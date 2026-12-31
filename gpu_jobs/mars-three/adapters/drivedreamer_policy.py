"""DriveDreamer-Policy (youngzhou1999/DriveDreamer-Policy @f35fe783, HF yangzhou99/DriveDreamer-Policy), Qwen3-VL-2B world-action planner.

Released NAVSIM inference (infer.py VLAAgent, starVLA/dataloader/navsim_dataset.py _get_sample, config ver_1225=1):
  image    current views in order cam_l0, cam_f0, cam_r0, each aspect-preserving centre crop to 16:9 then LANCZOS
           resize to 1024x576.
  state    previous -> current ego displacement in the current ego frame: [dx, dy, sin(dtheta), cos(dtheta)], with
           dx = (dx - 10.172484) / 8.805105 and dy = (dy - 0.360762) / 2.277741 (act_norm 1). Written into the
           <robot_history_action_0> token embedding.
  lang     "You are an autonomous driving agent. The navigation command for the current timestep is {turn left |
           keep straight | turn right | unknown}. Your task is to plan future actions based on the understanding
           of the driving scene." plus the history / 2d world / 3d world / action / reward query tokens.
  model    Qwenvl_OFT(infer_not_load_wan=1): Qwen3-VL-2B with 193 added special tokens, flow-matching DiT action head
           (10 steps), depth (PixelPerfectDepth) module built but not run by predict_action_infer_1d. The Wan2.1
           video head is not loaded at planning inference. Output (1, 8, 4) = [dx, dy, sin, cos] offsets from the
           current pose, decoded by deal_action_1225 to 8 poses (x, y, heading) at 0.5 s.
  weights  pytorch_model.pt (14.07 GB, BF16, 7.04B params incl. the 2.91B Wan head).

Inputs: left / front / right cameras + previous-to-current ego motion + turn command. No LiDAR, goal, route or map.
Precision: FP16 only (the release loads BF16 and autocasts BF16). BF16 tensors are converted to FP16 when loading.
The real model does not fit this 15 GiB RAM box, so on CPU the check uses a tiny random-init FP32 model of the same
architecture (2 Qwen layers, 2 vision blocks, 2 action DiT layers).
"""

from __future__ import annotations

import contextlib
import os
import importlib.util
import math
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import torch

import pinned_fetch
import plan as plan_mod
from adapters.base import Adapter, legacy_single_command

REPO = "https://github.com/youngzhou1999/DriveDreamer-Policy.git"
REPO_SHA = "f35fe7836625434dc4f67176a3967bf42b0d446d"
CKPT = "pytorch_model.pt"
CFG = "config.yaml"
QWEN_FILES = ("config.json", "preprocessor_config.json", "video_preprocessor_config.json", "tokenizer_config.json",
              "tokenizer.json", "vocab.json", "merges.txt", "chat_template.json", "generation_config.json")
TOKENS = "starVLA/model/modules/vlm/tools/add_qwen_special_tokens/world_tokens_all_64.txt"
DEPS = ("transformers==4.57.0", "tokenizers==0.22.2", "huggingface_hub==0.36.2", "diffusers==0.35.2", "safetensors",
        "qwen-vl-utils", "omegaconf", "antlr4-python3-runtime", "einops", "rich", "accelerate", "albumentations==1.4.18",
        "albucore==0.0.17", "opencv-python-headless", "pillow", "regex", "filelock", "fsspec", "packaging", "tqdm",
        "requests", "urllib3", "charset_normalizer", "idna", "certifi", "numpy", "pyyaml", "typing_extensions", "hf-xet", "timm", "scipy", "matplotlib", "imageio",
        "ftfy", "sentencepiece", "protobuf")
VIEWS = ("cam_l0", "cam_f0", "cam_r0")
TH, TW = 576, 1024
X_MEAN, X_STD, Y_MEAN, Y_STD = 10.172484, 8.805105, 0.360762, 2.277741
LABELS = ("turn left", "keep straight", "turn right", "unknown")
PROMPT = ("You are an autonomous driving agent. The navigation command for the current timestep is {c}. "
          "Your task is to plan future actions based on the understanding of the driving scene.")


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def _find(folder: Path, name: str) -> Path | None:
    for d in (folder, folder / "drivedreamer_policy"):
        if (d / name).is_file():
            return d / name
    return None


def ensure_weights(folder: Path) -> tuple[Path | None, Path, Path]:
    folder = Path(folder)
    ck, cfg = _find(folder, CKPT), _find(folder, CFG)
    qwen = None
    for d in (folder / "qwen3vl", folder / "drivedreamer_policy" / "qwen3vl", folder.parent / "qwen3vl"):
        if all((d / f).is_file() for f in QWEN_FILES):
            qwen = d
    if qwen is None or cfg is None or (ck is None and torch.cuda.is_available()):
        raise FileNotFoundError(f"DriveDreamer-Policy weights missing under {folder}. "
                                "Run ROVER=drivedreamer_policy bash gpu_jobs/mars-three/download_weights.sh first.")
    return ck, cfg, qwen


def _install(deps_dir: Path, pkgs, idx=()) -> None:
    if importlib.util.find_spec("pip") is not None:
        cmd = [sys.executable, "-m", "pip", "install"]
    elif shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--python", sys.executable]
    else:
        raise RuntimeError("neither pip nor uv available")
    subprocess.run([*cmd, "--quiet", "--no-deps", "--target", str(deps_dir), *idx, *pkgs], check=True)


def ensure_deps(deps_dir: Path) -> dict:
    deps_dir = Path(deps_dir)
    marker = deps_dir / ".ok"
    if not marker.is_file():
        deps_dir.mkdir(parents=True, exist_ok=True)
        _install(deps_dir, list(DEPS))
        tv = "torchvision==0.29.2+cpu" if torch.version.cuda is None else "torchvision==0.29.2"
        idx = ["--index-url", "https://download.pytorch.org/whl/cpu"] if torch.version.cuda is None else []
        _install(deps_dir, [tv], idx)
        for d in deps_dir.iterdir():
            if d.name == "torch" or d.name.startswith(("torch-", "nvidia", "cuda")):
                shutil.rmtree(d) if d.is_dir() else d.unlink()
        marker.write_text("ok\n")
    return {}


def _use_paths(deps_dir) -> None:
    p = str(deps_dir)
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)


def _random_init(model: torch.nn.Module) -> None:
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, prm in model.named_parameters():
            if "norm" in name.lower() and name.endswith("weight"):
                prm.fill_(1.0)
            elif name.endswith("bias"):
                prm.zero_()
            else:
                prm.normal_(0.0, 0.02, generator=gen)
        for _, buf in model.named_buffers():
            if buf.is_floating_point() and not torch.isfinite(buf.float()).all():
                buf.zero_()


def _prepare_vlm_dir(repo: Path, qwen: Path, cache: Path) -> Path:
    """Qwen3-VL config / processor files with the 193 world-action special tokens added (7-add_token.sh)."""
    from transformers import AutoProcessor
    root = Path(cache) / "drivedreamer_policy_vlm"
    vlm = root / "Qwen3-VL-2B-WorldAction"  # the loader picks the Qwen3 interface by name
    vlm.mkdir(parents=True, exist_ok=True)
    for f in QWEN_FILES:
        shutil.copy(Path(qwen) / f, vlm / f)
    proc = AutoProcessor.from_pretrained(str(vlm))
    toks = [l.strip() for l in open(Path(repo) / TOKENS) if l.strip()]
    proc.tokenizer.add_special_tokens({"additional_special_tokens": toks})
    proc.save_pretrained(str(vlm))
    return vlm


def load_model(repo: Path, weights, device: str, cache: Path):
    ck, cfg_path, qwen = weights
    repo = Path(repo)
    tiny = device == "cpu"
    dtype = torch.float32 if tiny else torch.float16
    if str(repo) not in sys.path:
        sys.path.insert(1, str(repo))
    vlm = _prepare_vlm_dir(repo, Path(qwen), Path(cache))

    import transformers
    from starVLA.model.modules.vlm.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration as Vendored

    def from_cfg(c, path, *a, **k):
        cfgq = transformers.AutoConfig.from_pretrained(str(vlm))
        cfgq._attn_implementation = "sdpa"
        for cc in (cfgq, cfgq.text_config, cfgq.vision_config):
            cc.dtype = "float32" if tiny else "float16"
        if tiny:
            cfgq.text_config.num_hidden_layers = 2
            cfgq.vision_config.depth = 2
        m = c._from_config(cfgq, attn_implementation="sdpa")
        proc = transformers.AutoProcessor.from_pretrained(str(vlm))
        m.resize_token_embeddings(len(proc.tokenizer))
        return m
    Vendored.from_pretrained = classmethod(from_cfg)

    # the Wan2.1 video head is only imported, never built, with infer_not_load_wan=1
    stub = types.ModuleType("starVLA.model.modules.video_model.wan_i2v_header")

    class WanWorldHead:
        def __init__(self, *a, **k):
            raise RuntimeError("Wan video head is not used for planning inference")
    stub.WanWorldHead = WanWorldHead
    sys.modules[stub.__name__] = stub

    import starVLA.model.modules.depth_model.models.ppd_train as ppd
    if device == "cpu":
        ppd.get_device = lambda: torch.device("cpu")
    _orig_load = torch.load

    def _load(f, *a, **k):
        if isinstance(f, (str, Path)) and "depth_model_ckpts" in str(f):
            return {}  # depth weights are part of pytorch_model.pt
        return _orig_load(f, *a, **k)
    torch.load = _load
    try:
        from starVLA.model.framework.QwenOFT import Qwenvl_OFT
        from omegaconf import OmegaConf
        cfg = OmegaConf.load(str(cfg_path))
        OmegaConf.set_struct(cfg, False)
        cfg.framework.qwenvl.base_vlm = str(vlm)
        cfg.framework.qwenvl.attn_implementation = "sdpa"
        if tiny:
            cfg.framework.action_model.diffusion_model_cfg.num_layers = 2
        torch.manual_seed(0)
        cwd = Path.cwd()
        os.chdir(repo)  # the depth config path is relative to the repo root
        try:
            model = Qwenvl_OFT(cfg, infer_not_load_wan=1)
        finally:
            os.chdir(cwd)
    finally:
        torch.load = _orig_load
    if tiny:
        _random_init(model)
    else:
        raw = torch.load(str(ck), map_location="cpu", weights_only=True)
        sd = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
        sd = {k: (v.to(torch.float16) if torch.is_tensor(v) and v.dtype == torch.bfloat16 else v)
              for k, v in sd.items() if not k.startswith("rgb_model.")}
        missing, _ = model.load_state_dict(sd, strict=False)
        del sd, raw
        missing = [k for k in missing if "num_batches_tracked" not in k]
        if missing:
            raise RuntimeError(f"DriveDreamer-Policy missing keys: {missing[:5]} ({len(missing)})")
    model.to(device=device, dtype=dtype).eval()
    bad = [n for n, p in model.named_parameters() if p.dtype == torch.bfloat16]
    if bad:
        raise RuntimeError(f"BF16 parameters present: {bad[:5]}")
    if device == "cpu":
        torch.Tensor.cuda = lambda self, *a, **k: self
        torch.autocast = lambda *a, **k: contextlib.nullcontext()
    return (model, tiny), {"params": int(sum(p.numel() for p in model.parameters())),
                           "weights": "tiny random-init FP32 (CPU)" if tiny else "real yangzhou99/DriveDreamer-Policy FP16"}


def _crop_resize(img: np.ndarray):
    from PIL import Image
    im = Image.fromarray(np.asarray(img)[..., :3].astype(np.uint8)).convert("RGB")
    w, h = im.size
    if w / h > TW / TH:
        cw = int(TW / TH * h)
        left = (w - cw) // 2
        im = im.crop((left, 0, (w + cw) // 2, h))
    elif w / h < TW / TH:
        ch = int(TH / TW * w)
        top = (h - ch) // 2
        im = im.crop((0, top, w, (h + ch) // 2))
    return im.resize((TW, TH), resample=Image.LANCZOS)


class DriveDreamerPolicyAdapter(Adapter):
    rover_key = "drivedreamer_policy"

    def setup(self) -> None:
        self.deps_dir = self.cache / "pydeps" / "drivedreamer_policy"
        self.deps = ensure_deps(self.deps_dir)
        _use_paths(self.deps_dir)
        self.repo = ensure_repo(self.cache / "repos" / "drivedreamer_policy")
        self.weights = ensure_weights(self.cache / "weights" / "drivedreamer_policy")

    def load(self) -> None:
        _use_paths(self.deps_dir)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        (self.model, self.tiny), info = load_model(self.repo, self.weights, self.device, self.cache)
        self.info = {**info, "device": f"{self.device} {'fp32' if self.tiny else 'fp16'}"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        cur = frames[-1]
        imgs = [_crop_resize(cur.get(v, cur["cam_f0"])) for v in VIEWS]
        hist = [[float(v) for v in p[:3]] for p in (ego.get("history") or [])]
        if len(hist) >= 2:
            px, py, ph = hist[-2]  # previous pose in the current ego frame
            dx, dy, dth = -px, -py, -ph
        else:
            vel = [float(v) for v in ego.get("velocity", (0.0, 0.0))]
            dx, dy, dth = vel[0] * 0.5, vel[1] * 0.5, 0.0
        dth = math.remainder(dth, 2 * math.pi)
        state = np.array([[(dx - X_MEAN) / X_STD, (dy - Y_MEAN) / Y_STD, math.sin(dth), math.cos(dth)]], np.float32)
        cmd = [float(x) for x in (ego.get("command") or [0.0, 1.0, 0.0, 0.0])]
        lang = PROMPT.format(c=LABELS[min(int(np.argmax(cmd[:4])), 3)])
        return {"examples": [{"image": imgs, "state": state, "lang": lang}]}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        torch.manual_seed(42)
        with torch.no_grad():
            out = self.model.predict_action_infer_1d(inputs["examples"])
        pred = np.asarray(out["normalized_actions"], dtype=np.float64)[:1, :8]
        dxy = pred[..., :2].copy()
        dxy[..., 0] = dxy[..., 0] * X_STD + X_MEAN
        dxy[..., 1] = dxy[..., 1] * Y_STD + Y_MEAN
        th = np.arctan2(pred[..., 2], pred[..., 3])
        th = np.remainder(th + math.pi, 2 * math.pi) - math.pi
        traj = torch.tensor(np.concatenate([dxy, th[..., None]], axis=-1), dtype=torch.float32)
        return traj, {"finite": bool(torch.isfinite(traj).all())}

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=raw, dt=0.5, heading_source="model")

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, 960)[None, :, None].repeat(540, 0).repeat(3, 2).astype(np.uint8)
        ego = {"velocity": (6.0, 0.0), "acceleration": (0.0, 0.0), "command": [0.0, 1.0, 0.0, 0.0],
               "history": [[-3.0, 0.0, 0.0], [0.0, 0.0, 0.0]]}
        traj, extra = self.forward(self.preprocess([{"cam_f0": g, "cam_l0": g, "cam_r0": g}], ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 960x540 left/front/right cameras, straight command, 6 m/s",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(v), 4) for v in traj[0, 0]],
                "last_pose": [round(float(v), 4) for v in traj[0, -1]],
                "plan_abs_sum": round(float(traj.abs().sum()), 4),
                "finite": extra["finite"],
                "command": legacy_single_command(traj)}
