"""CoWorld-VLA (AFARI-Research/CoWorld-VLA @9fd2010d, HF hmq1211/CoWorld-VLA), Qwen3-VL-2B + V-JEPA 2.1 ViT-g + VGGT planner.

Released NAVSIM PDM evaluation (scripts/evaluation/run_coworld_navsim_pdm.sh, configs/coworld_inference.yaml,
eval/navsim_agent.py WorldModelNavsimAgent):
  image    cam_f0 of the current frame only (num_history_image_frames 1), cv2 resize to frame_width x frame_height
           = 1024x512, scaled to [-1, 1], as history_images [B, 1, 3, H, W].
  state    history_trajectory = last 4 ego poses, navigation_command = argmax of the NAVSIM driving command,
           ego_status = [driving_command one-hot(4), velocity(2), acceleration(2)], ego_speed.
  model    AeActtokenVla: frozen Qwen3-VL-2B-Instruct (run online, use_cached_features false), external V-JEPA 2.1
           vitG and VGGT context encoders, HMEF flow action head (10 steps). Output 8 poses (x, y, heading) at 0.5 s.
  weights  checkpoints/model_state_dict.pt (11.37 GB) contains vlm.*, external_jepa_encoder.*,
           external_vggt_encoder.*, projectors and action_head.*, so no separate Qwen / V-JEPA / VGGT download is
           needed; the Qwen3-VL config and processor files are fetched from Qwen/Qwen3-VL-2B-Instruct.

Inputs: front camera + ego velocity / acceleration / past poses + turn command. No LiDAR, goal, route or map.
Precision: FP16 only (config dtype bfloat16 and autocast bfloat16 in the agent). BF16 tensors are converted to FP16
when loading. The real model does not fit this 15 GiB RAM box, so on CPU the check uses a tiny random-init FP32
model of the same architecture (2 Qwen layers, 12 V-JEPA blocks, 2 VGGT blocks).
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import pinned_fetch
import plan as plan_mod
from adapters.base import Adapter, legacy_single_command

REPO = "https://github.com/AFARI-Research/CoWorld-VLA.git"
REPO_SHA = "9fd2010d55137b376a271aad7cf1433637bbaefd"
CKPT = "checkpoints/model_state_dict.pt"
QWEN_FILES = ("config.json", "preprocessor_config.json", "video_preprocessor_config.json", "tokenizer_config.json",
              "tokenizer.json", "vocab.json", "merges.txt", "chat_template.json", "generation_config.json")
DEPS = ("diffusers==0.44.0", "transformers==5.27.1", "tokenizers==0.23.3", "huggingface_hub==2.9.0", "safetensors", "omegaconf",
        "antlr4-python3-runtime", "torchmetrics", "lightning-utilities", "qwen-vl-utils", "timm", "einops",
        "matplotlib", "opencv-python-headless", "pillow", "regex", "filelock", "fsspec", "packaging", "tqdm",
        "requests", "numpy", "httpx2", "httpcore2", "h11", "idna", "certifi", "truststore", "typing_extensions",
        "anyio", "hf-xet", "urllib3", "charset_normalizer", "pyyaml", "contourpy", "cycler", "fonttools",
        "kiwisolver", "pyparsing", "python-dateutil", "six", "av")
FH, FW = 512, 1024


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_weights(folder: Path) -> tuple[Path | None, Path]:
    folder = Path(folder)
    ck = None
    for d in (folder, folder / "coworld_vla"):
        if (d / CKPT).is_file():
            ck = d / CKPT
        elif (d / "model_state_dict.pt").is_file():
            ck = d / "model_state_dict.pt"
    qwen = None
    for d in (folder / "qwen3vl", folder / "coworld_vla" / "qwen3vl", folder.parent / "qwen3vl"):
        if all((d / f).is_file() for f in QWEN_FILES):
            qwen = d
    if qwen is None or (ck is None and torch.cuda.is_available()):
        raise FileNotFoundError(f"CoWorld-VLA weights missing under {folder}. "
                                "Run ROVER=coworld_vla bash gpu_jobs/mars-three/download_weights.sh first.")
    return ck, qwen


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


def _repo_path(repo: Path) -> None:
    for r in (str(repo), str(Path(repo) / "models" / "vggt")):
        if r not in sys.path:
            sys.path.insert(1, r)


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


def _patch_builders(repo: Path, qwen: Path, tiny: bool, dtype) -> None:
    """Build Qwen3-VL from its config (weights come from the CoWorld checkpoint), use SDPA instead of
    flash_attention_2, and build VGGT / V-JEPA without their own checkpoints."""
    import transformers
    cls = transformers.Qwen3VLForConditionalGeneration

    def from_cfg(c, path, *a, **k):
        cfgq = transformers.Qwen3VLConfig.from_pretrained(str(qwen))
        if tiny:
            cfgq.text_config.num_hidden_layers = 2
            cfgq.vision_config.depth = 2
        return c._from_config(cfgq, attn_implementation="sdpa")
    cls.from_pretrained = classmethod(from_cfg)
    _repo_path(repo)
    import models.vlm.qwen3_vl as q
    if hasattr(q, "Qwen3VLForConditionalGeneration"):
        q.Qwen3VLForConditionalGeneration.from_pretrained = classmethod(from_cfg)
    _orig_proc = transformers.AutoProcessor.from_pretrained

    def proc(path, *a, **k):
        return _orig_proc(str(qwen), *a, **k)
    transformers.AutoProcessor.from_pretrained = proc
    if hasattr(q, "AutoProcessor"):
        q.AutoProcessor.from_pretrained = proc

    from vggt.models.vggt import VGGT
    VGGT.from_pretrained = classmethod(lambda c, *a, **k: c())
    if tiny:
        sys.path.insert(0, str(Path(repo) / "models" / "vjepa2"))
        from app.vjepa_2_1.models import vision_transformer as vt
        base = vt.VisionTransformer

        def small_vt(*a, **k):
            k["depth"] = 12  # smallest depth with a defined hierarchical-layer table
            return base(*a, **k)
        vt.VisionTransformer = small_vt
        agg = VGGT.__init__.__globals__["Aggregator"]

        class SmallAgg(agg):
            def __init__(self, *a, **k):
                k["depth"] = 2
                super().__init__(*a, **k)
        VGGT.__init__.__globals__["Aggregator"] = SmallAgg


def load_model(repo: Path, weights, device: str, cache: Path):
    ck, qwen = weights
    tiny = device == "cpu"
    dtype = torch.float32 if tiny else torch.float16
    _patch_builders(Path(repo), Path(qwen), tiny, dtype)
    from omegaconf import OmegaConf
    from models.factory import build_world_model
    import models.trajectory_model as tm
    cfg = OmegaConf.load(str(Path(repo) / "configs" / "coworld_inference.yaml"))
    OmegaConf.set_struct(cfg, False)
    cfg.model.dtype = "float32" if tiny else "float16"
    cfg.model.use_cached_features = False
    cfg.model.load_history_images_from_cache = False
    cfg.model.vlm.model_path = str(qwen)
    cfg.model.external_vggt_context.vggt_model_path = str(qwen)
    jepa_tmp = None
    if tiny:
        sys.path.insert(0, str(Path(repo) / "models" / "vjepa2"))
        from app.vjepa_2_1.models import vision_transformer as vt
        m = vt.vit_gigantic_xformers(img_size=(384, 384), patch_size=16, num_frames=8, tubelet_size=2, use_sdpa=True,
                                     use_SiLU=False, wide_SiLU=True, uniform_power=False, use_rope=True,
                                     img_temporal_dim_size=1, interpolate_rope=True, n_output_distillation=1)
        jepa_tmp = Path(cache) / "coworld_tiny_vjepa.pt"
        torch.save({"encoder": m.state_dict()}, str(jepa_tmp))
        del m
        cfg.model.external_jepa_context.teacher_ckpt = str(jepa_tmp)
    else:
        # the V-JEPA loader needs a checkpoint file; give it the CoWorld checkpoint's own encoder tensors
        raw = torch.load(str(ck), map_location="cpu", weights_only=False)
        sd = raw.get("model_state_dict", raw.get("state_dict", raw)) if isinstance(raw, dict) else raw
        enc = {k[len("external_jepa_encoder."):]: v for k, v in sd.items() if k.startswith("external_jepa_encoder.")}
        jepa_tmp = Path(cache) / "coworld_vjepa_from_ckpt.pt"
        torch.save({"encoder": enc}, str(jepa_tmp))
        cfg.model.external_jepa_context.teacher_ckpt = str(jepa_tmp)
    cfg.model.external_jepa_context.teacher_dtype = "float32" if tiny else "float16"
    torch.manual_seed(0)
    model = build_world_model(cfg)
    if tiny:
        _random_init(model)
    else:
        sd = {k: (v.to(torch.float16) if torch.is_tensor(v) and v.dtype == torch.bfloat16 else v)
              for k, v in sd.items()}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        del sd, raw
        missing = [k for k in missing if "num_batches_tracked" not in k]
        if missing:
            raise RuntimeError(f"CoWorld-VLA missing keys: {missing[:5]} ({len(missing)})")
    if jepa_tmp is not None and jepa_tmp.is_file():
        jepa_tmp.unlink()
    model.to(device=device, dtype=dtype).eval()
    bad = [n for n, p in model.named_parameters() if p.dtype == torch.bfloat16]
    if bad:
        raise RuntimeError(f"BF16 parameters present: {bad[:5]}")
    return (model, tiny), {"params": int(sum(p.numel() for p in model.parameters())),
                           "weights": "tiny random-init FP32 (CPU)" if tiny else "real hmq1211/CoWorld-VLA FP16"}


class CoWorldVLAAdapter(Adapter):
    rover_key = "coworld_vla"

    def setup(self) -> None:
        self.deps_dir = self.cache / "pydeps" / "coworld_vla"
        self.deps = ensure_deps(self.deps_dir)
        _use_paths(self.deps_dir)
        self.repo = ensure_repo(self.cache / "repos" / "coworld_vla")
        self.weights = ensure_weights(self.cache / "weights" / "coworld_vla")

    def load(self) -> None:
        _use_paths(self.deps_dir)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        (self.model, self.tiny), info = load_model(self.repo, self.weights, self.device, self.cache)
        self.info = {**info, "device": f"{self.device} {'fp32' if self.tiny else 'fp16'}"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        import cv2
        img = np.asarray(frames[-1]["cam_f0"])[..., :3].astype(np.uint8)
        img = cv2.resize(img, (FW, FH), interpolation=cv2.INTER_AREA)
        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        t = t.mul(2.0).sub(1.0).clamp(-1.0, 1.0)
        vel = [float(v) for v in ego.get("velocity", (0.0, 0.0))][:2]
        acc = [float(v) for v in ego.get("acceleration", (0.0, 0.0))][:2]
        cmd = [float(x) for x in (ego.get("command") or [0.0, 1.0, 0.0, 0.0])]
        nav = int(np.argmax(cmd[:4]))
        oh = np.zeros(4, np.float32)
        oh[min(nav, 3)] = 1.0
        hist = [[float(v) for v in p[:3]] for p in (ego.get("history") or [[0.0, 0.0, 0.0]])]
        hist = [hist[0]] * (4 - len(hist)) + hist[-4:]
        status = np.concatenate([oh, np.asarray(vel, np.float32), np.asarray(acc, np.float32)])
        return {"history_images": t[None, None], "history_trajectory": torch.tensor([hist], dtype=torch.float32),
                "navigation_command": torch.tensor([nav]), "ego_speed": torch.tensor([float(np.hypot(*vel))]),
                "ego_status": torch.tensor(status[None], dtype=torch.float32),
                "trajectory_interval_s": torch.tensor([0.5])}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        dtype = torch.float32 if self.tiny else torch.float16
        inp = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
        inp["history_images"] = inp["history_images"].to(dtype)
        torch.manual_seed(42)
        with torch.no_grad():
            pred = self.model.predict_trajectory(inp)
        traj = pred[:1, :8, :3].detach().float().cpu()
        return traj, {"finite": bool(torch.isfinite(traj).all())}

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=raw, dt=0.5, heading_source="model")

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, 960)[None, :, None].repeat(540, 0).repeat(3, 2).astype(np.uint8)
        ego = {"velocity": (6.0, 0.0), "acceleration": (0.0, 0.0), "command": [0.0, 1.0, 0.0, 0.0],
               "history": [[0.0, 0.0, 0.0]] * 4}
        traj, extra = self.forward(self.preprocess([{"cam_f0": g}], ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 960x540 front camera, straight command, 6 m/s",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(v), 4) for v in traj[0, 0]],
                "last_pose": [round(float(v), 4) for v in traj[0, -1]],
                "plan_abs_sum": round(float(traj.abs().sum()), 4),
                "finite": extra["finite"],
                "command": legacy_single_command(traj)}
