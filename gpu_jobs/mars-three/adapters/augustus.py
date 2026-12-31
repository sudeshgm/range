"""AUGUstus (NAVSIM v1 PDMS 94.6, RL stage 2), Qwen3.5-2B backbone with a flow-matching action head.

Official code: haha-yuki-haha/AUGUstus @cdec55273e501b26cc25e2262103ebb224917ebb (AUGUstus_SFT).
Official weights: Hugging Face yuki-hahaha/AUGUstus RL/stage2_94.6/ (model.safetensors 6,314,641,860 B,
  sha256 6f0c4cb8..., stored bfloat16; plus config.json, config.yaml, processor/tokenizer files,
  chat_template.jinja and action_norm_stats.json). The checkpoint holds the whole model.

Official NAVSIM path (data_process 2_0/4_1, prompts/default.txt, model/dataset.py, test_qwen3p5.py) -> adapter:
  video     cam_l0, cam_f0, cam_r0 of 4 history frames (2 Hz). Crops: L0/R0 [28:-28, 416:-416], F0 [:-56];
            stitched left-front-right, cv2 resize to 2048x512. Passed as a video with fps 2 metadata.
  prompt    default.txt filled with the turn command (TURN LEFT / GO FORWARD / TURN RIGHT), ego state
            "vx: .. m/s, vy: .. m/s, ax: .. m/s², ay: .. m/s²" and the 4 history poses [-1.5 s .. 0.0 s].
  model     TransfusionQwen3p5, 3 flow-matching steps, cfg 1.0, action-first. FP16 on CUDA, FP32 on CPU.
            BF16 checkpoint tensors are cast on load; the constructor's BF16 cast is redirected.
  output    (1, 8, 3) poses at 0.5 s with heading.
CPU check: on CPU a tiny random-init model of the same architecture (4 language layers, 2 vision blocks) is
used unless AUGUSTUS_FULL_CPU=1.
Deps: transformers==5.9.0 isolated in cache/pydeps/augustus.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch

import pinned_fetch
from adapters.base import Adapter, legacy_single_command

REPO = "https://github.com/haha-yuki-haha/AUGUstus.git"
REPO_SHA = "cdec55273e501b26cc25e2262103ebb224917ebb"
HF_REPO = "yuki-hahaha/AUGUstus"
STAGE = "RL/stage2_94.6"
CKPT_FILE = f"{STAGE}/model.safetensors"
CKPT_BYTES = 6314641860
SIDE_FILES = ("action_norm_stats.json", "chat_template.jinja", "config.json", "config.yaml",
              "generation_config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json")
CAMS = ("cam_l0", "cam_f0", "cam_r0")
HIST = 4
POSES = 8
COMMANDS = {0: "TURN LEFT", 1: "GO FORWARD", 2: "TURN RIGHT", 3: "GO FORWARD"}

DEPS = ("transformers==5.9.0", "opencv-python-headless")
DEPS_MARKER = ".augustus_deps_v1"


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def _install(deps_dir: Path, pkgs, idx=()) -> None:
    if importlib.util.find_spec("pip") is not None:
        cmd = [sys.executable, "-m", "pip", "install"]
    elif shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--python", sys.executable]
    else:
        raise RuntimeError("neither pip nor uv available")
    subprocess.run([*cmd, "--quiet", "--no-deps", "--target", str(deps_dir), *idx, *pkgs], check=True)


def ensure_deps(deps_dir: Path) -> str:
    deps_dir = Path(deps_dir)
    marker = deps_dir / DEPS_MARKER
    if not marker.is_file():
        deps_dir.mkdir(parents=True, exist_ok=True)
        _install(deps_dir, ["transformers==5.9.0"])
        _install(deps_dir, ["opencv-python-headless"], ["--default-index", "https://pypi.org/simple"])
        tv = "torchvision==0.29.2+cpu" if torch.version.cuda is None else "torchvision==0.29.2"
        idx = ["--index-url", "https://download.pytorch.org/whl/cpu"] if torch.version.cuda is None else []
        _install(deps_dir, [tv], idx)
        for d in deps_dir.iterdir():
            if d.name == "torch" or d.name.startswith(("torch-", "nvidia", "cuda")):
                shutil.rmtree(d) if d.is_dir() else d.unlink()
        marker.write_text("ok\n")
    p = str(deps_dir)
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)
    import transformers
    if transformers.__version__ != "5.9.0":
        raise RuntimeError(f"AUGUstus needs transformers 5.9.0, found {transformers.__version__} at {transformers.__file__}")
    return p


def ensure_side_files(folder: Path) -> Path:
    """Config, processor and tokenizer files of RL/stage2_94.6 (small, not the weights)."""
    folder = Path(folder)
    stage = folder / STAGE if (folder / STAGE).is_dir() or not (folder / "config.json").is_file() else folder
    stage.mkdir(parents=True, exist_ok=True)
    for name in SIDE_FILES:
        dst = stage / name
        if dst.is_file() and dst.stat().st_size > 0:
            continue
        tmp = dst.with_suffix(dst.suffix + ".part")
        urllib.request.urlretrieve(f"https://huggingface.co/{HF_REPO}/resolve/main/{STAGE}/{name}", tmp)
        tmp.replace(dst)
    return stage


def ensure_weights(folder: Path) -> Path:
    folder = Path(folder)
    for path in (folder / CKPT_FILE, folder / "augustus" / CKPT_FILE, folder / "model.safetensors"):
        if path.is_file() and path.stat().st_size == CKPT_BYTES:
            return path
    raise FileNotFoundError(
        f"AUGUstus weight missing or not {CKPT_BYTES} bytes under {folder}. "
        "Run ROVER=augustus bash gpu_jobs/mars-three/download_weights.sh first."
    )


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


def _tiny_dir(stage: Path, cache_dir: Path) -> Path:
    out = Path(cache_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in SIDE_FILES:
        shutil.copy2(stage / name, out / name)
    cfg = json.loads((stage / "config.json").read_text())
    tc = cfg["text_config"]
    tc["num_hidden_layers"] = 4
    tc["layer_types"] = tc["layer_types"][:4]
    cfg["vision_config"]["depth"] = 2
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    return out


def load_model(repo: Path, stage: Path, ckpt: Path | None, device: str, tiny_dir: Path):
    sft = str(Path(repo) / "AUGUstus_SFT")
    if sft not in sys.path:
        sys.path.insert(0, sft)
    from model.model_qwen3p5 import TransfusionQwen3p5

    tiny = device == "cpu" and os.environ.get("AUGUSTUS_FULL_CPU") != "1"
    dtype = torch.float16 if device == "cuda" else torch.float32
    src = _tiny_dir(stage, tiny_dir) if tiny else Path(stage)
    stats = json.loads((Path(stage) / "action_norm_stats.json").read_text())

    # The config-only constructor casts the backbone to BF16; use the working dtype instead.
    orig_to = torch.nn.Module.to

    def patched_to(self, *args, **kwargs):
        args = tuple(dtype if a is torch.bfloat16 else a for a in args)
        if kwargs.get("dtype") is torch.bfloat16:
            kwargs["dtype"] = dtype
        return orig_to(self, *args, **kwargs)

    torch.nn.Module.to = patched_to
    try:
        model = TransfusionQwen3p5(
            qwen_model_name=str(src), traj_token=8, action_dim=3, num_inference_steps=3, timestep_shift=1.0,
            lambda_diffusion=10.0, cfg_scale=1.0, freeze_vision_encoder=True, freeze_llm=True, max_cot_tokens=512,
            action_norm=True, action_stats=stats, dim_weights=[1.0, 1.0, 1.0], action_repr="absolute",
            ada_layer_mode="full", cot_components=["prediction"], use_action_first=True,
            action_first_generate_cot=True, skip_backbone_weight_load=True,
        )
    finally:
        torch.nn.Module.to = orig_to

    if tiny:
        _random_init(model)
        matched, loaded = "n/a", "tiny random-init (CPU)"
    else:
        from safetensors.torch import load_file
        if ckpt is None:
            raise FileNotFoundError("AUGUstus checkpoint required")
        sd = load_file(str(ckpt))
        clean = {}
        for k, v in sd.items():
            kk = k
            changed = True
            while changed:
                changed = False
                for pre in ("module.", "model."):
                    if kk.startswith(pre):
                        kk = kk[len(pre):]
                        changed = True
            clean[kk] = v.to(dtype) if v.is_floating_point() else v
        own = model.state_dict()
        missing = [k for k in own if k not in clean]
        if len(missing) > 0.02 * len(own):
            raise RuntimeError(f"AUGUstus checkpoint missing {len(missing)}/{len(own)} tensors, e.g. {missing[:5]}")
        model.load_state_dict(clean, strict=False)
        matched = f"{len(own) - len(missing)}/{len(own)}"
        loaded = "real yuki-hahaha/AUGUstus RL/stage2_94.6"
        del sd, clean
    model.to(device=device, dtype=dtype).eval().requires_grad_(False)
    bad = [n for n, p in model.named_parameters() if p.dtype == torch.bfloat16]
    if bad:
        raise RuntimeError(f"BF16 parameters remain: {bad[:3]}")
    info = {
        "model": "AUGUstus RL stage 2 (Qwen3.5-2B + flow-matching action head)",
        "params": int(sum(p.numel() for p in model.parameters())),
        "weights": loaded,
        "checkpoint_tensors": matched,
        "dtype": str(dtype),
        "tiny": tiny,
    }
    return (model, tiny), info


def stitch(frames_by_cam: dict) -> list:
    import cv2
    from PIL import Image
    out = []
    for i in range(HIST):
        l0 = np.asarray(frames_by_cam["cam_l0"][i])
        f0 = np.asarray(frames_by_cam["cam_f0"][i])
        r0 = np.asarray(frames_by_cam["cam_r0"][i])
        if l0.shape[0] >= 1080 and l0.shape[1] >= 1920:
            l0 = l0[28:-28, 416:-416]
            f0 = f0[:-56]
            r0 = r0[28:-28, 416:-416]
        stitched = np.concatenate([l0, f0, r0], axis=1)
        stitched = cv2.resize(np.ascontiguousarray(stitched), (2048, 512))
        out.append(Image.fromarray(np.ascontiguousarray(stitched), mode="RGB"))
    return out


def prompt_text(repo: Path, velocity, acceleration, command, history) -> str:
    template = (Path(repo) / "AUGUstus_SFT" / "prompts" / "default.txt").read_text()
    v = [float(x) for x in np.asarray(velocity, dtype=np.float64).reshape(-1)[:2]]
    a = [float(x) for x in np.asarray(acceleration, dtype=np.float64).reshape(-1)[:2]]
    while len(v) < 2:
        v.append(0.0)
    while len(a) < 2:
        a.append(0.0)
    cmd = [float(x) for x in (command or [0.0, 1.0, 0.0, 0.0])][:4]
    name = COMMANDS[int(np.argmax(cmd))] if any(cmd) else "GO FORWARD"
    state = f"vx: {v[0]:.2f} m/s, vy: {v[1]:.2f} m/s, ax: {a[0]:.2f} m/s², ay: {a[1]:.2f} m/s²"
    hist = [[round(float(x), 2) for x in list(p)[:3]] for p in (history or [])][-4:]
    while len(hist) < 4:
        hist.insert(0, hist[0] if hist else [0.0, 0.0, 0.0])
    return template.format(driving_command=name, ego_dynamic_state=state, historical_x_y_angle=str(hist))


def forward(bundle, repo: Path, video: list, prompt: str):
    model, tiny = bundle
    proc = model.processor
    msgs = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": [{"type": "video", "video": video}, {"type": "text", "text": prompt}]},
    ]
    kw = {}
    tmpl = getattr(proc, "chat_template", None)
    if "enable_thinking" in str(tmpl or ""):
        kw["enable_thinking"] = False
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    text = text.replace("<think>\n\n</think>\n\n", "")
    meta = [{"total_num_frames": len(video), "fps": 2.0, "duration": len(video) / 2.0,
             "frames_indices": list(range(len(video)))}]
    inp = proc(text=[text], videos=[video], video_metadata=meta, padding=True, return_tensors="pt")
    p = next(model.parameters())
    inp = {k: (v.to(p.device, p.dtype) if v.is_floating_point() else v.to(p.device)) if torch.is_tensor(v) else v
           for k, v in inp.items()}
    torch.manual_seed(0)
    with torch.inference_mode():
        traj, _cot = model.generate_trajectory(
            input_ids=inp["input_ids"], attention_mask=inp.get("attention_mask"),
            pixel_values_videos=inp["pixel_values_videos"], video_grid_thw=inp["video_grid_thw"], cfg_scale=1.0)
    traj = traj.detach().float().cpu()
    if traj.ndim == 2:
        traj = traj[None]
    traj = traj[:, :POSES, :3]
    return traj, {"finite": bool(torch.isfinite(traj).all()), "prompt_tokens": int(inp["input_ids"].shape[1])}


class AugustusAdapter(Adapter):
    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "AUGUstus")
        ensure_deps(self.cache / "pydeps" / "augustus")
        self.stage = ensure_side_files(self.cache / "weights" / "augustus")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.ckpt = None
        if not (self.device == "cpu" and os.environ.get("AUGUSTUS_FULL_CPU") != "1"):
            self.ckpt = ensure_weights(self.cache / "weights" / "augustus")

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.bundle, info = load_model(self.repo, self.stage, self.ckpt, self.device,
                                       self.cache / "weights" / "augustus" / "tiny_config")
        self.info = {**info, "device": f"{self.device} {'fp16' if self.device == 'cuda' else 'fp32'}"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        hist = list(frames[-HIST:])
        while len(hist) < HIST:
            hist.insert(0, hist[0])
        by_cam = {c: [f[c] for f in hist] for c in CAMS}
        return {"video": stitch(by_cam),
                "prompt": prompt_text(self.repo, ego.get("velocity", (0.0, 0.0)),
                                      ego.get("acceleration", (0.0, 0.0)),
                                      ego.get("command", [0.0, 1.0, 0.0, 0.0]), ego.get("history"))}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.bundle, self.repo, inputs["video"], inputs["prompt"])

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, 1920)[None, :, None].repeat(1080, 0).repeat(3, 2).astype(np.uint8)
        frame = {c: g for c in CAMS}
        ego = {"velocity": (6.0, 0.0), "acceleration": (0.0, 0.0), "command": [0.0, 1.0, 0.0, 0.0],
               "history": [[-9.0, 0.0, 0.0], [-6.0, 0.0, 0.0], [-3.0, 0.0, 0.0], [0.0, 0.0, 0.0]]}
        traj, extra = self.forward(self.preprocess([frame] * HIST, ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 1920x1080 left/front/right x4 history stitched, GO FORWARD, 6 m/s",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(x), 4) for x in traj[0, 0]],
                "last_pose": [round(float(x), 4) for x in traj[0, -1]],
                **extra,
                "command": legacy_single_command(traj)}
