"""LightWAM-AD epoch 100 (L1ziang), NAVSIM front-camera one-pass planner on Wan2.1-T2V-1.3B.

Official code: L1ziang/LightWAM-AD branch lightwam-ad @a6bf8af4699c3fb2f1c91c71a07010c7a7286d58.
Official weights: Hugging Face l1ziang/LightWAM-AD-e100 step_131700.pt (221,205,573 B, sha256 7b880759c6c4...),
  format lightwam_ad_v1 (backbone LoRA + adapters + trajectory head + proprio encoder).
Base model: Wan-AI/Wan2.1-T2V-1.3B diffusion_pytorch_model.safetensors (5,676,070,424 B) and Wan2.1_VAE.pth (507,609,880 B).

Official prediction (experiments/navsim/predict_navhard.py, task lightwam_ad_navsim_front_384x672) -> adapter:
  image    current front camera cam_f0, torchvision resize to 384x672 (bilinear, antialias), mean/std 0.5 -> [-1, 1].
  proprio  [velocity(2), acceleration(2), driving_command(4)] of the current frame.
  text     fixed prompt (use_dynamic_prompt false), cached umt5-xxl context [256, 4096], file
           sha256(prompt).t5_len256.wan21t2v1.3b.pt. The cache is not published. Like SimWAM, setup() makes it once
           on the GPU VM with LightWAM-AD's own text encoder and tokenizer (scripts/precompute_navsim_text_embeds.py)
           when it is missing. umt5-xxl is 11.4 GB, so it is only fetched there, never for the local CPU check.
  infer    model.infer_action(prompt=None, input_image, action_horizon=8, proprio, context, context_mask), one pass.
  output   denorm_odo: x = (a+1)/2*66.74 - 1.57, y = (a+1)/2*42 - 19.68, heading = (a+1)/2*3.53 - 1.67; 8 poses at 0.5 s.

Precision: FP16 on CUDA (official eval is bf16, not allowed), FP32 on CPU.
CPU check: random-init model of the release architecture (skip_dit_load_from_pretrain, real VAE) with a zero text
context, unless LIGHTWAM_AD_FULL_CPU=1.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import pinned_fetch
from adapters.base import Adapter, legacy_single_command

REPO = "https://github.com/L1ziang/LightWAM-AD.git"
REPO_SHA = "a6bf8af4699c3fb2f1c91c71a07010c7a7286d58"
CKPT = "step_131700.pt"
CKPT_BYTES = 221205573
BASE = "Wan-AI/Wan2.1-T2V-1.3B"
DIT = "diffusion_pytorch_model.safetensors"
VAE = "Wan2.1_VAE.pth"
TEXT = "models_t5_umt5-xxl-enc-bf16.pth"
CONTEXT_LEN = 256
TEXT_ENCODER_ID = "wan21t2v1.3b"
FIXED_PROMPT = (
    "A high-quality, photorealistic dashboard camera view of autonomous driving. "
    "Given the current front-camera observation and current ego state, "
    "predict and generate the next 4 seconds of realistic driving continuation, "
    "Maintain temporal consistency, stable camera perspective, natural motion flow without jitter or artifacts, "
    "clear details, and realistic physics. "
)
PROMPT_SHA256 = "e1b26da9cd82c90fee00b335cbd6bf4bb6fdd6afea70f0a078da3b26c5747f39"
CONTEXT_FILE = f"{PROMPT_SHA256}.t5_len{CONTEXT_LEN}.{TEXT_ENCODER_ID}.pt"
VIDEO_SIZE = (384, 672)
HORIZON = 8
DEPS_MARKER = ".lightwam_ad_deps_v1"


def ensure_repo(dest: Path) -> Path:
    dest = Path(dest)
    if not (dest / ".git").exists() and not (dest / "src" / "simwam").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", "--branch", "lightwam-ad", REPO, str(dest)], check=True)
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_deps(deps_dir: Path) -> Path:
    deps_dir = Path(deps_dir)
    marker = deps_dir / DEPS_MARKER
    if not marker.is_file():
        deps_dir.mkdir(parents=True, exist_ok=True)
        pkgs = ["hydra-core", "omegaconf", "einops", "safetensors", "transformers==4.49.0", "sentencepiece",
                "modelscope", "imageio", "tqdm", "pyyaml", "ftfy"]
        tv = "torchvision==0.29.2+cpu" if torch.version.cuda is None else "torchvision==0.29.2"
        if importlib.util.find_spec("pip") is not None:
            cmd = [sys.executable, "-m", "pip", "install"]
        elif shutil.which("uv"):
            cmd = ["uv", "pip", "install", "--python", sys.executable]
        else:
            raise RuntimeError("neither pip nor uv available")
        subprocess.run([*cmd, "--quiet", "--target", str(deps_dir), *pkgs], check=True)
        idx = ["--index-url", "https://download.pytorch.org/whl/cpu"] if torch.version.cuda is None else []
        if not (deps_dir / "torchvision").is_dir():
            subprocess.run([*cmd, "--quiet", "--no-deps", "--target", str(deps_dir), *idx, tv], check=True)
        for d in list(deps_dir.iterdir()):
            if d.name in ("torch", "triton", "functorch", "torchgen") or d.name.startswith(
                    ("torch-", "nvidia", "cuda_", "triton-")):
                shutil.rmtree(d) if d.is_dir() else d.unlink()
        marker.write_text("ok\n")
    s = str(deps_dir)
    if s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)
    return deps_dir


def _use_deps(deps_dir: Path) -> None:
    s = str(deps_dir)
    if s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)


def base_dir(cache: Path) -> Path:
    return Path(cache) / "weights" / "lightwam_ad_base"


def find_file(folder: Path, name: str, size: int | None = None) -> Path | None:
    folder = Path(folder)
    if not folder.exists():
        return None
    for p in [folder / name, *folder.rglob(name)]:
        if p.is_file() and (size is None or p.stat().st_size == size):
            return p
    return None


def link_base(cache: Path, weights: Path) -> Path:
    """Lay the downloaded base files out as DIFFSYNTH_MODEL_BASE_PATH/Wan-AI/Wan2.1-T2V-1.3B/."""
    root = base_dir(cache)
    dst = root / BASE
    dst.mkdir(parents=True, exist_ok=True)
    for name in (DIT, VAE, TEXT):
        src = find_file(weights, name) or find_file(root, name)
        if src is not None and not (dst / name).exists():
            (dst / name).symlink_to(src.resolve())
    tok = None
    for folder in (Path(weights), root):
        if folder.exists():
            hits = list(folder.rglob("google/umt5-xxl/spiece.model"))
            if hits:
                tok = hits[0].parent
                break
    if tok is not None and not (dst / "google" / "umt5-xxl").exists():
        (dst / "google").mkdir(exist_ok=True)
        (dst / "google" / "umt5-xxl").symlink_to(tok.resolve())
    return root


def context_path(cache: Path) -> Path:
    return Path(cache) / "weights" / "lightwam_ad" / "text_embeds_cache" / CONTEXT_FILE


def ensure_context(cache: Path, device: str) -> Path:
    """Make the fixed-prompt umt5 context once, as scripts/precompute_navsim_text_embeds.py does."""
    path = context_path(cache)
    if path.is_file():
        return path
    if hashlib.sha256(FIXED_PROMPT.encode("utf-8")).hexdigest() != PROMPT_SHA256:
        raise RuntimeError("FIXED_PROMPT does not hash to the LightWAM-AD cache name")
    from simwam.models.wan22.helpers.loader import _load_registered_model, _resolve_configs
    from simwam.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer

    _, text_config, _, tokenizer_config = _resolve_configs(
        model_id=BASE, tokenizer_model_id=BASE, redirect_common_files=False)
    text_config.download_if_necessary()
    tokenizer_config.download_if_necessary()
    dtype = torch.float16 if device == "cuda" else torch.float32
    encoder = _load_registered_model(text_config.path, "wan_video_text_encoder", torch_dtype=dtype, device=device).eval()
    tokenizer = HuggingfaceTokenizer(name=tokenizer_config.path, seq_len=CONTEXT_LEN)
    with torch.no_grad():
        ids, mask = tokenizer([FIXED_PROMPT], return_mask=True, add_special_tokens=True)
        ids, mask = ids.to(device), mask.to(device=device, dtype=torch.bool)
        ctx = encoder(ids, mask)
    payload = {"context": ctx[0].detach().to("cpu", torch.float16).contiguous(),
               "mask": mask[0].detach().to("cpu", torch.bool).contiguous()}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(path) + ".tmp")
    os.replace(str(path) + ".tmp", path)
    del encoder
    return path


def build_model(repo: Path, device: str, tiny: bool):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from hydra.utils import instantiate
    from simwam.utils.config_resolvers import register_default_resolvers

    register_default_resolvers()
    GlobalHydra.instance().clear()
    overrides = ["task=lightwam_ad_navsim_front_384x672"]
    if tiny:
        overrides.append("model.skip_dit_load_from_pretrain=true")
    with initialize_config_dir(config_dir=str(Path(repo) / "configs"), version_base="1.3"):
        cfg = compose(config_name="train", overrides=overrides)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = instantiate(cfg.model, model_dtype=dtype, device=device)
    if tiny:
        gen = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if not p.is_floating_point():
                    continue
                if name.endswith("bias"):
                    p.zero_()
                elif p.ndim == 1:
                    p.fill_(1.0)
                else:
                    p.normal_(0.0, 0.02, generator=gen)
    return model


def load_model(repo: Path, cache: Path, device: str):
    src = str(Path(repo) / "src")
    if src not in sys.path:
        sys.path.insert(1, src)
    tiny = device == "cpu" and os.environ.get("LIGHTWAM_AD_FULL_CPU") != "1"
    weights = Path(cache) / "weights" / "lightwam_ad"
    root = link_base(cache, weights)
    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(root)
    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true" if tiny else os.environ.get("DIFFSYNTH_SKIP_DOWNLOAD", "false")
    if not tiny:
        ckpt = find_file(weights, CKPT, CKPT_BYTES)
        if ckpt is None:
            raise FileNotFoundError(f"LightWAM-AD {CKPT} missing under {weights}. "
                                    "Run ROVER=lightwam_ad bash gpu_jobs/mars-three/download_weights.sh first.")
        for name in (DIT, VAE):
            if not (root / BASE / name).is_file():
                raise FileNotFoundError(f"Wan2.1-T2V-1.3B {name} missing under {root / BASE}. Run the download script.")
    model = build_model(repo, device, tiny)
    if tiny:
        context = torch.zeros(CONTEXT_LEN, 4096)
        mask = torch.ones(CONTEXT_LEN, dtype=torch.bool)
        loaded = "random-init release architecture, zero text context (CPU check)"
    else:
        model.load_checkpoint(str(ckpt), optimizer=None)
        cpath = ensure_context(cache, device)
        payload = torch.load(cpath, map_location="cpu", weights_only=True)
        context, mask = payload["context"], payload["mask"].bool()
        if tuple(context.shape) != (CONTEXT_LEN, 4096) or not torch.isfinite(context.float()).all():
            raise ValueError("fixed-prompt context cache has the wrong shape or non-finite values")
        loaded = "real l1ziang/LightWAM-AD-e100 step_131700 + Wan2.1-T2V-1.3B"
    dtype = torch.float16 if device == "cuda" else torch.float32
    context = context.to(dtype).clone()
    context[~mask] = 0
    model.eval()
    info = {"model": "LightWAM-AD epoch 100 (Wan2.1-T2V-1.3B + LoRA adapters + trajectory head)",
            "params": int(sum(p.numel() for p in model.parameters())), "weights": loaded,
            "dtype": str(dtype), "tiny": tiny, "context_sha": PROMPT_SHA256}
    return {"model": model, "context": context, "mask": torch.ones_like(mask), "device": device, "dtype": dtype}, info


def image_tensor(image: np.ndarray) -> torch.Tensor:
    from PIL import Image
    pil = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
    try:
        from torchvision.transforms import functional as F
    except ImportError:  # lifecycle stub runs without the isolated deps; image content is unused there
        arr = np.asarray(pil.resize((VIDEO_SIZE[1], VIDEO_SIZE[0]), Image.BILINEAR), dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1)
        return ((t - 0.5) / 0.5).unsqueeze(0).contiguous()
    t = F.to_tensor(pil)
    t = F.resize(t, size=list(VIDEO_SIZE), interpolation=F.InterpolationMode.BILINEAR, antialias=True)
    return F.normalize(t, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]).unsqueeze(0).contiguous()


def build_inputs(frames: list[dict], ego: dict) -> dict:
    vel = [float(v) for v in (ego.get("velocity") or [0.0, 0.0])][:2]
    acc = [float(v) for v in (ego.get("acceleration") or [0.0, 0.0])][:2]
    cmd = [float(v) for v in (ego.get("command") or [0.0, 0.0, 0.0, 1.0])][:4]
    while len(cmd) < 4:
        cmd.append(0.0)
    proprio = torch.tensor([vel + acc + cmd], dtype=torch.float32)
    return {"image": image_tensor(frames[-1]["cam_f0"]), "proprio": proprio}


def denorm_odo(a: torch.Tensor) -> torch.Tensor:
    x = (a[..., 0:1] + 1) / 2 * 66.74 - 1.57
    y = (a[..., 1:2] + 1) / 2 * 42 - 19.68
    h = (a[..., 2:3] + 1) / 2 * 3.53 - 1.67
    return torch.cat([x, y, h], dim=-1)


def forward(bundle: dict, inputs: dict) -> tuple[torch.Tensor, dict]:
    model = bundle["model"]
    dev, dtype = bundle["device"], bundle["dtype"]
    image = inputs["image"].to(dev, dtype)
    proprio = inputs["proprio"].to(dev, dtype)
    with torch.no_grad():
        pred = model.infer_action(prompt=None, input_image=image, action_horizon=HORIZON, proprio=proprio,
                                  context=bundle["context"].to(dev, dtype), context_mask=bundle["mask"].to(dev))
    a = pred["action"].detach().float().cpu()
    if a.ndim == 3:
        a = a[0]
    poses = denorm_odo(a)
    return poses.reshape(1, HORIZON, 3), {"finite": bool(torch.isfinite(poses).all())}


class LightWamAdAdapter(Adapter):
    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "lightwam_ad")
        ensure_deps(self.cache / "pydeps" / "lightwam_ad")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        _use_deps(self.cache / "pydeps" / "lightwam_ad")
        self.bundle, info = load_model(self.repo, self.cache, self.device)
        self.info = {**info, "device": f"{self.device} {'fp16' if self.device == 'cuda' else 'fp32'}"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        _use_deps(self.cache / "pydeps" / "lightwam_ad")
        return build_inputs(frames, ego)

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.bundle, inputs)

    def single(self) -> dict:
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        img[:500] = [180, 200, 220]
        img[500:] = [90, 85, 80]
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [6.0, 0.0], "acceleration": [0.0, 0.0]}
        self.open()
        traj, extra = self.forward(self.preprocess([{"cam_f0": img}], ego))
        return {"state": "loaded", **self.info,
                "input": "synthetic 1920x1080 CAM_F0, 6 m/s straight, go straight, fixed-prompt context",
                "trajectory": traj[0].tolist(), **extra,
                "command": legacy_single_command(traj)}
