"""SV-WAM (arXiv 2609.03602), six-view Wan2.2 world-action transformer planner, 12 poses at 2 Hz.

Official code: JinyangWang427/SV-WAM @5ff4b8acb1759e2cfb2cfffb6d17d47d85e1f326.
Official weights: Hugging Face jinyang11111/svwam
  transformer/diffusion_pytorch_model.bin 10,004,784,881 B, sha256 58ac9f22..., stored BF16 (~5B params)
  transformer/config.json, norm_stats_autodrive_2hz_8action.json,
  autodrive_t5_embedding.pt 116,434 B, sha256 da2b6095... (precomputed text embedding; no T5 encoder).
VAE: Wan-AI/Wan2.2-TI2V-5B-Diffusers vae/diffusion_pytorch_model.safetensors 2,818,777,808 B, sha256 62cd18f1....

Official inference (svwam/planner.py, preprocessing.py, sampling.py, examples/prepare_navsim.py) -> adapter:
  images   6 cameras x 4 history frames, order front_left, front, front_right, rear_right, rear, rear_left =
           cam_l0, cam_f0, cam_r0, cam_r2, cam_b0, cam_l2. /255, resize 256x455, crop (16, 3, 224, 448),
           concat views horizontally -> [1, 3, 4, 224, 2688], scaled to [-1, 1].
  state    [4, 8] = driving command (4) + vx, vy, ax, ay per history frame, min/max normalised.
           Past velocity / acceleration are finite differences of the history poses; current uses the given values;
           the current command is repeated for the history frames.
  sampler  Wan VAE encode of history (+ zero future placeholders), 10 flow-matching steps on 12 action tokens.
  output   decoded increments -> (1, 12, 3) poses at 0.5 s (+0.5 .. +6.0 s) with heading.
Precision: FP16 on CUDA, FP32 on CPU. The release runs BF16; the one hardcoded `.to(torch.bfloat16)` before the
patch embedding is redirected to the patch-embedding weight dtype.
CPU check: tiny random-init transformer (2 of 30 layers) with the real VAE, unless SVWAM_FULL_CPU=1.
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

REPO = "https://github.com/JinyangWang427/SV-WAM.git"
REPO_SHA = "5ff4b8acb1759e2cfb2cfffb6d17d47d85e1f326"
HF_REPO = "jinyang11111/svwam"
VAE_REPO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
TRANSFORMER_FILE = "transformer/diffusion_pytorch_model.bin"
TRANSFORMER_BYTES = 10004784881
VAE_FILE = "vae/diffusion_pytorch_model.safetensors"
VAE_BYTES = 2818777808
SMALL_FILES = ("transformer/config.json", "norm_stats_autodrive_2hz_8action.json", "autodrive_t5_embedding.pt")
VIEW_CAMS = (("front_left", "cam_l0"), ("front", "cam_f0"), ("front_right", "cam_r0"),
             ("rear_right", "cam_r2"), ("rear", "cam_b0"), ("rear_left", "cam_l2"))
CAMS = tuple(c for _, c in VIEW_CAMS)
HIST = 4
POSES = 12
STEPS = 10
DT = 0.5
DEPS_MARKER = ".svwam_deps_v1"


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def _install(deps_dir: Path, pkgs, idx=()) -> None:
    if importlib.util.find_spec("pip") is not None:
        cmd = [sys.executable, "-m", "pip", "install"]
    elif shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--python", sys.executable]
    else:
        raise RuntimeError("neither pip nor uv available")
    subprocess.run([*cmd, "--quiet", "--target", str(deps_dir), *idx, *pkgs], check=True)


def ensure_deps(deps_dir: Path) -> str:
    deps_dir = Path(deps_dir)
    marker = deps_dir / DEPS_MARKER
    if not marker.is_file():
        deps_dir.mkdir(parents=True, exist_ok=True)
        _install(deps_dir, ["diffusers==0.36.0", "transformers==4.57.1", "peft==0.17.1", "accelerate",
                            "huggingface_hub<1.0", "safetensors"])
        tv = "torchvision==0.29.2+cpu" if torch.version.cuda is None else "torchvision==0.29.2"
        idx = ["--index-url", "https://download.pytorch.org/whl/cpu"] if torch.version.cuda is None else []
        _install(deps_dir, [tv, "--no-deps"], idx)
        for d in list(deps_dir.iterdir()):
            n = d.name
            if n in ("torch", "triton", "functorch", "torchgen") or n.startswith(
                    ("torch-", "nvidia", "cuda_", "triton-")):
                shutil.rmtree(d) if d.is_dir() else d.unlink()
        marker.write_text("ok\n")
    p = str(deps_dir)
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)
    return p


def _fetch(url: str, dst: Path) -> None:
    if dst.is_file() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dst)


def ensure_small(folder: Path) -> Path:
    folder = Path(folder)
    for name in SMALL_FILES:
        _fetch(f"https://huggingface.co/{HF_REPO}/resolve/main/{name}", folder / name)
    _fetch(f"https://huggingface.co/{VAE_REPO}/resolve/main/vae/config.json", folder / "wan_vae" / "vae" / "config.json")
    return folder


def ensure_weights(folder: Path) -> tuple[Path, Path]:
    folder = Path(folder)
    tr = folder / TRANSFORMER_FILE
    vae = None
    for cand in (folder / "wan_vae" / VAE_FILE, folder / VAE_FILE):
        if cand.is_file() and cand.stat().st_size == VAE_BYTES:
            vae = cand
            break
    if not (tr.is_file() and tr.stat().st_size == TRANSFORMER_BYTES) or vae is None:
        raise FileNotFoundError(
            f"SV-WAM weights missing under {folder} (need {TRANSFORMER_FILE} and wan_vae/{VAE_FILE}). "
            "Run ROVER=svwam bash gpu_jobs/mars-three/download_weights.sh first."
        )
    return tr, vae.parent.parent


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


def load_model(repo: Path, small: Path, weights, device: str):
    repo = str(repo)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from diffusers.models import AutoencoderKLWan
    from svwam.models.transformer import CasualWorldActionTransformer
    from svwam.sampling import TrajectorySampler

    tiny = device == "cpu" and os.environ.get("SVWAM_FULL_CPU") != "1"
    dtype = torch.float16 if device == "cuda" else torch.float32
    small = Path(small)
    cfg = json.loads((small / "transformer" / "config.json").read_text())
    for k in ("_class_name", "_diffusers_version", "_name_or_path"):
        cfg.pop(k, None)
    if tiny:
        cfg["num_layers"] = 2
        model = CasualWorldActionTransformer(**cfg)
        _random_init(model)
        loaded, matched = "tiny random-init transformer (CPU) + real Wan2.2 VAE", "n/a"
        vae_root = small / "wan_vae"
        if not (vae_root / VAE_FILE).is_file():
            _fetch(f"https://huggingface.co/{VAE_REPO}/resolve/main/{VAE_FILE}", vae_root / VAE_FILE)
    else:
        tr, vae_root = weights
        model = CasualWorldActionTransformer.from_pretrained(str(Path(tr).parent), torch_dtype=dtype)
        loaded, matched = "real jinyang11111/svwam", "all"
    vae = AutoencoderKLWan.from_pretrained(str(vae_root), subfolder="vae", torch_dtype=dtype)

    # The release casts the patch-embedding input to BF16; use the weight dtype instead.
    pe = model.patch_embedding
    orig = pe.forward
    pe.forward = lambda x, _o=orig, _p=pe: _o(x.to(_p.weight.dtype))

    model.to(device=device, dtype=dtype).eval().requires_grad_(False)
    vae.to(device=device, dtype=dtype).eval().requires_grad_(False)
    bad = [n for m in (model, vae) for n, p in m.named_parameters() if p.dtype == torch.bfloat16]
    if bad:
        raise RuntimeError(f"BF16 parameters remain: {bad[:3]}")

    stats = json.loads((small / "norm_stats_autodrive_2hz_8action.json").read_text())["norm_stats"]["observation.state"]
    emb = torch.load(str(small / "autodrive_t5_embedding.pt"), map_location="cpu", weights_only=True)
    if isinstance(emb, dict):
        emb = emb.get("t5_embedding", emb.get("prompt_embeds"))
    emb = emb[:64].float()
    prompt = torch.nn.functional.pad(emb, (0, 0, 0, 64 - emb.shape[0])).unsqueeze(0)
    sampler = TrajectorySampler(vae, model)
    info = {
        "model": "SV-WAM (Wan2.2 world-action transformer + Wan VAE)",
        "params": int(sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in vae.parameters())),
        "weights": loaded,
        "checkpoint_tensors": matched,
        "dtype": str(dtype),
        "tiny": tiny,
    }
    return (sampler, stats, prompt), info


def ego_state_rows(ego: dict) -> np.ndarray:
    vel = [float(v) for v in ego.get("velocity", (0.0, 0.0))][:2]
    acc = [float(v) for v in ego.get("acceleration", (0.0, 0.0))][:2]
    cmd = [float(x) for x in (ego.get("command") or [0.0, 1.0, 0.0, 0.0])][:4]
    poses = [[float(v) for v in p[:3]] for p in (ego.get("history") or [[0.0, 0.0, 0.0]])]
    poses = [poses[0]] * (HIST - len(poses)) + poses[-HIST:]
    xy = np.array([[p[0], p[1]] for p in poses], dtype=np.float64)
    v = np.zeros((HIST, 2))
    for i in range(HIST - 1):
        v[i] = (xy[i + 1] - xy[i]) / DT
    v[-1] = vel
    a = np.zeros((HIST, 2))
    for i in range(HIST - 1):
        a[i] = (v[i + 1] - v[i]) / DT
    a[-1] = acc
    rows = [cmd + list(v[i]) + list(a[i]) for i in range(HIST)]
    return np.asarray(rows, dtype=np.float32)


def forward(bundle, images: dict, ego_state: np.ndarray):
    from svwam.preprocessing import decode_trajectory, prepare_images, prepare_state

    sampler, stats, prompt = bundle
    device = next(sampler.transformer.parameters()).device
    history = prepare_images(images).to(device, dtype=torch.float32)
    state = prepare_state(ego_state, stats, device)
    gen = torch.Generator(device=device).manual_seed(1234)
    normalized = sampler(history, state, prompt, steps=STEPS, generator=gen)
    traj = decode_trajectory(normalized).float().cpu()[None]
    return traj, {"finite": bool(torch.isfinite(traj).all())}


class SVWAMAdapter(Adapter):
    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "SV-WAM")
        ensure_deps(self.cache / "pydeps" / "svwam")
        self.small = ensure_small(self.cache / "weights" / "svwam")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.weights = None
        if not (self.device == "cpu" and os.environ.get("SVWAM_FULL_CPU") != "1"):
            self.weights = ensure_weights(self.cache / "weights" / "svwam")

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.bundle, info = load_model(self.repo, self.small, self.weights, self.device)
        self.info = {**info, "device": f"{self.device} {'fp16' if self.device == 'cuda' else 'fp32'}"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        hist = list(frames[-HIST:])
        while len(hist) < HIST:
            hist.insert(0, hist[0])
        images = {key: np.stack([np.asarray(f[cam], dtype=np.uint8) for f in hist]) for key, cam in VIEW_CAMS}
        return {"images": images, "ego_state": ego_state_rows(ego)}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.bundle, inputs["images"], inputs["ego_state"])

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, 1920)[None, :, None].repeat(1080, 0).repeat(3, 2).astype(np.uint8)
        frame = {c: g for c in CAMS}
        ego = {"velocity": (6.0, 0.0), "acceleration": (0.0, 0.0), "command": [0.0, 1.0, 0.0, 0.0],
               "history": [[-9.0, 0.0, 0.0], [-6.0, 0.0, 0.0], [-3.0, 0.0, 0.0], [0.0, 0.0, 0.0]]}
        traj, extra = self.forward(self.preprocess([frame] * HIST, ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 1920x1080 x6 cameras x4 history, straight command, 6 m/s",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(x), 4) for x in traj[0, 0]],
                "last_pose": [round(float(x), 4) for x in traj[0, -1]],
                **extra,
                "command": legacy_single_command(traj)}
