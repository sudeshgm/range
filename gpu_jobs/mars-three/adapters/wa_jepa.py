"""WA-JEPA (AFARI-Research/WA-JEPA @bec2966) as a Range rover: ROVER=wa_jepa. Plain zero-shot inference of the
released checkpoint, no adaptation.

Model (models/multiview_causal_future_jepa.py, configs/wa_jepa_navsim_epdms.yaml, the preset of the reported 91.7
EPDMS on NAVSIM v2 navtest): V-JEPA 2.1 ViT-L/16 encoder (vjepa2_1_vit_large_384) over 4 cameras (l0 f0 r0 b0) x 4
history frames at 256x512 -> scene projector -> a joint flow predictor (12 layers, 512-d) that denoises the future
scene tokens and the ego trajectory together (4 flow steps, flow_inference_seed 1) -> 8 poses at 0.5 s.
Inputs (eval/navsim_agent.py WorldModelFeatureBuilder): history_images [1, 4, 4, 3, 256, 512] (time, view; each image
cv2.resize INTER_AREA to 512x256, /255, x2-1), history_trajectory [1, 4, 3] (the 4 ego poses of the last 4 NAVSIM
frames in the current ego frame, current last = 0), ego_status [1, 8] = driving command one-hot (4: left, straight,
right, unknown) + velocity (2) + acceleration (2). NO goal point, NO route polyline, NO map, NO LiDAR
(SensorConfig lidar_pc=False). 1162 tensors, 787.7 M parameters including the EMA target encoder (304.7 M) that
inference does not run.

Checkpoint: https://huggingface.co/AFARI-Research/WA-JEPA/resolve/main/model_state_dict.pt, 1 575 763 741 B,
sha256 e1d3be01...d6408 (LFS oid), Apache-2.0, not gated. Its header lists the encoder and target encoder (302
tensors each), so the separate Meta V-JEPA 2.1 file the YAML names (model.vjepa2_ckpt, require_pretrained: true) is
not needed: the model is built without it (as configs/wa_jepa_hugsim.yaml does) and the released state dict fills
every tensor (1162/1162, checked against the checkpoint header read with HTTP range requests).
Deviations (none changes a weight): the config is read with OmegaConf and model.vjepa2_ckpt / require_pretrained are
overridden to skip the pretrained download; fp32 on every device (the YAML dtype bfloat16 is a training setting).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import registry
from adapters.base import Adapter, run

SPEC = registry.get("wa_jepa")
REPO = SPEC.repo
REPO_SHA = SPEC.repo_sha
CKPT_NAME = SPEC.weights[0].files[0]
CONFIG = "configs/wa_jepa_navsim_epdms.yaml"
CAMS = ("cam_l0", "cam_f0", "cam_r0", "cam_b0")  # configs/wa_jepa_navsim_epdms.yaml data.camera_names
IMG_H, IMG_W = 256, 512
HISTORY = 4
TENSORS = 1162
PIP_PACKAGES = ("einops", "omegaconf", "timm>=0.9,<1.0", "opencv-python-headless")
PIP_MODULES = ("einops", "omegaconf", "timm", "cv2")


def ensure_repo(dest: Path) -> Path:
    if not (dest / "models" / "multiview_causal_future_jepa.py").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", REPO, str(dest)])
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        run(["git", "fetch", "--depth", "1", "origin", REPO_SHA], cwd=dest)
        run(["git", "checkout", "--quiet", REPO_SHA], cwd=dest)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        raise SystemExit(f"WA-JEPA HEAD {sha} is not {REPO_SHA}")
    return dest


def ensure_deps(cache: Path) -> dict:
    """einops + omegaconf + timm<1 + opencv. Never touches torch or numpy."""
    import importlib.util

    torch_before = torch.__version__
    pins = cache / "pip_constraints_wa_jepa.txt"
    pins.parent.mkdir(parents=True, exist_ok=True)
    pins.write_text(f"torch=={torch_before}\nnumpy=={np.__version__}\n")
    need = [pkg for mod, pkg in zip(PIP_MODULES, PIP_PACKAGES) if importlib.util.find_spec(mod) is None]
    if need:
        run([sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), *need])
    if torch.__version__ != torch_before:
        raise RuntimeError(f"torch changed {torch_before} -> {torch.__version__}; refusing")
    import timm

    return {"torch": torch.__version__, "timm": timm.__version__}


def image_tensor(img: np.ndarray) -> torch.Tensor:
    """WorldModelFeatureBuilder._image_tensor_from_camera: cv2.resize to (512, 256) INTER_AREA, /255, x2-1, clamp."""
    import cv2

    if img.shape[:2] != (IMG_H, IMG_W):
        img = cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
    return t.mul(2.0).sub(1.0).clamp(-1.0, 1.0)


def history_images(frames: list[dict]) -> torch.Tensor:
    """[1, T, V, 3, 256, 512], oldest first, views in CAMS order (compute_features stacks per time then per view)."""
    hist = frames[-HISTORY:]
    if len(hist) < HISTORY:
        hist = [hist[0]] * (HISTORY - len(hist)) + list(hist)  # before t = 1.5 s the oldest frame repeats (parked)
    per_time = [torch.stack([image_tensor(fr[c]) for c in CAMS], dim=0) for fr in hist]
    return torch.stack(per_time, dim=0)[None]


def ego_inputs(ego: dict) -> dict:
    """history_trajectory (4, 3) from ego["history"] (already relative to the current ego frame, current last),
    ego_status (8,) = command one-hot + velocity + acceleration, as compute_features builds them."""
    hist = ego.get("history") or [[0.0, 0.0, 0.0]] * HISTORY
    hist = [list(map(float, h)) for h in hist][-HISTORY:]
    if len(hist) < HISTORY:
        hist = [hist[0]] * (HISTORY - len(hist)) + hist
    cmd = np.asarray(ego["command"], dtype=np.float32).ravel()
    if cmd.size != 4:
        raise ValueError(f"driving_command must have 4 values, got {cmd.size}")
    nav = min(int(np.argmax(cmd)), 3)
    oh = np.zeros(4, dtype=np.float32)
    oh[nav] = 1.0
    status = np.concatenate([oh, np.asarray(ego["velocity"], dtype=np.float32).ravel(),
                             np.asarray(ego["acceleration"], dtype=np.float32).ravel()])
    return {"history_trajectory": torch.tensor(hist, dtype=torch.float32)[None],
            "ego_status": torch.from_numpy(status)[None]}


def build_model(repo: Path) -> torch.nn.Module:
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from omegaconf import OmegaConf
    from models import build_world_model

    cfg = OmegaConf.load(repo / CONFIG)
    cfg.model.vjepa2_ckpt = None  # the released checkpoint already holds the encoder (see the module docstring)
    cfg.model.require_pretrained = False
    return build_world_model(OmegaConf.to_container(cfg, resolve=True))


def load_model(repo: Path, ckpt: Path, device: str) -> tuple[torch.nn.Module, dict]:
    model = build_model(repo)
    blob = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    raw = blob.get("model_state_dict", raw) if isinstance(blob, dict) else raw
    own = model.state_dict()
    missing = sorted(set(own) - set(raw))
    unexpected = sorted(set(raw) - set(own))
    bad = [k for k in own if k in raw and tuple(raw[k].shape) != tuple(own[k].shape)]
    if missing or unexpected or bad:
        raise RuntimeError(f"WA-JEPA checkpoint matched {len(own) - len(missing)}/{len(own)}: missing {len(missing)} "
                           f"{missing[:6]}, unexpected {len(unexpected)} {unexpected[:6]}, wrong shape {len(bad)} {bad[:6]}")
    model.load_state_dict({k: v for k, v in raw.items()}, strict=True)
    del blob, raw
    model.to(device).float().eval()
    return model, {"weights_matched": f"{len(own)}/{len(own)}", "tensors": len(own),
                   "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1)}


def wa_forward(model: torch.nn.Module, inputs: dict, device: str) -> tuple[torch.Tensor, dict]:
    feats = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.predict_trajectory(feats)
    traj = out.detach().float().cpu()
    if traj.ndim == 2:
        traj = traj[None]
    if tuple(traj.shape[-2:]) != (8, 3):
        raise RuntimeError(f"WA-JEPA trajectory shape {tuple(traj.shape)} is not (B, 8, 3)")
    if not torch.isfinite(traj).all():
        raise RuntimeError("WA-JEPA trajectory has non-finite values")
    return traj, {}


class WaJepaAdapter(Adapter):
    def weights_file(self) -> Path:
        w = self.spec.weights[0]
        path = self.cache / "weights" / w.subdir / w.files[0]
        if not path.exists() or path.stat().st_size < 1_000_000_000:
            raise FileNotFoundError(f"WA-JEPA weight missing: expected {path}. Run bash gpu_jobs/mars-three/"
                                    f"download_weights.sh with ROVER={self.rover} first. No command invented.")
        return path

    def setup(self) -> None:
        self.ckpt = self.weights_file()
        self.versions = ensure_deps(self.cache)
        self.repo = ensure_repo(self.cache / "WA-JEPA")

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, cfg = load_model(self.repo, self.ckpt, self.device)
        self.info = {"checkpoint": self.ckpt.name, "repo_sha": REPO_SHA, "device": f"{self.device} fp32",
                     "deps": self.versions, **cfg}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        return {"history_images": history_images(frames), **ego_inputs(ego)}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return wa_forward(self.model, inputs, self.device)

    def single(self) -> dict:
        self.open()
        gray = np.full((IMG_H, IMG_W, 3), 128, dtype=np.uint8)
        frames = [{c: gray for c in CAMS}] * HISTORY
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [0.0, 0.0], "acceleration": [0.0, 0.0],
               "history": [[0.0, 0.0, 0.0]] * HISTORY}
        plan, extra, _rec = self.step(frames, ego)
        first = [round(float(x), 4) for x in plan.trajectory[0, 0].tolist()]
        return {"state": "loaded", **self.info, "input": "uniform grey 512x256 x4 cams x4 frames, straight command, zero speed",
                "poses": int(plan.trajectory.shape[1]), "first_pose": first, **extra}
