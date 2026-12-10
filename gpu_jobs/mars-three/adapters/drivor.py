"""DrivoR (valeoai/DrivoR @fc6e5aa, Apache-2.0; "Driving on Registers"), camera only, NAVSIM v1.

Checkpoint drivor_Nav1_train_only_85k_25epochs.ckpt (GitHub release `model_weights`, 305,525,829 B): NAVSIM v1, the 85k
navtrain samples only, 25 epochs (README PDMS 93.1). 467 tensors, every one loaded strictly. The model is a DINOv2
ViT-S/14-reg4 with LoRA (rank 32) per camera that compresses each 1148x672 image into 16 learned register tokens, a
transformer decoder that turns 64 learned queries into 64 trajectory proposals (8 poses, 0.5 s apart, x y heading,
NAVSIM ego frame), and a scorer head that predicts the PDM sub-scores of each proposal; the plan is the proposal with
the highest combined score (drivor_model.py: argmax of pdm_score). No BEV, no LiDAR (drivoR.yaml: lidar_pc: []).

Official inference path (DrivoRAgent.compute_trajectory):
  DrivoRFeatureBuilder: the cameras in the order cam_f0, cam_b0, cam_l0, cam_r0 (the builder lists f0, b0, l0, l1, l2, r0,
    r1, r2 and keeps the ones with an image; the config asks for f0, l0, r0, b0), each resized to image_size [1148, 672]
    and normalised with the ImageNet mean / std -> (1, 4, 3, 672, 1148).
  ego_status (1, 4 frames, 11) = ego_pose(3), velocity(2), acceleration(2), driving_command(4) per history frame. With
    full_history_status false the model reads only the last frame: ego_status[:, -1]. The last frame's pose is the
    origin of the local frame (0, 0, 0), so the 11 values are 0, 0, 0, vx, vy, ax, ay, command.
Fairness: cameras + own velocity / acceleration + the turn command; no LiDAR, no target / goal / route point, no
centreline. The earlier ego poses of the history are never read.

Deviations (none changes the weights):
  - timm's DINOv2 download is skipped (pretrained=False): the checkpoint holds the whole ViT (`lora_vit.*`, including the
    1x3936x384 position embedding) next to the LoRA matrices.
  - pytorch_lightning is imported by the repo's pylogger only for rank_zero_only; a pass-through stub is used when it is
    not installed. The config is the `config:` section of drivoR.yaml read with PyYAML (no OmegaConf, no Hydra).
  - GridMask (training augmentation) is inactive in eval mode. The model is deterministic: no seed needed.
  - timm 1.0.15 is the repo's pin; the adapter runs with whatever timm is installed (the strict load plus the forward
    check in test_drivor.py would fail if its ViT changed shape).
"""

from __future__ import annotations

import contextlib
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import torch

import navsim_path
import registry
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("drivor")
REPO = SPEC.repo
REPO_SHA = SPEC.repo_sha
CKPT_FILE = SPEC.weights[0].files[0]  # drivor_Nav1_train_only_85k_25epochs.ckpt
CKPT_BYTES = 305_525_829
CAMS = tuple(c.name for c in SPEC.cams)  # cam_f0, cam_b0, cam_l0, cam_r0 (the model's camera order)
IMG_W, IMG_H = 1148, 672
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
AGENT_DIR = Path("navsim") / "agents" / "drivoR"
MODEL_FILE = AGENT_DIR / "drivor_model.py"
FEATURES_FILE = AGENT_DIR / "drivor_features.py"
CONFIG_FILE = Path("navsim") / "planning" / "script" / "config" / "common" / "agent" / "drivoR.yaml"
CKPT_PREFIX = "agent._drivor_model."
WEIGHTS_EXPECTED = 467
STATUS_DIM = 11  # ego_pose(3) + velocity(2) + acceleration(2) + driving_command(4)
PROPOSALS = 64
POSES = 8


class AttrDict(dict):
    """dict with attribute access, recursively: the OmegaConf subset DrivoRModel uses (cfg.x, cfg["x"], "x" in cfg)."""

    def __init__(self, data: dict) -> None:
        super().__init__({k: AttrDict(v) if isinstance(v, dict) else v for k, v in data.items()})

    def __getattr__(self, key: str):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


def read_config(repo: Path) -> AttrDict:
    import yaml

    cfg = yaml.safe_load((repo / CONFIG_FILE).read_text())["config"]
    return AttrDict(cfg)


def ensure_repo(dest: Path) -> Path:
    """valeoai/DrivoR at the pinned commit; only `navsim/` is checked out (the nuplan-devkit submodule is not needed)."""
    if not (dest / MODEL_FILE).exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO, str(dest)])
        run(["git", "sparse-checkout", "set", "navsim"], cwd=dest)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        run(["git", "fetch", "--depth", "1", "origin", REPO_SHA], cwd=dest)
        run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", REPO_SHA], cwd=dest)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        raise SystemExit(f"DrivoR HEAD {sha} is not {REPO_SHA}")
    return dest


def ensure_weights(folder: Path) -> Path:
    path = folder / CKPT_FILE
    if not (path.is_file() and path.stat().st_size == CKPT_BYTES):
        raise FileNotFoundError(f"DrivoR weight missing or not {CKPT_BYTES} bytes: {path}. Run ROVER=drivor bash "
                                "gpu_jobs/mars-three/download_weights.sh first. No command invented.")
    return path


def ensure_deps() -> dict:
    """timm, einops, safetensors, PyYAML (all imported by the repo's image encoder) must already be installed; torch is
    never touched. pytorch_lightning is stubbed (pylogger only needs rank_zero_only)."""
    import einops
    import safetensors
    import timm
    import yaml  # noqa: F401

    try:
        import pytorch_lightning  # noqa: F401
        pl_note = getattr(pytorch_lightning, "__version__", "stub (rank_zero_only pass-through)")
    except ImportError:
        name = "pytorch_lightning.utilities"
        pkg = types.ModuleType("pytorch_lightning")
        pkg.__path__ = []
        util = types.ModuleType(name)
        util.rank_zero_only = lambda fn: fn
        sys.modules["pytorch_lightning"] = pkg
        sys.modules[name] = util
        pkg.utilities = util
        pl_note = "stub (rank_zero_only pass-through)"
    return {"torch": torch.__version__, "timm": timm.__version__, "einops": einops.__version__,
            "safetensors": safetensors.__version__, "pytorch_lightning": pl_note}


@contextlib.contextmanager
def no_pretrained_download():
    """ImgEncoder calls timm.create_model(..., pretrained=True) for the DINOv2 weights; the checkpoint holds every one of
    them (467/467 strict), so skip the download: pretrained=False."""
    import timm

    real = timm.create_model

    def create_model(name, *args, **kwargs):
        kwargs["pretrained"] = False
        kwargs.pop("pretrained_cfg_overlay", None)
        # timm >= 1.0.2x rejects the bare "timm/<arch>" id the repo passes (1.0.15 accepts it): the same architecture name
        return real(name[len("timm/"):] if name.startswith("timm/") else name, *args, **kwargs)

    timm.create_model = create_model
    try:
        yield
    finally:
        timm.create_model = real


def build_model(repo: Path) -> tuple[torch.nn.Module, AttrDict]:
    navsim_path.use_navsim(repo)
    config = read_config(repo)
    from navsim.agents.drivoR.drivor_model import DrivoRModel

    with no_pretrained_download():
        model = DrivoRModel(config)
    return model, config


def load_model(repo: Path, ckpt_path: Path) -> tuple[torch.nn.Module, dict]:
    model, config = build_model(repo)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    state = {k[len(CKPT_PREFIX):]: v for k, v in raw.items() if k.startswith(CKPT_PREFIX)}
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in raw if not k.startswith(CKPT_PREFIX)] + [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if missing or unexpected or wrong or len(state) != WEIGHTS_EXPECTED:
        raise RuntimeError(f"DrivoR checkpoint matched badly: {len(state)} tensors, missing {len(missing)} {missing[:6]}, "
                           f"unexpected {len(unexpected)} {unexpected[:6]}, wrong shape {len(wrong)} {wrong[:6]}")
    model.load_state_dict(state, strict=True)
    model.float().eval()
    info = {"weights_matched": f"{len(state)}/{len(own)}", "checkpoint_tensors": len(raw),
            "params": int(sum(p.numel() for p in model.parameters())), "num_cams": int(model.num_cams),
            "num_lidar": int(model.num_lidar), "num_poses": int(config.num_poses),
            "proposals": int(config.proposal_num), "num_scene_tokens": int(config.num_scene_tokens),
            "image_size": list(config.image_size), "full_history_status": bool(config.full_history_status),
            "lidar_input": "none (lidar_pc: [], no lidar backbone tensor in the checkpoint)",
            "ckpt_epoch": blob.get("epoch"), "ckpt_global_step": blob.get("global_step"),
            "pytorch_lightning_version": blob.get("pytorch-lightning_version")}
    if model.num_cams != 4 or model.num_lidar != 0 or int(config.num_poses) != POSES:
        raise RuntimeError(f"DrivoR config is not the camera-only 4-camera model: {info}")
    return model, info


def image_tensor(images: list[np.ndarray]) -> torch.Tensor:
    """cam_f0, cam_b0, cam_l0, cam_r0 RGB uint8 at 1148x672 -> (1, 4, 3, 672, 1148), (x / 255 - mean) / std
    (drivor_features.py: the same float32 arithmetic)."""
    if len(images) != len(CAMS):
        raise ValueError(f"{len(images)} images, expected {len(CAMS)} ({CAMS})")
    arrs = []
    for name, im in zip(CAMS, images):
        if im.shape != (IMG_H, IMG_W, 3) or im.dtype != np.uint8:
            raise ValueError(f"{name}: {im.shape} {im.dtype}, expected ({IMG_H}, {IMG_W}, 3) uint8")
        arrs.append(((im.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1))
    return torch.from_numpy(np.stack(arrs).astype(np.float32))[None]


def status_tensor(velocity, acceleration, command) -> torch.Tensor:
    """(1, 1, 11): the last frame's [ego_pose 0 0 0, velocity, acceleration, command] (the frame's own pose in its own frame)."""
    vec = torch.tensor([0.0, 0.0, 0.0, *velocity, *acceleration, *command], dtype=torch.float32)
    if vec.numel() != STATUS_DIM:
        raise ValueError(f"status has {vec.numel()} values, expected {STATUS_DIM}")
    return vec[None, None]


def forward(model: torch.nn.Module, image: torch.Tensor, status: torch.Tensor) -> tuple[torch.Tensor, dict]:
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    feats = {"image": image.to(device), "ego_status": status.to(device)}
    with torch.no_grad():
        out = model(feats)
    trajectory = out["trajectory"].detach().float().cpu()
    if trajectory.shape != (1, POSES, 3) or not torch.isfinite(trajectory).all():
        raise RuntimeError(f"DrivoR trajectory {tuple(trajectory.shape)} or non-finite")
    score = out["pdm_score"].detach().float().cpu()
    extra = {"picked_proposal": int(score.argmax(dim=1)[0]), "pdm_score_max": round(float(score.max()), 4),
             "pdm_score_min": round(float(score.min()), 4)}
    if cuda:
        extra["cuda_max_mem_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
    return trajectory, extra


class DrivorAdapter(Adapter):
    def setup(self) -> None:
        self.deps = ensure_deps()
        self.repo = ensure_repo(self.cache / "DrivoR")
        self.ckpt = ensure_weights(self.cache / "weights" / SPEC.weights[0].subdir)

    def load(self) -> None:
        self.model, info = load_model(self.repo, self.ckpt)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, **self.deps, "checkpoint": CKPT_FILE, "checkpoint_bytes": CKPT_BYTES,
                     "repo_sha": REPO_SHA, "device": f"{self.device} fp32"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        frame = frames[-1]
        return {"image": image_tensor([frame[n] for n in CAMS]),
                "ego_status": status_tensor(ego["velocity"], ego["acceleration"], ego["command"])}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.model, inputs["image"], inputs["ego_status"])

    def single(self) -> dict:
        """MODE=single: one forward on four gradient images, straight command, zero speed."""
        self.open()
        grad = np.linspace(50, 200, IMG_W, dtype=np.float64)[None, :, None].repeat(IMG_H, 0).repeat(3, 2).astype(np.uint8)
        image = image_tensor([grad] * len(CAMS))
        status = status_tensor([0.0, 0.0], [0.0, 0.0], [0.0, 1.0, 0.0, 0.0])
        trajectory, extra = forward(self.model, image, status)
        return {"state": "loaded", **self.info, "input": "gradient 1148x672 x4 cameras, straight command, zero speed",
                "poses": int(trajectory.shape[1]), "first_pose": [round(float(x), 4) for x in trajectory[0, 0]],
                "last_pose": [round(float(x), 4) for x in trajectory[0, -1]], **extra,
                "command": legacy_single_command(trajectory)}
