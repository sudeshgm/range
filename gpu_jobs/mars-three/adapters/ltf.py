"""Latent TransFuser (LTF), the official NAVSIM camera-only baseline: TransfuserModel with config.latent=True
(the LiDAR BEV is replaced by a learned latent), navsim devkit-v1.1, checkpoint ltf_seed_0.ckpt, CPU/GPU FP32.

Inputs, as TransfuserFeatureBuilder.compute_features (navsim v1.1):
  camera_feature (1, 3, 256, 1024)  l0[28:-28, 416:-416] | f0[28:-28] | r0[28:-28, 416:-416] stitched, resized to
                                    1024x256, transforms.ToTensor (RGB in [0, 1], no normalisation)
  lidar_feature  (1, 1, 256, 256)   zeros: with latent=True the backbone replaces it with lidar_latent (only its
                                    batch size is read), so its content never reaches the model
  status_feature (1, 8)             driving_command(4), ego_velocity(2), ego_acceleration(2)
The three cameras are rendered directly at their share of the stitch (272 + 480 + 272 = 1024 wide, 256 high: each is
exactly 4x down from the official 1088x1024 / 1920x1024 crops), so the official cv2.resize is the identity here;
test_generic_pipeline.py::test_ltf_preprocess_equals_official checks this against the official function run on the
equivalent 1920x1080 frames. Output: trajectory (1, 8, 3) x, y, heading in the NAVSIM ego frame, 0.5 s apart.
"""

from __future__ import annotations

import ast
import contextlib
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import torch

import navsim_path
import registry
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("ltf")
REPO = SPEC.repo
REPO_SHA = SPEC.repo_sha
HF_REPO = SPEC.weights[0].repo
CKPT_FILE = SPEC.weights[0].files[0]  # "ltf/ltf_seed_0.ckpt" in the HF repo
CAMS = tuple(c.name for c in SPEC.cams)  # ("cam_l0", "cam_f0", "cam_r0"), stitch order
CAM_W, CAM_H = 1024, 256
LIDAR_SHAPE = (1, 1, 256, 256)  # (B, lidar_seq_len, lidar_resolution_height, lidar_resolution_width)
FEATURES_FILE = Path("navsim") / "agents" / "transfuser" / "transfuser_features.py"


def ensure_repo(dest: Path) -> Path:
    """navsim at the pinned devkit-v1.1 commit (a shallow clone of the tag)."""
    if not (dest / "navsim" / "agents" / "transfuser" / "transfuser_model.py").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", "--branch", "v1.1", REPO, str(dest)])
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        run(["git", "fetch", "--depth", "1", "origin", REPO_SHA], cwd=dest)
        run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", REPO_SHA], cwd=dest)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        raise SystemExit(f"navsim HEAD {sha} is not {REPO_SHA}")
    return dest


def ensure_weights(folder: Path) -> Path:
    """cache/weights/ltf/ltf/ltf_seed_0.ckpt, where `ROVER=ltf bash download_weights.sh` puts it; fetched only if absent."""
    path = folder / CKPT_FILE
    if not (path.is_file() and path.stat().st_size > 1_000_000):
        from huggingface_hub import hf_hub_download

        folder.mkdir(parents=True, exist_ok=True)
        path = Path(hf_hub_download(repo_id=HF_REPO, filename=CKPT_FILE, local_dir=folder,
                                    token=os.environ.get("HF_TOKEN") or None))
    return path


def _official_source(repo: Path, names: tuple[str, ...], features_file: Path = FEATURES_FILE) -> ast.Module:
    """Only the named top-level classes / functions of the official transfuser_features.py (no nuplan imports)."""
    path = repo / features_file
    tree = ast.parse(path.read_text(), filename=str(path))
    keep = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    if [n.name for n in keep] != list(names):
        raise RuntimeError(f"{path}: expected {names}, found {[n.name for n in keep]}")
    return ast.Module(body=keep, type_ignores=[])


def install_features_module(repo: Path, features_file: Path = FEATURES_FILE) -> types.ModuleType:
    """transfuser_model imports BoundingBox2DIndex from transfuser_features, which also imports nuplan maps, shapely
    and the dataclasses (training targets only). Load just the official BoundingBox2DIndex class body, and set the
    index values its @classmethod @property methods return (they do not bind on Python 3.13). features_file: the
    navsim-relative path of that transfuser_features.py (DiffusionDrive ships its own copy)."""
    name = ".".join(features_file.with_suffix("").parts)
    mod = types.ModuleType(name)
    mod.__file__ = str(repo / features_file)
    from enum import IntEnum

    mod.__dict__["IntEnum"] = IntEnum
    code = navsim_path._strip_class_properties(
        ast.unparse(_official_source(repo, ("BoundingBox2DIndex",), features_file)), mod.__file__)
    exec(code, mod.__dict__)  # noqa: S102 - the official class body
    idx = mod.BoundingBox2DIndex
    for attr in ("X", "Y", "HEADING", "LENGTH", "WIDTH"):
        setattr(idx, attr, int(getattr(idx, "_" + attr)))
    idx.POINT = slice(idx._X, idx._Y + 1)
    idx.STATE_SE2 = slice(idx._X, idx._HEADING + 1)
    if (idx.POINT, idx.HEADING, idx.size()) != (slice(0, 2), 2, 5):
        raise RuntimeError(f"BoundingBox2DIndex unexpected: {idx.POINT} {idx.HEADING} {idx.size()}")
    sys.modules[name] = mod
    return mod


@contextlib.contextmanager
def no_pretrained_download():
    """TransfuserBackbone builds its image encoder with timm pretrained=True (ImageNet). Every tensor is then
    overwritten by the checkpoint (strict n/n load below), so skip that download: pretrained=False."""
    import timm

    real = timm.create_model

    def create_model(*args, **kwargs):
        kwargs["pretrained"] = False
        return real(*args, **kwargs)

    timm.create_model = create_model
    try:
        yield
    finally:
        timm.create_model = real


def load_model(repo: Path, ckpt_path: Path) -> tuple[torch.nn.Module, dict]:
    navsim_path.use_navsim(repo)
    navsim_path.stub_nuplan_for_pad()  # TransfuserConfig imports SemanticMapLayer / TrackedObjectType for defaults
    install_features_module(repo)
    from navsim.agents.transfuser.transfuser_config import TransfuserConfig
    from navsim.agents.transfuser.transfuser_model import TransfuserModel

    config = TransfuserConfig()
    config.latent = True  # LTF (docs/agents.md: agent.config.latent=True); everything else the v1.1 defaults
    with no_pretrained_download():
        model = TransfuserModel(config)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    prefix = "agent._transfuser_model."
    state = {k[len(prefix):]: v for k, v in raw.items() if k.startswith(prefix)}
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in raw if not k.startswith(prefix)] + [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if missing or unexpected or wrong:
        raise RuntimeError(f"LTF checkpoint matched badly: missing {len(missing)} {missing[:6]}, unexpected "
                           f"{len(unexpected)} {unexpected[:6]}, wrong shape {len(wrong)} {wrong[:6]}")
    model.load_state_dict(state, strict=True)
    model.float().eval()
    info = {"weights_matched": f"{len(state)}/{len(own)}", "checkpoint_tensors": len(raw),
            "latent": config.latent, "image_architecture": config.image_architecture,
            "num_poses": int(config.trajectory_sampling.num_poses),
            "ckpt_epoch": blob.get("epoch"), "ckpt_global_step": blob.get("global_step"),
            "pytorch_lightning_version": blob.get("pytorch-lightning_version")}
    return model, info


def camera_feature(images: list[np.ndarray]) -> torch.Tensor:
    """l0, f0, r0 RGB uint8 at 272x256, 480x256, 272x256 (already cropped and 4x down) -> (1, 3, 256, 1024) in [0, 1]:
    np.concatenate(axis=1), cv2.resize to (1024, 256) (identity at this size), transforms.ToTensor."""
    stitched = np.concatenate(images, axis=1)
    if stitched.shape != (CAM_H, CAM_W, 3) or stitched.dtype != np.uint8:
        raise ValueError(f"LTF stitch is {stitched.shape} {stitched.dtype}, expected ({CAM_H}, {CAM_W}, 3) uint8")
    return (torch.from_numpy(stitched.copy()).float().permute(2, 0, 1) / 255.0)[None]


def forward(model: torch.nn.Module, camera: torch.Tensor, status: torch.Tensor) -> tuple[torch.Tensor, dict]:
    device = next(model.parameters()).device
    feats = {"camera_feature": camera.to(device), "lidar_feature": torch.zeros(LIDAR_SHAPE, device=device),
             "status_feature": status.to(device)}
    with torch.no_grad():
        out = model(feats)
    trajectory = out["trajectory"].detach().float().cpu()
    if trajectory.shape != (1, 8, 3) or not torch.isfinite(trajectory).all():
        raise RuntimeError(f"LTF trajectory {tuple(trajectory.shape)} or non-finite")
    labels = out["agent_labels"].detach().float().cpu()
    return trajectory, {"agents_above_0.5": int((labels.sigmoid() > 0.5).sum())}


class LtfAdapter(Adapter):
    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "navsim-ltf")
        self.ckpt = ensure_weights(self.cache / "weights" / "ltf")

    def load(self) -> None:
        self.model, info = load_model(self.repo, self.ckpt)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, "checkpoint": CKPT_FILE, "repo_sha": REPO_SHA, "device": f"{self.device} fp32"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        cmd = torch.tensor(ego["command"], dtype=torch.float32)
        vel = torch.tensor(ego["velocity"], dtype=torch.float32)
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        return {"camera_feature": camera_feature([frames[-1][n] for n in CAMS]),
                "status_feature": torch.cat([cmd, vel, acc])[None]}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.model, inputs["camera_feature"], inputs["status_feature"])

    def single(self) -> dict:
        """MODE=single: one forward on a gradient stitch, straight command, zero speed."""
        self.open()
        grad = np.linspace(50, 200, CAM_W, dtype=np.float64)[None, :, None].repeat(CAM_H, 0).repeat(3, 2)
        camera = (torch.from_numpy(grad.astype(np.uint8)).float().permute(2, 0, 1) / 255.0)[None]
        status = torch.tensor([[0, 1, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)
        trajectory, extra = forward(self.model, camera, status)
        return {"state": "loaded", **self.info, "input": "gradient 1024x256 stitch, straight command, zero speed",
                "poses": int(trajectory.shape[1]), "first_pose": [round(float(x), 4) for x in trajectory[0, 0]],
                "last_pose": [round(float(x), 4) for x in trajectory[0, -1]], **extra,
                "command": legacy_single_command(trajectory)}
