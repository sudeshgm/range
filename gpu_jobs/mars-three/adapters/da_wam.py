"""DA-WAM (LeapWM/da-wam @2a97caf) as a Range rover: ROVER=da_wam. Plain zero-shot inference of the released
NAVSIM checkpoint (SafetyFinal epoch 1, the one shared by the NAVSIM v1 93.68 PDMS and v2.2 89.22 EPDMS results), no
adaptation.

Model (navsim_v1/navsim/agents/drive_jepa_perception_based, scripts/eval_navsim_v1.sh): Drive-JEPA perception-based
agent. Front camera, current + previous frame, cropped [28:-28] and resized to 512x256 -> V-JEPA 2.1 ViT-L/16
(vjepa2_1_vit_large_384, LoRA rank 32, frozen) + linear projector -> trajectory head (4 refiners, proposal_num 32)
-> candidate-conditioned future-latent predictor -> scorer; the plan is the proposal with the highest learned score
(argmax). NAVSIM v1 uses the learned scores directly (v2 adds a training-free temporal rerank, not used here).
Inputs: camera_feature_1 (current) and camera_feature_2 (previous), ImageNet-normalised; ego_status (1, T, 11) =
pose (3, 0 in its own frame) + velocity (2) + acceleration (2) + driving command one-hot (4), last frame used;
lidar2img / img_shape from the BEV feature builder are only sliced (the image encoder ignores img_metas). The
SensorConfig lists l0/r0/b0 at the current frame, but the camera feature reads cam_f0 only. NO goal, NO route
polyline, NO map, NO LiDAR (lidar_pc=[]). 1137 tensors, 638.8 M parameters including the EMA target backbone
(308.1 M) used for training only. Plan: 8 poses at 0.5 s.

Checkpoint: https://huggingface.co/Ruiguo1/DA-WAM/resolve/main/checkpoints/navsim_final.ckpt, 2 589 226 131 B,
sha256 7aa1d473...a92de1 (repo checkpoints/final_sha256.json), Apache-2.0 repo, not gated. initialize() loads it
strictly; its header holds the backbone (870 tensors under agent._pad_model._backbone), so the separate
checkpoints/vjepa2_1_vitl.pt (5.15 GB, the pretraining init) is not needed: the encoder is built from code and the
released checkpoint fills every tensor (1137/1137 against the header read with HTTP range requests).
Deviations (none changes a weight):
  * the repo vendors facebookresearch/vjepa2 WITHOUT its app/ folder, but vjepa_encoder.py imports
    app.vjepa_2_1.models.vision_transformer; the adapter adds app/ from facebookresearch/vjepa2 @204698b.
  * mmcv 1.7.2 pure-Python source (as iPad) and mmdet 2.28.2; the compiled ms_deform_attn kernel is not built, so the
    deformable attention always takes mmcv's multi_scale_deformable_attn_pytorch path (the official CPU path).
  * nuplan-devkit is not installed: navsim_path.stub_nuplan_for_pad.
fp32 on every device.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import torch

import navsim_path
import registry
from adapters.base import Adapter, run

SPEC = registry.get("da_wam")
REPO = SPEC.repo
REPO_SHA = SPEC.repo_sha
CKPT_NAME = SPEC.weights[0].files[0]
VJEPA2_REPO = "https://github.com/facebookresearch/vjepa2.git"
VJEPA2_SHA = "204698b45b3712590f06245fbfba32d3be539812"
MMCV_URL = "https://files.pythonhosted.org/packages/88/ef/862b968b07ae49c21e4d71984e5e9da887d24ab117e40980405b8e228d1d/mmcv-1.7.2.tar.gz"
MMCV_SHA256 = "2116a1609f9d3f59824074774366fd8b9410437bc95a24d535669b35d55352be"
IMG_H, IMG_W = 256, 512
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
TENSORS = 1137
CONFIG_OVERRIDES = dict(  # scripts/eval_navsim_v1.sh
    vjepa_version="2.1", image_architecture="vjepa2_1_vit_large_384", freeze_encoder=True, use_lora=True, lora_rank=32,
    proposal_num=32, posttraj_future_enabled=True, posttraj_future_loss_weight=0.1, posttraj_future_ema_decay=0.99925,
    posttraj_future_frame_offsets=[1], posttraj_future_candidate_layers=2, posttraj_future_full_decoder_layers=2,
    posttraj_scorer_temporal_layers=1, posttraj_future_layernorm_target=True, posttraj_detach_trajectory_inputs=True,
    posttraj_stage2_enabled=False, posttraj_joint_enabled=False, sub_score_weight=0, final_score_weight=1)


def _clone_pinned(repo: str, sha: str, dest: Path, marker: str) -> Path:
    if not (dest / marker).exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", repo, str(dest)])
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if head != sha:
        run(["git", "fetch", "--depth", "1", "origin", sha], cwd=dest)
        run(["git", "checkout", "--quiet", sha], cwd=dest)
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if head != sha:
        raise SystemExit(f"{repo} HEAD {head} is not {sha}")
    return dest


def ensure_repo(cache: Path) -> Path:
    repo = _clone_pinned(REPO, REPO_SHA, cache / "da-wam", "navsim_v1/navsim/agents/drive_jepa_perception_based")
    vend = repo / "third_party" / "vjepa2"
    if not (vend / "app" / "vjepa_2_1" / "models" / "vision_transformer.py").exists():
        up = _clone_pinned(VJEPA2_REPO, VJEPA2_SHA, cache / "vjepa2-upstream", "app/vjepa_2_1/models/vision_transformer.py")
        if not (vend / "app").exists():
            subprocess.check_call(["cp", "-r", str(up / "app"), str(vend / "app")])
    return repo


def ensure_deps(cache: Path) -> dict:
    """mmcv 1.7.2 (pure Python source, no compiled ops) + mmdet 2.28.2 + its imports. Never touches torch."""
    import importlib.util

    torch_before = torch.__version__
    pins = cache / "pip_constraints_da_wam.txt"
    pins.parent.mkdir(parents=True, exist_ok=True)
    pins.write_text(f"torch=={torch_before}\nnumpy=={np.__version__}\n")
    need = [req for mod, req in (("addict", "addict"), ("yapf", "yapf"), ("terminaltables", "terminaltables"),
                                 ("pycocotools", "pycocotools"), ("matplotlib", "matplotlib"), ("scipy", "scipy"),
                                 ("shapely", "shapely"), ("yaml", "PyYAML"), ("timm", "timm"), ("einops", "einops"),
                                 ("mmdet", "mmdet==2.28.2")) if importlib.util.find_spec(mod) is None]
    if need:
        run([sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), *need])
    try:
        import mmcv  # noqa: F401

        if not mmcv.__version__.startswith("1."):
            raise ImportError(f"mmcv {mmcv.__version__} is not 1.x")
    except Exception:  # noqa: BLE001
        src = cache / "pydeps" / "mmcv-1.7.2"
        if not (src / "mmcv" / "__init__.py").exists():
            tar = cache / "pydeps" / "mmcv-1.7.2.tar.gz"
            tar.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(MMCV_URL, tar)
            digest = hashlib.sha256(tar.read_bytes()).hexdigest()
            if digest != MMCV_SHA256:
                raise RuntimeError(f"mmcv-1.7.2.tar.gz sha256 {digest} != {MMCV_SHA256}")
            with tarfile.open(tar) as handle:
                try:
                    handle.extractall(tar.parent, filter="data")
                except TypeError:
                    handle.extractall(tar.parent)
        sys.path.insert(0, str(src))
        for name in [m for m in sys.modules if m == "mmcv" or m.startswith("mmcv.")]:
            del sys.modules[name]
    if torch.__version__ != torch_before:
        raise RuntimeError(f"torch changed {torch_before} -> {torch.__version__}; refusing")
    import mmcv

    return {"torch": torch.__version__, "mmcv": mmcv.__version__}


def install_shims(repo: Path) -> None:
    """Missing compiled mmcv ops -> stub (the layers then use the PyTorch path); the V-JEPA 2.1 pretraining file is
    not loaded (the released checkpoint holds the backbone)."""
    import mmcv.utils.ext_loader as ext_loader

    real_load_ext = ext_loader.load_ext

    class MissingExt:
        def __init__(self, name: str) -> None:
            self._name = name

        def __getattr__(self, attr: str):
            raise RuntimeError(f"compiled mmcv op {self._name}.{attr} is not built")

    def load_ext(name, funcs):
        try:
            return real_load_ext(name, funcs)
        except (ImportError, AssertionError, ModuleNotFoundError):
            return MissingExt(name)

    ext_loader.load_ext = load_ext
    vend = str(repo / "third_party" / "vjepa2")
    if vend not in sys.path:
        sys.path.insert(0, vend)


def force_pytorch_deform_attn() -> None:
    """Make the deformable-attention layers take multi_scale_deformable_attn_pytorch on CUDA too."""
    import navsim.agents.drive_jepa_perception_based.bevformer.spatial_cross_attention as sca
    import navsim.agents.drive_jepa_perception_based.bevformer.temporal_self_attention as tsa
    from mmcv.ops.multi_scale_deform_attn import multi_scale_deformable_attn_pytorch

    class PytorchFn:
        @staticmethod
        def apply(value, spatial_shapes, level_start_index, sampling_locations, attention_weights, im2col_step=64):
            return multi_scale_deformable_attn_pytorch(value, spatial_shapes, sampling_locations, attention_weights)

    for mod in (sca, tsa):
        for name in ("MultiScaleDeformableAttnFunction_fp32", "MultiScaleDeformableAttnFunction_fp16"):
            if hasattr(mod, name):
                setattr(mod, name, PytorchFn)


def build_model(repo: Path) -> torch.nn.Module:
    nav = repo / "navsim_v1"
    navsim_path.use_navsim(nav)
    navsim_path.stub_nuplan_for_pad()
    install_shims(repo)
    import navsim.agents.drive_jepa_perception_free.vjepa_encoder as ve

    ve._load_checkpoint_state = lambda path, key: {}
    import navsim.agents.drive_jepa_perception_based.bevformer.simple_image_encoder as sie

    sie.load_vjepa_encoder = ve.load_vjepa_encoder
    from navsim.agents.drive_jepa_perception_based.drive_jepa_config import DriveJEPAConfig
    from navsim.agents.drive_jepa_perception_based.drive_jepa_model import DriveJEPAModel

    force_pytorch_deform_attn()
    cfg = DriveJEPAConfig()
    for k, v in CONFIG_OVERRIDES.items():
        setattr(cfg, k, v)
    cfg.pretrain_pt_path = "/nonexistent/vjepa2_1_vitl.pt"
    cfg.anchor_trajectory_path = str(nav / "data" / "8192.npy")
    prev = os.getcwd()
    os.chdir(nav)  # vjepa configs are relative paths (./vjepa2/configs/...)
    try:
        model = DriveJEPAModel(cfg)
    finally:
        os.chdir(prev)
    return model


def load_model(repo: Path, ckpt: Path, device: str) -> tuple[torch.nn.Module, dict]:
    model = build_model(repo)
    blob = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    state = {k.replace("agent._pad_model.", "", 1): v for k, v in raw.items() if k.startswith("agent._pad_model.")}
    own = model.state_dict()
    missing = sorted(set(own) - set(state))
    unexpected = sorted(set(state) - set(own))
    bad = [k for k in own if k in state and tuple(state[k].shape) != tuple(own[k].shape)]
    if missing or unexpected or bad:
        raise RuntimeError(f"DA-WAM checkpoint matched {len(own) - len(missing)}/{len(own)}: missing {len(missing)} "
                           f"{missing[:6]}, unexpected {len(unexpected)} {unexpected[:6]}, wrong shape {len(bad)} {bad[:6]}")
    model.load_state_dict(state, strict=True)
    del blob, raw, state
    model.to(device).float().eval()
    return model, {"weights_matched": f"{len(own)}/{len(own)}", "tensors": len(own),
                   "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1)}


def front_feature(img: np.ndarray) -> torch.Tensor:
    """DriveJEPAFeatureBuilder._get_camera_feature: cam_f0 [28:-28] -> cv2.resize (512, 256) -> ToTensor."""
    import cv2

    if img.shape[0] == 1080:
        img = img[28:-28]
    if img.shape[:2] != (IMG_H, IMG_W):
        img = cv2.resize(img, (IMG_W, IMG_H))
    return torch.from_numpy(np.ascontiguousarray(img)).float().permute(2, 0, 1) / 255.0


def da_forward(model: torch.nn.Module, inputs: dict, device: str) -> tuple[torch.Tensor, dict]:
    feats = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(feats)
    traj = out["trajectory"].detach().float().cpu()
    if tuple(traj.shape[-2:]) != (8, 3):
        raise RuntimeError(f"DA-WAM trajectory shape {tuple(traj.shape)} is not (B, 8, 3)")
    if not torch.isfinite(traj).all():
        raise RuntimeError("DA-WAM trajectory has non-finite values")
    score = out["pdm_score"].detach().float().cpu()
    best = int(torch.argmax(score[0]).item())
    return traj, {"proposal": best, "proposals": int(score.shape[1]), "score": round(float(score[0, best]), 4)}


class DaWamAdapter(Adapter):
    def weights_file(self) -> Path:
        w = self.spec.weights[0]
        path = self.cache / "weights" / w.subdir / w.files[0]
        if not path.exists() or path.stat().st_size < 1_000_000_000:
            raise FileNotFoundError(f"DA-WAM weight missing: expected {path}. Run bash gpu_jobs/mars-three/"
                                    f"download_weights.sh with ROVER={self.rover} first. No command invented.")
        return path

    def setup(self) -> None:
        self.ckpt = self.weights_file()
        self.versions = ensure_deps(self.cache)
        self.repo = ensure_repo(self.cache)

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, cfg = load_model(self.repo, self.ckpt, self.device)
        self.info = {"checkpoint": self.ckpt.name, "repo_sha": REPO_SHA, "device": f"{self.device} fp32",
                     "deps": self.versions, **cfg}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        cur = front_feature(frames[-1]["cam_f0"])
        prev = front_feature(frames[-2]["cam_f0"]) if len(frames) > 1 else cur
        cmd = torch.tensor(ego["command"], dtype=torch.float32)
        vel = torch.tensor(ego["velocity"], dtype=torch.float32)
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        status = torch.cat([torch.zeros(3), vel, acc, cmd])[None, None]
        return {"camera_feature_1": cur[None], "camera_feature_2": prev[None], "ego_status": status,
                "lidar2img": torch.eye(4)[None, None].repeat(1, 4, 1, 1),
                "img_shape": torch.tensor([[[432.0, 768.0, 3.0]] * 4])}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return da_forward(self.model, inputs, self.device)

    def single(self) -> dict:
        self.open()
        frames = [{"cam_f0": np.full((256, 512, 3), 128, dtype=np.uint8)}] * 2
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [0.0, 0.0], "acceleration": [0.0, 0.0]}
        plan, extra, _rec = self.step(frames, ego)
        first = [round(float(x), 4) for x in plan.trajectory[0, 0].tolist()]
        return {"state": "loaded", **self.info, "input": "uniform grey front camera 512x256, two frames, straight command",
                "poses": int(plan.trajectory.shape[1]), "first_pose": first, **extra}
