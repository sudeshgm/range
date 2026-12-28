"""DVGT-2 (wzzheng/DVGT @51cf3f6) as a Range rover: ROVER=dvgt2. Plain zero-shot inference of the released
dvgt2.pt with the closed-loop NAVSIM eval config (configs/eval/dvgt2/closed_loop_default.yaml), no adaptation.

Model (dvgt/models/architectures/dvgt2.py): DINOv3 ViT-L/16 patch embed (303 M) -> streaming alternating-attention
aggregator (24 blocks each of intra-view, cross-view, cross-frame attention, 1024-d, causal over frames) -> ego-pose
head (4-block trunk, 453 M) with a diffusion trajectory decoder (20 anchors, 2 denoising steps from t=10). The plan
is the top-scoring of 20 trajectory modes at the last frame, converted RDF -> FLU [x forward, y left, heading]
(post_process_traj_for_eval). 8 poses at 0.5 s (future_frame_window 8, OpenScene 2 Hz).
Inputs: images [1, T, V, 3, 288, 512] in [0, 1] (normalised inside the aggregator with ImageNet mean/std). The
closed-loop config uses enable_ego_status False and the checkpoint has no hist_encoding, so ego status is NOT read.
NO goal, NO route, NO command, NO map, NO LiDAR. 1951 tensors, 1710.1 M parameters (incl. the point head, 35.5 M).

Cameras: DVGT's OpenScene / navtest view order is CAM_F0, CAM_B0, CAM_L0, CAM_L1, CAM_L2, CAM_R0, CAM_R1, CAM_R2
(scene_dataset.CAM_TYPE_MAP). The Range NAVSIM rig has no cam_l1 / cam_r1 poses, so this rover renders the other six
(f0 b0 l0 l2 r0 r2). DVGT supports any number and order of views and has no per-camera embedding, but this is a
deviation from the 8-view NAVSIM evaluation.
Image size: image_width 512, fixed_aspect_ratio 1.77 -> height int(512/1.77)=289 -> 288 (multiple of patch 16).
Rendering the NAVSIM camera (principal point at the image centre) directly at 512x288 equals the official
principal-point crop + resize up to resampling.

Checkpoint: https://huggingface.co/RainyNight/DVGT-2/resolve/main/dvgt2.pt, 6 840 965 134 B, sha256
a1dafdfb...44af6, Apache-2.0, not gated; loaded strictly (1951/1951 against the header read with HTTP range
requests). It contains the DINOv3 patch embed (736 tensors), so the gated facebook/dinov3 weights are never
downloaded: the DINOv3 code (facebookresearch/dinov3 @6876159, cloned into third_party/dinov3 as the README says) is
imported directly with pretrained=False. The diffusion anchors are buffers in the checkpoint; they are needed only
to construct the head, from the public dvgt_2_anchors.zip (datasets/RainyNight/DVGT_demo_dataset, 159 232 B).
Deviations (none changes a weight): diffusion sampling starts from torch.randn; the adapter seeds it with
DVGT2_SEED (default 0) at every call so a lap is reproducible. fp32 on every device (the official eval uses bf16
autocast on Ampere+; T4 has no bf16).
Point head skipped: in DVGT2.forward the ego-pose head (which holds the diffusion trajectory decoder) runs first,
then point_head runs only "if self.point_head is not None" and only adds predictions["points"] / ["points_conf"],
which the adapter never reads (the official closed-loop eval config sets eval_point_and_pose: False). On the Kaggle
T4 the plain STEPS=10 probe ran out of memory inside point_head (DPT refinenet, 864 MiB request, 14.5 GiB in use),
so after the strict 1951/1951 load, and before moving to the device, the adapter sets model.point_head = None.
No weight, input, camera, history, precision, seeding or trajectory selection changes; the trajectory is identical.
DVGT2_POINT_HEAD=1 keeps the point head (not needed for a lap).
Trajectory scale: the model works in units scaled by gt_scale_factor 0.1 (configs/_base_/default_dataset.yaml; the
trajectory anchors are multiplied by it in TrajectoryPoseDecoder). Upstream restores metres in
DVGT2.post_process_for_eval: outputs['trajectories'][..., :2] /= gt_scale_factor (heading unchanged), with
gt_scale_factor passed through configs/eval/dvgt2/closed_loop_default.yaml model_wrapper_conf.eval_config. The
adapter does the same in dvgt_forward after the RDF -> FLU conversion, on a clone, and records gt_scale_factor.
Without it the plan was 10x too short (attempt-2 lap at 89c6309).
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

import registry
from adapters.base import Adapter, run

SPEC = registry.get("dvgt2")
REPO = SPEC.repo
REPO_SHA = SPEC.repo_sha
CKPT_NAME = SPEC.weights[0].files[0]
ANCHORS_URL = "https://huggingface.co/datasets/RainyNight/DVGT_demo_dataset/resolve/main/dvgt_2_anchors.zip"
DINOV3_REPO = "https://github.com/facebookresearch/dinov3.git"
DINOV3_SHA = "6876159a11b4df116f30f667f8c9888617df0751"
CAMS = ("cam_f0", "cam_b0", "cam_l0", "cam_l2", "cam_r0", "cam_r2")  # OpenScene order minus the missing l1 / r1
IMG_H, IMG_W = 288, 512
HISTORY = 4
TENSORS = 1951
GT_SCALE_FACTOR = 0.1  # configs/_base_/default_dataset.yaml; re-read from the composed closed-loop config at build
PIP_PACKAGES = ("einops", "hydra-core", "omegaconf", "iopath", "safetensors", "diffusers", "opencv-python-headless")
PIP_MODULES = ("einops", "hydra", "omegaconf", "iopath", "safetensors", "diffusers", "cv2")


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
    repo = _clone_pinned(REPO, REPO_SHA, cache / "DVGT", "dvgt/models/architectures/dvgt2.py")
    dino = repo / "third_party" / "dinov3"
    if not (dino / "dinov3" / "hub" / "backbones.py").exists():
        up = _clone_pinned(DINOV3_REPO, DINOV3_SHA, cache / "dinov3-code", "dinov3/hub/backbones.py")
        dino.parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(["cp", "-r", str(up), str(dino)])
    anchors = repo / "data_annotation" / "anchors" / "train_total_20"
    if not (anchors / "future_anchors_20_rdf.npz").exists():
        anchors.mkdir(parents=True, exist_ok=True)
        z = anchors / "dvgt_2_anchors.zip"
        run(["curl", "-sfL", "--retry", "3", ANCHORS_URL, "-o", str(z)])
        with zipfile.ZipFile(z) as zf:
            for name in zf.namelist():
                if name.endswith(".npz"):
                    (anchors / Path(name).name).write_bytes(zf.read(name))
    return repo


def ensure_deps(cache: Path) -> dict:
    import importlib.util

    torch_before = torch.__version__
    pins = cache / "pip_constraints_dvgt2.txt"
    pins.parent.mkdir(parents=True, exist_ok=True)
    pins.write_text(f"torch=={torch_before}\nnumpy=={np.__version__}\n")
    need = [pkg for mod, pkg in zip(PIP_MODULES, PIP_PACKAGES) if importlib.util.find_spec(mod) is None]
    if need:
        run([sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), *need])
    if torch.__version__ != torch_before:
        raise RuntimeError(f"torch changed {torch_before} -> {torch.__version__}; refusing")
    return {"torch": torch.__version__}


def build_model(repo: Path) -> torch.nn.Module:
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    dino_root = str(repo / "third_party" / "dinov3")
    if dino_root not in sys.path:
        sys.path.insert(0, dino_root)
    backbones = importlib.import_module("dinov3.hub.backbones")  # code only; hubconf would pull eval deps

    def hub_load(hub_repo, name, *a, **k):
        if k.get("source") != "local" or "weights" in k:
            raise RuntimeError(f"unexpected torch.hub.load({hub_repo!r}, {name!r}, {k})")
        return getattr(backbones, name)(pretrained=False)  # never contact the gated DINOv3 weights

    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    with initialize_config_dir(config_dir=str(repo / "configs"), version_base=None):
        cfg = compose(config_name="eval/dvgt2/closed_loop_default.yaml")
    from omegaconf import OmegaConf

    global GT_SCALE_FACTOR
    GT_SCALE_FACTOR = float(cfg.gt_scale_factor)  # closed-loop eval: model_wrapper_conf.eval_config.gt_scale_factor
    if GT_SCALE_FACTOR != 0.1:
        raise RuntimeError(f"DVGT-2 closed-loop gt_scale_factor {GT_SCALE_FACTOR} is not 0.1")
    mcfg = OmegaConf.to_container(cfg.model, resolve=True)
    mcfg["dino_v3_weight_path"] = None
    prev_cwd, prev_hub = os.getcwd(), torch.hub.load
    os.chdir(repo)  # anchor paths are relative to the repo root
    torch.hub.load = hub_load
    try:
        model = instantiate(mcfg, _recursive_=False)
    finally:
        torch.hub.load = prev_hub
        os.chdir(prev_cwd)
    return model


def load_model(repo: Path, ckpt: Path, device: str) -> tuple[torch.nn.Module, dict]:
    model = build_model(repo)
    blob = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=True)
    raw = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
    own = model.state_dict()
    missing = sorted(set(own) - set(raw))
    unexpected = sorted(set(raw) - set(own))
    bad = [k for k in own if k in raw and tuple(raw[k].shape) != tuple(own[k].shape)]
    if missing or unexpected or bad:
        raise RuntimeError(f"DVGT-2 checkpoint matched {len(own) - len(missing)}/{len(own)}: missing {len(missing)} "
                           f"{missing[:6]}, unexpected {len(unexpected)} {unexpected[:6]}, wrong shape {len(bad)} {bad[:6]}")
    model.load_state_dict(raw, strict=True)
    del blob, raw
    params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)  # full model, incl. the point head
    skipped = skip_point_head(model)  # unused outputs; frees T4 memory (see the module docstring)
    model.to(device).float().eval()
    return model, {"weights_matched": f"{len(own)}/{len(own)}", "tensors": len(own), "params_m": params_m,
                   "gt_scale_factor": GT_SCALE_FACTOR,
                   "point_head": "skipped (unused points / points_conf; model.point_head = None)" if skipped
                   else "kept (DVGT2_POINT_HEAD=1)"}


def skip_point_head(model: torch.nn.Module) -> bool:
    """Drop the unused DPT point head unless DVGT2_POINT_HEAD=1. Returns True if the point head is skipped."""
    if os.environ.get("DVGT2_POINT_HEAD", "0") == "1":
        return model.point_head is None
    model.point_head = None
    return True


def images_tensor(frames: list[dict]) -> torch.Tensor:
    """[1, T, V, 3, 288, 512] in [0, 1], oldest first, views in CAMS order."""
    import cv2

    hist = list(frames[-HISTORY:])
    if len(hist) < HISTORY:
        hist = [hist[0]] * (HISTORY - len(hist)) + hist
    out = []
    for fr in hist:
        views = []
        for c in CAMS:
            img = fr[c]
            if img.shape[:2] != (IMG_H, IMG_W):
                img = cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
            views.append(torch.from_numpy(np.ascontiguousarray(img)).float().permute(2, 0, 1) / 255.0)
        out.append(torch.stack(views))
    return torch.stack(out)[None]


def dvgt_forward(model: torch.nn.Module, inputs: dict, device: str, repo: Path) -> tuple[torch.Tensor, dict]:
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from dvgt.utils.trajectory import convert_rdf_traj_to_flu_traj

    images = inputs["images"].to(device)
    torch.manual_seed(int(os.environ.get("DVGT2_SEED", "0")))
    with torch.no_grad():
        pred = model(images=images, ego_status=None)
        scores = pred["diff_traj_cls_list"][-1]  # [B, T, 20]
        traj = pred["diff_traj_reg_list"][-1]  # [B, T, 20, 8, 3] RDF
        best = scores[:, -1].argmax(dim=-1)
        pick = traj[:, -1][torch.arange(traj.shape[0], device=traj.device), best]
        out = convert_rdf_traj_to_flu_traj(pick)[None] if pick.ndim == 2 else convert_rdf_traj_to_flu_traj(pick)
    out = out.detach().float().cpu().clone()  # upstream post_process_for_eval: x, y back to metres
    scale = float(GT_SCALE_FACTOR)
    if scale != 0.1:
        raise RuntimeError(f"DVGT-2 gt_scale_factor {scale} is not 0.1")
    out[..., :2] /= scale
    if out.ndim == 2:
        out = out[None]
    if tuple(out.shape[-2:]) != (8, 3):
        raise RuntimeError(f"DVGT-2 trajectory shape {tuple(out.shape)} is not (B, 8, 3)")
    if not torch.isfinite(out).all():
        raise RuntimeError("DVGT-2 trajectory has non-finite values")
    return out, {"mode": int(best[0]), "modes": int(scores.shape[-1]), "gt_scale_factor": scale}


class Dvgt2Adapter(Adapter):
    def weights_file(self) -> Path:
        w = self.spec.weights[0]
        path = self.cache / "weights" / w.subdir / w.files[0]
        if not path.exists() or path.stat().st_size < 1_000_000_000:
            raise FileNotFoundError(f"DVGT-2 weight missing: expected {path}. Run bash gpu_jobs/mars-three/"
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
                     "deps": self.versions, "views": list(CAMS), **cfg}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        if "target_point" in ego:
            raise RuntimeError("dvgt2 reads cameras only; a route target point must never be passed")
        return {"images": images_tensor(frames)}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return dvgt_forward(self.model, inputs, self.device, self.repo)

    def single(self) -> dict:
        self.open()
        gray = np.full((IMG_H, IMG_W, 3), 128, dtype=np.uint8)
        frames = [{c: gray for c in CAMS}] * HISTORY
        plan, extra, _rec = self.step(frames, {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [0.0, 0.0],
                                               "acceleration": [0.0, 0.0]})
        first = [round(float(x), 4) for x in plan.trajectory[0, 0].tolist()]
        return {"state": "loaded", **self.info, "input": "uniform grey 512x288 x6 cams x4 frames",
                "poses": int(plan.trajectory.shape[1]), "first_pose": first, **extra}
