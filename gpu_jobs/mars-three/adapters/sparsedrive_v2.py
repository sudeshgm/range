"""SparseDriveV2 (ECCV 2026, arXiv 2603.29163; swc-17/SparseDriveV2 @696ef779): scoring-based planner with a factorized
vocabulary (1024 paths x 256 velocity profiles), ResNet-34 + FPN, deformable aggregation of path / trajectory points
from 3 cameras. Camera only, NAVSIM.

Checkpoint: HF wenchaosun/SparseDriveV2 (revision 42c15531) sparsedrive_navsimv1_92p2.ckpt (536,373,288 B, 400 tensors,
epoch 9; README PDMS 92.22 on NAVSIM v1). The NAVSIM v2 checkpoint sparsedrive_navsimv2_90p3.ckpt (542,724,808 B, 408
tensors) has 8 metric heads instead of 6 and is not used. The vocabulary files path_1024.npy, velocity_256.npy and
trajectory_1024_256.npz come from the same HF repo (the checkpoint also stores them).

Official inference path (scripts/evaluation/run_pdm_score_navtest_v1.sh: +agent.config.dataset_version=v1,
metrics = [no_at_fault_collisions, drivable_area_compliance, driving_direction_compliance, time_to_collision_within_bound,
comfort, ego_progress], velocity_filter_num=[64, 20]):
  SparseDriveFeatureBuilder: current frame only; cams = (cam_l0, cam_f0, cam_r0) (SparseDriveConfig.cams). Test-mode
    resize_crop_flip_img: resize = max(256/1080, 512/1920) = 512/1920 -> 512x288 (PIL resize), crop (0, 32, 512, 288),
    no flip / rotation; normalize mean [123.675, 116.28, 103.53] std [58.395, 57.12, 57.375], RGB.
    = original rows 120..1080 -> rendered here directly at 512x256 with crop_top=120.
  projection_mat = the pipeline's lidar2img: K (updated by the resize / crop matrix) @ lidar2cam; image_wh = (512, 256).
    Built from the rendered camera intrinsics and the NAVSIM rig extrinsics (lidar2ego is identity in NAVSIM).
  status_feature = driving_command(4) + ego_velocity(2) + ego_acceleration(2).
  Trajectory selection: the learned metric heads of the final decoder layer, combined with the PDM formula of the
    dataset version (v1 here); argmax over the filtered path x velocity candidates. No metric cache is read at test.
  Output trajectory (1, 8, 3) x, y, heading, NAVSIM ego frame, 0.5 s apart.
Fairness: cameras + camera calibration + command + velocity + acceleration. No LiDAR (sensor config lidar_pc=[]), no
target / goal / route point, no map. targets are only read in the `if self.training:` branch of the decoder.

Runtime deviations (none changes a weight):
  - The CUDA op navsim/agents/sparsedrive/ops (deformable_aggregation_ext) is replaced by adapters/sparsedrive_ops.py
    (pure torch). SparseDriveV2's kernel takes mc_ms_feat as [bs, cams, num_feat, C] with per-scale shapes shared by all
    cameras (spatial_shape [scales, 2], scale_start_index [scales]); it is mapped onto the SparseDrive layout
    [bs, cams * num_feat, C] by flattening the camera axis and offsetting scale_start_index per camera. Same bilinear
    rule (pixel centres i + 0.5, zero padding) and the same early-out for locations outside (0, 1).
  - custom_decoder imports navsim.common.dataclasses.Trajectory (unused) and the training-only PDM scorers (nuplan,
    hydra, omegaconf): stubbed at import.
  - timm backbone init from ckpt/resnet34.bin is skipped (pretrained=False); the checkpoint holds every tensor.
"""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import torch

import mars_scene
import navsim_path
import registry
from adapters import hydra_mdp as H
from adapters import ltf as LTF
from adapters import sparsedrive_ops as O
from adapters import vad as V
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("sparsedrive_v2")
CKPT_FILE = "sparsedrive_navsimv1_92p2.ckpt"
ANCHORS = ("path_1024.npy", "velocity_256.npy", "trajectory_1024_256.npz")
SIZES = {CKPT_FILE: 536_373_288, "path_1024.npy": 1_228_928, "velocity_256.npy": 16_512,
         "trajectory_1024_256.npz": 67_109_400}
CKPT_PREFIX = "agent._sparsedrive_model."
WEIGHTS_EXPECTED = 400
CAMS = tuple(c.name for c in SPEC.cams)  # cam_l0, cam_f0, cam_r0 (config order)
IMG_W, IMG_H = 512, 256
CROP_TOP = 120  # 32 resized rows / (512 / 1920)
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float64)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float64)
V1_METRICS = ["no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance",
              "time_to_collision_within_bound", "comfort", "ego_progress"]
NUM_POSES = 8
AGENT_DIR = Path("navsim") / "agents" / "sparsedrive"


def ensure_repo(dest: Path) -> Path:
    if not (dest / AGENT_DIR / "sparsedrive_model.py").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--filter=blob:none", "--no-checkout", SPEC.repo, str(dest)])
        run(["git", "sparse-checkout", "set", "--no-cone", "/navsim/", "/scripts/"], cwd=dest)
        run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", SPEC.repo_sha], cwd=dest)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != SPEC.repo_sha:
        raise SystemExit(f"SparseDriveV2 HEAD {sha} is not {SPEC.repo_sha}")
    return dest


def deformable_aggregation_v2(feat, spatial_shape, scale_start_index, loc, weights, *rest):
    """SparseDriveV2 DAF(mc_ms_feat [bs, cams, num_feat, C], spatial_shape [scales, 2], scale_start_index [scales],
    sampling_location [bs, A, cams, 2], weights [bs, A, cams, scales, G]) -> [bs, A, C], via the SparseDrive layout."""
    if rest:
        raise RuntimeError("SparseDriveV2 deformable aggregation with depth is not used by the planner")
    bs, nc, nf, c = feat.shape
    flat = feat.reshape(bs, nc * nf, c)
    ss = spatial_shape.reshape(-1, 2)[None].expand(nc, -1, -1).contiguous()
    si = (scale_start_index.reshape(-1)[None] + torch.arange(nc, device=feat.device)[:, None] * nf).contiguous()
    return O.apply(flat, ss, si, loc[:, :, None], weights[:, :, None])


def install_runtime(repo: Path) -> None:
    """Import-time stand-ins: the ops package without its CUDA extensions, the unused Trajectory import, the
    training-only scorers."""
    pkg = "navsim.agents.sparsedrive.ops"
    ops = types.ModuleType(pkg)
    ops.__path__ = [str(repo / AGENT_DIR / "ops")]
    src = (repo / AGENT_DIR / "ops" / "deformable_aggregation.py").read_text()
    src = src.replace("from . import deformable_aggregation_ext", "").replace(
        "from . import deformable_aggregation_with_depth_ext", "")
    exec(compile(src, str(repo / AGENT_DIR / "ops" / "deformable_aggregation.py"), "exec"), ops.__dict__)  # noqa: S102
    ops.deformable_aggregation_func = deformable_aggregation_v2
    sys.modules[pkg] = ops
    dc = types.ModuleType("navsim.common.dataclasses")
    dc.Trajectory = object  # imported by custom_decoder, never used
    sys.modules["navsim.common.dataclasses"] = dc
    for n in ("get_pdm_score_v1", "get_pdm_score_v2"):
        m = types.ModuleType(f"navsim.agents.sparsedrive.scorer.{n}")

        def _training_only(*_a, _n=n, **_k):
            raise RuntimeError(f"{_n} is only called in the training branch")

        m.get_pdm_score_para = _training_only
        sys.modules[m.__name__] = m


def build_config(folder: Path, version: str = "v1"):
    from navsim.agents.sparsedrive.sparsedrive_config import SparseDriveConfig

    cfg = SparseDriveConfig()
    cfg.path_anchor = str(folder / "path_1024.npy")
    cfg.velocity_anchor = str(folder / "velocity_256.npy")
    cfg.trajectory_anchor = str(folder / "trajectory_1024_256.npz")
    if version == "v1":  # run_pdm_score_navtest_v1.sh
        cfg.dataset_version = "v1"
        cfg.metrics = list(V1_METRICS)
        cfg.velocity_filter_num = [64, 20]
    return cfg


def load_model(repo: Path, folder: Path) -> tuple[torch.nn.Module, dict]:
    navsim_path.use_navsim(repo)
    navsim_path.stub_nuplan_for_pad()
    install_runtime(repo)
    from navsim.agents.sparsedrive.sparsedrive_model import SparseDriveModel

    cfg = build_config(folder)
    with LTF.no_pretrained_download():
        model = SparseDriveModel(cfg)
    blob = torch.load(folder / CKPT_FILE, map_location="cpu", weights_only=False)
    raw = blob["state_dict"]
    state = {k[len(CKPT_PREFIX):]: v for k, v in raw.items() if k.startswith(CKPT_PREFIX)}
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in raw if not k.startswith(CKPT_PREFIX)] + [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if missing or unexpected or wrong or len(state) != WEIGHTS_EXPECTED or len(own) != WEIGHTS_EXPECTED:
        raise RuntimeError(f"SparseDriveV2 checkpoint matched badly: {len(state)} tensors (model {len(own)}), missing "
                           f"{missing[:6]}, unexpected {unexpected[:6]}, wrong shape {wrong[:6]}")
    model.load_state_dict(state, strict=True)
    model.float().eval()
    if tuple(cfg.cams) != CAMS:
        raise RuntimeError(f"SparseDriveV2 cams {cfg.cams} != {CAMS}")
    info = {"weights_matched": f"{len(state)}/{len(own)}", "checkpoint_tensors": len(raw),
            "params": int(sum(p.numel() for p in model.parameters())), "dataset_version": cfg.dataset_version,
            "metrics": list(cfg.metrics), "velocity_filter_num": list(cfg.velocity_filter_num),
            "cams": list(cfg.cams), "lidar_input": "none (lidar_pc: [])",
            "deformable_aggregation": "pure torch (adapters/sparsedrive_ops.py, SparseDriveV2 layout)",
            "ckpt_epoch": blob.get("epoch"), "ckpt_global_step": blob.get("global_step")}
    return model, info


def image_tensor(images: list[np.ndarray]) -> torch.Tensor:
    """cam_l0, cam_f0, cam_r0 RGB uint8 512x256 -> (1, 3, 3, 256, 512), cv2-style (x - mean) * (1 / std) in float64."""
    if len(images) != len(CAMS):
        raise ValueError(f"{len(images)} images, expected {len(CAMS)}")
    out = []
    stdinv = 1 / STD.reshape(1, -1)
    for name, im in zip(CAMS, images):
        if im.shape != (IMG_H, IMG_W, 3) or im.dtype != np.uint8:
            raise ValueError(f"{name}: {im.shape} {im.dtype}, expected ({IMG_H}, {IMG_W}, 3) uint8")
        x = im.astype(np.float32).copy()
        x = ((x.astype(np.float64) - MEAN.reshape(1, -1)) * stdinv).astype(np.float32)
        out.append(x.transpose(2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(np.stack(out)).astype(np.float32))[None]


def projection_mat() -> torch.Tensor:
    """(3, 4, 4) lidar2img for cam_l0, cam_f0, cam_r0 as rendered (512x256, crop_top 120 of the 1920x1080 NAVSIM image)."""
    mats = []
    for c in SPEC.cams:
        rc = mars_scene.navsim_cam(c.name, c.width, c.height, crop_top=c.crop_top, crop_bottom=c.crop_bottom,
                                   yaw_deg=c.yaw_deg, forward=c.forward, up=c.up, pitch_deg=c.pitch_deg, left=c.left)
        k = np.eye(4)
        k[0, 0], k[1, 1], k[0, 2], k[1, 2] = rc.fx, rc.fy, rc.cx, rc.cy
        s2l = V.cam2ego(c).copy()
        s2l[2, 3] -= registry.NAVSIM_EGO_ORIGIN_HEIGHT  # rendered height is above the ground; lidar/ego origin is 0.35 m up
        mats.append(k @ np.linalg.inv(s2l))
    return torch.from_numpy(np.stack(mats).astype(np.float32))


def forward(model, imgs: torch.Tensor, proj: torch.Tensor, status: torch.Tensor) -> tuple[torch.Tensor, dict]:
    device = next(model.parameters()).device
    n = len(CAMS)
    feat = {"imgs": imgs.to(device), "projection_mat": proj.to(device)[None],
            "image_wh": torch.tensor([[[IMG_W, IMG_H]] * n], dtype=torch.float32, device=device)}
    with torch.no_grad():
        out, _ = model({"camera_feature": feat, "status_feature": status.to(device)}, {})
    trajectory = out["trajectory"].detach().float().cpu()
    if trajectory.shape != (1, NUM_POSES, 3) or not torch.isfinite(trajectory).all():
        raise RuntimeError(f"SparseDriveV2 trajectory {tuple(trajectory.shape)} or non-finite")
    return trajectory, {}


class SparseDriveV2Adapter(Adapter):
    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "sparsedrive-v2-repo")
        folder = self.cache / "weights" / SPEC.weights[0].subdir
        known = dict(SPEC.weights[0].known_sha256)
        for f, size in SIZES.items():
            p = folder / f
            if not (p.is_file() and p.stat().st_size == size):
                got = p.stat().st_size if p.is_file() else "missing"
                raise FileNotFoundError(f"SparseDriveV2 weight {p}: size {got}, expected {size}. Run "
                                        "ROVER=sparsedrive_v2 bash gpu_jobs/mars-three/download_weights.sh first.")
            if H.sha256_file(p) != known[f]:
                raise RuntimeError(f"{p} sha256 mismatch")
        self.folder = folder

    def load(self) -> None:
        self.model, info = load_model(self.repo, self.folder)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.proj = projection_mat()
        self.info = {**info, "checkpoint": CKPT_FILE, "checkpoint_bytes": SIZES[CKPT_FILE], "repo_sha": SPEC.repo_sha,
                     "device": f"{self.device} fp32"}

    def prepare_preprocess(self) -> None:
        self.proj = projection_mat()

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        if not hasattr(self, "proj"):
            self.proj = projection_mat()
        cmd = torch.tensor(ego["command"], dtype=torch.float32)
        vel = torch.tensor(ego["velocity"], dtype=torch.float32)
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        return {"imgs": image_tensor([frames[-1][n] for n in CAMS]), "projection_mat": self.proj,
                "status_feature": torch.cat([cmd, vel, acc])[None]}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.model, inputs["imgs"], inputs["projection_mat"], inputs["status_feature"])

    def single(self) -> dict:
        self.open()
        grad = np.linspace(50, 200, IMG_W, dtype=np.float64)[None, :, None].repeat(IMG_H, 0).repeat(3, 2)
        imgs = image_tensor([grad.astype(np.uint8)] * len(CAMS))
        status = torch.tensor([[0, 1, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)
        trajectory, extra = forward(self.model, imgs, self.proj, status)
        return {"state": "loaded", **self.info, "input": "gradient 512x256 x3 cameras, straight command, zero speed",
                "poses": int(trajectory.shape[1]), "first_pose": [round(float(x), 4) for x in trajectory[0, 0]],
                "last_pose": [round(float(x), 4) for x in trajectory[0, -1]], **extra,
                "command": legacy_single_command(trajectory)}
