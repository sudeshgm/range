"""GenAD (Generative End-to-End Autonomous Driving; Zheng, Song, Guo et al., ECCV 2024, arXiv 2402.11502),
official nuScenes checkpoint from wzzheng/GenAD (Apache-2.0) @b16667f4.

Checkpoint: Google Drive id 1F-2riER160-3pFMXF2KdiINwOWPSbcdG (checkpoints.pth, 826,573,385 B, sha256
4db9c18fa4e8a3bafdbbb0b9476b9d8e9acbd1b8cc836951dfe684a451f66123; meta: VADCustomNuScenesDataset, 10 nuScenes
classes, epoch 58, iter 203986, use_lidar=False). 1048/1048 tensors loaded strictly, 112.4M params. CPU/GPU FP32.

Runtime library: wzzheng/GenAD itself ships the Bench2DriveZoo-style pure-Python merged `closed-loop/mmcv/` package
containing `GenAD` and `GenADHead`, so no second library repo is cloned. We import `closed-loop/mmcv` via
`adapters.vad.import_official` (pure-PyTorch chunked `multi_scale_deformable_attn_pytorch`, no compiled CUDA ops).
The official nuScenes config `projects/configs/GenAD/GenAD_config.py` is used directly (only `pretrained=None` and
`pts_bbox_head.transformer.type='VADPerceptionTransformer'`, the registered name of the identical transformer in
`closed-loop/mmcv/models/modules/transformer.py`).

Official test path (GenAD_config.py test_pipeline + GenAD.forward_test, video_test_mode=True) -> this adapter:
  images  6 nuScenes cameras CAM_FRONT, CAM_FRONT_RIGHT, CAM_FRONT_LEFT, CAM_BACK, CAM_BACK_LEFT, CAM_BACK_RIGHT
          (1600x900), NormalizeMultiviewImage (mean 123.675, 116.28, 103.53, std 58.395, 57.12, 57.375, to RGB),
          RandomScaleImageMultiViewImage scales=[0.4] (640x360; lidar2img = diag(0.4, 0.4, 1, 1) @ K @ lidar2cam),
          PadMultiViewImage size_divisor=32 (640x384, 24 rows of zeros at the bottom).
  can_bus 18 values per frame, identical to VAD (adapters/vad.py).
  queue   3 keyframes 0.5 s apart (queue_length=3), fed oldest -> newest into model.forward_test so prev_bev builds
          across the window; prev_frame_info is reset before and after each call.
  command NAVSIM (left, straight, right, unknown) -> nuScenes 3-way (Right, Left, Straight); selects ego_fut_preds[cmd].
          (ego_his_encoder=None, ego_lcf_feat_idx=None in GenAD_config.py).
  plan    ego_fut_preds (3, 6, 2) offsets -> cumsum(dim=-2) -> 6 waypoints 0.5 s apart (3 s) in the nuScenes LiDAR
          frame (x right, y forward) -> lidar_to_plan -> (1, 6, 3) NAVSIM ego (x forward, y left, heading derived_tangent).

Note on generative sampling: GenADHead.distribution_forward draws `noise = torch.randn_like(present_mu)` at eval time
(the official generative latent sampling). We run model.forward_test unchanged.
"""
from __future__ import annotations

import copy
import subprocess
import warnings
from pathlib import Path

import numpy as np
import torch

import plan as plan_mod
import registry
from adapters.base import Adapter, legacy_single_command
from adapters import vad as V

SPEC = registry.get("genad")
REPO = SPEC.repo
REPO_SHA = SPEC.repo_sha
CONFIG_FILE = Path("projects/configs/GenAD/GenAD_config.py")
LIB_SUBDIR = Path("closed-loop")
CKPT_FILE = SPEC.weights[0].files[0]
CKPT_SHA256 = dict(SPEC.weights[0].known_sha256)[CKPT_FILE]
WEIGHTS_EXPECTED = 1048

SCALE = 0.4
IMG_W, IMG_H, PAD_H = 640, 360, 384  # 1600x900 * 0.4, padded to a multiple of 32
QUEUE = SPEC.history_frames  # 3 (queue_length = 3)
NUM_POSES = SPEC.plan.poses  # 6 (3 s at 0.5 s)
DT = SPEC.plan.dt
CHANNELS = tuple(registry.NUSCENES_RIG)
CAMS = tuple(c.name for c in SPEC.cams)


def ensure_repo(dest: Path) -> Path:
    if not (dest / CONFIG_FILE).exists() or not (dest / LIB_SUBDIR / "mmcv" / "models" / "detectors" / "GenAD.py").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        V.run(["git", "clone", "--depth", "1", REPO, str(dest)])
    if V._git_sha(dest) != REPO_SHA:
        V.run(["git", "fetch", "--depth", "1", "origin", REPO_SHA], cwd=dest)
        V.run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", REPO_SHA], cwd=dest)
    if V._git_sha(dest) != REPO_SHA:
        raise SystemExit(f"GenAD HEAD {V._git_sha(dest)} is not {REPO_SHA}")
    return dest


def ensure_weights(folder: Path) -> Path:
    path = folder / CKPT_FILE
    if not (path.is_file() and path.stat().st_size > 1_000_000):
        raise FileNotFoundError(
            f"GenAD weight missing: {path}. Run ROVER=genad bash gpu_jobs/mars-three/download_weights.sh first."
        )
    return path


def model_config(repo: Path) -> dict:
    ns: dict = {}
    exec(compile((Path(repo) / CONFIG_FILE).read_text(), str(CONFIG_FILE), "exec"), ns)
    cfg = copy.deepcopy(ns["model"])
    cfg["pretrained"] = None
    # closed-loop/mmcv registers the identical transformer under VADPerceptionTransformer
    cfg["pts_bbox_head"]["transformer"]["type"] = "VADPerceptionTransformer"
    return cfg


def load_model(repo: Path, ckpt_path: Path, check_sha: bool = True) -> tuple[torch.nn.Module, dict]:
    if check_sha and V.sha256_file(ckpt_path) != CKPT_SHA256:
        raise RuntimeError(f"{ckpt_path} sha256 is not {CKPT_SHA256}")
    lib = Path(repo) / LIB_SUBDIR
    imp = V.import_official(lib)
    cfg = model_config(repo)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = imp["build_model"](imp["Config"](dict(model=cfg)).model, train_cfg=None, test_cfg=None)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = blob["state_dict"]
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if missing or unexpected or wrong or len(state) != WEIGHTS_EXPECTED:
        raise RuntimeError(
            f"GenAD checkpoint matched badly: {len(state)} tensors, missing {len(missing)} {missing[:6]}, "
            f"unexpected {len(unexpected)} {unexpected[:6]}, wrong shape {len(wrong)} {wrong[:6]}"
        )
    model.load_state_dict(state, strict=True)
    model.float().eval()
    head = model.pts_bbox_head
    if (
        (head.fut_ts, head.ego_fut_mode) != (NUM_POSES, 3)
        or head.ego_his_encoder is not None
        or head.ego_lcf_feat_idx is not None
        or not model.video_test_mode
    ):
        raise RuntimeError("unexpected GenAD config (fut_ts / ego_fut_mode / ego status inputs / video_test_mode)")
    meta = blob.get("meta", {}) or {}
    info = {
        "weights_matched": f"{len(state)}/{len(own)}",
        "params": int(sum(p.numel() for p in model.parameters())),
        "config": str(CONFIG_FILE),
        "ckpt_epoch": meta.get("epoch"),
        "ckpt_iter": meta.get("iter"),
        "ckpt_mmdet3d": meta.get("mmdet3d_version"),
        "stubbed_modules": imp["stubbed_modules"],
        "msda": f"mmcv multi_scale_deformable_attn_pytorch in {V.MSDA_CHUNK}-query chunks ({imp['msda_patched']} entry points)",
        "addict": imp["addict"],
    }
    return model, info


def lidar2img_all() -> list[np.ndarray]:
    """K' (rendered intrinsics = nuScenes K x 0.4) @ inv(cam2ego) @ lidar2ego, in GenAD's camera order."""
    out = []
    for c in SPEC.cams:
        fx, fy, cx, cy = c.intrinsics
        k = np.eye(4)
        k[0, 0], k[1, 1], k[0, 2], k[1, 2] = fx, fy, cx, cy
        out.append(k @ np.linalg.inv(V.cam2ego(c)) @ V.LIDAR2EGO)
    return out


def normalize_and_pad(frame: dict[str, np.ndarray]) -> torch.Tensor:
    """6 RGB (360, 640, 3) uint8 frames -> (1, 6, 3, 384, 640) FP32 (NormalizeMultiviewImage + PadMultiViewImage 32)."""
    imgs = []
    for name in CAMS:
        arr = frame[name]
        if arr.shape != (IMG_H, IMG_W, 3):
            raise RuntimeError(f"GenAD {name} shape {arr.shape}, expected ({IMG_H}, {IMG_W}, 3)")
        mean = torch.tensor(V.MEAN, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(V.STD, dtype=torch.float32).view(3, 1, 1)
        t = (torch.from_numpy(arr.copy()).float().permute(2, 0, 1) - mean) / std
        t = torch.nn.functional.pad(t, (0, 0, 0, PAD_H - IMG_H), value=0.0)
        imgs.append(t)
    return torch.stack(imgs)[None].contiguous()


def metas_for(can_bus: np.ndarray, token: str, box_type) -> dict:
    return {
        "lidar2img": lidar2img_all(),
        "img_shape": [(IMG_H, IMG_W, 3)] * len(CAMS),
        "pad_shape": [(PAD_H, IMG_W, 3)] * len(CAMS),
        "ori_shape": [(900, 1600, 3)] * len(CAMS),
        "scale_factor": 1.0,
        "can_bus": can_bus.copy(),
        "scene_token": token,
        "box_type_3d": box_type,
        "lidar2ego": V.LIDAR2EGO.copy(),
    }


def forward(
    model, box_type, images: list[torch.Tensor], can_buses: list[np.ndarray], cmd: int
) -> tuple[torch.Tensor, dict]:
    """Official test loop over one 3-keyframe scene (oldest first); returns the current frame's plan for `cmd`."""
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    model.prev_frame_info = {"prev_bev": None, "scene_token": None, "prev_pos": 0, "prev_angle": 0}
    ego_cmd = V.command_tensor(cmd).to(device)
    result = None
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for img, cb in zip(images, can_buses):
            metas = metas_for(cb, "mars-call", box_type)
            result = model.forward_test(
                img_metas=[[metas]],
                gt_bboxes_3d=None,
                gt_labels_3d=None,
                img=[img.to(device, copy=True)],
                ego_fut_cmd=[ego_cmd],
            )
    model.prev_frame_info = {"prev_bev": None, "scene_token": None, "prev_pos": 0, "prev_angle": 0}
    pts = result[0]["pts_bbox"]
    preds = pts["ego_fut_preds"].detach().float().cpu()  # (3, 6, 2) offsets
    if preds.shape != (3, NUM_POSES, 2) or not torch.isfinite(preds).all():
        raise RuntimeError(f"GenAD ego_fut_preds {tuple(preds.shape)} or non-finite")
    paths = preds.cumsum(dim=-2)
    extra = {
        "genad_command": V.VAD_NAMES[cmd],
        "branch_end_lidar_xy": {V.VAD_NAMES[i]: [round(float(v), 3) for v in paths[i, -1]] for i in range(3)},
        "agents_above_0.5": int((pts["scores_3d"] > 0.5).sum()) if "scores_3d" in pts else None,
        "map_vectors_above_0.5": int((pts["map_scores_3d"] > 0.5).sum()) if "map_scores_3d" in pts else None,
    }
    if cuda:
        extra["cuda_max_mem_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
    return paths[cmd][None], extra


class GenadAdapter(Adapter):
    def prepare_preprocess(self) -> None:
        """preprocess() is pure numpy / torch (rig, can_bus, normalisation); nothing to fetch."""

    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "genad")
        self.ckpt = ensure_weights(self.cache / "weights" / SPEC.weights[0].subdir)

    def load(self) -> None:
        self.model, info = load_model(self.repo, self.ckpt)
        self.box_type = V.import_official(self.repo / LIB_SUBDIR)["LiDARInstance3DBoxes"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {
            **info,
            "checkpoint": CKPT_FILE,
            "repo_sha": REPO_SHA,
            "device": f"{self.device} fp32",
            "queue": QUEUE,
            "scale": SCALE,
            "plan": "ego_fut_preds[command].cumsum (generative planning head); heading derived_tangent",
            "command_map": "navsim right->Right, left->Left, straight/unknown->Straight",
            "note": "closed-loop/mmcv from wzzheng/GenAD; transformer type alias VADPerceptionTransformer; "
                    "official generative latent noise sampling in distribution_forward unchanged",
        }

    def preprocess(self, frames: list[dict[str, np.ndarray]], ego: dict) -> dict:
        if len(frames) < QUEUE:
            raise RuntimeError(f"GenAD needs {QUEUE} frames, got {len(frames)}")
        snaps = ego.get("can_bus_frames") or []
        if len(snaps) < QUEUE:
            raise RuntimeError(f"GenAD needs {QUEUE} ego can_bus_frames, got {len(snaps)}")
        cmd = V.vad_command(ego["command"])
        return {
            "images": [normalize_and_pad(f) for f in frames[-QUEUE:]],
            "can_bus": torch.tensor(np.stack([V.can_bus_vector(s, ego["gravity"]) for s in snaps[-QUEUE:]])),
            "lidar2img": torch.tensor(np.stack(lidar2img_all())),
            "vad_command": torch.tensor([cmd]),
        }

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        can = [row.numpy().astype(np.float64) for row in inputs["can_bus"]]
        return forward(self.model, self.box_type, inputs["images"], can, int(inputs["vad_command"][0]))

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=V.lidar_to_plan(raw), dt=DT, frame="navsim_ego", heading_source="derived_tangent")

    def single(self) -> dict:
        """MODE=single: one forward on three identical gradient frames, Straight, at rest (CAN bus all zero motion)."""
        self.open()
        grad = np.linspace(50, 200, IMG_W, dtype=np.float64)[None, :, None].repeat(IMG_H, 0).repeat(3, 2)
        frame = {n: grad.astype(np.uint8) for n in CAMS}
        snap = {"pos": [0.0, 0.0, 0.0], "yaw": 0.0, "pitch": 0.0, "roll": 0.0, "vel": [0.0, 0.0], "acc": [0.0, 0.0],
                "yaw_rate": 0.0}
        can = [V.can_bus_vector(snap, 9.81)] * QUEUE
        raw, extra = forward(self.model, self.box_type, [normalize_and_pad(frame)] * QUEUE, can, V.VAD_STRAIGHT)
        trajectory = V.lidar_to_plan(raw)
        return {"state": "loaded", **self.info, "input": "gradient 640x360 images x 6 cameras x 3 frames, Straight, "
                "at rest", "poses": int(trajectory.shape[1]),
                "first_pose": [round(float(x), 4) for x in trajectory[0, 0]],
                "last_pose": [round(float(x), 4) for x in trajectory[0, -1]], **extra,
                "command": legacy_single_command(trajectory)}

    def adapter_info(self) -> dict:
        return dict(self.info)
