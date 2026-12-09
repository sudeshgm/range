"""UniAD (Planning-oriented Autonomous Driving; Hu, Yang, Chen et al., CVPR 2023), the official nuScenes UniAD-B stage-2
end-to-end model: config projects/configs/stage2_e2e/base_e2e.py from OpenDriveLab/UniAD `main` @532fc330 (Apache-2.0,
the v1.0 code the weights were trained with), checkpoint uniad_base_e2e.pth from the v1.0.1 GitHub release (996,345,538
bytes; README: R101-DCN, 131.8M parameters, avg L2 0.90 m, avg collision 0.29 %, AMOTA 0.380). 2457/2457 tensors
(checked by name and shape against the published file's own pickle index, no weights needed). CPU/GPU FP32.

Runtime library: the same merged pure-Python `mmcv` as adapters/vad.py (Thinklab-SJTU/Bench2DriveZoo branch uniad/vad
@498c1f79, CC BY-NC-ND 4.0, `ensure_lib`), which carries UniAD's detector, track / seg / motion / occupancy / planning
heads. Against OpenDriveLab/UniAD main it differs only in: the transformer class is named UniADPerceptionTransformer
(the config's "PerceptionTransformer" is renamed, nothing else); the detectors take explicit calling conventions and
tolerate absent ground truth in forward_test (the official test loop passes gt_lane_*, gt_segmentation, ... for its
metrics only); the segmentation head's get_bboxes skips the drivable-area ("stuff") mask head, whose output only feeds
the segmentation metric and is not read by the motion, occupancy or planning heads (they read the head's args_tuple,
computed before it). planning_head.py, track_head.py and the BEV encoder are line-identical. Nothing is compiled:
  - compiled extension modules and dataset/eval-only imports are empty stubs (vad.py's import shim);
  - multi-scale deformable attention: mmcv's pure-PyTorch implementation in query chunks (vad.py);
  - the R101's DCNv2 (modulated deformable conv, stages 3-4): torchvision.ops.deform_conv2d. Same algorithm and the
    same offset / mask layout as the mmcv CUDA kernel (offset_h, offset_w interleaved per kernel tap, bilinear sampling
    with zeros outside (-1, size), modulation mask); test_uniad.py checks it against a transcription of that kernel;
  - the planner's collision post-process (use_col_optim=True, the config default and what the paper's numbers use)
    needs `casadi` (CasADi / IPOPT): installed with --no-deps into cache/uniaddeps if missing (~280 MB), never torch.

Official test path (NuScenesE2EDataset test pipeline + UniAD.forward_test, video_test_mode=True, one scene in order) ->
this adapter:
  images   6 cameras CAM_FRONT, CAM_FRONT_RIGHT, CAM_FRONT_LEFT, CAM_BACK, CAM_BACK_LEFT, CAM_BACK_RIGHT (1600x900, no
           resize), NormalizeMultiviewImage mean (103.53, 116.28, 123.675) std 1 on BGR images (to_rgb False), then
           PadMultiViewImage size_divisor 32 (1600x928, zeros at the bottom); lidar2img = K @ lidar2cam, unscaled
  can_bus  18 values (adapters/vad.py can_bus_vector): ego2global translation, rotation quaternion, accel, rotation rate,
           velocity, patch angle (rad, deg); forward_test turns translation / angle into deltas against the previous
           frame; the BEV encoder shifts the previous BEV by them and can_bus_mlp reads all 18
  l2g_t, l2g_r_mat, timestamp   LiDAR-to-global pose (the dataset's formulas, from the ego pose and lidar2ego) and the
           frame time in seconds: the tracker moves its track queries' reference points with them (ego motion + velocity
           x time delta)
  command  0 Right, 1 Left, 2 Forward (the dataset labels it from the 3 s future, |x| >= 2 m; here the turn-level
           ROUTE_CMD): planning_head embeds it (navi_embed) and fuses it with the SDC track / trajectory queries
  output   result[0]["planning"]["result_planning"]["sdc_traj"]: 6 positions 0.5 s apart in the current LiDAR frame
           (x right, y forward), after the collision post-process
No ground truth is passed (gt_lane_*, gt_segmentation, gt_instance, sdc_planning(_mask) are metric-only inputs; the
tracker, motion, occupancy and planning heads do not read them at test time). Nothing about the route, a goal or a target
point exists in any input. The model plans from its own queries only; no steer / throttle / brake is made up.

Mapping of our inputs (documented here, in registry.py and infer.py):
  - cameras: the real nuScenes rig (registry.NUSCENES_RIG, one n015 calibration) rendered at 1600x900 with K unscaled;
    lidar2img = K @ inv(cam2ego) @ lidar2ego, checked against the renderer's own projection in test_uniad.py.
  - temporal state: one call = a fresh 3-keyframe scene (the stage-2 training clip, queue_length 3): two previous frames
    (0.5 s apart) then the current one, each through the official UniAD.forward_test in order, with tracks, prev BEV and
    the SDC query carried between them exactly as in a test scene. All state is reset before every call (a unique
    scene_token, test_track_instances None), so a call never depends on an earlier call and replays are deterministic.
    Like the official loop's first frame, frame 1 sees its pose against a zero previous pose (prev BEV is None there).
  - can_bus / l2g: from ego["can_bus_frames"] (infer.EgoTrack.can_frame: the rover's own simulated pose and motion only;
    gravity as in vad.py, Mars g on the accelerometer z). timestamp = 0.5 s x frame index.
  - plan: LiDAR frame -> NAVSIM ego frame exactly as vad.lidar_to_plan: the points are future positions of the LiDAR mount
    (UniAD's labels are the SDC box centre at the lidar origin, moved by lidar2ego / ego poses), so each is moved back to
    the rear axle (0.944 m) along the path heading; heading from the path tangent (heading_source "derived_tangent").
Not modelled: the nuScenes car's own body in the back / side cameras. The per-call log keeps the collision
post-process before / after, the agent counts and the CUDA peak memory.
"""

from __future__ import annotations

import copy
import importlib
import math
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

import plan as plan_mod
import registry
from adapters import vad as V
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("uniad")
REPO = SPEC.repo
REPO_SHA = SPEC.repo_sha
CONFIG_FILE = Path("projects") / "configs" / "stage2_e2e" / "base_e2e.py"
CKPT_FILE = SPEC.weights[0].files[0]  # uniad_base_e2e.pth
CKPT_BYTES = 996_345_538
ANCHOR_FILE = SPEC.weights[1].files[0]  # motion_anchor_infos_mode6.pkl
ANCHOR_SHA256 = dict(SPEC.weights[1].known_sha256)[ANCHOR_FILE]
WEIGHTS_EXPECTED = 2457
CHANNELS = tuple(registry.NUSCENES_RIG)
CAMS = tuple(c.name for c in SPEC.cams)
IMG_W, IMG_H = 1600, 900
PAD_H = 928  # PadMultiViewImage size_divisor 32
MEAN_BGR = (103.53, 116.28, 123.675)  # std 1, to_rgb False
NUM_POSES, DT = SPEC.plan.poses, SPEC.plan.dt  # 6, 0.5
QUEUE = SPEC.history_frames  # 3
LIDAR2EGO = V.LIDAR2EGO
CASADI_PIP = ["casadi==3.8.2"]
JOB_CACHE = Path(__file__).resolve().parent.parent / "cache"
TYPE_RENAMES = {"PerceptionTransformer": "UniADPerceptionTransformer"}
UNIAD_RIGHT, UNIAD_LEFT, UNIAD_FORWARD = 0, 1, 2  # = VAD's (Right, Left, Straight)
COMMAND_NAMES = ("Right", "Left", "Forward")


# ---------------------------------------------------------------- repos, weights, deps
def ensure_repo(dest: Path) -> Path:
    """OpenDriveLab/UniAD main at the pinned commit, sparse: only projects/configs (the model code is the merged mmcv)."""
    marker = dest / CONFIG_FILE
    if not marker.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", "--branch", "main", REPO, str(dest)])
        run(["git", "sparse-checkout", "set", "projects/configs"], cwd=dest)
    if V._git_sha(dest) != REPO_SHA:
        run(["git", "fetch", "--depth", "1", "--filter=blob:none", "origin", REPO_SHA], cwd=dest)
        run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", REPO_SHA], cwd=dest)
    if V._git_sha(dest) != REPO_SHA:
        raise SystemExit(f"UniAD HEAD {V._git_sha(dest)} is not {REPO_SHA}")
    return dest


def ensure_weights(folder: Path) -> tuple[Path, Path]:
    """cache/weights/uniad/{uniad_base_e2e.pth, motion_anchor_infos_mode6.pkl} from `ROVER=uniad bash download_weights.sh`.
    Never fetched here."""
    ckpt, anchors = folder / CKPT_FILE, folder / ANCHOR_FILE
    if not (ckpt.is_file() and ckpt.stat().st_size == CKPT_BYTES):
        raise FileNotFoundError(f"UniAD weight missing or not {CKPT_BYTES} bytes: {ckpt}. Run ROVER=uniad bash "
                                "gpu_jobs/mars-three/download_weights.sh first. No command invented.")
    if not anchors.is_file() or V.sha256_file(anchors) != ANCHOR_SHA256:
        raise FileNotFoundError(f"UniAD motion anchors missing or sha256 != {ANCHOR_SHA256}: {anchors}")
    return ckpt, anchors


def ensure_deps(cache: Path) -> dict:
    """casadi (the planner's collision optimisation). If it is not importable, cache/uniaddeps (this cache, then the
    job's default cache) is put on sys.path; only if neither has it, casadi is installed there with --no-deps.
    torch is never touched."""
    torch_before = torch.__version__
    try:
        import casadi

        if isinstance(casadi, V._Stub):  # vad.py's import shim stubs any missing module: that is not casadi
            raise ImportError("casadi is only a stub")
    except ImportError:
        for name in [m for m in sys.modules if m == "casadi" or m.startswith("casadi.")]:
            del sys.modules[name]
        dirs = [Path(cache) / "uniaddeps", JOB_CACHE / "uniaddeps"]
        target = next((d for d in dirs if (d / "casadi").is_dir()), None)
        if target is None:
            target = dirs[0]
            target.mkdir(parents=True, exist_ok=True)
            run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--target", str(target), *CASADI_PIP])
        sys.path.insert(0, str(target))
    import casadi

    if torch.__version__ != torch_before:
        raise RuntimeError(f"torch changed {torch_before} -> {torch.__version__}; refusing")
    return {"torch": torch.__version__, "casadi": casadi.__version__}


# ---------------------------------------------------------------- DCNv2 without the compiled op
def deform_conv_torchvision(x, offset, mask, weight, bias, stride, padding, dilation, groups, deform_groups):
    """mmcv's modulated_deform_conv2d (x, offset (2 K per deform group, (h, w) interleaved per tap), sigmoid mask) via
    torchvision.ops.deform_conv2d, which implements the same kernel."""
    from torchvision.ops import deform_conv2d

    pair = lambda v: (v, v) if isinstance(v, int) else tuple(v)  # noqa: E731
    if groups != 1 or offset.shape[1] != 2 * deform_groups * weight.shape[2] * weight.shape[3]:
        raise RuntimeError("deform_conv_torchvision: unsupported layout")
    return deform_conv2d(x, offset, weight, bias, stride=pair(stride), padding=pair(padding), dilation=pair(dilation),
                         mask=mask)


def patch_dcn() -> int:
    """Replace the compiled ModulatedDeformConv2dFunction.apply used by the R101's DCNv2 layers."""
    mod = importlib.import_module("mmcv.ops.modulated_deform_conv")
    mod.modulated_deform_conv2d = deform_conv_torchvision
    return 1


# ---------------------------------------------------------------- model
def model_config(repo: Path, anchors: Path) -> dict:
    """The `model` dict of the official config (plain Python), with the one renamed class, the anchor file path and
    no ImageNet download (every tensor comes from the checkpoint)."""
    ns: dict = {}
    exec(compile((Path(repo) / CONFIG_FILE).read_text(), str(CONFIG_FILE), "exec"), ns)
    cfg = copy.deepcopy(ns["model"])

    def walk(node):
        if isinstance(node, dict):
            for k, v in list(node.items()):
                if k == "type" and v in TYPE_RENAMES:
                    node[k] = TYPE_RENAMES[v]
                else:
                    walk(v)
        elif isinstance(node, (list, tuple)):
            for v in node:
                walk(v)

    walk(cfg)
    cfg["motion_head"]["anchor_info_path"] = str(anchors)
    cfg["pretrained"] = None
    return cfg


def build_model(repo: Path, lib: Path, anchors: Path) -> tuple[torch.nn.Module, dict]:
    deps = ensure_deps(Path(lib).parent)
    imp = V.import_official(lib)
    patch_dcn()
    cfg = model_config(repo, anchors)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = imp["build_model"](imp["Config"](dict(model=cfg)).model, train_cfg=None, test_cfg=None)
    skip_seg_postprocess(model)
    return model, {"casadi": deps["casadi"], "stubbed_modules": imp["stubbed_modules"], "addict": imp["addict"],
                   "msda": f"mmcv multi_scale_deformable_attn_pytorch in {V.MSDA_CHUNK}-query chunks "
                           f"({imp['msda_patched']} entry points)", "dcn": "torchvision.ops.deform_conv2d"}


def skip_seg_postprocess(model) -> None:
    """The segmentation head's get_bboxes (lane / drivable mask post-process, metric and visualisation only) is stubbed
    out. Its output is only attached to the result dict (and then popped in UniAD.forward_test); the motion, occupancy
    and planning heads read the head's args_tuple, which forward_test computes before it. The merged library's
    version of it (the stuff-mask head removed) raises a size mismatch (100 masks vs 99 scores) on this checkpoint."""
    model.seg_head.get_bboxes = lambda *args, **kwargs: [dict() for _ in args[6]]


def load_model(repo: Path, lib: Path, ckpt_path: Path, anchors: Path) -> tuple[torch.nn.Module, dict]:
    model, info = build_model(repo, lib, anchors)
    try:
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
    except Exception:  # noqa: BLE001 - mmap needs the zip format; fall back to a plain load
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = blob["state_dict"]
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if missing or unexpected or wrong or len(state) != WEIGHTS_EXPECTED:
        raise RuntimeError(f"UniAD checkpoint matched badly: {len(state)} tensors, missing {len(missing)} {missing[:6]}, "
                           f"unexpected {len(unexpected)} {unexpected[:6]}, wrong shape {len(wrong)} {wrong[:6]}")
    model.load_state_dict(state, strict=True)
    model.float().eval()
    skip_seg_postprocess(model)
    plan_head, motion = model.planning_head, model.motion_head
    if (plan_head.planning_steps, model.queue_length) != (NUM_POSES, 3) or not model.video_test_mode \
            or not plan_head.use_col_optim or not (model.with_motion_head and model.with_occ_head):
        raise RuntimeError("unexpected UniAD config (planning_steps / queue_length / video_test_mode / col optim)")
    meta = blob.get("meta", {}) or {}
    info.update({"weights_matched": f"{len(state)}/{len(own)}", "params": int(sum(p.numel() for p in model.parameters())),
                 "config": str(CONFIG_FILE), "ckpt_epoch": meta.get("epoch"), "ckpt_iter": meta.get("iter"),
                 "ckpt_mmdet3d": meta.get("mmdet3d_version"), "col_optim": bool(plan_head.use_col_optim),
                 "motion_modes": getattr(motion, "predict_modes", None)})
    return model, info


# ---------------------------------------------------------------- inputs
def lidar2img_all() -> list[np.ndarray]:
    """K (the rendered intrinsics = the nuScenes K, unscaled) @ inv(cam2ego) @ lidar2ego, in the model's camera order."""
    out = []
    for c in SPEC.cams:
        fx, fy, cx, cy = c.intrinsics
        k = np.eye(4)
        k[0, 0], k[1, 1], k[0, 2], k[1, 2] = fx, fy, cx, cy
        out.append(k @ np.linalg.inv(V.cam2ego(c)) @ LIDAR2EGO)
    return out


def image_tensor(frame: dict) -> torch.Tensor:
    """6 rendered RGB uint8 1600x900 images -> (1, 6, 3, 928, 1600): BGR, minus the BGR mean (std 1), zero-padded at the
    bottom (NormalizeMultiviewImage to_rgb=False on cv2-style BGR, then PadMultiViewImage)."""
    out = torch.zeros(len(CAMS), 3, PAD_H, IMG_W, dtype=torch.float32)
    mean = torch.tensor(MEAN_BGR, dtype=torch.float32).view(3, 1, 1)
    for i, name in enumerate(CAMS):
        img = frame[name]
        if img.shape != (IMG_H, IMG_W, 3) or img.dtype != np.uint8:
            raise ValueError(f"UniAD {name} is {img.shape} {img.dtype}, expected ({IMG_H}, {IMG_W}, 3) uint8")
        bgr = torch.from_numpy(np.ascontiguousarray(img[..., ::-1])).permute(2, 0, 1).float()
        out[i, :, :IMG_H] = bgr - mean
    return out[None]


def lidar_to_global(snap: dict) -> tuple[np.ndarray, np.ndarray]:
    """The dataset's l2g_r_mat / l2g_t (nuscenes_e2e_dataset.get_data_info, row-vector convention):
    l2g_r_mat = l2e_r_mat.T @ e2g_r_mat.T, l2g_t = l2e_t @ e2g_r_mat.T + e2g_t."""
    e2g_r = V.rot_matrix(V.quaternion_wxyz(snap["yaw"], snap["pitch"], snap["roll"]))
    l2e_r, l2e_t = LIDAR2EGO[:3, :3], LIDAR2EGO[:3, 3]
    return l2e_r.T @ e2g_r.T, l2e_t @ e2g_r.T + np.asarray(snap["pos"], dtype=np.float64)


def metas_for(can_bus: np.ndarray, token: str, box_type, idx: int) -> dict:
    return {"lidar2img": lidar2img_all(), "img_shape": [(IMG_H, IMG_W, 3)] * len(CAMS),
            "pad_shape": [(PAD_H, IMG_W, 3)] * len(CAMS), "ori_shape": [(IMG_H, IMG_W, 3)] * len(CAMS),
            "scale_factor": 1.0, "can_bus": can_bus.copy(), "scene_token": token, "sample_idx": f"{token}-{idx}",
            "box_type_3d": box_type, "lidar2ego": LIDAR2EGO.copy()}


_CALLS = [0]


def reset_state(model, token: str) -> None:
    """Forget every earlier call: the model carries state only through these attributes (prev BEV / pose deltas in
    prev_frame_info, the tracker's instances and previous pose / time)."""
    model.prev_frame_info = {"prev_bev": None, "scene_token": None, "prev_pos": 0, "prev_angle": 0}
    model.test_track_instances = None
    model.scene_token = token
    model.prev_bev = None
    model.timestamp = None
    model.l2g_t = None
    model.l2g_r_mat = None


class _ColOptRecorder:
    """Wrap planning_head.collision_optimization: keep the trajectory before and after the post-process."""

    def __init__(self, head) -> None:
        self.head, self.orig = head, head.collision_optimization
        self.before = self.after = None
        head.collision_optimization = self

    def __call__(self, sdc_traj_all, occ_mask):
        self.before = sdc_traj_all.detach().clone()
        out = self.orig(sdc_traj_all, occ_mask)
        self.after = out.detach().clone()
        return out

    def restore(self) -> None:
        self.head.collision_optimization = self.orig


def forward(model, box_type, images: list[torch.Tensor], can_buses: list[np.ndarray], snaps: list[dict],
            cmd: int) -> tuple[torch.Tensor, dict]:
    """The official test loop over one 3-keyframe scene (oldest first); the current frame's planned trajectory."""
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    _CALLS[0] += 1
    token = f"mars-call-{_CALLS[0]}"
    reset_state(model, token)
    rec = _ColOptRecorder(model.planning_head)
    result = None
    try:
        with torch.no_grad(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for k, (img, cb, snap) in enumerate(zip(images, can_buses, snaps)):
                r_mat, l2g_t = lidar_to_global(snap)
                metas = metas_for(cb, token, box_type, k)
                result = model.forward_test(
                    img=[img.to(device, copy=True)], img_metas=[[metas]],
                    l2g_t=[torch.tensor(l2g_t, dtype=torch.float32, device=device)],
                    l2g_r_mat=[torch.tensor(r_mat, dtype=torch.float32, device=device)],
                    timestamp=[torch.tensor(DT * k, dtype=torch.float64, device=device)],
                    command=torch.tensor([int(cmd)], device=device), rescale=False)
    finally:
        rec.restore()
        reset_state(model, None)
    res = result[0]
    traj = res["planning"]["result_planning"]["sdc_traj"].detach().float().cpu()
    if traj.shape != (1, NUM_POSES, 2) or not torch.isfinite(traj).all():
        raise RuntimeError(f"UniAD sdc_traj {tuple(traj.shape)} or non-finite")
    extra = {"uniad_command": COMMAND_NAMES[cmd], "col_optim_applied": rec.after is not None,
             "col_optim_max_shift_m": (round(float((rec.after - rec.before).abs().max()), 4)
                                       if rec.after is not None and rec.after.shape == rec.before.shape else None),
             "plan_end_lidar_xy": [round(float(v), 3) for v in traj[0, -1]]}
    scores = res.get("scores_3d")
    if scores is not None:
        extra["agents_above_0.4"] = int((scores.detach().float().cpu() > 0.4).sum())
    if cuda:
        extra["cuda_max_mem_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
    return traj, extra


class UniadAdapter(Adapter):
    def prepare_preprocess(self) -> None:
        """preprocess() is pure numpy / torch (rig, can_bus, normalisation); nothing to fetch."""

    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "uniad")
        self.lib = V.ensure_lib(self.cache / "bench2drivezoo-vad")
        self.ckpt, self.anchors = ensure_weights(self.cache / "weights" / SPEC.weights[0].subdir)

    def load(self) -> None:
        self.model, info = load_model(self.repo, self.lib, self.ckpt, self.anchors)
        self.box_type = V.import_official(self.lib)["LiDARInstance3DBoxes"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, "checkpoint": CKPT_FILE, "checkpoint_bytes": CKPT_BYTES,
                     "checkpoint_sha256": V.sha256_file(self.ckpt), "anchors_sha256": ANCHOR_SHA256,
                     "repo_sha": REPO_SHA, "lib_repo": V.LIB_REPO, "lib_sha": V.LIB_SHA, "device": f"{self.device} fp32",
                     "queue": QUEUE, "plan": "planning_head sdc_traj (+ its collision post-process); heading derived_tangent",
                     "command_map": "navsim right->Right, left->Left, straight/unknown->Forward"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        if len(frames) != QUEUE or len(ego["can_bus_frames"]) < QUEUE:
            raise ValueError(f"UniAD needs {QUEUE} frames and CAN-bus snapshots, got {len(frames)} / "
                             f"{len(ego['can_bus_frames'])}")
        snaps = ego["can_bus_frames"][-QUEUE:]
        cmd = V.vad_command(ego["command"])  # NAVSIM one-hot -> (Right 0, Left 1, Straight/Forward 2)
        l2g = [lidar_to_global(s) for s in snaps]
        return {"images": [image_tensor(fr) for fr in frames],
                "can_bus": torch.tensor(np.stack([V.can_bus_vector(s, ego["gravity"]) for s in snaps])),
                "l2g_r_mat": torch.tensor(np.stack([r for r, _ in l2g])), "l2g_t": torch.tensor(np.stack([t for _, t in l2g])),
                "timestamp": torch.tensor([DT * k for k in range(QUEUE)], dtype=torch.float64),
                "lidar2img": torch.tensor(np.stack(lidar2img_all())), "uniad_command": torch.tensor([cmd]),
                "snaps": [dict(s) for s in snaps]}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        can = [row.numpy().astype(np.float64) for row in inputs["can_bus"]]
        return forward(self.model, self.box_type, inputs["images"], can, inputs["snaps"], int(inputs["uniad_command"][0]))

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=V.lidar_to_plan(raw), dt=DT, frame="navsim_ego", heading_source="derived_tangent")

    def single(self) -> dict:
        """MODE=single: one forward on three identical gradient frames, Forward, at rest (CAN bus: no motion)."""
        self.open()
        grad = np.linspace(50, 200, IMG_W, dtype=np.float64)[None, :, None].repeat(IMG_H, 0).repeat(3, 2)
        frame = {n: grad.astype(np.uint8) for n in CAMS}
        snap = {"pos": [0.0, 0.0, 0.0], "yaw": 0.0, "pitch": 0.0, "roll": 0.0, "vel": [0.0, 0.0], "acc": [0.0, 0.0],
                "yaw_rate": 0.0}
        can = [V.can_bus_vector(snap, 9.81)] * QUEUE
        raw, extra = forward(self.model, self.box_type, [image_tensor(frame)] * QUEUE, can, [snap] * QUEUE, UNIAD_FORWARD)
        trajectory = V.lidar_to_plan(raw)
        return {"state": "loaded", **self.info, "input": "gradient 1600x900 images x 6 cameras x 3 frames, Forward, at rest",
                "poses": int(trajectory.shape[1]), "first_pose": [round(float(x), 4) for x in trajectory[0, 0]],
                "last_pose": [round(float(x), 4) for x in trajectory[0, -1]], **extra,
                "command": legacy_single_command(trajectory)}
