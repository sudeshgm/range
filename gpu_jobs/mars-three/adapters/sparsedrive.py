"""SparseDrive (Sun et al., arXiv 2405.19620), the official nuScenes stage-2 checkpoint: swc-17/SparseDrive (MIT) @fbadea69,
config projects/configs/sparsedrive_small_stage2.py, GitHub release v1.0 sparsedrive_stage2.pth (1,033,678,905 bytes; 1324
model tensors + optimizer state + meta). CPU/GPU FP32.

Official test path (NuScenes3DDataset test pipeline + SparseDrive.simple_test) -> this adapter:
  images  6 cameras in VAD's order, ResizeCropFlipImage at test (resize 0.44 -> 704x396, crop the bottom 256 rows, no flip
          / rotation), mean / std normalisation to RGB. Rendered here directly at 704x256 with K x 0.44 and cy - 140, so
          projection_mat = K' @ lidar2cam is exactly the pipeline's `mat @ lidar2img`; image_wh = (704, 256).
  model   ResNet-50 + FPN (4 levels, 256 ch) -> SparseDriveHead: Sparse4DHead for 900 3D boxes and for 100 map polylines
          (instance banks with 600 / 33 temporal instances, deformable aggregation over the 6 cameras x 4 levels), then
          MotionPlanningHead (an ego instance from the front camera's last FPN level, temporal queue of 4, agent / map
          cross attention) -> 3 commands x 6 modes x 6 waypoints + scores; HierarchicalPlanningDecoder picks the command's
          modes (gt_ego_fut_cmd.argmax), rescores them against the model's OWN detections + motion forecasts (collision),
          and returns `final_planning` (6 positions, cumulative, LiDAR frame).
  output  final_planning: 6 positions 0.5 s apart in the current LiDAR frame (x right, y forward)

FAIRNESS: what reaches the network. The metas dict the head receives carries exactly: projection_mat, image_wh, timestamp,
img_metas[i] = {T_global, T_global_inv, timestamp} and gt_ego_fut_cmd (the 3-way command one-hot, read only through
`.argmax` in HierarchicalPlanningDecoder.select). The test pipeline also collects `ego_status` (CAN-bus accel / rotation
rate / velocity / steering), which the official code reads ONLY in MotionPlanningHead.loss_planning (a training target):
it is not built here at all. The ego anchor's velocity (InstanceQueue.prepare_planning: ego_anchor[VY] =
prev_ego_status[6]) comes from `cache_planning(plan_status)`, i.e. the model's own `plan_status_branch` output of the
previous frame (0 on the first frame of a clip); test_sparsedrive asserts that, and that changing the rover's velocity /
acceleration / yaw rate in its snapshots leaves the plan bit-identical. T_global (lidar -> global) is built from the
rover's own simulated pose only (pos, yaw, pitch, roll of EgoTrack.can_frame), exactly as nuScenes' ego2global @ lidar2ego.
No target / goal / route / centreline value exists anywhere in preprocess(), the metas or SparseDriveNet.forward
(test_sparsedrive: AST, a guarded ego dict that raises on any other read, a spy on the metas, and the poison test).

Runtime library. SparseDrive's own model files (models/attention.py, blocks.py, instance_bank.py, sparsedrive.py,
sparsedrive_head.py, detection3d/{detection3d_head,detection3d_blocks,decoder}.py, map/{map_blocks,decoder}.py,
motion/{motion_planning_head,motion_blocks,instance_queue,decoder}.py, core/box3d.py, datasets/utils.py, ops/__init__.py) are
loaded unmodified from the pinned checkout. Not imported: targets / samplers / losses / match costs / datasets (training only).
  - mmcv 1.x / mmdet names: aliased onto the Bench2DriveZoo merged mmcv (the VAD / UniAD / SSR checkout), SparseDrive's
    classes register in shadow registries (own entries first, the merged ones as fallback).
  - ops.deformable_aggregation (the CUDA extension) -> adapters/sparsedrive_ops.py (pure torch, checked against a scalar
    port of the kernel). flash_attn -> adapters/sparsedrive_ops flash stand-in (plain fp32 attention, checked against
    torch.nn.MultiheadAttention). FlashAttention.forward is replaced by the same body without its fp16 / CUDA asserts.
  - INFERENCE-ONLY construction: the official SparseDrive / SparseDriveHead / Sparse4DHead / MotionPlanningHead
    constructors run with every loss / sampler config set to None (nothing to build), the decoders are the real ones; the
    two Sparse4DHeads get `InferenceSampler` (dn_metas = None: what the real sampler holds at test, no denoising queries).
  - k-means anchors: the release ships no data/kmeans/*.npy. The constructors np.load them, so the adapter writes NaN
    placeholders of the exact shapes to a temp dir; every one is a checkpoint tensor (head.det_head.instance_bank.anchor,
    head.map_head.instance_bank.anchor, head.motion_plan_head.motion_anchor / plan_anchor), and load_model asserts that each
    placeholder was NaN before and equals the checkpoint tensor (finite) after the strict 1324-tensor load.
Only one of the LAW / SSR / SparseDrive adapters should be opened per process (each installs mmdet / mmcv alias modules).

Temporal state (instance banks, instance queue, ego status): recursive over every earlier frame in the official loop. One
call here = a fresh 4-keyframe clip (queue_length 4, 0.5 s apart, oldest first): every bank is reset, the 3 previous frames
run the full head (so the banks, the tracked instances and the model's own ego-status estimate are carried exactly as in the
official loop), the current frame's plan is returned. Deterministic, no state leaks between calls; it is an approximation of
an unbounded run (at most 3 frames of history instead of the whole scene) and is logged as "replay".
Mapping of our inputs: command NAVSIM one-hot (left, straight, right, unknown) -> (Right, Left, Straight) as for VAD; plan
LiDAR frame -> NAVSIM ego (adapters/vad.lidar_to_plan, 0.944 m lever arm); no heading from the model: heading_source
"derived_tangent".
"""

from __future__ import annotations

import ast
import contextlib
import copy
import importlib
import json
import sys
import tempfile
import types
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn

import plan as plan_mod
import registry
from adapters import law as L
from adapters import sparsedrive_ops as O
from adapters import vad as V
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("sparsedrive")
REPO = SPEC.repo
REPO_SHA = SPEC.repo_sha
CONFIG_FILE = Path("projects") / "configs" / "sparsedrive_small_stage2.py"
PLUGIN = Path("projects") / "mmdet3d_plugin"
CKPT_FILE = SPEC.weights[0].files[0]  # sparsedrive_stage2.pth
CKPT_BYTES = 1_033_678_905
CKPT_SHA256 = ""  # not published; the GPU run logs it
WEIGHTS_EXPECTED = 1324
INDEX_FILE = Path(__file__).resolve().parent.parent / "ckpt_shapes" / "sparsedrive.json"
CAMS = tuple(c.name for c in SPEC.cams)
IMG_W, IMG_H = 704, 256
NUM_POSES, DT = SPEC.plan.poses, SPEC.plan.dt
QUEUE = SPEC.history_frames  # 4
FRAME_DT = 0.5
MEAN, STD = (123.675, 116.28, 103.53), (58.395, 57.12, 57.375)
INPUT_KEYS = ("images", "T_global", "timestamp", "projection_mat", "command")
EGO_KEYS_READ = ("command", "can_bus_frames")
POSE_KEYS_READ = ("pos", "yaw", "pitch", "roll")  # the only fields of a snapshot read (no velocity / acceleration / yaw rate)
META_KEYS = {"projection_mat", "image_wh", "timestamp", "img_metas", "gt_ego_fut_cmd"}
LIDAR2EGO = V.LIDAR2EGO
# the k-means anchors the config np.loads (not shipped): (checkpoint name, placeholder shape before the constructor's reshape)
# (state-dict name, placeholder .npy shape = the official k-means file's; the instance bank flattens the map one to (100, 40))
ANCHORS = {"det": ("head.det_head.instance_bank.anchor", (900, 11)),
           "map": ("head.map_head.instance_bank.anchor", (100, 20, 2)),
           "motion": ("head.motion_plan_head.motion_anchor", (10, 6, 12, 2)),
           "plan": ("head.motion_plan_head.plan_anchor", (3, 6, 6, 2))}


# ---------------------------------------------------------------- repo, weights
def ensure_repo(dest: Path) -> Path:
    if not (dest / CONFIG_FILE).exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            run(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", REPO, str(dest)])
    if V._git_sha(dest) != REPO_SHA:
        run(["git", "fetch", "--depth", "1", "origin", REPO_SHA], cwd=dest)
        run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", REPO_SHA], cwd=dest)
    if V._git_sha(dest) != REPO_SHA:
        raise SystemExit(f"SparseDrive HEAD {V._git_sha(dest)} is not {REPO_SHA}")
    return dest


def ensure_einops(cache: Path) -> str:
    """einops (SparseDrive's attention.py): installed --no-deps into cache/sparsedrivedeps only when missing; torch untouched."""
    torch_before = torch.__version__
    try:
        import einops  # noqa: F401
    except ImportError:
        target = cache / "sparsedrivedeps"
        if not (target / "einops").is_dir():
            target.mkdir(parents=True, exist_ok=True)
            run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--target", str(target), "einops==0.8.2"])
        sys.path.insert(0, str(target))
    import einops

    if torch.__version__ != torch_before:
        raise RuntimeError(f"torch changed {torch_before} -> {torch.__version__}; refusing")
    return einops.__version__


def ensure_weights(folder: Path) -> Path:
    path = folder / CKPT_FILE
    if not path.is_file():
        raise FileNotFoundError(f"SparseDrive weight missing: {path}. Run ROVER=sparsedrive bash "
                                "gpu_jobs/mars-three/download_weights.sh first. No command invented.")
    size = path.stat().st_size
    if size != CKPT_BYTES:
        raise RuntimeError(f"SparseDrive weight {path} is {size} bytes, expected exactly {CKPT_BYTES} (a partial "
                           "download?). Delete it and run the download again.")
    return path


def committed_index() -> dict:
    data = json.loads(INDEX_FILE.read_text())
    if data["bytes"] != CKPT_BYTES:
        raise RuntimeError(f"{INDEX_FILE} describes a {data['bytes']}-byte file, not {CKPT_BYTES}")
    return {k: tuple(v) for k, v in data["shapes"].items()}


def check_strict(own: dict, ckpt: dict, what: str = "SparseDrive checkpoint") -> None:
    L.check_strict(own, ckpt, what, expected=WEIGHTS_EXPECTED)


# ---------------------------------------------------------------- import shim
_IMPORTED: dict = {}
_SHADOWED = ("ATTENTION", "PLUGIN_LAYERS", "POSITIONAL_ENCODING", "FEEDFORWARD_NETWORK", "NORM_LAYERS")


def _real_module(name: str, **attrs) -> types.ModuleType:
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    return mod


def _shadow(base, label: str):
    from mmcv.utils import Registry

    class Shadow(Registry):
        def _register_module(self, module_class, module_name=None, force=False):
            super()._register_module(module_class, module_name, force=True)

        def get(self, key):
            own = super().get(key)
            return own if own is not None or base is None else base.get(key)

    return Shadow(label + " (sparsedrive)")


class Scale(nn.Module):
    """mmcv.cnn.Scale (mmcv 1.x): a learnable scale (here a vector, Scale([1.0] * n)); the merged mmcv has none."""

    def __init__(self, scale=1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(scale, dtype=torch.float))

    def forward(self, x):
        return x * self.scale


class InferenceSampler:
    """What Sparse4DHead.forward reads from its sampler at test time: dn_metas (None: no denoising queries; the real
    SparseBox3DTarget / SparsePoint3DTarget start with None and only fill it in training)."""

    dn_metas = None
    num_temp_dn_groups = 0


def _install_aliases() -> dict:
    mb = importlib.import_module("mmcv.models.builder")
    br = importlib.import_module("mmcv.models.bricks")
    breg = importlib.import_module("mmcv.models.bricks.registry")
    btr = importlib.import_module("mmcv.models.bricks.transformer")
    drop = importlib.import_module("mmcv.models.bricks.drop")
    bm = importlib.import_module("mmcv.models.backbones.base_module")
    wi = importlib.import_module("mmcv.models.utils.weight_init")
    fp16 = importlib.import_module("mmcv.utils.fp16_utils")
    du = importlib.import_module("mmcv.core.utils.dist_utils")
    mmcv = sys.modules["mmcv"]
    import mmcv.utils as mu
    from mmcv.utils import build_from_cfg

    mmcv.ConfigDict, mmcv.deprecated_api_warning = mu.ConfigDict, mu.deprecated_api_warning
    shadows = {n: _shadow(getattr(breg, n), n) for n in _SHADOWED}
    reg = _real_module("mmcv.cnn.bricks.registry", **{**{k: v for k, v in vars(breg).items() if not k.startswith("__")},
                                                      **shadows})
    transformer = _real_module("mmcv.cnn.bricks.transformer",
                               **{k: v for k, v in vars(btr).items() if not k.startswith("__")})
    cnn = _real_module("mmcv.cnn", Linear=nn.Linear, Scale=Scale, bias_init_with_prob=wi.bias_init_with_prob,
                       xavier_init=wi.xavier_init, constant_init=wi.constant_init,
                       build_activation_layer=br.build_activation_layer, build_norm_layer=br.build_norm_layer)
    cnn.bricks = _real_module("mmcv.cnn.bricks", registry=reg, transformer=transformer,
                              drop=_real_module("mmcv.cnn.bricks.drop", build_dropout=drop.build_dropout))
    mmcv.cnn = cnn
    runner = sys.modules["mmcv.runner"]
    runner.BaseModule, runner.ModuleList, runner.Sequential = bm.BaseModule, bm.ModuleList, nn.Sequential
    runner.force_fp32, runner.auto_fp16 = fp16.force_fp32, fp16.auto_fp16
    runner.base_module = _real_module("mmcv.runner.base_module", BaseModule=bm.BaseModule, ModuleList=bm.ModuleList,
                                      Sequential=bm.Sequential if hasattr(bm, "Sequential") else nn.Sequential)
    heads, detectors = _shadow(None, "HEADS"), _shadow(None, "DETECTORS")
    coders, samplers, losses = _shadow(None, "BBOX_CODERS"), _shadow(None, "BBOX_SAMPLERS"), _shadow(None, "LOSSES")

    def build_loss(cfg):
        if cfg is None:
            return None
        raise RuntimeError(f"inference-only SparseDrive: a loss config reached build_loss ({cfg.get('type')})")

    class BaseDetector(bm.BaseModule):
        """mmdet BaseDetector, the part SparseDrive uses at test time (an nn.Module with init_cfg)."""

    _real_module("mmdet")
    _real_module("mmdet.models", HEADS=heads, LOSSES=losses, DETECTORS=detectors, BaseDetector=BaseDetector,
                 build_backbone=mb.build_backbone, build_neck=mb.build_neck,
                 build_head=lambda cfg: build_from_cfg(cfg, heads), build_loss=build_loss)
    _real_module("mmdet.models.builder", LOSSES=losses)
    _real_module("mmdet.core", reduce_mean=du.reduce_mean)
    _real_module("mmdet.core.bbox")
    _real_module("mmdet.core.bbox.builder", BBOX_CODERS=coders, BBOX_SAMPLERS=samplers)
    for name, mod in O.flash_modules().items():
        sys.modules[name] = mod
    return {"shadows": shadows, "heads": heads, "detectors": detectors, "coders": coders, "build_from_cfg": build_from_cfg,
            "aliases": ["mmcv.cnn(.bricks.*)", "mmcv.runner(.base_module)", "mmdet.models", "mmdet.core(.bbox.builder)",
                        "flash_attn -> sparsedrive_ops stand-in", "ops.deformable_aggregation -> sparsedrive_ops",
                        "shadow registries"]}


def _package(name: str, path: Path) -> None:
    mod = types.ModuleType(name)
    mod.__path__ = [str(path)]
    sys.modules[name] = mod


MODEL_MODULES = ("models.attention", "models.blocks", "models.instance_bank", "models.grid_mask", "models.sparsedrive_head",
                 "models.sparsedrive", "models.detection3d.detection3d_blocks", "models.detection3d.decoder",
                 "models.detection3d.detection3d_head", "models.map.map_blocks", "models.map.decoder",
                 "models.motion.motion_blocks", "models.motion.instance_queue", "models.motion.motion_planning_head",
                 "models.motion.decoder")


def import_official(repo: Path, lib: Path) -> dict:
    """SparseDrive's model modules from the pinned checkout, unmodified (once per process)."""
    key = (str(Path(repo).resolve()), str(Path(lib).resolve()))
    if _IMPORTED.get("key") == key:
        return _IMPORTED
    repo = Path(repo).resolve()
    imp = V.import_official(lib)
    shim = _install_aliases()
    for name in [m for m in sys.modules if m == "projects" or m.startswith("projects.")]:
        del sys.modules[name]
    plugin = repo / PLUGIN
    _package("projects", repo / "projects")
    _package("projects.mmdet3d_plugin", plugin)
    for sub in ("core", "datasets", "models", "models.detection3d", "models.map", "models.motion"):
        _package(f"projects.mmdet3d_plugin.{sub}", plugin.joinpath(*sub.split(".")))
    daf = _real_module("projects.mmdet3d_plugin.ops.deformable_aggregation",
                       DeformableAggregationFunction=types.SimpleNamespace(apply=O.apply))
    mods = {}
    with warnings.catch_warnings(), contextlib.redirect_stdout(sys.stderr):
        warnings.simplefilter("ignore")
        ops = importlib.import_module("projects.mmdet3d_plugin.ops")  # the official ops/__init__.py, our op behind it
        for m in MODEL_MODULES:
            mods[m] = importlib.import_module(f"projects.mmdet3d_plugin.{m}")
    for m in (ops, *mods.values()):
        if not str(m.__file__).startswith(str(repo)):
            raise RuntimeError(f"{m.__name__} imported from {m.__file__}, not {repo}")
    if ops.deformable_aggregation_function.__module__ != "projects.mmdet3d_plugin.ops" or daf.__name__ not in sys.modules:
        raise RuntimeError("SparseDrive ops not wired to the pure-torch DeformableAggregation")
    blocks = mods["models.blocks"]
    if getattr(blocks, "DAF", None) is None or not getattr(mods["models.sparsedrive"], "DAF_VALID", False):
        raise RuntimeError("SparseDrive blocks did not pick up the deformable aggregation function")
    att = mods["models.attention"]
    att.FlashAttention.forward = O.plain_flash_forward  # parameter-free: no checkpoint key changes
    _IMPORTED.clear()
    _IMPORTED.update({"key": key, "mods": mods, "ops": ops, "shim": shim, "lib": imp, "aliases": shim["aliases"],
                      "stubbed_modules": imp["stubbed_modules"]})
    return _IMPORTED


def model_config(repo: Path) -> dict:
    ns: dict = {}
    exec(compile((Path(repo) / CONFIG_FILE).read_text(), str(CONFIG_FILE), "exec"), ns)
    return copy.deepcopy(ns["model"])


def inference_config(cfg: dict, anchor_dir: Path) -> dict:
    """The official model dict with every training-only part removed (losses, samplers: None) and the k-means anchor paths
    pointed at NaN placeholders (overwritten by the checkpoint, asserted in load_model)."""
    cfg = copy.deepcopy(cfg)
    cfg["img_backbone"]["pretrained"] = None
    cfg.pop("pretrained", None)
    h = cfg["head"]
    for name in ("det_head", "map_head"):
        for k in ("loss_cls", "loss_reg", "sampler"):
            h[name][k] = None
    for k in ("motion_sampler", "planning_sampler", "motion_loss_cls", "motion_loss_reg", "plan_loss_cls",
              "plan_loss_reg", "plan_loss_status"):
        h["motion_plan_head"][k] = None
    paths = {}
    for tag, (_, shape) in ANCHORS.items():
        p = Path(anchor_dir) / f"placeholder_{tag}.npy"
        np.save(p, np.full(shape, np.nan, dtype=np.float32))
        paths[tag] = str(p)
    h["det_head"]["instance_bank"]["anchor"] = paths["det"]
    h["map_head"]["instance_bank"]["anchor"] = paths["map"]
    h["motion_plan_head"]["motion_anchor"] = paths["motion"]
    h["motion_plan_head"]["plan_anchor"] = paths["plan"]
    return cfg


class SparseDriveNet(nn.Module):
    """The official SparseDrive detector (img_backbone, img_neck, depth_branch, head: the checkpoint's names) built in
    inference-only mode. forward() takes the clip's images, poses, timestamps, projection and the command: nothing else."""

    def __init__(self, repo: Path, imp: dict) -> None:
        super().__init__()
        cfg = model_config(repo)
        self.cfg = cfg
        with tempfile.TemporaryDirectory() as d:
            icfg = inference_config(cfg, Path(d))
            det = imp["mods"]["models.sparsedrive"].SparseDrive
            args = {k: v for k, v in icfg.items() if k != "type"}
            self.net = det(**args)
        head = self.net.head
        head.det_head.sampler = InferenceSampler()
        head.map_head.sampler = InferenceSampler()

    def state_dict(self, *a, **k):  # the checkpoint's names: no "net." prefix
        return self.net.state_dict(*a, **k)

    def load_state_dict(self, state, strict=True):
        return self.net.load_state_dict(state, strict=strict)

    def reset(self) -> None:
        h = self.net.head
        h.det_head.instance_bank.reset()
        h.map_head.instance_bank.reset()
        h.motion_plan_head.instance_queue.reset()
        h.det_head.sampler.dn_metas = None
        h.map_head.sampler.dn_metas = None

    def frame(self, img: torch.Tensor, metas: dict):
        feature_maps = self.net.extract_feat(img)
        det, mp, motion, planning = self.net.head(feature_maps, metas)
        return det, mp, motion, planning

    def forward(self, images: list[torch.Tensor], metas: list[dict]) -> tuple[torch.Tensor, dict]:
        """One clip, oldest first; banks reset first. Returns final_planning (1, 6, 2) of the last frame + its decode."""
        self.reset()
        out = None
        for img, m in zip(images, metas):
            det, mp, motion, planning = self.frame(img, m)
            out = (det, motion, planning, m)
        det, motion, planning, m = out
        dec = self.net.head.motion_plan_head.planning_decoder.decode(det, motion, planning, m)
        return dec[0]["final_planning"][None], dec[0]


def build_model(repo: Path, lib: Path) -> tuple[SparseDriveNet, dict]:
    imp = import_official(repo, lib)
    with warnings.catch_warnings(), contextlib.redirect_stdout(sys.stderr):
        warnings.simplefilter("ignore")
        model = SparseDriveNet(repo, imp)
    return model, imp


ANCHOR_STATE_SHAPES = {"det": (900, 11), "map": (100, 40), "motion": (10, 6, 12, 2), "plan": (3, 6, 6, 2)}


def placeholder_names() -> list[str]:
    return [name for name, _ in ANCHORS.values()]


def check_placeholders_overwritten(model: SparseDriveNet, state: dict) -> dict:
    """Every k-means placeholder must have been NaN (ours) and now equal the checkpoint tensor, finite."""
    own = model.state_dict()
    report = {}
    for name in placeholder_names():
        if name not in state:
            raise RuntimeError(f"placeholder {name} is not in the checkpoint: it would stay NaN")
        t = own[name]
        if not torch.isfinite(t).all() or not torch.equal(t.cpu(), state[name].float().cpu()):
            raise RuntimeError(f"placeholder {name} was not overwritten by the checkpoint")
        report[name] = list(t.shape)
    return report


def load_model(repo: Path, lib: Path, ckpt_path: Path, log=print) -> tuple[SparseDriveNet, dict]:
    size = Path(ckpt_path).stat().st_size
    if size != CKPT_BYTES:
        raise RuntimeError(f"{ckpt_path} is {size} bytes, expected exactly {CKPT_BYTES}")
    sha = L.sha256_file(ckpt_path)
    log(f"sparsedrive checkpoint {CKPT_FILE}: {size} bytes, sha256 {sha} (no published digest: record this value)")
    if CKPT_SHA256 and sha != CKPT_SHA256:
        raise RuntimeError(f"{ckpt_path} sha256 {sha} != {CKPT_SHA256}")
    model, imp = build_model(repo, lib)
    before = {n: bool(torch.isnan(model.state_dict()[n]).all()) for n in placeholder_names()}
    if not all(before.values()):
        raise RuntimeError(f"anchor placeholders are not NaN before the load: {before}")
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = blob["state_dict"]
    blob.pop("optimizer", None)
    check_strict(L.shapes_of(model.state_dict()), L.shapes_of(state), "SparseDrive checkpoint vs the official model")
    check_strict(committed_index(), L.shapes_of(state), "SparseDrive checkpoint vs the Range-read index (ckpt_shapes/sparsedrive.json)")
    model.load_state_dict(state, strict=True)
    anchors = check_placeholders_overwritten(model, state)
    model.float().eval()
    meta = blob.get("meta", {}) or {}
    info = {"weights_matched": f"{len(state)}/{len(model.state_dict())}", "checkpoint_bytes": size, "checkpoint_sha256": sha,
            "params": int(sum(p.numel() for p in model.parameters())), "config": str(CONFIG_FILE),
            "anchors_from_checkpoint": anchors, "ckpt_mmdet": meta.get("mmdet_version"),
            "stubbed_modules": imp["stubbed_modules"], "aliases": imp["aliases"],
            "attention": "flash_attn stand-in: plain fp32 softmax attention (official run: fp16 flash)",
            "deformable_aggregation": "pure torch (adapters/sparsedrive_ops.py)",
            "temporal": f"replay: banks reset, {QUEUE}-keyframe clip per call ({FRAME_DT} s apart)"}
    return model, info


# ---------------------------------------------------------------- inputs
def lidar2img_all() -> list[np.ndarray]:
    """projection_mat: K' (rendered = nuScenes K x 0.44, cy - 140) @ inv(cam2ego) @ lidar2ego, VAD's camera order."""
    out = []
    for c in SPEC.cams:
        fx, fy, cx, cy = c.intrinsics
        k = np.eye(4)
        k[0, 0], k[1, 1], k[0, 2], k[1, 2] = fx, fy, cx, cy
        out.append(k @ np.linalg.inv(V.cam2ego(c)) @ LIDAR2EGO)
    return out


def image_tensor(frame: dict) -> torch.Tensor:
    """6 rendered RGB uint8 704x256 images -> (1, 6, 3, 256, 704), mean / std normalised (to_rgb: already RGB)."""
    out = torch.zeros(len(CAMS), 3, IMG_H, IMG_W, dtype=torch.float32)
    mean = torch.tensor(MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(STD, dtype=torch.float32).view(3, 1, 1)
    for i, name in enumerate(CAMS):
        img = frame[name]
        if img.shape != (IMG_H, IMG_W, 3) or img.dtype != np.uint8:
            raise ValueError(f"SparseDrive {name} is {img.shape} {img.dtype}, expected ({IMG_H}, {IMG_W}, 3) uint8")
        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float()
        out[i] = (t - mean) / std
    return out[None]


def lidar2global(snap) -> np.ndarray:
    """T_global = ego2global @ lidar2ego from the rover's own pose (EgoTrack.can_frame: pos, yaw, pitch, roll ONLY)."""
    pos, yaw, pitch, roll = (snap[k] for k in POSE_KEYS_READ)
    e2g = np.eye(4)
    e2g[:3, :3] = V.rot_matrix(V.quaternion_wxyz(yaw, pitch, roll))
    e2g[:3, 3] = np.asarray(pos, dtype=np.float64)
    return e2g @ LIDAR2EGO


def command_onehot(idx: int) -> torch.Tensor:
    """gt_ego_fut_cmd (1, 3): (Right, Left, Straight) one-hot, the nuScenes converter's order (= VAD's)."""
    t = torch.zeros(1, 3)
    t[0, idx] = 1.0
    return t


def metas_for(T_global: np.ndarray, timestamp: float, projection: np.ndarray, cmd: int, device="cpu") -> dict:
    """The collated test-time data dict the head receives (bs 1): everything SparseDrive's Collect gives it except
    `img` (passed separately) and `ego_status` (a training target, never read at test, so never built)."""
    t = torch.tensor([timestamp], dtype=torch.float64, device=device)
    return {"projection_mat": torch.tensor(np.asarray(projection), dtype=torch.float32, device=device)[None],
            "image_wh": torch.tensor([[IMG_W, IMG_H]] * len(CAMS), dtype=torch.float32, device=device)[None],
            "timestamp": t,
            "img_metas": [{"T_global": np.asarray(T_global, dtype=np.float64),
                           "T_global_inv": np.linalg.inv(np.asarray(T_global, dtype=np.float64)), "timestamp": timestamp}],
            "gt_ego_fut_cmd": command_onehot(cmd).to(device)}


def forward(model: SparseDriveNet, images: list[torch.Tensor], T_globals: list[np.ndarray], timestamps: list[float],
            projection: np.ndarray, cmd: int) -> tuple[torch.Tensor, dict]:
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    metas = [metas_for(T, ts, projection, cmd, device) for T, ts in zip(T_globals, timestamps)]
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan, dec = model([im.to(device) for im in images], metas)
    plan = plan.detach().float().cpu()
    if plan.shape != (1, NUM_POSES, 2) or not torch.isfinite(plan).all():
        raise RuntimeError(f"SparseDrive final_planning {tuple(plan.shape)} or non-finite")
    modes = dec["planning"]  # (3, 6, 6, 2) cumulative
    scores = dec["planning_score"]  # (3, 6)
    extra = {"vad_command": V.VAD_NAMES[cmd],
             "mode_scores": [round(float(s), 4) for s in scores[cmd]],
             "branch_best_end_lidar_xy": {V.VAD_NAMES[i]: [round(float(v), 3) for v in modes[i, int(scores[i].argmax()), -1]]
                                          for i in range(3)},
             "ego_velocity_estimate": round(float(model.net.head.motion_plan_head.instance_queue.prev_ego_status[0, 0, 6]), 4),
             "temporal": "replay"}
    if cuda:
        extra["cuda_max_mem_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
    return plan, extra


class SparseDriveAdapter(Adapter):
    def prepare_preprocess(self) -> None:
        """preprocess() is pure numpy / torch (rig, poses, normalisation); nothing to fetch."""

    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "SparseDrive")
        ensure_einops(self.cache)
        self.lib = V.ensure_lib(self.cache / "bench2drivezoo-vad")
        self.ckpt = ensure_weights(self.cache / "weights" / SPEC.weights[0].subdir)

    def load(self) -> None:
        self.model, info = load_model(self.repo, self.lib, self.ckpt)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, "checkpoint": CKPT_FILE, "repo_sha": REPO_SHA, "lib_repo": V.LIB_REPO, "lib_sha": V.LIB_SHA,
                     "device": f"{self.device} fp32", "queue": QUEUE,
                     "inputs": "6 cameras + camera calibration + the rover's own pose (T_global) and timestamps + 3-way "
                               "command (no ego status / velocity input, no target point, no centreline value)",
                     "plan": "final_planning (command's modes, collision rescored by the model's own detections)",
                     "command_map": "navsim right->Right, left->Left, straight/unknown->Straight"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        if len(frames) != QUEUE or len(ego["can_bus_frames"]) < QUEUE:
            raise ValueError(f"SparseDrive needs {QUEUE} frames and pose snapshots, got {len(frames)} / "
                             f"{len(ego['can_bus_frames'])}")
        snaps = ego["can_bus_frames"][-QUEUE:]
        return {"images": [image_tensor(fr) for fr in frames],
                "T_global": torch.tensor(np.stack([lidar2global(f) for f in snaps])),
                "timestamp": torch.tensor([FRAME_DT * k for k in range(QUEUE)], dtype=torch.float64),
                "projection_mat": torch.tensor(np.stack(lidar2img_all())),
                "command": torch.tensor([V.vad_command(ego["command"])])}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        if set(inputs) != set(INPUT_KEYS):
            raise RuntimeError(f"SparseDrive inputs {sorted(inputs)}, expected {sorted(INPUT_KEYS)}")
        return forward(self.model, inputs["images"], [m.numpy() for m in inputs["T_global"]],
                       [float(t) for t in inputs["timestamp"]], inputs["projection_mat"].numpy(),
                       int(inputs["command"][0]))

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=V.lidar_to_plan(raw), dt=DT, frame="navsim_ego", heading_source="derived_tangent")

    def single(self) -> dict:
        """MODE=single: one forward on four identical gradient frames, Straight, at rest."""
        self.open()
        grad = np.linspace(50, 200, IMG_W, dtype=np.float64)[None, :, None].repeat(IMG_H, 0).repeat(3, 2)
        frame = {n: grad.astype(np.uint8) for n in CAMS}
        snap = {"pos": [0.0, 0.0, 0.0], "yaw": 0.0, "pitch": 0.0, "roll": 0.0}
        raw, extra = forward(self.model, [image_tensor(frame)] * QUEUE, [lidar2global(snap)] * QUEUE,
                             [FRAME_DT * k for k in range(QUEUE)], np.stack(lidar2img_all()), V.VAD_STRAIGHT)
        trajectory = V.lidar_to_plan(raw)
        return {"state": "loaded", **self.info, "input": "gradient 704x256 images x 6 cameras x 4 frames, Straight, at rest",
                "poses": int(trajectory.shape[1]), "first_pose": [round(float(x), 4) for x in trajectory[0, 0]],
                "last_pose": [round(float(x), 4) for x in trajectory[0, -1]], **extra,
                "command": legacy_single_command(trajectory)}
