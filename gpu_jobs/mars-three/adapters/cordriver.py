"""CorDriver (Drive in Corridors: Enhancing the Safety of End-to-End Autonomous Driving via Corridor Learning and
Planning; Zhang et al., arXiv:2504.07507), official nuScenes ResNet-50 Stage-2 model.

Official code: Fudan-MAGIC-Lab/Drive-in-Corridors @5a0ef06cb84156f6fa8510f5bf584403bf91c3dc.
Official weights: Google Drive 1rVqycviJQOsJP3FYJLqNwsIEZ34lex5B (CorDriver_stage2.pth).

Runtime library:
  Built directly on hustvl/VAD (projects/configs/VAD/Corridor_stage_2.py). Reuses Bench2DriveZoo's pure-Python
  merged mmcv/mmdet/mmdet3d runtime (same as adapters/vad.py, no compiled CUDA ops) plus CorDriver's own
  projects/mmdet3d_plugin/VAD/ and projects/DifferentiableLQR/ (pure-PyTorch qpth QPControl + CorridorClipper).
  All multi-scale deformable attention calls use pure-PyTorch multi_scale_deformable_attn_pytorch (FP32).

Official test path (Corridor_stage_2.py + VAD.forward_test, video_test_mode=True) -> this adapter:
  images        6 nuScenes cameras (CAM_FRONT, FRONT_RIGHT, FRONT_LEFT, BACK, BACK_LEFT, BACK_RIGHT) at 1280x720
                (0.8 scale), normalized to RGB and padded to 1280x736.
  can_bus       18-value nuScenes CAN bus per keyframe (4 keyframes at 0.5 s intervals).
  ego_lcf_feat  9-value ego kinematic feature [vx, vy, ax, ay, yaw_rate, length, width, speed, steer=0.0] in the
                LiDAR frame (no steering invented; 0.0 when unmeasured).
  command       3-way driving command (Right, Left, Straight) mapped from NAVSIM 4-way one-hot.
  output        bbox_result['ego_fut_mpc'] (differentiable corridor QP trajectory; automatic fallback to
                bbox_result['ego_fut_preds'] if QP fails), 6 offsets at 0.5 s (3.0 s horizon), cumsummed and
                converted from nuScenes LiDAR frame to NAVSIM ego frame via adapters.vad.lidar_to_plan.
"""

from __future__ import annotations

import gc
import importlib
import os
import subprocess
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import torch

import pinned_fetch as provenance
import plan as plan_mod
import registry
from adapters import vad as vad_mod
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("cordriver")
CKPT_FILE = "CorDriver_stage2.pth"
NUM_POSES = 6
EGO_LENGTH = 4.084
EGO_WIDTH = 1.85

CORDRIVER_DEPS = (
    "shapely==2.0.7",
    "scipy==1.15.2",
)
DEPS_MARKER = ".deps_v1_shapely"


def ensure_deps(deps_dir: Path) -> Path:
    marker = deps_dir / DEPS_MARKER
    if not marker.is_file():
        deps_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, "-m", "pip", "install", "--no-deps", "--quiet",
            "--target", str(deps_dir), *CORDRIVER_DEPS,
        ]
        subprocess.run(cmd, check=True)
        marker.write_text("ok\n")
    s = str(deps_dir)
    if s not in sys.path:
        sys.path.insert(0, s)
    return deps_dir


def _install_numba_fallback() -> None:
    """Provide a pure-Python no-op @numba.jit decorator if numba is not installed."""
    if "numba" in sys.modules:
        return
    try:
        import numba  # noqa: F401
        return
    except ImportError:
        pass
    mod = types.ModuleType("numba")

    def jit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]

        def deco(fn):
            return fn

        return deco

    mod.jit = jit  # type: ignore[attr-defined]
    mod.njit = jit  # type: ignore[attr-defined]
    sys.modules["numba"] = mod


def build_ego_lcf_feat(ego: dict) -> torch.Tensor:
    """Build CorDriver's 9-value ego_lcf_feat tensor [1, 1, 1, 9] in the nuScenes LiDAR frame.

    nuScenes LiDAR frame: +x right, +y forward. NAVSIM ego frame: +x forward, +y left.
    So (vx_lidar, vy_lidar) = (-vy_ego, vx_ego), (ax_lidar, ay_lidar) = (-ay_ego, ax_ego).
    """
    vx_e, vy_e = ego.get("velocity", (0.0, 0.0))[:2]
    ax_e, ay_e = ego.get("acceleration", (0.0, 0.0))[:2]
    can_frames = ego.get("can_bus_frames") or []
    yaw_rate = float(can_frames[-1]["yaw_rate"] if can_frames else ego.get("yaw_rate", 0.0))
    speed = float(np.hypot(float(vx_e), float(vy_e)))
    feat = np.array([
        -float(vy_e),
        float(vx_e),
        -float(ay_e),
        float(ax_e),
        yaw_rate,
        EGO_LENGTH,
        EGO_WIDTH,
        speed,
        0.0,  # unmeasured steering angle (never invented)
    ], dtype=np.float32)
    return torch.from_numpy(feat).view(1, 1, 1, 9)


def _can_bus_list(ego: dict, n: int) -> list[np.ndarray]:
    gravity = float(ego.get("gravity", 9.81))
    can_frames = list(ego.get("can_bus_frames") or [])
    if len(can_frames) >= n:
        return [vad_mod.can_bus_vector(f, gravity) for f in can_frames[-n:]]
    vx, vy = ego.get("velocity", (0.0, 0.0))[:2]
    ax, ay = ego.get("acceleration", (0.0, 0.0))[:2]
    yaw_rate = float(ego.get("yaw_rate", 0.0))
    fallback = {
        "pos": [0.0, 0.0, 0.0],
        "yaw": 0.0,
        "pitch": 0.0,
        "roll": 0.0,
        "vel": [float(vx), float(vy)],
        "acc": [float(ax), float(ay)],
        "yaw_rate": yaw_rate,
    }
    padded = [fallback] * (n - len(can_frames)) + can_frames
    return [vad_mod.can_bus_vector(f, gravity) for f in padded]


def build_inputs(frames: list[dict], ego: dict) -> dict:
    if not frames:
        raise ValueError("cordriver: expected at least one camera frame")
    images = [vad_mod.image_tensor(f) for f in frames]
    can_buses = _can_bus_list(ego, len(frames))
    cmd = vad_mod.vad_command(list(ego.get("command", [0.0, 1.0, 0.0, 0.0])))
    ego_lcf_feat = build_ego_lcf_feat(ego)
    return {
        "images": images,
        "can_buses": can_buses,
        "cmd": cmd,
        "ego_lcf_feat": ego_lcf_feat,
    }


def _real(name: str, **attrs) -> types.ModuleType:
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    return mod


def _package(name: str, path: Path) -> None:
    mod = types.ModuleType(name)
    mod.__path__ = [str(path)]
    sys.modules[name] = mod


def _public(mod) -> dict:
    return {k: v for k, v in vars(mod).items() if not k.startswith("__")}


def install_mmlab_aliases(repo_dir: Path) -> None:
    """CorDriver's plugin imports the classic mmcv 1.x / mmdet 2.x / mmdet3d 0.17 names. Point them at the
    Bench2DriveZoo merged pure-Python mmcv (same aliasing as adapters/uncad.py), and expose the plugin packages
    without running projects/mmdet3d_plugin/__init__.py (which imports training / dataset-only modules)."""
    nn = torch.nn
    mb = importlib.import_module("mmcv.models.builder")
    br = importlib.import_module("mmcv.models.bricks")
    breg = importlib.import_module("mmcv.models.bricks.registry")
    btr = importlib.import_module("mmcv.models.bricks.transformer")
    bm = importlib.import_module("mmcv.models.backbones.base_module")
    wi = importlib.import_module("mmcv.models.utils.weight_init")
    pe = importlib.import_module("mmcv.models.utils.positional_encoding")
    dh = importlib.import_module("mmcv.models.dense_heads.detr_head")
    fp16 = importlib.import_module("mmcv.utils.fp16_utils")
    mt = importlib.import_module("mmcv.models.utils.transformer")
    mmcv = sys.modules["mmcv"]
    import mmcv.utils as mu

    mmcv.ConfigDict, mmcv.deprecated_api_warning = mu.ConfigDict, mu.deprecated_api_warning
    if not hasattr(mmcv, "jit"):
        mmcv.jit = lambda *a, **k: (lambda f: f)
    reg = _real("mmcv.cnn.bricks.registry", **_public(breg))
    transformer = _real("mmcv.cnn.bricks.transformer", **_public(btr))
    cnn = _real("mmcv.cnn", Linear=nn.Linear, bias_init_with_prob=wi.bias_init_with_prob, xavier_init=wi.xavier_init,
                constant_init=wi.constant_init, build_activation_layer=br.build_activation_layer,
                build_conv_layer=br.build_conv_layer, build_norm_layer=br.build_norm_layer)
    cnn.bricks = _real("mmcv.cnn.bricks", DropPath=br.DropPath, registry=reg, transformer=transformer)
    mmcv.cnn = cnn
    runner = sys.modules["mmcv.runner"]
    runner.BaseModule, runner.ModuleList, runner.Sequential = bm.BaseModule, bm.ModuleList, nn.Sequential
    runner.force_fp32, runner.auto_fp16 = fp16.force_fp32, fp16.auto_fp16
    runner.base_module = _real("mmcv.runner.base_module", BaseModule=bm.BaseModule, ModuleList=bm.ModuleList,
                               Sequential=nn.Sequential)
    cb = importlib.import_module("mmcv.core.bbox.builder")
    core_utils = importlib.import_module("mmcv.core.utils")
    _real("mmdet")
    _real("mmdet.models", HEADS=mb.HEADS, DETECTORS=mb.MODELS, build_loss=mb.build_loss,
          weighted_loss=importlib.import_module("mmcv.models.losses.utils").weighted_loss)
    sys.modules["mmdet.models"].dense_heads = _real("mmdet.models.dense_heads", DETRHead=dh.DETRHead)
    _real("mmdet.models.builder", **_public(mb))
    _real("mmdet.models.utils", LearnedPositionalEncoding=pe.LearnedPositionalEncoding)
    _real("mmdet.models.utils.builder", TRANSFORMER=mb.MODELS)
    _real("mmdet.models.utils.transformer", inverse_sigmoid=mt.inverse_sigmoid)
    _real("mmdet.core", build_assigner=cb.build_assigner, build_sampler=cb.build_sampler,
          multi_apply=core_utils.multi_apply, reduce_mean=lambda x: x)
    _real("mmdet.core.bbox", BaseBBoxCoder=importlib.import_module("mmcv.core.bbox.coder.base_bbox_coder").BaseBBoxCoder)
    _real("mmdet.core.bbox.builder", **_public(cb))
    _real("mmdet.core.bbox.transforms", **_public(importlib.import_module("mmcv.core.bbox.transforms")))
    sys.modules["mmdet.core.bbox.match_costs"] = importlib.import_module("mmcv.core.bbox.match_costs")
    sys.modules["mmdet.core.bbox.match_costs.builder"] = importlib.import_module("mmcv.core.bbox.match_costs.builder")
    _real("mmdet3d")
    _real("mmdet3d.core", bbox3d2result=importlib.import_module("mmcv.core.bbox.transforms").bbox3d2result)
    _real("mmdet3d.core.bbox")
    _real("mmdet3d.core.bbox.coders", build_bbox_coder=cb.build_bbox_coder)
    _real("mmdet3d.models")
    _real("mmdet3d.models.builder", build_loss=mb.build_loss)
    _real("mmdet3d.models.detectors")
    sys.modules["mmdet3d.models.detectors.mvx_two_stage"] = importlib.import_module("mmcv.models.detectors.mvx_two_stage")

    for name in [m for m in sys.modules if m == "projects" or m.startswith("projects.")]:
        del sys.modules[name]
    plugin = repo_dir / "projects" / "mmdet3d_plugin"
    _package("projects", repo_dir / "projects")
    _package("projects.mmdet3d_plugin", plugin)
    for sub in ("VAD", "VAD.modules", "VAD.utils", "VAD.planner", "models", "models.utils", "core", "core.bbox",
                "core.bbox.coders", "core.bbox.assigners", "core.bbox.match_costs"):
        _package(f"projects.mmdet3d_plugin.{sub}", plugin.joinpath(*sub.split(".")))
    _package("projects.DifferentiableLQR", repo_dir / "projects" / "DifferentiableLQR")
    _package("tools", repo_dir / "tools")
    _package("tools.data_converter", repo_dir / "tools" / "data_converter")


def load_models(cache: Path, ckpt_path: Path, deps_dir: Path, device: str = "cpu") -> tuple[dict, dict]:
    ensure_deps(deps_dir)
    _install_numba_fallback()

    repo_dir = provenance.ensure_repo(cache / "repos" / SPEC.name, SPEC.repo, SPEC.repo_sha)
    lib_dir = vad_mod.ensure_lib(cache / "repos" / "bench2drivezoo_mmcv")
    imp = vad_mod.import_official(lib_dir)

    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))

    from mmcv.core.bbox.structures.lidar_box3d import LiDARInstance3DBoxes
    from mmcv.models import build_model
    from mmcv.utils import Config

    # Register CorDriver's plugin modules (VAD, VADHead, QPControl, CorridorClipper)
    install_mmlab_aliases(repo_dir)
    mb = importlib.import_module("mmcv.models.builder")
    regs = [mb.MODELS, importlib.import_module("mmcv.core.bbox.match_costs.builder").MATCH_COST,
            importlib.import_module("mmcv.core.bbox.builder").BBOX_CODERS]
    saved = []
    for R in regs:  # the merged mmcv already registers its own VAD classes: let CorDriver's override them
        orig = R._register_module
        saved.append((R, orig))

        def force(module_class, module_name=None, force=False, _R=R, _orig=orig):
            return _orig.__func__(_R, module_class, module_name, True) if hasattr(_orig, "__func__") else _orig(
                module_class, module_name, True)

        R._register_module = force
    try:
        importlib.import_module("projects.mmdet3d_plugin.VAD.VAD")
        importlib.import_module("projects.mmdet3d_plugin.VAD.VAD_head")
        importlib.import_module("projects.mmdet3d_plugin.VAD.utils.corridor_loss")  # registers Corridor*Loss
        for _coder in ("map_nms_free_coder", "nms_free_coder", "fut_nms_free_coder"):  # CorDriver coders decode corridor_pts
            importlib.import_module(f"projects.mmdet3d_plugin.core.bbox.coders.{_coder}")
    finally:
        for R, orig in saved:
            R._register_module = orig

    cfg_path = repo_dir / "projects" / "configs" / "VAD" / "Corridor_stage_2.py"
    cfg = Config.fromfile(str(cfg_path))
    cfg.model.pretrained = None
    cfg.model.train_cfg = None

    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    raw = torch.load(str(ckpt_path), map_location="cpu")
    sd = raw.get("state_dict", raw)
    missing, unexpected = model.load_state_dict(sd, strict=False)

    model.to(device)
    model.eval()
    gc.collect()

    n_params = sum(p.numel() for p in model.parameters())
    info = {
        "model": "CorDriver (VAD-R50 + Differentiable Corridor QP)",
        "checkpoint": str(ckpt_path),
        "dtype": "torch.float32",
        "device": device,
        "params": n_params,
        "missing_keys": len(missing),
        "unexpected_keys": len(unexpected),
        "msda_patched": imp.get("msda_patched"),
    }
    skip_gt_metrics(model)
    return {"model": model, "box_type": LiDARInstance3DBoxes, "device": device}, info


def skip_gt_metrics(model) -> None:
    """CorDriver's official simple_test_pts always scores predictions against the dataset ground truth
    (gt_bboxes_3d / gt_labels_3d / map GT / gt_attr_labels / ego_fut_trajs) after the predictions are made, and only
    adds metric fields ('coll', 'inter'). The Mars rover has no ground truth, so run the same prediction code and
    return before that metric block. The plan (ego_fut_mpc / ego_fut_preds) is computed before it and unchanged."""
    import types as _types

    bbox3d2result = importlib.import_module("mmcv.core.bbox.transforms").bbox3d2result

    def simple_test_pts(self, x, img_metas, gt_bboxes_3d=None, gt_labels_3d=None, map_gt_bboxes_3d=None,
                        map_gt_labels_3d=None, gt_corridor=None, prev_bev=None, fut_valid_flag=None, rescale=False,
                        start=None, ego_his_trajs=None, ego_fut_trajs=None, ego_fut_cmd=None, ego_lcf_feat=None,
                        gt_attr_labels=None):
        outs = self.pts_bbox_head(x, img_metas, prev_bev=prev_bev, ego_his_trajs=ego_his_trajs,
                                  ego_lcf_feat=ego_lcf_feat, gt_corridor=gt_corridor, ego_fut_trajs=ego_fut_trajs,
                                  ego_fut_cmd=ego_fut_cmd)
        bbox_list = self.pts_bbox_head.get_bboxes(outs, img_metas, rescale=rescale)
        bbox_results = []
        for i, (bboxes, scores, labels, trajs, map_bboxes,
                map_scores, map_labels, map_pts, corr_pts, corr_clip) in enumerate(bbox_list):
            bbox_result = bbox3d2result(bboxes, scores, labels)
            bbox_result["trajs_3d"] = trajs.cpu()
            bbox_result.update(self.map_pred2result(map_bboxes, map_scores, map_labels, map_pts))
            bbox_result["ego_fut_preds"] = outs["ego_fut_preds"][i].cpu()
            bbox_result["ego_fut_mpc"] = outs["mpc_trajs"][i].cpu()
            bbox_result["ego_fut_cmd"] = ego_fut_cmd.cpu()
            bbox_result["ego_cor_preds"] = corr_pts.cpu()
            bbox_result["clipped_cor"] = corr_clip.cpu()
            bbox_results.append(bbox_result)
        return outs["bev_embed"], bbox_results, {}

    model.simple_test_pts = _types.MethodType(simple_test_pts, model)


def run_forward(bundle: dict, inputs: dict) -> tuple[torch.Tensor, dict]:
    model = bundle["model"]
    box_type = bundle["box_type"]
    device = bundle["device"]

    images = inputs["images"]
    can_buses = inputs["can_buses"]
    cmd = int(inputs["cmd"])
    ego_cmd = vad_mod.command_tensor(cmd).to(device)
    ego_lcf = inputs["ego_lcf_feat"].to(device)

    model.prev_frame_info = {"prev_bev": None, "scene_token": None, "prev_pos": 0, "prev_angle": 0}
    result = None
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for img, cb in zip(images, can_buses):
            metas = vad_mod.metas_for(cb, "mars-call", box_type)
            result = model.forward_test(
                img_metas=[[metas]],
                img=[img.to(device, copy=True)],
                ego_fut_cmd=[ego_cmd],
                ego_lcf_feat=[ego_lcf],
                gt_bboxes_3d=None, gt_labels_3d=None, map_gt_bboxes_3d=None, map_gt_labels_3d=None,
                ego_his_trajs=[None], ego_fut_trajs=[None],  # ego_his_encoder=None in Corridor_stage_2; fut trajs only feed GT metrics
                gt_corridor=[torch.zeros(1, NUM_POSES, 5)],  # unused dummy: head reads gt_corridor[0], never uses it
            )
    model.prev_frame_info = {"prev_bev": None, "scene_token": None, "prev_pos": 0, "prev_angle": 0}

    pts = result[0]["pts_bbox"]
    used_mpc = "ego_fut_mpc" in pts and pts["ego_fut_mpc"] is not None
    raw_preds = pts["ego_fut_mpc"] if used_mpc else pts["ego_fut_preds"]
    preds = raw_preds.detach().float().cpu()
    if preds.ndim == 2 and preds.shape == (NUM_POSES, 2):
        path = preds.cumsum(dim=-2).unsqueeze(0)
    else:
        if preds.shape != (3, NUM_POSES, 2) or not torch.isfinite(preds).all():
            preds = pts["ego_fut_preds"].detach().float().cpu()
            used_mpc = False
        path = preds[cmd].cumsum(dim=-2).unsqueeze(0)

    extra = {
        "vad_command": vad_mod.VAD_NAMES[cmd],
        "used_mpc": bool(used_mpc),
    }
    return path, extra


class CorDriverAdapter(Adapter):
    rover = "cordriver"

    def setup(self) -> None:
        """Pinned repo, deps and weight file (download_weights.sh fetches the same files; idempotent)."""
        provenance.ensure_repo(self.cache / "repos" / self.rover, SPEC.repo, SPEC.repo_sha)
        ensure_deps(Path(os.environ.get("CORDRIVER_DEPS", str(self.cache / "pydeps" / self.rover))))
        if not os.environ.get("CORDRIVER_CKPT"):
            provenance.ensure_weights(self.cache / "weights", SPEC.weights)

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt_path = Path(os.environ.get("CORDRIVER_CKPT", str(self.cache / "weights" / "cordriver" / CKPT_FILE)))
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"CorDriver weight missing: {ckpt_path}. Run ROVER=cordriver bash gpu_jobs/mars-three/download_weights.sh first."
            )
        deps_dir = Path(os.environ.get("CORDRIVER_DEPS", str(self.cache / "pydeps" / self.rover)))
        self.model, self.info = load_models(self.cache, ckpt_path, deps_dir, device=self.device)

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        return build_inputs(frames, ego)

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return run_forward(self.model, inputs)

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        traj = vad_mod.lidar_to_plan(raw)
        return plan_mod.Plan(trajectory=traj, dt=self.spec.plan.dt, frame="navsim_ego", heading_source="derived_tangent")

    def single(self) -> dict:
        frame = {c: np.full((720, 1280, 3), 110, dtype=np.uint8) for c in vad_mod.CAMS}
        ego = {
            "command": [0.0, 1.0, 0.0, 0.0],
            "velocity": [8.0, 0.0],
            "acceleration": [0.0, 0.0],
            "yaw_rate": 0.0,
            "history": [[-12.0, 0.0, 0.0], [-8.0, 0.0, 0.0], [-4.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        }
        self.open()
        p, extra, _rec = self.step([frame] * 4, ego)
        return {
            "state": "loaded",
            **self.info,
            "input": "synthetic 4x6x 1280x720 nuScenes rig at 8 m/s straight",
            "trajectory": p.trajectory[0].tolist(),
            "extra": extra,
            "command": legacy_single_command(p.trajectory),
        }


if __name__ == "__main__":
    run(CorDriverAdapter)
