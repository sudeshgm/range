"""UncAD (Towards Safe End-to-end Autonomous Driving via Online Map Uncertainty; Yang et al., ICRA 2025), the official
nuScenes VAD_unc checkpoint: pengxuanyang/UncAD @50dd4b58, config VAD_UncAD/projects/configs/VAD/VAD_base_e2e_modified.py,
VAD_UncAD.pth from the README Google Drive link (711,151,988 bytes). Camera-only (use_lidar=False), queue_length 4,
6 cameras at the VAD test scale 0.8 (1280x720, pad 736). Planning head: 3 command modes x 6 motion modes x 6 offsets.
The official test path (VAD.simple_test_pts) cumsums the offsets and picks one mode of the commanded slice with the
uncertainty-aware `select` / `rescore`, which uses only the model's own predicted map (points, Laplace betas, labels,
scores) and predicted agents. GT boxes / GT ego trajectory are metric-only and are not passed.

Runtime: UncAD's own VAD / VAD_head (modified Laplace map head and multimodal ego head), with mmcv 1.4 / mmdet /
mmdet3d names aliased onto the Bench2DriveZoo merged pure-Python mmcv used by VAD. Evaluation-only imports
(metric_stp3, the nuScenes DAC map dataset, scipy / skimage if absent) are stubbed. The head reads
data/kmeans/kmeans_plan_6.npy at construction; that file is not in the repo, and ego_motion_mode_ref is in the
checkpoint, so construction uses a zero placeholder and the checkpoint value is loaded. The checkpoint also stores
ego_motion_mode_embedding.* (14 tensors) which this code never builds or reads; those keys are ignored.
Registrations that collide with the merged library are forced only while importing and then restored.
"""
from __future__ import annotations

import copy
import importlib
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn

import plan as plan_mod
import registry
from adapters import vad as V
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("uncad")
REPO = SPEC.repo
REPO_SHA = SPEC.repo_sha
CONFIG_FILE = Path("VAD_UncAD/projects/configs/VAD/VAD_base_e2e_modified.py")
PLUGIN = Path("VAD_UncAD/projects/mmdet3d_plugin")
CKPT_FILE = SPEC.weights[0].files[0]
CKPT_BYTES = 711_151_988
CKPT_SHA256 = dict(SPEC.weights[0].known_sha256)[CKPT_FILE]
WEIGHTS_EXPECTED = 1133
UNUSED_PREFIX = "pts_bbox_head.ego_motion_mode_embedding."

CHANNELS = tuple(registry.NUSCENES_RIG)
CAMS = tuple(c.name for c in SPEC.cams)
IMG_W, IMG_H, PAD_H = 1280, 720, 736
QUEUE = SPEC.history_frames
NUM_POSES, DT = SPEC.plan.poses, SPEC.plan.dt
INPUT_KEYS = ("images", "can_bus", "vad_command")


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
        raise SystemExit(f"UncAD HEAD {V._git_sha(dest)} is not {REPO_SHA}")
    return dest


def ensure_weights(folder: Path) -> Path:
    path = folder / CKPT_FILE
    if not path.is_file():
        raise FileNotFoundError(f"UncAD weight missing: {path}. Run ROVER=uncad bash "
                                "gpu_jobs/mars-three/download_weights.sh first.")
    size = path.stat().st_size
    if size != CKPT_BYTES:
        raise RuntimeError(f"UncAD weight {path} is {size} bytes, expected exactly {CKPT_BYTES}")
    return path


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


def _stub_missing(name: str) -> None:
    try:
        importlib.import_module(name)
    except ImportError:
        stub = V._Stub(name)
        stub.__path__ = []
        sys.modules[name] = stub


_IMPORTED: dict = {}


def import_official(repo: Path, lib: Path) -> dict:
    key = (str(Path(repo).resolve()), str(Path(lib).resolve()))
    if _IMPORTED.get("key") == key:
        return _IMPORTED
    repo = Path(repo).resolve()
    root = repo / "VAD_UncAD"
    imp = V.import_official(lib)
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
    for name in ("scipy", "scipy.optimize", "skimage", "skimage.draw"):
        _stub_missing(name)

    for name in [m for m in sys.modules if m == "projects" or m.startswith("projects.")]:
        del sys.modules[name]
    plugin = root / "projects" / "mmdet3d_plugin"
    _package("projects", root / "projects")
    _package("projects.mmdet3d_plugin", plugin)
    for sub in ("VAD", "VAD.modules", "VAD.utils", "models", "models.utils", "core", "core.bbox",
                "core.bbox.coders", "datasets"):
        _package(f"projects.mmdet3d_plugin.{sub}", plugin.joinpath(*sub.split(".")))
    for n in ("projects.mmdet3d_plugin.VAD.planner", "projects.mmdet3d_plugin.VAD.planner.metric_stp3"):
        m = types.ModuleType(n)
        m.PlanningMetric = object
        m.__path__ = []
        sys.modules[n] = m

    class _Empty:
        def __init__(self, *a, **k):
            pass

        def __len__(self):
            return 0

    ds = types.ModuleType("projects.mmdet3d_plugin.datasets.nuscenes_vad_dataset")
    ds.VADCustomNuScenesDataset = object
    ds.VADCustomNuScenesDataset_DAC = _Empty
    sys.modules[ds.__name__] = ds

    regs = [mb.MODELS, importlib.import_module("mmcv.core.bbox.match_costs.builder").MATCH_COST, cb.BBOX_CODERS]
    saved = []
    for R in regs:
        orig = R._register_module
        saved.append((R, orig, dict(R.module_dict)))

        def force(module_class, module_name=None, force=False, _R=R, _orig=orig):
            return _orig.__func__(_R, module_class, module_name, True) if hasattr(_orig, "__func__") else _orig(
                module_class, module_name, True)

        R._register_module = force
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            head = importlib.import_module("projects.mmdet3d_plugin.VAD.VAD_head")
            det = importlib.import_module("projects.mmdet3d_plugin.VAD.VAD")
            for n in ("projects.mmdet3d_plugin.VAD.utils.CD_loss", "projects.mmdet3d_plugin.VAD.utils.plan_loss",
                      "projects.mmdet3d_plugin.core.bbox.coders.nms_free_coder",
                      "projects.mmdet3d_plugin.core.bbox.coders.fut_nms_free_coder",
                      "projects.mmdet3d_plugin.core.bbox.coders.map_nms_free_coder"):
                importlib.import_module(n)
    finally:
        for R, orig, prev in saved:
            R._register_module = orig
            # keep the constructed classes reachable until the model is built: restored by build_model
            R._uncad_prev = prev
    for mod in (head, det):
        if not str(mod.__file__).startswith(str(root)):
            raise RuntimeError(f"{mod.__name__} imported from {mod.__file__}, not {root}")
    _IMPORTED.clear()
    _IMPORTED.update({"key": key, "head": head, "det": det, "mb": mb, "saved": saved, "lib": imp})
    return _IMPORTED


def _restore(imp: dict) -> None:
    for R, orig, prev in imp["saved"]:
        R._register_module = orig
        R.module_dict.clear()
        R.module_dict.update(prev)


def model_config(repo: Path) -> dict:
    ns: dict = {}
    path = Path(repo) / CONFIG_FILE
    exec(compile(path.read_text(), str(CONFIG_FILE), "exec"), ns)
    cfg = copy.deepcopy(ns["model"])
    cfg["pretrained"] = None
    cfg.pop("train_cfg", None)
    cfg.pop("type", None)
    return cfg


def load_model(repo: Path, lib: Path, ckpt_path: Path, check_sha: bool = True) -> tuple[nn.Module, dict]:
    if check_sha and V.sha256_file(ckpt_path) != CKPT_SHA256:
        raise RuntimeError(f"{ckpt_path} sha256 is not {CKPT_SHA256}")
    imp = import_official(repo, lib)
    cfg = model_config(repo)
    orig_load = np.load
    np.load = lambda *a, **k: np.zeros((3, 6, 6, 2), np.float32)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = imp["det"].VAD(**cfg, train_cfg=None, test_cfg=None)
    finally:
        np.load = orig_load
        _restore(imp)
    if type(model.pts_bbox_head).__module__ != "projects.mmdet3d_plugin.VAD.VAD_head":
        raise RuntimeError(f"built {type(model.pts_bbox_head)}, not UncAD VADHead")
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = blob["state_dict"]
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    bad_unexpected = [k for k in unexpected if not k.startswith(UNUSED_PREFIX)]
    matched = len(own) - len(missing)
    if missing or bad_unexpected or wrong or len(state) != WEIGHTS_EXPECTED or matched != len(own):
        raise RuntimeError(f"UncAD checkpoint matched badly: {len(state)} tensors, model {len(own)}, missing "
                           f"{len(missing)} {missing[:6]}, unexpected {len(unexpected)} {bad_unexpected[:6]}, "
                           f"wrong shape {len(wrong)} {wrong[:6]}")
    model.load_state_dict({k: v for k, v in state.items() if k in own}, strict=True)
    model.float().eval()
    head = model.pts_bbox_head
    if (head.fut_ts, head.ego_fut_mode, head.fut_mode) != (NUM_POSES, 3, 6) or head.ego_his_encoder is not None \
            or head.ego_lcf_feat_idx is not None or not model.video_test_mode:
        raise RuntimeError("unexpected UncAD config")
    meta = blob.get("meta", {}) or {}
    info = {"weights_matched": f"{matched}/{len(own)}", "checkpoint_tensors": len(state),
            "unused_checkpoint_tensors": len(unexpected),
            "params": int(sum(p.numel() for p in model.parameters())),
            "config": str(CONFIG_FILE), "ckpt_epoch": meta.get("epoch"), "ckpt_iter": meta.get("iter")}
    return model, info


def build_inputs(frames: list[dict], ego: dict) -> dict:
    if len(frames) != QUEUE:
        raise ValueError(f"UncAD expects {QUEUE} frames, got {len(frames)}")
    snaps = ego["can_bus_frames"][-QUEUE:]
    if len(snaps) != QUEUE:
        raise ValueError(f"UncAD expects {QUEUE} can_bus frames, got {len(snaps)}")
    cmd = V.vad_command(ego["command"])
    return {"images": [V.image_tensor(fr) for fr in frames],
            "can_bus": torch.tensor(np.stack([V.can_bus_vector(f, ego["gravity"]) for f in snaps])),
            "vad_command": torch.tensor([cmd])}


def forward(model, box_type, inputs: dict) -> tuple[torch.Tensor, dict]:
    """Official video_test_mode loop over the 4 keyframes, then the official uncertainty-aware mode selection."""
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    images = inputs["images"]
    can_buses = [row.numpy().astype(np.float64) for row in inputs["can_bus"]]
    cmd = int(inputs["vad_command"][0])
    ego_cmd = V.command_tensor(cmd).to(device)
    model.prev_frame_info = {"prev_bev": None, "scene_token": None, "prev_pos": 0, "prev_angle": 0}
    prev_bev = None
    outs = None
    metas = None
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for img, cb in zip(images, can_buses):
            metas = [V.metas_for(cb, "mars-call", box_type)]
            tmp_pos = copy.deepcopy(metas[0]["can_bus"][:3])
            tmp_angle = copy.deepcopy(metas[0]["can_bus"][-1])
            if prev_bev is not None:
                metas[0]["can_bus"][:3] -= model.prev_frame_info["prev_pos"]
                metas[0]["can_bus"][-1] -= model.prev_frame_info["prev_angle"]
            else:
                metas[0]["can_bus"][-1] = 0
                metas[0]["can_bus"][:3] = 0
            img_feats = model.extract_feat(img=img.to(device, copy=True), img_metas=metas)
            outs = model.pts_bbox_head(img_feats, metas, prev_bev=prev_bev, ego_his_trajs=None, ego_lcf_feat=None)
            prev_bev = outs["bev_embed"]
            model.prev_frame_info["prev_pos"] = tmp_pos
            model.prev_frame_info["prev_angle"] = tmp_angle
            model.prev_frame_info["prev_bev"] = prev_bev
        bbox_list = model.pts_bbox_head.get_bboxes(outs, metas, rescale=False)
        bboxes, scores, labels, trajs, trajs_cls_scores, map_bboxes, map_scores, map_labels, map_pts, map_betas = bbox_list[0]
        mask = scores > 0.4
        det_bbox = bboxes[mask].tensor.to(device)
        motion_traj_pred = trajs[mask].to(device)
        motion_traj_scores = trajs_cls_scores[mask].to(device).sigmoid()
        ego_fut_preds = outs["ego_fut_preds"][0].to(device)
        ego_traj_cls_scores = outs["ego_traj_cls_scores"][0].to(device)
        ego_fut_preds = ego_fut_preds.cumsum(dim=-2)
        cmd_idx = torch.nonzero(ego_cmd[0, 0, 0])[0, 0]
        _cls, _nll, _score, best = model.select(
            map_pts.to(device), map_betas.to(device), map_labels.to(device), map_scores.to(device),
            det_bbox, labels[mask].to(device), scores[mask].to(device),
            motion_traj_pred, motion_traj_scores, ego_fut_preds, ego_traj_cls_scores, cmd_idx)
    model.prev_frame_info = {"prev_bev": None, "scene_token": None, "prev_pos": 0, "prev_angle": 0}
    raw = best.detach().float().cpu()
    if raw.dim() == 3 and raw.shape[0] == 1:
        raw = raw[0][None]
    if raw.shape != (1, NUM_POSES, 2) or not torch.isfinite(raw).all():
        raise RuntimeError(f"UncAD plan {tuple(raw.shape)} or non-finite")
    extra = {"uncad_command": V.VAD_NAMES[cmd], "agents_above_0.4": int(mask.sum()),
             "selected_end_lidar_xy": [round(float(v), 3) for v in raw[0, -1]]}
    if cuda:
        extra["cuda_max_mem_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
    return raw, extra


class UncadAdapter(Adapter):
    def prepare_preprocess(self) -> None:
        """preprocess() is pure numpy / torch; nothing to fetch."""

    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "uncad")
        self.lib = V.ensure_lib(self.cache / "bench2drivezoo-vad")
        self.ckpt = ensure_weights(self.cache / "weights" / SPEC.weights[0].subdir)

    def load(self) -> None:
        self.model, info = load_model(self.repo, self.lib, self.ckpt)
        self.box_type = V.import_official(self.lib)["LiDARInstance3DBoxes"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, "checkpoint": CKPT_FILE, "repo_sha": REPO_SHA, "device": f"{self.device} fp32",
                     "queue": QUEUE,
                     "plan": "official select() of the commanded 6-mode slice after cumsum; heading derived_tangent",
                     "command_map": "navsim right->Right, left->Left, straight/unknown->Straight"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        return build_inputs(frames, ego)

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.model, self.box_type, inputs)

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=V.lidar_to_plan(raw), dt=DT, frame="navsim_ego", heading_source="derived_tangent")

    def single(self) -> dict:
        self.open()
        grad = np.linspace(50, 200, IMG_W, dtype=np.float64)[None, :, None].repeat(IMG_H, 0).repeat(3, 2)
        frame = {n: grad.astype(np.uint8) for n in CAMS}
        snap = {"pos": [0.0, 0.0, 0.0], "yaw": 0.0, "pitch": 0.0, "roll": 0.0, "vel": [0.0, 0.0], "acc": [0.0, 0.0],
                "yaw_rate": 0.0}
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "can_bus_frames": [dict(snap)] * QUEUE, "gravity": 9.81}
        raw, extra = forward(self.model, self.box_type, build_inputs([frame] * QUEUE, ego))
        trajectory = V.lidar_to_plan(raw)
        return {"state": "loaded", **self.info, "input": "gradient 1280x720 images x 6 cameras x 4 frames, Straight, at rest",
                "poses": int(trajectory.shape[1]), "first_pose": [round(float(x), 4) for x in trajectory[0, 0]],
                "last_pose": [round(float(x), 4) for x in trajectory[0, -1]], **extra,
                "command": legacy_single_command(trajectory)}

    def adapter_info(self) -> dict:
        return dict(self.info)
