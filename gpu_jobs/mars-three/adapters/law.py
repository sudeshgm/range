"""LAW (Enhancing End-to-End Autonomous Driving with Latent World Model; Li et al., ICLR 2025), the official nuScenes
checkpoint: BraveGroup/LAW (Apache-2.0) @b2f6a784, config projects/configs/law/default.py (Swin-T, one-layer decoder,
"perception-free": no detection, map, motion or occupancy head), LAW.pth from the README's Google Drive link
(475,149,415 bytes, 368 tensors, epoch 12 / iter 42204 of the authors' run). CPU/GPU FP32.

Official test path (VADCustomNuScenesDataset test pipeline + LAW.simple_test) -> this adapter:
  images  6 cameras in VAD's order (CAM_FRONT, FRONT_RIGHT, FRONT_LEFT, BACK, BACK_LEFT, BACK_RIGHT), mean / std
          normalisation to RGB, RandomScaleImageMultiViewImage 0.4 (1600x900 -> 640x360; lidar2img =
          diag(0.4, 0.4, 1, 1) @ K @ lidar2cam), PadMultiViewImage 32 (640x384, zeros at the bottom)
  model   SwinTransformer3D (tiny, patch (2, 4, 4), window (8, 7, 7); fed one frame, depth 1) on the 6 images ->
          stride-32 features (768 x 12 x 20) -> swin_img_mlp Linear(768 -> 256) -> WaypointHead: StreamPETR-style 3D
          position embedding from lidar2img + pad_shape, 6 per-view spatial decoder layers (6 learned view queries x 6
          tokens), one waypoint-query decoder layer, an MLP to 3 command-specific modes x 6 x 2 offsets; the command
          selects one mode. The world-model branch (wm_prediction) only produces the latent for the training loss.
  output  cur_waypoint (1, 6, 2) offsets; ego_fut_preds = cumsum(-2): 6 positions 0.5 s apart in the current LiDAR
          frame (x right, y forward), the same convention as VAD (compute_planner_metric_stp3)

FAIRNESS: what reaches the network. The head is called as `head(img_feats, img_metas)`; it reads img_feat, the
metas' `lidar2img` (camera calibration), `pad_shape` (image size) and `ego_fut_cmd` (the 3-way command). LAW.simple_test_pts
also builds an `ego_info` from ego_his_trajs, ego_lcf_feat and ego_fut_cmd, but never passes it to the head (it is a dead
local; the test metrics use the future ground truth, which we never provide). So: the 6 cameras, the camera calibration
and the command are the only inputs; no ego status, CAN bus, history, target / goal point or route / centreline value
exists in `LawNet.forward`'s signature, in preprocess() or in the metas built here (test_law asserts the key sets).
The model is single frame at test time: the official loop also encodes the earlier queue frames
(obtain_history_feat) but the head keeps no state (prev_view_feat is only ever reset to None), so the plan depends on the
current frame alone; the earlier frames only feed the training-time world-model loss. history_frames is 1.

Runtime library. LAW's own files (models/backbones/swin_3d.py, LAW/dense_heads/waypoint_query_decoder.py,
LAW/utils/) are loaded unmodified from the pinned checkout; they import mmcv 1.4 / mmengine / mmdet / mmdet3d names. The
Bench2DriveZoo merged mmcv that VAD / UniAD use (adapters/vad.py `import_official`, the same compiled-op-free shim and
checkout) provides each of them under its own paths (mmcv.models.bricks, mmcv.models.backbones.base_module, ...); this
module registers thin aliases for the old names and stubs the training-only ones (mmdet3d / mmdet core, matplotlib if
absent). The detector wrapper (LAW.py, which subclasses VAD and pulls in the whole VAD plugin) is not imported: LawNet
below is the same three modules (img_backbone, swin_img_mlp, pts_bbox_head) with the same names, so the 368 checkpoint
keys match one to one (strict, size-checked, sha256 logged).

Mapping of our inputs (written down here and in registry.py / infer.py):
  - cameras: rendered at the real nuScenes rig (registry.NUSCENES_RIG) directly at 640x360 with K x 0.4: the official
    lidar2img for that rig is exact for our pixels (no resampling of a 1600x900 image).
  - command: NAVSIM one-hot (left, straight, right, unknown) -> (Right, Left, Straight) as for VAD; right -> Right, left ->
    Left, straight / unknown -> Straight. It is passed as img_metas[0]["ego_fut_cmd"], shape (1, 1, 3).
  - plan: LiDAR frame -> NAVSIM ego frame with the sample's lidar2ego and the 0.944 m lever arm (adapters/vad.py
    lidar_to_plan). LAW outputs no heading: heading_source "derived_tangent" (tangent of the LiDAR path).
Not modelled: the nuScenes car's own body in the back / side cameras (the rover renders none).
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch
from torch import nn

import plan as plan_mod
import registry
from adapters import vad as V
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("law")
REPO = SPEC.repo
REPO_SHA = SPEC.repo_sha
CONFIG_FILE = Path("projects") / "configs" / "law" / "default.py"
PLUGIN = Path("projects") / "mmdet3d_plugin"
CKPT_FILE = SPEC.weights[0].files[0]  # LAW.pth
CKPT_BYTES = 475_149_415  # Content-Length of the Google Drive file (HTTP Range answered 206 for it)
CKPT_SHA256 = ""  # not published, and the file is not downloaded off the GPU box: the first GPU run logs it (see load())
WEIGHTS_EXPECTED = 368
INDEX_FILE = Path(__file__).resolve().parent.parent / "ckpt_shapes" / "law.json"  # names / shapes read with HTTP Range
CAMS = tuple(c.name for c in SPEC.cams)
IMG_W, IMG_H = 640, 360  # 1600x900 x RandomScale 0.4
PAD_H = 384  # PadMultiViewImage size_divisor 32
MEAN, STD = V.MEAN, V.STD
NUM_POSES, DT = SPEC.plan.poses, SPEC.plan.dt  # 6, 0.5
FEAT_H, FEAT_W, FEAT_C = PAD_H // 32, IMG_W // 32, 256
INPUT_KEYS = ("images", "lidar2img", "pad_shape", "command")  # everything preprocess() hands the model
LIDAR2EGO = V.LIDAR2EGO


# ---------------------------------------------------------------- repo, weights, strict matching
def ensure_repo(dest: Path) -> Path:
    """BraveGroup/LAW at the pinned commit (shallow clone, then fetch of the SHA): the official model code."""
    if not (dest / CONFIG_FILE).exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            run(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", REPO, str(dest)])
    if V._git_sha(dest) != REPO_SHA:
        run(["git", "fetch", "--depth", "1", "origin", REPO_SHA], cwd=dest)
        run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", REPO_SHA], cwd=dest)
    if V._git_sha(dest) != REPO_SHA:
        raise SystemExit(f"LAW HEAD {V._git_sha(dest)} is not {REPO_SHA}")
    return dest


def ensure_weights(folder: Path) -> Path:
    """cache/weights/law/LAW.pth from `ROVER=law bash download_weights.sh`, exactly 475,149,415 bytes. Never fetched
    here. A Drive quota page or a partial download has another size and stops the run."""
    path = folder / CKPT_FILE
    if not path.is_file():
        raise FileNotFoundError(f"LAW weight missing: {path}. Run ROVER=law bash gpu_jobs/mars-three/download_weights.sh "
                                "first. No command invented.")
    size = path.stat().st_size
    if size != CKPT_BYTES:
        raise RuntimeError(f"LAW weight {path} is {size} bytes, expected exactly {CKPT_BYTES} (a Google Drive quota "
                           "page or a partial download?). Delete it and run the download again.")
    return path


def match_report(own: dict, ckpt: dict) -> dict:
    """own / ckpt: name -> shape tuple. The three ways a checkpoint can fail to match a model."""
    return {"missing": sorted(k for k in own if k not in ckpt), "unexpected": sorted(k for k in ckpt if k not in own),
            "wrong_shape": sorted(k for k in ckpt if k in own and tuple(own[k]) != tuple(ckpt[k]))}


def check_strict(own: dict, ckpt: dict, what: str = "LAW checkpoint", expected: int = WEIGHTS_EXPECTED) -> None:
    """Loud: any missing, unexpected or wrong-shape tensor (or a count other than 368) raises, listing the names."""
    rep = match_report(own, ckpt)
    if any(rep.values()) or len(ckpt) != expected:
        raise RuntimeError(f"{what} matched badly: {len(ckpt)} tensors (expected {expected}), model has {len(own)}; "
                           f"missing {len(rep['missing'])} {rep['missing'][:8]}, unexpected {len(rep['unexpected'])} "
                           f"{rep['unexpected'][:8]}, wrong shape {len(rep['wrong_shape'])} {rep['wrong_shape'][:8]}")


def shapes_of(state: dict) -> dict:
    return {k: tuple(v.shape) for k, v in state.items()}


def committed_index() -> dict:
    """name -> shape of the real LAW.pth, read with HTTP Range (ckpt_shapes/remote_ckpt.py): a second, independent
    reference besides the model built from the official code."""
    data = json.loads(INDEX_FILE.read_text())
    if data["bytes"] != CKPT_BYTES:
        raise RuntimeError(f"{INDEX_FILE} describes a {data['bytes']}-byte file, not {CKPT_BYTES}")
    return {k: tuple(v) for k, v in data["shapes"].items()}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- import shim
_IMPORTED: dict = {}


def _module(name: str, **attrs) -> types.ModuleType:
    mod = V._Stub(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    return mod


def _install_aliases(lib: Path) -> dict:
    """Old mmcv 1.4 / mmengine / mmdet / mmdet3d names -> the merged library's classes (or an import-time stub). Done
    once, after vad.import_official has put the merged `mmcv` in sys.modules."""
    mb = importlib.import_module("mmcv.models.builder")
    from mmcv.models import bricks as br
    from mmcv.models.backbones.base_module import BaseModule, ModuleList
    from mmcv.models.utils import transformer as mt
    from mmcv.models.utils import weight_init as wi
    from mmcv.utils import fp16_utils

    mmcv = sys.modules["mmcv"]
    for name in ("BaseModule", "ModuleList"):
        setattr(sys.modules["mmcv.runner"], name, {"BaseModule": BaseModule, "ModuleList": ModuleList}[name])
    sys.modules["mmcv.runner"].force_fp32 = fp16_utils.force_fp32
    sys.modules["mmcv.runner"].auto_fp16 = fp16_utils.auto_fp16
    cnn = types.ModuleType("mmcv.cnn")
    cnn.build_activation_layer, cnn.build_conv_layer, cnn.build_norm_layer = (
        br.build_activation_layer, br.build_conv_layer, br.build_norm_layer)
    cnn.bricks = types.ModuleType("mmcv.cnn.bricks")
    cnn.bricks.DropPath = br.DropPath
    sys.modules["mmcv.cnn"], sys.modules["mmcv.cnn.bricks"], mmcv.cnn = cnn, cnn.bricks, cnn

    def _no_pretrained(*_a, **_k):
        raise RuntimeError("LAW adapter: pretrained=None, nothing to inflate; every tensor comes from LAW.pth")

    class _Logger:
        @staticmethod
        def get_current_instance():
            return None

    _module("mmengine")
    _module("mmengine.logging", MMLogger=_Logger)
    _module("mmengine.model", BaseModule=BaseModule, ModuleList=ModuleList)
    _module("mmengine.model.weight_init", trunc_normal_=wi.trunc_normal_)
    _module("mmengine.runner")
    _module("mmengine.runner.checkpoint", _load_checkpoint=_no_pretrained)
    sys.modules["mmengine.model"].weight_init = sys.modules["mmengine.model.weight_init"]
    _module("mmdet")
    _module("mmdet.models", HEADS=mb.HEADS, BACKBONES=mb.BACKBONES)
    _module("mmdet.models.builder", BACKBONES=mb.BACKBONES, HEADS=mb.HEADS)
    _module("mmdet.models.utils")
    _module("mmdet.models.utils.transformer", inverse_sigmoid=mt.inverse_sigmoid)
    _module("mmdet.core")  # build_bbox_coder, build_assigner, multi_apply, reduce_mean: the head's training code only
    _module("mmdet3d")
    _module("mmdet3d.core")
    _module("mmdet3d.models", builder=_module("mmdet3d.models.builder", build_loss=mb.build_loss))
    stubbed = []
    try:
        import matplotlib.pyplot  # noqa: F401
    except ImportError:
        _module("matplotlib")
        _module("matplotlib.pyplot")
        stubbed.append("matplotlib")
    return {"aliases": ["mmcv.cnn", "mmcv.runner", "mmengine.*", "mmdet.*", "mmdet3d.*"], "stubbed": stubbed}


def _package(name: str, path: Path) -> None:
    if name not in sys.modules:
        mod = types.ModuleType(name)
        mod.__path__ = [str(path)]
        sys.modules[name] = mod


def import_official(repo: Path, lib: Path) -> dict:
    """SwinTransformer3D and WaypointHead from the pinned LAW checkout, unmodified (once per process)."""
    key = (str(Path(repo).resolve()), str(Path(lib).resolve()))
    if _IMPORTED.get("key") == key:
        return _IMPORTED
    repo = Path(repo).resolve()
    imp = V.import_official(lib)
    try:
        import einops  # noqa: F401
    except ImportError:
        run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--target", str(Path(lib).parent / "lawdeps"),
             "einops"])
        sys.path.insert(0, str(Path(lib).parent / "lawdeps"))
    shim = _install_aliases(lib)
    for name in [m for m in sys.modules if m == "projects" or m.startswith("projects.")]:
        del sys.modules[name]
    plugin = repo / PLUGIN
    _package("projects", repo / "projects")
    _package("projects.mmdet3d_plugin", plugin)
    for sub in ("LAW", "LAW.dense_heads", "models", "models.backbones"):  # LAW.utils runs its own (light) __init__
        _package(f"projects.mmdet3d_plugin.{sub}", plugin.joinpath(*sub.split(".")))
    swin = importlib.import_module("projects.mmdet3d_plugin.models.backbones.swin_3d")
    head = importlib.import_module("projects.mmdet3d_plugin.LAW.dense_heads.waypoint_query_decoder")
    for mod in (swin, head):
        if not str(mod.__file__).startswith(str(repo)):
            raise RuntimeError(f"{mod.__name__} imported from {mod.__file__}, not {repo}")
    _IMPORTED.clear()
    _IMPORTED.update({"key": key, "SwinTransformer3D": swin.SwinTransformer3D, "WaypointHead": head.WaypointHead,
                      "stubbed_modules": imp["stubbed_modules"] + shim["stubbed"], "aliases": shim["aliases"],
                      "lib": imp})
    return _IMPORTED


def model_config(repo: Path) -> dict:
    """The `model` dict of the official config (plain Python). pretrained=None: no ImageNet / Kinetics download."""
    ns: dict = {}
    exec(compile((Path(repo) / CONFIG_FILE).read_text(), str(CONFIG_FILE), "exec"), ns)
    cfg = copy.deepcopy(ns["model"])
    cfg["img_backbone"]["pretrained"] = None
    return cfg


class LawNet(nn.Module):
    """LAW.extract_img_feat (use_swin, no neck, no video) + the head, as the three official modules under the official
    names. forward() takes the images, the calibration (inside metas), the pad shape and the command: nothing else."""

    def __init__(self, cfg: dict, imp: dict) -> None:
        super().__init__()
        if not (cfg["use_swin"] and not cfg.get("use_video") and cfg["use_multi_view"]):
            raise RuntimeError("unexpected LAW config (use_swin / use_video / use_multi_view)")
        bb = {k: v for k, v in cfg["img_backbone"].items() if k != "type"}
        hd = {k: v for k, v in cfg["pts_bbox_head"].items() if k != "type"}
        self.img_backbone = imp["SwinTransformer3D"](**bb)
        self.swin_img_mlp = nn.Linear(cfg["swin_input_channel"], cfg["hidden_channel"])
        self.pts_bbox_head = imp["WaypointHead"](**hd)

    def forward(self, images: torch.Tensor, metas: list[dict]) -> torch.Tensor:
        """images (1, 6, 3, 384, 640) -> cur_waypoint (1, 6, 2): per-step offsets for the command in metas."""
        b, n, c, h, w = images.shape
        feat = self.img_backbone(images.reshape(b * n, c, h, w).unsqueeze(2)).squeeze(2)  # (6, 768, 12, 20)
        feat = self.swin_img_mlp(feat.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()
        wp, _view_feat, _wm_latent = self.pts_bbox_head(feat.view(b, n, *feat.shape[1:]), metas)
        return wp


def load_model(repo: Path, lib: Path, ckpt_path: Path, log=print) -> tuple[LawNet, dict]:
    size = Path(ckpt_path).stat().st_size
    if size != CKPT_BYTES:
        raise RuntimeError(f"{ckpt_path} is {size} bytes, expected exactly {CKPT_BYTES}")
    sha = sha256_file(ckpt_path)
    log(f"law checkpoint {CKPT_FILE}: {size} bytes, sha256 {sha} (no published digest: record this value)")
    if CKPT_SHA256 and sha != CKPT_SHA256:
        raise RuntimeError(f"{ckpt_path} sha256 {sha} != {CKPT_SHA256}")
    imp = import_official(repo, lib)
    cfg = model_config(repo)
    model = LawNet(cfg, imp)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = blob["state_dict"]
    check_strict(shapes_of(model.state_dict()), shapes_of(state), "LAW checkpoint vs model built from the official code")
    check_strict(committed_index(), shapes_of(state), "LAW checkpoint vs the Range-read index (ckpt_shapes/law.json)")
    model.load_state_dict(state, strict=True)
    model.float().eval()
    head = model.pts_bbox_head
    if (head.num_traj_modal, head.num_proposals, head.num_views) != (3, NUM_POSES, 6):
        raise RuntimeError("unexpected LAW head (num_traj_modal / num_proposals / num_views)")
    meta = blob.get("meta", {}) or {}
    info = {"weights_matched": f"{len(state)}/{len(model.state_dict())}", "checkpoint_bytes": size,
            "checkpoint_sha256": sha, "params": int(sum(p.numel() for p in model.parameters())),
            "config": str(CONFIG_FILE), "ckpt_epoch": meta.get("epoch"), "ckpt_iter": meta.get("iter"),
            "ckpt_exp": meta.get("exp_name"), "stubbed_modules": imp["stubbed_modules"], "aliases": imp["aliases"]}
    return model, info


# ---------------------------------------------------------------- inputs
def lidar2img_all() -> list[np.ndarray]:
    """K' (the rendered intrinsics, = nuScenes K x 0.4) @ inv(cam2ego) @ lidar2ego, in VAD's camera order."""
    out = []
    for c in SPEC.cams:
        fx, fy, cx, cy = c.intrinsics
        k = np.eye(4)
        k[0, 0], k[1, 1], k[0, 2], k[1, 2] = fx, fy, cx, cy
        out.append(k @ np.linalg.inv(V.cam2ego(c)) @ LIDAR2EGO)
    return out


def image_tensor(frame: dict) -> torch.Tensor:
    """6 rendered RGB uint8 640x360 images -> (1, 6, 3, 384, 640): Normalize (RGB mean / std), pad the bottom with 0."""
    out = torch.zeros(len(CAMS), 3, PAD_H, IMG_W, dtype=torch.float32)
    mean = torch.tensor(MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(STD, dtype=torch.float32).view(3, 1, 1)
    for i, name in enumerate(CAMS):
        img = frame[name]
        if img.shape != (IMG_H, IMG_W, 3) or img.dtype != np.uint8:
            raise ValueError(f"LAW {name} is {img.shape} {img.dtype}, expected ({IMG_H}, {IMG_W}, 3) uint8")
        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float()
        out[i, :, :IMG_H] = (t - mean) / std
    return out[None]


def command_meta(idx: int) -> torch.Tensor:
    """img_metas[0]["ego_fut_cmd"]: the (1, 1, 3) one-hot (Right, Left, Straight) the head indexes with [0, 0]."""
    one_hot = torch.zeros(1, 1, 3)
    one_hot[..., idx] = 1.0
    return one_hot


def metas_for(lidar2img: list[np.ndarray], command: torch.Tensor) -> list[dict]:
    """The only metas the head reads: the calibration, the padded image size and the command."""
    return [{"lidar2img": [np.asarray(m, dtype=np.float64) for m in lidar2img], "pad_shape": [(PAD_H, IMG_W, 3)] * len(CAMS),
             "ego_fut_cmd": command}]


def forward(model: LawNet, images: torch.Tensor, lidar2img: list[np.ndarray], cmd: int) -> tuple[torch.Tensor, dict]:
    """(1, 6, 2) future positions of the LiDAR origin (LiDAR frame, x right / y forward): cur_waypoint.cumsum(-2)."""
    dev = next(model.parameters()).device
    with torch.no_grad():
        offsets = model(images.to(dev), metas_for(lidar2img, command_meta(cmd).to(dev)))
    if offsets.shape != (1, NUM_POSES, 2):
        raise RuntimeError(f"LAW head returned {tuple(offsets.shape)}, expected (1, {NUM_POSES}, 2)")
    return offsets.cumsum(dim=-2).float().cpu(), {"command": V.VAD_NAMES[cmd]}


class LawAdapter(Adapter):
    def prepare_preprocess(self) -> None:
        """preprocess() is pure numpy / torch (rig, normalisation); nothing to fetch."""

    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "LAW")
        self.lib = V.ensure_lib(self.cache / "bench2drivezoo-vad")
        self.ckpt = ensure_weights(self.cache / "weights" / SPEC.weights[0].subdir)

    def load(self) -> None:
        self.model, info = load_model(self.repo, self.lib, self.ckpt)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, "checkpoint": CKPT_FILE, "repo_sha": REPO_SHA, "lib_repo": V.LIB_REPO, "lib_sha": V.LIB_SHA,
                     "device": f"{self.device} fp32", "queue": 1,
                     "inputs": "6 cameras + camera calibration + 3-way command (no ego status, no target point)",
                     "plan": "cur_waypoint[command].cumsum (planning head only); heading derived_tangent",
                     "command_map": "navsim right->Right, left->Left, straight/unknown->Straight"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        if len(frames) != 1:
            raise ValueError(f"LAW is single frame, got {len(frames)}")
        # only ego["command"] is read: the speed, acceleration, pose and any target in `ego` are never touched
        return {"images": image_tensor(frames[-1]), "lidar2img": torch.tensor(np.stack(lidar2img_all())),
                "pad_shape": torch.tensor([PAD_H, IMG_W, 3]), "command": torch.tensor([V.vad_command(ego["command"])])}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        if set(inputs) != set(INPUT_KEYS):
            raise RuntimeError(f"LAW inputs {sorted(inputs)}, expected {sorted(INPUT_KEYS)}")
        return forward(self.model, inputs["images"], [m.numpy() for m in inputs["lidar2img"]], int(inputs["command"][0]))

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=V.lidar_to_plan(raw), dt=DT, frame="navsim_ego", heading_source="derived_tangent")

    def single(self) -> dict:
        """MODE=single: one forward on a gradient image in all six cameras, Straight."""
        self.open()
        grad = np.linspace(50, 200, IMG_W, dtype=np.float64)[None, :, None].repeat(IMG_H, 0).repeat(3, 2)
        frame = {n: grad.astype(np.uint8) for n in CAMS}
        raw, extra = forward(self.model, image_tensor(frame), lidar2img_all(), V.VAD_STRAIGHT)
        trajectory = V.lidar_to_plan(raw)
        return {"state": "loaded", **self.info, "input": "gradient 640x360 images x 6 cameras, Straight",
                "poses": int(trajectory.shape[1]), "first_pose": [round(float(x), 4) for x in trajectory[0, 0]],
                "last_pose": [round(float(x), 4) for x in trajectory[0, -1]], **extra,
                "command": legacy_single_command(trajectory)}


def run_adapter(cache: Path) -> LawAdapter:  # convenience for the CPU test
    return LawAdapter(SPEC, cache)
