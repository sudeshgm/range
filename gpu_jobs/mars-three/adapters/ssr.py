"""SSR (Navigation-Guided Sparse Scene Representation for End-to-End Autonomous Driving; Li et al., ICLR 2025), the
official nuScenes checkpoint: PeidongLi/SSR (Apache-2.0) @9b17910e, config projects/configs/SSR/SSR_e2e.py, ssr.pth from
the README's Google Drive folder (401,048,428 bytes, 583 tensors, epoch 12 / iter 42204). CPU/GPU FP32.

Official test path (VADCustomNuScenesDataset test pipeline + SSR.forward_test, video_test_mode=True) -> this adapter:
  images  6 cameras in VAD's order, mean / std normalisation to RGB, RandomScaleImageMultiViewImage 0.4 (640x360;
          lidar2img = diag(0.4, 0.4, 1, 1) @ K @ lidar2cam), PadMultiViewImage 32 (640x384, zeros at the bottom)
  model   ResNet-50 (stride 32) + FPN (one level, 256 ch, 12 x 20) -> SSRPerceptionTransformer.get_bev_features: a 100 x 100
          BEV query grid (3 BEVFormer layers: TemporalSelfAttention on the previous BEV + SpatialCrossAttention over
          the 6 cameras, CAN-bus shift of the previous BEV and `can_bus_mlp(can_bus)` added to the queries) ->
          navigation-command embedding gated onto the BEV (SELayer) -> TokenLearner (16 scene tokens) -> latent
          decoder (3 layers) -> waypoint decoder (1 layer, 18 learned waypoint queries = 3 command modes x 6) ->
          ego_fut_decoder: 3 x 6 x 2 offsets, the command picks one mode. The head's `action_mln` (next-BEV world model
          input) and every detection / map branch exist in the checkpoint but are not part of the test-time plan.
  output  ego_fut_preds[cmd].cumsum(-2): 6 positions 0.5 s apart in the current LiDAR frame (x right, y forward)

FAIRNESS: what reaches the network. The head's forward takes (mlvl_feats, img_metas, prev_bev, only_bev, ego_his_trajs,
ego_lcf_feat, cmd). With this checkpoint's config `ego_his_encoder=None` and `ego_lcf_feat_idx=None`, so ego_his_trajs and
ego_lcf_feat are never read (the ego decoder input is embed_dims, not embed_dims + ego features). The only vehicle-state
input is the 18-value `can_bus` of img_metas (VAD's: ego2global pose, accel, rotation rate, velocity, patch angle), which
shifts the previous BEV and goes through `can_bus_mlp`; it is the rover's OWN simulated pose and motion (the same
EgoTrack.can_frame as vad / uniad). The command is the 3-way one-hot. No target / goal / route / centreline value exists
in `SsrNet.forward`, in preprocess() or in the metas built here (test_ssr asserts the key sets, and a poison test shows a
bit-identical plan when every other `ego` field is replaced by garbage).

Runtime library. SSR's own files (SSR/SSR_head.py, SSR_transformer.py, tokenlearner.py, modules/*) are loaded unmodified from
the pinned checkout. They import mmcv 1.4 / mmdet / mmdet3d names (registries, build_transformer_layer_sequence,
TransformerLayerSequence, DETRHead, ...); the Bench2DriveZoo merged mmcv that VAD / UniAD use (adapters/vad.py
import_official; the same checkout, compiled-op-free, pure-PyTorch MSDA in chunks) provides each one under its own paths, and
this module registers thin aliases for the old names. SSR's classes register in SHADOW registries (own entries first,
the merged ones as fallback), which are swapped into the merged transformer builders only while the model is built, so a
VAD / UniAD adapter in the same process never sees SSR's `BEVFormerLayer` etc. The detector wrapper (SSR.py) and
SSRHead.__init__ (a DETRHead subclass that builds losses, assigners and coders) are not run: HeadShell is an nn.Module
that holds the head's tensors under the head's names, built by SSRHead's own `_init_layers` and the official transformer /
decoder classes, and runs SSRHead's own `forward` function unbound. The 583 checkpoint keys must match one to one
(strict, size-checked, sha256 logged). Only one of the LAW / SSR adapters should be opened per process (both install
mmdet / mmcv alias modules).

Mapping of our inputs (written down here and in registry.py / infer.py):
  - cameras: rendered at the real nuScenes rig directly at 640x360 with K x 0.4 (the same rig as LAW).
  - temporal BEV: one call = a fresh 3-keyframe scene (training queue_length 3): the 2 previous frames (0.5 s apart)
    build the previous BEV with SSR.forward_test's delta of can_bus translation / angle, then the current frame; the state is
    reset before every call, so a call never depends on an earlier call and replays are deterministic. Previous frames run
    the head with only_bev=True (the same BEV, without the plan decoders).
  - can_bus: ego["can_bus_frames"] (infer.EgoTrack.can_frame), the same 18 values as vad (adapters/vad.can_bus_vector).
  - command: NAVSIM one-hot (left, straight, right, unknown) -> (Right, Left, Straight) as for VAD.
  - plan: LiDAR frame -> NAVSIM ego (adapters/vad.lidar_to_plan, 0.944 m lever arm); SSR outputs no heading:
    heading_source "derived_tangent".
"""

from __future__ import annotations

import contextlib
import copy
import importlib
import importlib.util
import json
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
from adapters import law as L
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("ssr")
REPO = SPEC.repo
REPO_SHA = SPEC.repo_sha
CONFIG_FILE = Path("projects") / "configs" / "SSR" / "SSR_e2e.py"
PLUGIN = Path("projects") / "mmdet3d_plugin"
CKPT_FILE = SPEC.weights[0].files[0]  # ssr.pth
CKPT_BYTES = 401_048_428  # Content-Length of the Google Drive file (HTTP Range answered 206 for it)
CKPT_SHA256 = ""  # not published, and the file is not downloaded off the GPU box: the first GPU run logs it (see load_model)
WEIGHTS_EXPECTED = 583
INDEX_FILE = Path(__file__).resolve().parent.parent / "ckpt_shapes" / "ssr.json"
CAMS = tuple(c.name for c in SPEC.cams)
IMG_W, IMG_H, PAD_H = L.IMG_W, L.IMG_H, L.PAD_H  # 640x360 -> 640x384
NUM_POSES, DT = SPEC.plan.poses, SPEC.plan.dt
QUEUE = SPEC.history_frames  # 3
BEV_H = BEV_W = 100
INPUT_KEYS = ("images", "can_bus", "lidar2img", "command")  # everything preprocess() hands the model
EGO_KEYS_READ = ("command", "can_bus_frames", "gravity")  # the only fields of `ego` preprocess() reads
LIDAR2EGO = V.LIDAR2EGO


# ---------------------------------------------------------------- repo, weights
def ensure_repo(dest: Path) -> Path:
    """PeidongLi/SSR at the pinned commit (shallow clone, then fetch of the SHA): the official model code."""
    if not (dest / CONFIG_FILE).exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            run(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", REPO, str(dest)])
    if V._git_sha(dest) != REPO_SHA:
        run(["git", "fetch", "--depth", "1", "origin", REPO_SHA], cwd=dest)
        run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", REPO_SHA], cwd=dest)
    if V._git_sha(dest) != REPO_SHA:
        raise SystemExit(f"SSR HEAD {V._git_sha(dest)} is not {REPO_SHA}")
    return dest


def ensure_weights(folder: Path) -> Path:
    """cache/weights/ssr/ssr.pth from `ROVER=ssr bash download_weights.sh`, exactly 401,048,428 bytes. Never fetched here."""
    path = folder / CKPT_FILE
    if not path.is_file():
        raise FileNotFoundError(f"SSR weight missing: {path}. Run ROVER=ssr bash gpu_jobs/mars-three/download_weights.sh "
                                "first. No command invented.")
    size = path.stat().st_size
    if size != CKPT_BYTES:
        raise RuntimeError(f"SSR weight {path} is {size} bytes, expected exactly {CKPT_BYTES} (a Google Drive quota "
                           "page or a partial download?). Delete it and run the download again.")
    return path


def committed_index() -> dict:
    """name -> shape of the real ssr.pth, read with HTTP Range (ckpt_shapes/remote_ckpt.py)."""
    data = json.loads(INDEX_FILE.read_text())
    if data["bytes"] != CKPT_BYTES:
        raise RuntimeError(f"{INDEX_FILE} describes a {data['bytes']}-byte file, not {CKPT_BYTES}")
    return {k: tuple(v) for k, v in data["shapes"].items()}


def check_strict(own: dict, ckpt: dict, what: str = "SSR checkpoint") -> None:
    L.check_strict(own, ckpt, what, expected=WEIGHTS_EXPECTED)


# ---------------------------------------------------------------- import shim
_IMPORTED: dict = {}
_REG_NAMES = ("ATTENTION", "FEEDFORWARD_NETWORK", "POSITIONAL_ENCODING", "TRANSFORMER_LAYER", "TRANSFORMER_LAYER_SEQUENCE")


def _module(name: str, **attrs) -> types.ModuleType:
    mod = V._Stub(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    return mod


def _real_module(name: str, **attrs) -> types.ModuleType:
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    return mod


def _shadow(base):
    """A registry that registers into its own dict (always forced) and falls back to `base` for lookups."""
    from mmcv.utils import Registry

    class Shadow(Registry):
        def _register_module(self, module_class, module_name=None, force=False):
            super()._register_module(module_class, module_name, force=True)

        def get(self, key):
            own = super().get(key)
            return own if own is not None else base.get(key)

    return Shadow(base.name + " (ssr)")


def _install_aliases() -> dict:
    """Old mmcv 1.4 / mmdet / mmdet3d names -> the merged library (or an import-time stub). After V.import_official."""
    mb = importlib.import_module("mmcv.models.builder")
    br = importlib.import_module("mmcv.models.bricks")
    breg = importlib.import_module("mmcv.models.bricks.registry")
    btr = importlib.import_module("mmcv.models.bricks.transformer")
    bm = importlib.import_module("mmcv.models.backbones.base_module")
    mt = importlib.import_module("mmcv.models.utils.transformer")
    wi = importlib.import_module("mmcv.models.utils.weight_init")
    pe = importlib.import_module("mmcv.models.utils.positional_encoding")
    dh = importlib.import_module("mmcv.models.dense_heads.detr_head")
    fp16 = importlib.import_module("mmcv.utils.fp16_utils")
    mmcv = sys.modules["mmcv"]
    import mmcv.utils as mu

    mmcv.ConfigDict, mmcv.deprecated_api_warning = mu.ConfigDict, mu.deprecated_api_warning
    shadows = {n: _shadow(getattr(breg, n)) for n in _REG_NAMES}
    reg = _real_module("mmcv.cnn.bricks.registry", **{**{k: v for k, v in vars(breg).items() if not k.startswith("__")},
                                                      **shadows})
    transformer = _real_module("mmcv.cnn.bricks.transformer", **{k: v for k, v in vars(btr).items() if not k.startswith("__")})
    cnn = _real_module("mmcv.cnn", Linear=nn.Linear, bias_init_with_prob=wi.bias_init_with_prob, xavier_init=wi.xavier_init,
                       constant_init=wi.constant_init, build_activation_layer=br.build_activation_layer,
                       build_conv_layer=br.build_conv_layer, build_norm_layer=br.build_norm_layer)
    cnn.bricks = _real_module("mmcv.cnn.bricks", DropPath=br.DropPath, registry=reg, transformer=transformer)
    mmcv.cnn = cnn
    runner = sys.modules["mmcv.runner"]
    runner.BaseModule, runner.ModuleList, runner.Sequential = bm.BaseModule, bm.ModuleList, nn.Sequential
    runner.force_fp32, runner.auto_fp16 = fp16.force_fp32, fp16.auto_fp16
    runner.base_module = _real_module("mmcv.runner.base_module", BaseModule=bm.BaseModule, ModuleList=bm.ModuleList,
                                      Sequential=nn.Sequential)
    shadow_heads = _shadow(mb.HEADS)
    transformer_reg = _shadow(mb.MODELS)  # mmdet's TRANSFORMER registry
    _module("mmdet")
    _module("mmdet.models", HEADS=shadow_heads, DETECTORS=_shadow(mb.MODELS), build_loss=mb.build_loss)
    sys.modules["mmdet.models"].dense_heads = _module("mmdet.models.dense_heads", DETRHead=dh.DETRHead)
    _module("mmdet.models.utils", LearnedPositionalEncoding=pe.LearnedPositionalEncoding)
    _module("mmdet.models.utils.builder", TRANSFORMER=transformer_reg)
    _module("mmdet.models.utils.transformer", inverse_sigmoid=mt.inverse_sigmoid)
    _module("mmdet.core")
    _module("mmdet.core.bbox")
    _module("mmdet.core.bbox.transforms")
    _module("mmdet3d")
    _module("mmdet3d.core")
    _module("mmdet3d.core.bbox")
    _module("mmdet3d.core.bbox.coders")
    _module("mmdet3d.models")
    _module("mmdet3d.models.builder", build_loss=mb.build_loss)
    _module("mmdet3d.models.detectors")
    _module("mmdet3d.models.detectors.mvx_two_stage")
    stubbed = []
    for name in ("matplotlib", "matplotlib.pyplot"):
        try:
            importlib.import_module(name)
        except ImportError:
            _module(name)
            stubbed.append(name)
    return {"shadows": shadows, "stubbed": stubbed, "btr": btr, "mb": mb,
            "aliases": ["mmcv.cnn", "mmcv.cnn.bricks.*", "mmcv.runner(.base_module)", "mmdet.*", "mmdet3d.*", "shadow registries"]}


def _package(name: str, path: Path) -> None:
    if name not in sys.modules:
        mod = types.ModuleType(name)
        mod.__path__ = [str(path)]
        sys.modules[name] = mod


def import_official(repo: Path, lib: Path) -> dict:
    """SSR's head / transformer / modules from the pinned checkout, unmodified (once per process)."""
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
    for sub in ("SSR", "SSR.utils", "core", "core.bbox", "models", "models.utils"):
        _package(f"projects.mmdet3d_plugin.{sub}", plugin.joinpath(*sub.split(".")))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        trans = importlib.import_module("projects.mmdet3d_plugin.SSR.SSR_transformer")
        head = importlib.import_module("projects.mmdet3d_plugin.SSR.SSR_head")
    for mod in (trans, head):
        if not str(mod.__file__).startswith(str(repo)):
            raise RuntimeError(f"{mod.__name__} imported from {mod.__file__}, not {repo}")
    patched = []
    for name, mod in list(sys.modules.items()):  # the SSR modules bind the compiled-op Function names at import
        if not name.startswith("projects.mmdet3d_plugin") or not isinstance(mod, types.ModuleType):
            continue
        for attr in ("MultiScaleDeformableAttnFunction_fp32", "MultiScaleDeformableAttnFunction_fp16",
                     "MultiScaleDeformableAttnFunction"):
            if attr in vars(mod) and name != "projects.mmdet3d_plugin.SSR.modules.multi_scale_deformable_attn_function":
                setattr(mod, attr, V._TorchMSDA)
                patched.append(f"{name}.{attr}")
    _IMPORTED.clear()
    _IMPORTED.update({"key": key, "head": head, "trans": trans, "shim": shim, "msda_patched": len(patched),
                      "stubbed_modules": imp["stubbed_modules"] + shim["stubbed"], "aliases": shim["aliases"], "lib": imp})
    return _IMPORTED


@contextlib.contextmanager
def shadow_builders(shim: dict):
    """Swap SSR's shadow registries into the merged transformer builders while the model is built."""
    btr = shim["btr"]
    saved = {n: getattr(btr, n) for n in _REG_NAMES}
    try:
        for n in _REG_NAMES:
            setattr(btr, n, shim["shadows"][n])
        yield
    finally:
        for n, v in saved.items():
            setattr(btr, n, v)


def model_config(repo: Path) -> dict:
    """The `model` dict of the official config (plain Python). pretrained=None: no ImageNet download."""
    ns: dict = {}
    exec(compile((Path(repo) / CONFIG_FILE).read_text(), str(CONFIG_FILE), "exec"), ns)
    cfg = copy.deepcopy(ns["model"])
    cfg["pretrained"] = None
    return cfg


class HeadShell(nn.Module):
    """SSRHead's tensors under SSRHead's names, without SSRHead.__init__ (a DETRHead that builds losses / assigners).
    The attributes are the ones SSRHead._init_layers and SSRHead.forward read, set the way SSRHead.__init__ sets them
    (defaults of the signature + the config); the layers are built by SSRHead._init_layers itself."""

    def __init__(self, cfg: dict, imp: dict) -> None:
        super().__init__()
        head = imp["head"]
        trans = imp["trans"]
        c = {k: v for k, v in cfg.items() if k != "type"}
        sig = {"bev_h": 30, "bev_w": 30, "fut_ts": 6, "fut_mode": 6, "num_scenes": 16, "ego_fut_mode": 3, "num_reg_fcs": 2}
        for k, v in sig.items():
            setattr(self, k, c.get(k, v))
        self.fp16_enabled = False
        self.latent_decoder, self.way_decoder = c["latent_decoder"], c["way_decoder"]
        self.ego_lcf_feat_idx, self.valid_fut_ts = c["ego_lcf_feat_idx"], c["valid_fut_ts"]
        if c["ego_his_encoder"] is not None or c["ego_lcf_feat_idx"] is not None:
            raise RuntimeError("unexpected SSR config: ego_his_encoder / ego_lcf_feat_idx must be None (no ego status)")
        self.traj_num_cls = 1 if dict(head_default_loss_traj_cls(c))["use_sigmoid"] else 2
        self.with_box_refine, self.as_two_stage = c["with_box_refine"], c["as_two_stage"]
        self.code_size, self.map_code_size = 10, c["map_code_size"]
        self.pc_range = c["bbox_coder"]["pc_range"]
        self.real_w, self.real_h = self.pc_range[3] - self.pc_range[0], self.pc_range[4] - self.pc_range[1]
        self.map_query_embed_type, self.map_num_vec = c["map_query_embed_type"], c["map_num_vec"]
        self.map_num_pts_per_vec = c["map_num_pts_per_vec"]
        self.map_cls_out_channels = c["map_num_classes"] if c["loss_map_cls"]["use_sigmoid"] else c["map_num_classes"] + 1
        self.num_classes, self.num_query = c["num_classes"], c["num_query"]
        self.cls_out_channels = self.num_classes if c["loss_cls"]["use_sigmoid"] else self.num_classes + 1
        tcfg = {k: v for k, v in c["transformer"].items() if k != "type"}
        self.transformer = trans.SSRPerceptionTransformer(**tcfg)
        self.embed_dims = self.transformer.embed_dims
        self.code_weights = nn.Parameter(torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.2],
                                                      requires_grad=False), requires_grad=False)
        self.map_code_weights = nn.Parameter(torch.tensor(c["map_code_weights"], requires_grad=False), requires_grad=False)
        self.positional_encoding = imp["lib_pe"](**{k: v for k, v in c["positional_encoding"].items() if k != "type"})
        head.SSRHead._init_layers(self)  # the official layer construction (clones, embeddings, TokenLearner, decoders)
        self._forward = head.SSRHead.forward


def head_default_loss_traj_cls(c: dict) -> dict:
    return c.get("loss_traj_cls", dict(type="FocalLoss", use_sigmoid=True, gamma=2.0, alpha=0.25, loss_weight=0.8))


class SsrNet(nn.Module):
    """SSR.extract_img_feat (no grid mask in eval) + the head, under the detector's names: img_backbone, img_neck,
    pts_bbox_head, latent_world_model. forward() takes the images, the metas (calibration, CAN bus), the previous BEV and
    the command: nothing else."""

    def __init__(self, cfg: dict, imp: dict, shim: dict) -> None:
        super().__init__()
        mb = shim["mb"]
        imp = {**imp, "lib_pe": importlib.import_module("mmcv.models.utils.positional_encoding").LearnedPositionalEncoding}
        self.img_backbone = mb.build_backbone({k: v for k, v in cfg["img_backbone"].items()})
        self.img_neck = mb.build_neck(cfg["img_neck"])
        # SSR.py builds `tokenfuser` (world-model ballast, unused at test time) on the detector; its keys are in the checkpoint
        self.tokenfuser = sys.modules["projects.mmdet3d_plugin.SSR.tokenlearner"].TokenFuser(16, 256)
        with shadow_builders(shim):
            self.pts_bbox_head = HeadShell(cfg["pts_bbox_head"], imp)
            self.latent_world_model = shim["btr"].build_transformer_layer_sequence(cfg["latent_world_model"])

    def features(self, images: torch.Tensor) -> list[torch.Tensor]:
        b, n, c, h, w = images.shape
        feats = self.img_neck(self.img_backbone(images.reshape(b * n, c, h, w)))
        return [f.view(b, n, *f.shape[1:]) for f in feats]

    def forward(self, images: torch.Tensor, metas: list[dict], prev_bev, cmd: torch.Tensor | None, only_bev: bool = False):
        head = self.pts_bbox_head
        return head._forward(head, self.features(images), metas, prev_bev=prev_bev, only_bev=only_bev, cmd=cmd)


def build_model(repo: Path, lib: Path) -> tuple[SsrNet, dict, dict]:
    imp = import_official(repo, lib)
    cfg = model_config(repo)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SsrNet(cfg, imp, imp["shim"])
    return model, cfg, imp


def load_model(repo: Path, lib: Path, ckpt_path: Path, log=print) -> tuple[SsrNet, dict]:
    size = Path(ckpt_path).stat().st_size
    if size != CKPT_BYTES:
        raise RuntimeError(f"{ckpt_path} is {size} bytes, expected exactly {CKPT_BYTES}")
    sha = L.sha256_file(ckpt_path)
    log(f"ssr checkpoint {CKPT_FILE}: {size} bytes, sha256 {sha} (no published digest: record this value)")
    if CKPT_SHA256 and sha != CKPT_SHA256:
        raise RuntimeError(f"{ckpt_path} sha256 {sha} != {CKPT_SHA256}")
    model, cfg, imp = build_model(repo, lib)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = blob["state_dict"]
    check_strict(L.shapes_of(model.state_dict()), L.shapes_of(state), "SSR checkpoint vs model built from the official code")
    check_strict(committed_index(), L.shapes_of(state), "SSR checkpoint vs the Range-read index (ckpt_shapes/ssr.json)")
    model.load_state_dict(state, strict=True)
    model.float().eval()
    head = model.pts_bbox_head
    if (head.bev_h, head.bev_w, head.ego_fut_mode, head.fut_ts) != (BEV_H, BEV_W, 3, NUM_POSES):
        raise RuntimeError("unexpected SSR head (bev size / ego_fut_mode / fut_ts)")
    meta = blob.get("meta", {}) or {}
    info = {"weights_matched": f"{len(state)}/{len(model.state_dict())}", "checkpoint_bytes": size, "checkpoint_sha256": sha,
            "params": int(sum(p.numel() for p in model.parameters())), "config": str(CONFIG_FILE),
            "ckpt_epoch": meta.get("epoch"), "ckpt_iter": meta.get("iter"), "ckpt_exp": meta.get("exp_name"),
            "stubbed_modules": imp["stubbed_modules"], "aliases": imp["aliases"],
            "msda": f"mmcv multi_scale_deformable_attn_pytorch in chunks ({imp['msda_patched']} SSR entry points)"}
    return model, info


# ---------------------------------------------------------------- inputs
def lidar2img_all() -> list[np.ndarray]:
    """K' (rendered intrinsics = nuScenes K x 0.4) @ inv(cam2ego) @ lidar2ego, in VAD's camera order."""
    return L.lidar2img_all()


def image_tensor(frame: dict) -> torch.Tensor:
    return L.image_tensor(frame)


def metas_for(can_bus: np.ndarray, lidar2img: list[np.ndarray]) -> list[dict]:
    """The only metas SSR's encoder / transformer read: lidar2img, img_shape (the scaled, unpadded size) and can_bus."""
    return [{"lidar2img": [np.asarray(m, dtype=np.float64) for m in lidar2img], "img_shape": [(IMG_H, IMG_W, 3)] * len(CAMS),
             "pad_shape": [(PAD_H, IMG_W, 3)] * len(CAMS), "can_bus": np.array(can_bus, dtype=np.float64)}]


def command_tensor(idx: int) -> torch.Tensor:
    return V.command_tensor(idx)  # (1, 1, 1, 3): the head reads cmd[0, 0, 0]


def forward(model: SsrNet, images: list[torch.Tensor], can_buses: list[np.ndarray], lidar2img: list[np.ndarray],
            cmd: int) -> tuple[torch.Tensor, dict]:
    """SSR.forward_test over one scene (oldest first): prev_bev and the can_bus translation / angle deltas exactly as the
    official loop carries them; the current frame's plan for `cmd`, as (1, 6, 2) LiDAR-frame positions."""
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    ego_cmd = command_tensor(cmd).to(device)
    prev_bev, prev_pos, prev_angle, outs = None, 0.0, 0.0, None
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, (img, cb) in enumerate(zip(images, can_buses)):
            cb = np.array(cb, dtype=np.float64)
            tmp_pos, tmp_angle = cb[:3].copy(), float(cb[-1])
            if prev_bev is not None:
                cb[:3] -= prev_pos
                cb[-1] -= prev_angle
            else:
                cb[-1], cb[:3] = 0.0, 0.0
            last = i == len(images) - 1
            res = model(img.to(device), metas_for(cb, lidar2img), prev_bev, ego_cmd if last else None, only_bev=not last)
            prev_bev, prev_pos, prev_angle = (res if not last else res["bev_embed"]), tmp_pos, tmp_angle
            if last:
                outs = res
    preds = outs["ego_fut_preds"].detach().float().cpu()  # (1, 3, 6, 2) offsets
    if preds.shape != (1, 3, NUM_POSES, 2) or not torch.isfinite(preds).all():
        raise RuntimeError(f"SSR ego_fut_preds {tuple(preds.shape)} or non-finite")
    paths = preds[0].cumsum(dim=-2)
    extra = {"vad_command": V.VAD_NAMES[cmd],
             "branch_end_lidar_xy": {V.VAD_NAMES[i]: [round(float(v), 3) for v in paths[i, -1]] for i in range(3)}}
    if cuda:
        extra["cuda_max_mem_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
    return paths[cmd][None], extra


class SsrAdapter(Adapter):
    def prepare_preprocess(self) -> None:
        """preprocess() is pure numpy / torch (rig, can_bus, normalisation); nothing to fetch."""

    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "SSR")
        self.lib = V.ensure_lib(self.cache / "bench2drivezoo-vad")
        self.ckpt = ensure_weights(self.cache / "weights" / SPEC.weights[0].subdir)

    def load(self) -> None:
        self.model, info = load_model(self.repo, self.lib, self.ckpt)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, "checkpoint": CKPT_FILE, "repo_sha": REPO_SHA, "lib_repo": V.LIB_REPO, "lib_sha": V.LIB_SHA,
                     "device": f"{self.device} fp32", "queue": QUEUE,
                     "inputs": "6 cameras + camera calibration + the rover's own CAN bus (as vad) + 3-way command "
                               "(no target point, no centreline value)",
                     "plan": "ego_fut_preds[command].cumsum (planning head only); heading derived_tangent",
                     "command_map": "navsim right->Right, left->Left, straight/unknown->Straight"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        if len(frames) != QUEUE or len(ego["can_bus_frames"]) < QUEUE:
            raise ValueError(f"SSR needs {QUEUE} frames and CAN-bus snapshots, got {len(frames)} / {len(ego['can_bus_frames'])}")
        snaps = ego["can_bus_frames"][-QUEUE:]
        return {"images": [image_tensor(fr) for fr in frames],
                "can_bus": torch.tensor(np.stack([V.can_bus_vector(f, ego["gravity"]) for f in snaps])),
                "lidar2img": torch.tensor(np.stack(lidar2img_all())),
                "command": torch.tensor([V.vad_command(ego["command"])])}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        if set(inputs) != set(INPUT_KEYS):
            raise RuntimeError(f"SSR inputs {sorted(inputs)}, expected {sorted(INPUT_KEYS)}")
        return forward(self.model, inputs["images"], [row.numpy().astype(np.float64) for row in inputs["can_bus"]],
                       [m.numpy() for m in inputs["lidar2img"]], int(inputs["command"][0]))

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=V.lidar_to_plan(raw), dt=DT, frame="navsim_ego", heading_source="derived_tangent")

    def single(self) -> dict:
        """MODE=single: one forward on three identical gradient frames, Straight, at rest (CAN bus: no motion)."""
        self.open()
        grad = np.linspace(50, 200, IMG_W, dtype=np.float64)[None, :, None].repeat(IMG_H, 0).repeat(3, 2)
        frame = {n: grad.astype(np.uint8) for n in CAMS}
        snap = {"pos": [0.0, 0.0, 0.0], "yaw": 0.0, "pitch": 0.0, "roll": 0.0, "vel": [0.0, 0.0], "acc": [0.0, 0.0],
                "yaw_rate": 0.0}
        can = [V.can_bus_vector(snap, 9.81)] * QUEUE
        raw, extra = forward(self.model, [image_tensor(frame)] * QUEUE, can, lidar2img_all(), V.VAD_STRAIGHT)
        trajectory = V.lidar_to_plan(raw)
        return {"state": "loaded", **self.info, "input": "gradient 640x360 images x 6 cameras x 3 frames, Straight, at rest",
                "poses": int(trajectory.shape[1]), "first_pose": [round(float(x), 4) for x in trajectory[0, 0]],
                "last_pose": [round(float(x), 4) for x in trajectory[0, -1]], **extra,
                "command": legacy_single_command(trajectory)}
