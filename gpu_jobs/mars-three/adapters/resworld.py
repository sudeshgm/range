"""ResWorld (Temporal Residual World Model for End-to-End Autonomous Driving; Zhang et al., ICLR 2026,
arXiv 2602.10884), the official nuScenes checkpoint: mengtan00/ResWorld @a5ae9730, config
projects/configs/resworld/resworld_config.py, resworld.pth from the README's Google Drive link
(323,621,057 B, sha256 3a605c0d..., 704 tensors, 80.8M params). CPU/GPU FP32.

Official test path (PrepareImageInputs(sequential=True) test pipeline + ResWorld.forward_test) -> this adapter:
  images  6 nuScenes cameras in BEVDet order CAM_FRONT_LEFT, CAM_FRONT, CAM_FRONT_RIGHT, CAM_BACK_LEFT, CAM_BACK,
          CAM_BACK_RIGHT; PIL resize 1600x900 -> 704x396 (x 0.44), crop the top 140 rows -> 704x256; mmlabNormalize
          (mean 123.675, 116.28, 103.53, std 58.395, 57.12, 57.375, to_rgb=True on the PIL RGB array, i.e. the
          channels are swapped exactly as upstream does). 3 keyframes (current, t-1, t-2; 0.5 s apart), stored
          camera-major: [cam0 t, cam0 t-1, cam0 t-2, cam1 t, ...].
  geom    img_inputs = (imgs, sensor2ego, ego2global, intrin, post_rot, post_tran, bda=I): sensor2ego = the rendered
          camera -> nuScenes ego (x forward, y left); ego2global from the rover's own pose snapshot; intrin = the
          original nuScenes K; post_rot = diag(0.44, 0.44, 1), post_tran = (0, -140, 0), as img_transform computes.
  can_bus 18-value nuScenes CAN bus per keyframe [curr, t-1, t-2] (adapters/vad.can_bus_vector), made relative as
          PrepareImageInputs does: curr -= t-1, t-1 -= t-2 (translation xyz and yaw angle), t-2 position / angle = 0.
  model   ResNet-50 (stages 3-4) + CustomFPN -> RCSample (camera-aware depth, grid_sample view transform) -> pre_process
          -> per-frame BEV, 3 frames stacked on the batch dim -> BEV encoder -> ResWorldHead: CAN-bus SE gate, fusion
          conv over the 3 frames, navigation-command SE gate, TokenLearner (16 tokens) latent decoder, waypoint decoder
          (3 modes x 6), temporal-residual tokens (frame differences) -> residual latent decoder conditioned on the
          initial plan (action_mln) -> TokenFuser predicted BEV -> deformable col_attn -> ego_fut_decoder.
  output  ego_fut_preds[cmd].cumsum(-2): 6 positions 0.5 s apart in the nuScenes LiDAR frame (x right, y forward).

FAIRNESS: the head reads bev feats, can_bus and the 3-way command only (ego_lcf_feat_idx=None; ego_his_trajs is not an
argument of the test path that reaches the head). can_bus / ego2global are the rover's OWN simulated pose and motion
(EgoTrack.can_frame, as vad / ssr / genad). No target / goal / route / centreline value, no LiDAR.

Runtime library: ResWorld's own modules (bevdet.py, rcsample.py, custom_module.py, tokenlearner.py, resworld_head.py,
resworld.py) are imported unmodified from the pinned checkout. Their mmcv 1.4 / mmdet 2.14 / mmdet3d 0.17 names are
alias modules onto the Bench2DriveZoo merged pure-Python mmcv that VAD / SSR use (adapters/vad.import_official and
ensure_lib; compiled-op-free, pure-PyTorch MSDA). ResWorld's CustomTransformerDecoder has the same name as VAD's; it is
registered with force only while the module imports and VAD's entry is put back, so other adapters are unaffected.
The detector's CenterPoint base class and the metric module (metric_stp3: nuscenes / skimage / scipy imports, used only
for evaluation) are not needed: Net builds the sub-modules under the checkpoint's names and runs the official
ResWorld.extract_img_feat and ResWorldHead.forward. 704/704 checkpoint tensors match strictly.
"""
from __future__ import annotations

import copy
import importlib
import math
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

SPEC = registry.get("resworld")
REPO = SPEC.repo
REPO_SHA = SPEC.repo_sha
CONFIG_FILE = Path("projects/configs/resworld/resworld_config.py")
PLUGIN = Path("projects/mmdet3d_plugin")
CKPT_FILE = SPEC.weights[0].files[0]
CKPT_BYTES = 323_621_057
CKPT_SHA256 = dict(SPEC.weights[0].known_sha256)[CKPT_FILE]
WEIGHTS_EXPECTED = 704

CHANNELS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")
CAMS = tuple(c.name for c in SPEC.cams)
SCALE = 0.44
IMG_W, IMG_H, CROP_TOP = 704, 256, 140
QUEUE = SPEC.history_frames  # 3 keyframes: current, t-1, t-2
NUM_POSES = SPEC.plan.poses
DT = SPEC.plan.dt
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
INPUT_KEYS = ("images", "sensor2ego", "ego2global", "can_bus", "command")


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
        raise SystemExit(f"ResWorld HEAD {V._git_sha(dest)} is not {REPO_SHA}")
    return dest


def ensure_weights(folder: Path) -> Path:
    path = folder / CKPT_FILE
    if not path.is_file():
        raise FileNotFoundError(f"ResWorld weight missing: {path}. Run ROVER=resworld bash "
                                "gpu_jobs/mars-three/download_weights.sh first.")
    size = path.stat().st_size
    if size != CKPT_BYTES:
        raise RuntimeError(f"ResWorld weight {path} is {size} bytes, expected exactly {CKPT_BYTES}")
    return path


# ---------------------------------------------------------------- import shim
_IMPORTED: dict = {}


def _real(name: str, **attrs) -> types.ModuleType:
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    return mod


def _package(name: str, path: Path) -> None:
    if name not in sys.modules:
        mod = types.ModuleType(name)
        mod.__path__ = [str(path)]
        sys.modules[name] = mod


def _public(mod) -> dict:
    return {k: v for k, v in vars(mod).items() if not k.startswith("__")}


def import_official(repo: Path, lib: Path) -> dict:
    key = (str(Path(repo).resolve()), str(Path(lib).resolve()))
    if _IMPORTED.get("key") == key:
        return _IMPORTED
    repo = Path(repo).resolve()
    imp = V.import_official(lib)
    mb = importlib.import_module("mmcv.models.builder")
    br = importlib.import_module("mmcv.models.bricks")
    breg = importlib.import_module("mmcv.models.bricks.registry")
    btr = importlib.import_module("mmcv.models.bricks.transformer")
    bm = importlib.import_module("mmcv.models.backbones.base_module")
    resnet = importlib.import_module("mmcv.models.backbones.resnet")
    wi = importlib.import_module("mmcv.models.utils.weight_init")
    fp16 = importlib.import_module("mmcv.utils.fp16_utils")
    msda = importlib.import_module("mmcv.ops.multi_scale_deform_attn")
    mmcv = sys.modules["mmcv"]
    mmcv.ConfigDict = sys.modules["mmcv.utils"].ConfigDict
    reg = _real("mmcv.cnn.bricks.registry", **_public(breg))
    tr = _real("mmcv.cnn.bricks.transformer", **_public(btr))
    cnn = _real("mmcv.cnn", Linear=nn.Linear, ConvModule=br.ConvModule, build_conv_layer=br.build_conv_layer,
                build_norm_layer=br.build_norm_layer, build_activation_layer=br.build_activation_layer,
                bias_init_with_prob=wi.bias_init_with_prob, xavier_init=wi.xavier_init, constant_init=wi.constant_init)
    cnn.bricks = _real("mmcv.cnn.bricks", registry=reg, transformer=tr, ConvModule=br.ConvModule)
    _real("mmcv.cnn.bricks.conv_module", ConvModule=br.ConvModule)
    mmcv.cnn = cnn
    runner = sys.modules["mmcv.runner"]
    runner.BaseModule = bm.BaseModule
    runner.force_fp32, runner.auto_fp16 = fp16.force_fp32, fp16.auto_fp16
    _real("mmcv.ops.multi_scale_deform_attn", MultiScaleDeformableAttention=msda.MultiScaleDeformableAttention,
          multi_scale_deformable_attn_pytorch=msda.multi_scale_deformable_attn_pytorch)
    _real("mmdet")
    _real("mmdet.models", DETECTORS=mb.MODELS, HEADS=mb.MODELS, BACKBONES=mb.MODELS, build_loss=mb.build_loss)
    _real("mmdet.models.backbones")
    _real("mmdet.models.backbones.resnet", ResNet=resnet.ResNet, BasicBlock=resnet.BasicBlock,
          Bottleneck=resnet.Bottleneck)
    _real("mmdet.models.dense_heads", DETRHead=object)
    _real("mmdet3d")
    _real("mmdet3d.models", builder=mb)
    _real("mmdet3d.models.builder", NECKS=mb.MODELS, BACKBONES=mb.MODELS, build_loss=mb.build_loss)
    _real("mmdet3d.models.detectors")
    _real("mmdet3d.models.detectors.centerpoint", CenterPoint=nn.Module)
    _real("mmdet3d.core")
    _real("mmdet3d.core.bbox")
    _real("mmdet3d.core.bbox.coders", build_bbox_coder=None)

    for name in [m for m in sys.modules if m == "projects" or m.startswith("projects.")]:
        del sys.modules[name]
    plugin = repo / PLUGIN
    _package("projects", repo / "projects")
    _package("projects.mmdet3d_plugin", plugin)
    for sub in ("resworld", "resworld.modules", "models", "models.utils"):
        _package(f"projects.mmdet3d_plugin.{sub}", plugin.joinpath(*sub.split(".")))
    for n in ("projects.mmdet3d_plugin.resworld.planner", "projects.mmdet3d_plugin.resworld.planner.metric_stp3"):
        m = types.ModuleType(n)
        m.PlanningMetric = object
        m.__path__ = []
        sys.modules[n] = m

    tls = breg.TRANSFORMER_LAYER_SEQUENCE
    prev = tls.module_dict.get("CustomTransformerDecoder")
    orig_register = tls._register_module

    def force_register(module_class, module_name=None, force=False):
        return orig_register(module_class, module_name, True)

    tls._register_module = force_register
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            importlib.import_module("projects.mmdet3d_plugin.resworld.custom_module")
            bd = importlib.import_module("projects.mmdet3d_plugin.resworld.bevdet")
            hd = importlib.import_module("projects.mmdet3d_plugin.resworld.resworld_head")
            rw = importlib.import_module("projects.mmdet3d_plugin.resworld.resworld")
    finally:
        tls._register_module = orig_register
        if prev is not None:
            tls.module_dict["CustomTransformerDecoder"] = prev
    for mod in (bd, hd, rw):
        if not str(mod.__file__).startswith(str(repo)):
            raise RuntimeError(f"{mod.__name__} imported from {mod.__file__}, not {repo}")
    _IMPORTED.clear()
    _IMPORTED.update({"key": key, "bd": bd, "hd": hd, "rw": rw, "mb": mb, "lib": imp})
    return _IMPORTED


def model_config(repo: Path) -> dict:
    ns: dict = {}
    exec(compile((Path(repo) / CONFIG_FILE).read_text(), str(CONFIG_FILE), "exec"), ns)
    cfg = copy.deepcopy(ns["model"])
    cfg["pretrained"] = None
    return cfg


def build_net(imp: dict, cfg: dict) -> nn.Module:
    mb, hd, rw = imp["mb"], imp["hd"], imp["rw"]

    class Net(rw.ResWorld):
        """ResWorld's sub-modules under the checkpoint names, without CenterPoint.__init__."""

        def __init__(self, c: dict) -> None:
            nn.Module.__init__(self)
            self.img_backbone = mb.build_backbone(c["img_backbone"])
            self.with_img_neck = True
            self.img_neck = mb.build_neck(c["img_neck"])
            self.img_view_transformer = mb.build_neck(c["img_view_transformer"])
            self.img_bev_encoder_backbone = mb.build_backbone(c["img_bev_encoder_backbone"])
            self.img_bev_encoder_neck = mb.build_neck(c["img_bev_encoder_neck"])
            self.pre_process = c.get("pre_process") is not None
            if self.pre_process:
                self.pre_process_net = mb.build_backbone(c["pre_process"])
            self.align_after_view_transfromation = c["align_after_view_transfromation"]
            self.num_frame = c["num_adj"] + 1
            self.with_prev = True
            self.grid = None
            self.pts_bbox_head = hd.ResWorldHead(**{k: v for k, v in c["pts_bbox_head"].items() if k != "type"})
            self.fp16_enabled = False

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = Net(cfg)
    if net.pts_bbox_head.ego_lcf_feat_idx is not None or net.num_frame != QUEUE:
        raise RuntimeError("unexpected ResWorld config (ego_lcf_feat_idx / num_frames)")
    return net


def load_model(repo: Path, lib: Path, ckpt_path: Path, check_sha: bool = True) -> tuple[nn.Module, dict]:
    size = Path(ckpt_path).stat().st_size
    if size != CKPT_BYTES:
        raise RuntimeError(f"{ckpt_path} is {size} bytes, expected {CKPT_BYTES}")
    digest = V.sha256_file(ckpt_path)
    if check_sha and digest != CKPT_SHA256:
        raise RuntimeError(f"{ckpt_path} sha256 {digest} is not {CKPT_SHA256}")
    imp = import_official(repo, lib)
    model = build_net(imp, model_config(repo))
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = blob["state_dict"] if "state_dict" in blob else blob
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if missing or unexpected or wrong or len(state) != WEIGHTS_EXPECTED:
        raise RuntimeError(f"ResWorld checkpoint matched badly: {len(state)} tensors, missing {len(missing)} "
                           f"{missing[:6]}, unexpected {len(unexpected)} {unexpected[:6]}, wrong shape {len(wrong)}")
    model.load_state_dict(state, strict=True)
    model.float().eval()
    info = {"weights_matched": f"{len(state)}/{len(own)}",
            "params": int(sum(p.numel() for p in model.parameters())),
            "checkpoint_sha256": digest, "config": str(CONFIG_FILE)}
    return model, info


# ---------------------------------------------------------------- inputs
def normalize(img: np.ndarray) -> torch.Tensor:
    """RGB uint8 (256, 704, 3) -> (3, 256, 704): upstream mmlabNormalize (to_rgb=True on a PIL RGB array)."""
    if img.shape != (IMG_H, IMG_W, 3) or img.dtype != np.uint8:
        raise ValueError(f"ResWorld image {img.shape} {img.dtype}, expected ({IMG_H}, {IMG_W}, 3) uint8")
    x = img[:, :, ::-1].astype(np.float32)  # cv2.cvtColor(RGB, COLOR_BGR2RGB) == channel swap
    x = (x - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def image_stack(frames: list[dict[str, np.ndarray]]) -> torch.Tensor:
    """frames oldest first -> (1, 18, 3, 256, 704), camera-major with [current, t-1, t-2] inside each camera."""
    order = list(reversed(frames[-QUEUE:]))  # current, t-1, t-2
    out = [normalize(f[name]) for name in CAMS for f in order]
    return torch.stack(out)[None]


def sensor2ego_all() -> np.ndarray:
    return np.stack([V.cam2ego(c) for c in SPEC.cams])  # (6, 4, 4)


def intrinsics_all() -> np.ndarray:
    out = []
    for ch in CHANNELS:
        _, _, _, _, _, _, fx, fy, cx, cy = registry.NUSCENES_RIG[ch]
        k = np.eye(3)
        k[0, 0], k[1, 1], k[0, 2], k[1, 2] = fx, fy, cx, cy
        out.append(k)
    return np.stack(out)


def ego2global(snap: dict) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = V.rot_matrix(V.quaternion_wxyz(snap["yaw"], snap["pitch"], snap["roll"]))
    m[:3, 3] = snap["pos"]
    return m


def relative_can_bus(snaps_current_first: list[dict], gravity: float) -> np.ndarray:
    cb = np.stack([V.can_bus_vector(s, gravity) for s in snaps_current_first]).astype(np.float64)
    cb[:-1, :3] -= cb[1:, :3]
    cb[:-1, -1] -= cb[1:, -1]
    cb[-1, :3] = 0
    cb[-1, -1] = 0
    return cb


def build_inputs(frames: list[dict[str, np.ndarray]], ego: dict) -> dict:
    if len(frames) < QUEUE:
        raise RuntimeError(f"ResWorld needs {QUEUE} frames, got {len(frames)}")
    snaps = ego.get("can_bus_frames") or []
    if len(snaps) < QUEUE:
        raise RuntimeError(f"ResWorld needs {QUEUE} ego can_bus_frames, got {len(snaps)}")
    snaps_cf = list(reversed(snaps[-QUEUE:]))  # current, t-1, t-2
    s2e = sensor2ego_all()
    k = intrinsics_all()
    e2g = [ego2global(s) for s in snaps_cf]
    n = len(CAMS) * QUEUE
    return {
        "images": image_stack(frames),
        "sensor2ego": torch.tensor(np.stack([s2e[c] for c in range(len(CAMS)) for _ in range(QUEUE)])).float()[None],
        "ego2global": torch.tensor(np.stack([e2g[t] for _ in range(len(CAMS)) for t in range(QUEUE)])).float()[None],
        "can_bus": torch.tensor(relative_can_bus(snaps_cf, ego["gravity"])).float()[None],
        "command": torch.tensor([V.vad_command(ego["command"])]),
    }


def geometry() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    k = torch.tensor(intrinsics_all()).float()
    intrins = torch.stack([k[c] for c in range(len(CAMS)) for _ in range(QUEUE)])[None]
    pr = torch.eye(3)
    pr[0, 0] = pr[1, 1] = SCALE
    pt = torch.tensor([0.0, -float(CROP_TOP), 0.0])
    n = len(CAMS) * QUEUE
    return intrins, pr[None, None].repeat(1, n, 1, 1), pt[None, None].repeat(1, n, 1)


def forward(model: nn.Module, inputs: dict) -> tuple[torch.Tensor, dict]:
    if set(inputs) != set(INPUT_KEYS):
        raise RuntimeError(f"ResWorld inputs {sorted(inputs)}, expected {sorted(INPUT_KEYS)}")
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    intrins, post_rots, post_trans = geometry()
    img_inputs = [inputs["images"].to(device), inputs["sensor2ego"].to(device), inputs["ego2global"].to(device),
                  intrins.to(device), post_rots.to(device), post_trans.to(device), torch.eye(3, device=device)[None]]
    can_bus = inputs["can_bus"].to(device)
    cmd_idx = int(inputs["command"][0])
    cmd = V.command_tensor(cmd_idx).to(device)
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        feats, _, _ = model.extract_feat(None, img=img_inputs, img_metas=[{}])
        outs = model.pts_bbox_head([feats[0], can_bus], [{}], cmd=cmd)
    preds = outs["ego_fut_preds"].detach().float().cpu()  # (1, 3, 6, 2) offsets
    if preds.shape != (1, 3, NUM_POSES, 2) or not torch.isfinite(preds).all():
        raise RuntimeError(f"ResWorld ego_fut_preds {tuple(preds.shape)} or non-finite")
    paths = preds[0].cumsum(dim=-2)
    extra = {"resworld_command": V.VAD_NAMES[cmd_idx],
             "branch_end_lidar_xy": {V.VAD_NAMES[i]: [round(float(v), 3) for v in paths[i, -1]] for i in range(3)}}
    if cuda:
        extra["cuda_max_mem_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
    return paths[cmd_idx][None], extra


class ResworldAdapter(Adapter):
    def prepare_preprocess(self) -> None:
        """preprocess() is pure numpy / torch; nothing to fetch."""

    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "resworld")
        self.lib = V.ensure_lib(self.cache / "bench2drivezoo-vad")
        self.ckpt = ensure_weights(self.cache / "weights" / SPEC.weights[0].subdir)

    def load(self) -> None:
        self.model, info = load_model(self.repo, self.lib, self.ckpt)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {
            **info,
            "checkpoint": CKPT_FILE,
            "repo_sha": REPO_SHA,
            "device": f"{self.device} fp32",
            "frames": QUEUE,
            "plan": "ego_fut_preds[command].cumsum; heading derived_tangent",
            "command_map": "navsim right->Right, left->Left, straight/unknown->Straight",
        }

    def preprocess(self, frames: list[dict[str, np.ndarray]], ego: dict) -> dict:
        return build_inputs(frames, ego)

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.model, inputs)

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=V.lidar_to_plan(raw), dt=DT, frame="navsim_ego", heading_source="derived_tangent")

    def single(self) -> dict:
        """MODE=single: one forward on three identical gradient frames, Straight, at rest."""
        self.open()
        grad = np.linspace(50, 200, IMG_W, dtype=np.float64)[None, :, None].repeat(IMG_H, 0).repeat(3, 2)
        frame = {n: grad.astype(np.uint8) for n in CAMS}
        snap = {"pos": [0.0, 0.0, 0.0], "yaw": 0.0, "pitch": 0.0, "roll": 0.0, "vel": [0.0, 0.0], "acc": [0.0, 0.0],
                "yaw_rate": 0.0}
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "can_bus_frames": [dict(snap)] * QUEUE, "gravity": 9.81}
        raw, extra = forward(self.model, build_inputs([frame] * QUEUE, ego))
        trajectory = V.lidar_to_plan(raw)
        return {"state": "loaded", **self.info, "input": "gradient 704x256 images x 6 cameras x 3 frames, Straight, at rest",
                "poses": int(trajectory.shape[1]), "first_pose": [round(float(x), 4) for x in trajectory[0, 0]],
                "last_pose": [round(float(x), 4) for x in trajectory[0, -1]], **extra,
                "command": legacy_single_command(trajectory)}

    def adapter_info(self) -> dict:
        return dict(self.info)
