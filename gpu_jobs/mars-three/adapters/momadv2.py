"""MomADv2 (arXiv:2608.23405), Reliable Temporal Memory for End-to-End Autonomous Driving (SparseDrive +
PureTorchSelectiveSSM planning head, 6 s horizon).

Official code: ADEPT-ORG/MomADv2 @84e67af15e1db50d83cc115851fc432424eba08b.
Official weights: GitHub ADEPT-ORG/MomADv2 checkpoints/MomADv2_small_stage2_6s.pth (351,387,381 B, sha256 f3564059...;
1380 tensors). Confirmed: NextTokenPredictor is only an unused import in motion_planning_head_MomADv2_6s.py, is never
instantiated (asserted in load_model), and has 0 keys in the checkpoint.

Official test path (open_loop/projects/configs/MomADv2_small_stage2_6s.py) -> this adapter:
  cameras   6 nuScenes cameras at 704x256 (SparseDrive rig), 4-keyframe temporal replay.
  command   3-way nuScenes command gt_ego_fut_cmd (Right, Left, Straight).
  model     SparseDrive + Sparse4DHead_roboAD + MotionPlanningHeadMomADv2_6s (FP32, pure-PyTorch deformable
            aggregation and plain softmax attention via adapters/sparsedrive_ops.py; deterministic seed=0).
  output    final_planning (1, 12, 2) in LiDAR frame -> (1, 12, 3) poses at 0.5 s (6.0 s horizon) in NAVSIM ego frame.
"""

from __future__ import annotations

import math
import contextlib
import copy
import importlib
import sys
import tempfile
import types
import warnings
from pathlib import Path

import numpy as np
import torch

import pinned_fetch
import plan as plan_mod
from adapters import sparsedrive as S
from adapters import sparsedrive_ops as O
from adapters import vad as V
from adapters.base import legacy_single_command

REPO = "https://github.com/ADEPT-ORG/MomADv2.git"
REPO_SHA = "84e67af15e1db50d83cc115851fc432424eba08b"
CONFIG_FILE = Path("open_loop/projects/configs/MomADv2_small_stage2_6s.py")
PLUGIN_SUB = Path("open_loop/projects/mmdet3d_plugin")
CKPT_FILE = "MomADv2_small_stage2_6s.pth"
CKPT_BYTES = 351387381
CKPT_SHA256 = "f3564059f4b4807d213a4e71be897937f9a1b4579bb50a18468b43c6d6709e05"
WEIGHTS_EXPECTED = 1380

NUM_POSES = 12
SEED = 0

MODEL_MODULES = (
    "core.box3d",
    "models.attention",
    "models.blocks",
    "models.instance_bank",
    "models.detection3d.detection3d_blocks",
    "models.detection3d.decoder",
    "models.detection3d.detection3d_head",
    "models.detection3d.detection3d_head_roboAD",
    "models.map.map_blocks",
    "models.map.decoder",
    "models.motion.instance_queue",
    "models.motion.mamba_block",
    "models.motion.motion_blocks",
    "models.motion.decoder",
    "models.motion.motion_planning_head",
    "models.motion.motion_planning_head_MomADv2_6s",
    "models.sparsedrive_head",
    "models.sparsedrive",
)

_IMPORTED: dict = {}


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_deps(deps_dir: Path) -> dict:
    import importlib.util, shutil, subprocess
    marker = deps_dir / ".einops_deps_v1"
    if not marker.is_file():
        deps_dir.mkdir(parents=True, exist_ok=True)
        if importlib.util.find_spec("pip") is not None:
            cmd = [sys.executable, "-m", "pip", "install", "--no-deps", "--quiet", "--target", str(deps_dir), "einops==0.8.1", "opencv-python-headless==4.10.0.84", "scipy==1.15.2", "fastdtw==0.3.4"]
        elif shutil.which("uv"):
            cmd = ["uv", "pip", "install", "--python", sys.executable, "--no-deps", "--quiet", "--target", str(deps_dir), "einops==0.8.1", "opencv-python-headless==4.10.0.84", "scipy==1.15.2", "fastdtw==0.3.4"]
        else:
            raise RuntimeError("Neither pip nor uv is available")
        subprocess.run(cmd, check=True)
        marker.write_text("ok\n")
    s = str(deps_dir)
    while s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)
    importlib.invalidate_caches()
    import einops
    return {"torch": torch.__version__, "einops": einops.__version__}


def ensure_weights(folder: Path) -> Path:
    path = folder / CKPT_FILE
    if not (path.is_file() and path.stat().st_size == CKPT_BYTES):
        raise FileNotFoundError(
            f"MomADv2 weight missing or not {CKPT_BYTES} bytes: {path}. "
            "Run ROVER=momadv2 bash gpu_jobs/mars-three/download_weights.sh first."
        )
    return path


def import_official(repo: Path, lib: Path) -> dict:
    key = (str(Path(repo).resolve()), str(Path(lib).resolve()))
    if _IMPORTED.get("key") == key:
        return _IMPORTED
    repo = Path(repo).resolve()
    imp = V.import_official(lib)
    shim = S._install_aliases()
    for name in [m for m in sys.modules if m == "projects" or m.startswith("projects.")]:
        del sys.modules[name]
    plugin = repo / PLUGIN_SUB
    S._package("projects", repo / "open_loop" / "projects")
    S._package("projects.mmdet3d_plugin", plugin)
    for sub in ("core", "datasets", "models", "models.detection3d", "models.map", "models.motion"):
        S._package(f"projects.mmdet3d_plugin.{sub}", plugin.joinpath(*sub.split(".")))
    daf = S._real_module(
        "projects.mmdet3d_plugin.ops.deformable_aggregation",
        DeformableAggregationFunction=types.SimpleNamespace(apply=O.apply),
    )
    if "nuscenes.nuscenes" not in sys.modules:
        ns_pkg = types.ModuleType("nuscenes")
        ns_pkg.__path__ = []
        ns_mod = types.ModuleType("nuscenes.nuscenes")
        class _NuScenesStub:
            def __init__(self, *args, **kwargs):
                pass
            def get(self, table, token):
                # Link synthetic replay frame tokens mars_f0 <- mars_f1 <- mars_f2 <- mars_f3
                if isinstance(token, str) and token.startswith("mars_f"):
                    idx = int(token.split("mars_f", 1)[1])
                    return {"prev": f"mars_f{idx - 1}" if idx > 0 else "", "scene_token": "mars_scene"}
                return {"prev": "", "scene_token": "mars_scene"}
        ns_mod.NuScenes = _NuScenesStub
        ns_pkg.nuscenes = ns_mod
        sys.modules["nuscenes"] = ns_pkg
        sys.modules["nuscenes.nuscenes"] = ns_mod
    mods = {}
    with warnings.catch_warnings(), contextlib.redirect_stdout(sys.stderr):
        warnings.simplefilter("ignore")
        ops = importlib.import_module("projects.mmdet3d_plugin.ops")
        # Import any extra detection3d modules (e.g. sparse4d_head_roboAD) if present
        for m in MODEL_MODULES:
            mods[m] = importlib.import_module(f"projects.mmdet3d_plugin.{m}")
    if ops.deformable_aggregation_function.__module__ != "projects.mmdet3d_plugin.ops" or daf.__name__ not in sys.modules:
        raise RuntimeError("MomADv2 ops not wired to pure-torch DeformableAggregation")
    mods["models.attention"].FlashAttention.forward = O.plain_flash_forward
    _IMPORTED.clear()
    _IMPORTED.update({"key": key, "mods": mods, "ops": ops, "shim": shim, "lib": imp})
    return _IMPORTED


def model_config(repo: Path) -> dict:
    ns: dict = {}
    exec(compile((Path(repo) / CONFIG_FILE).read_text(), str(CONFIG_FILE), "exec"), ns)
    return copy.deepcopy(ns["model"])


class MomADv2Net(S.SparseDriveNet):
    def __init__(self, repo: Path, imp: dict) -> None:
        torch.nn.Module.__init__(self)
        cfg = model_config(repo)
        self.cfg = cfg
        with tempfile.TemporaryDirectory() as d:
            icfg = S.inference_config(cfg, Path(d))
            # MomADv2_small_stage2_6s.pth was trained with SSM only (no flow_matching_head, no ssm_tail_offset_head)
            # and (3, 6, 6, 2) plan_anchor (S.inference_config's default).
            mph = icfg["head"]["motion_plan_head"]
            mph["flow_matching_head"] = None
            mph["use_flow_aux_loss"] = False
            mph["use_flow_decode"] = False
            det = imp["mods"]["models.sparsedrive"].SparseDrive
            self.net = det(**{k: v for k, v in icfg.items() if k != "type"})
            # Disable and remove ssm_tail_offset_* (absent from checkpoint; never runs)
            h = self.net.head.motion_plan_head
            h.use_ssm_tail_offset = False
            if hasattr(h, "ssm_tail_offset_head"):
                del h.ssm_tail_offset_head
            if hasattr(h, "ssm_tail_offset_gate"):
                del h.ssm_tail_offset_gate
        self.net.head.det_head.sampler = S.InferenceSampler()
        self.net.head.map_head.sampler = S.InferenceSampler()


def load_model(repo: Path, lib: Path, ckpt_path: Path) -> tuple[MomADv2Net, dict]:
    imp = import_official(repo, lib)
    with warnings.catch_warnings(), contextlib.redirect_stdout(sys.stderr):
        warnings.simplefilter("ignore")
        model = MomADv2Net(repo, imp)

    # Confirm NextTokenPredictor is never instantiated anywhere in the model.
    for mod in model.modules():
        if type(mod).__name__ == "NextTokenPredictor":
            raise RuntimeError("MomADv2 instantiated NextTokenPredictor (ineligible)")

    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    ntp_keys = [k for k in state if "next_token" in k.lower() or "token_pred" in k.lower()]
    if ntp_keys:
        raise RuntimeError(f"MomADv2 checkpoint unexpectedly contains NextTokenPredictor keys: {ntp_keys[:5]}")

    own = model.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if missing or unexpected or wrong or len(state) != WEIGHTS_EXPECTED:
        raise RuntimeError(
            f"MomADv2 checkpoint mismatch: {len(state)} tensors, missing={len(missing)} {missing[:5]}, "
            f"unexpected={len(unexpected)} {unexpected[:5]}, wrong={len(wrong)} {wrong[:5]}"
        )
    model.load_state_dict(state, strict=True)
    model.float().eval()
    info = {
        "model": "MomADv2 small_stage2_6s (SparseDrive + PureTorchSelectiveSSM, 6s)",
        "weights_matched": f"{len(state)}/{len(own)}",
        "params": int(sum(p.numel() for p in model.parameters())),
        "next_token_predictor_instantiated": False,
        "num_poses": NUM_POSES,
        "dtype": "torch.float32",
        "deformable_aggregation": "pure torch (adapters/sparsedrive_ops.py)",
    }
    return model, info


def forward(model: MomADv2Net, images: list[torch.Tensor], T_globals: list[np.ndarray],
            timestamps: list[float], projection: np.ndarray, cmd: int) -> tuple[torch.Tensor, dict]:
    device = next(model.parameters()).device
    metas = []
    for k, (T, ts) in enumerate(zip(T_globals, timestamps)):
        m = S.metas_for(T, ts, projection, cmd, device)
        m["img_metas"][0]["token"] = f"mars_f{k}"
        metas.append(m)
    model.net.head.motion_plan_head.ssm_memory.clear()
    torch.manual_seed(SEED)
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan, dec = model([im.to(device) for im in images], metas)
    plan = plan.detach().float().cpu()
    if plan.shape != (1, NUM_POSES, 2) or not torch.isfinite(plan).all():
        raise RuntimeError(f"MomADv2 final_planning {tuple(plan.shape)} or non-finite")
    extra = {"vad_command": V.VAD_NAMES[cmd], "temporal": "replay"}
    return plan, extra


def lidar_to_plan_12(raw: torch.Tensor) -> torch.Tensor:
    """(1, 12, 2) future LiDAR-origin positions in LiDAR frame -> (1, 12, 3) NAVSIM ego (rear axle), matching V.lidar_to_plan."""
    if raw.shape != (1, NUM_POSES, 2):
        raise RuntimeError(f"MomADv2 plan {tuple(raw.shape)}, expected (1, {NUM_POSES}, 2)")
    r, t = V.LIDAR2EGO[:3, :3], V.LIDAR2EGO[:3, 3]
    origin = t[:2]
    lidar_ego = [(r @ np.array([x, y, 0.0]) + t)[:2] for x, y in raw[0].double().tolist()]
    heads = V.tangent_heading([[float(p[0] - origin[0]), float(p[1] - origin[1])] for p in lidar_ego])
    out = [[float(p[0] - math.cos(h) * origin[0] + math.sin(h) * origin[1]),
            float(p[1] - math.sin(h) * origin[0] - math.cos(h) * origin[1]), h] for p, h in zip(lidar_ego, heads)]
    return torch.tensor([out], dtype=torch.float32)


class MomADv2Adapter(S.SparseDriveAdapter):
    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "MomADv2")
        self.deps = ensure_deps(self.cache / "pydeps" / self.rover)
        self.lib = V.ensure_lib(self.cache / "bench2drivezoo-vad")
        self.ckpt = ensure_weights(self.cache / "weights" / self.rover)

    def load(self) -> None:
        self.model, info = load_model(self.repo, self.lib, self.ckpt)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, "device": self.device}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(
            self.model,
            inputs["images"],
            [m.numpy() for m in inputs["T_global"]],
            [float(t) for t in inputs["timestamp"]],
            inputs["projection_mat"].numpy(),
            int(inputs["command"][0]),
        )

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=lidar_to_plan_12(raw), dt=S.DT, frame="navsim_ego", heading_source="derived_tangent")

    def single(self) -> dict:
        self.open()
        grad = np.linspace(50, 200, S.IMG_W, dtype=np.float64)[None, :, None].repeat(S.IMG_H, 0).repeat(3, 2)
        frame = {n: grad.astype(np.uint8) for n in S.CAMS}
        snap = {"pos": [0.0, 0.0, 0.0], "yaw": 0.0, "pitch": 0.0, "roll": 0.0}
        raw, extra = forward(
            self.model,
            [S.image_tensor(frame)] * S.QUEUE,
            [S.lidar2global(snap)] * S.QUEUE,
            [S.FRAME_DT * k for k in range(S.QUEUE)],
            np.stack(S.lidar2img_all()),
            V.VAD_STRAIGHT,
        )
        trajectory = lidar_to_plan_12(raw)
        return {
            "state": "loaded",
            **self.info,
            "input": "gradient 704x256 x 6 cameras x 4 frames, Straight, at rest",
            "poses": int(trajectory.shape[1]),
            "first_pose": [round(float(x), 4) for x in trajectory[0, 0]],
            "last_pose": [round(float(x), 4) for x in trajectory[0, -1]],
            **extra,
            "command": legacy_single_command(trajectory),
        }
