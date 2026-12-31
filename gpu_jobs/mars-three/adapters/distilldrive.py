"""DistillDrive (ICCV 2025, arXiv:2508.05402), camera-only Student planner (SparseDrive-based, Stage 2 distribution
distillation checkpoint).

Official code: YuruiAI/DistillDrive @461f0722ffac5df7c5a2247bfda67ecdcb8b7952.
Official weights: Hugging Face RuiYuStudying/DistillDrive distilldrive_stage2_distribution.pth (1,084,600,798 B,
sha256 13467f2f...; Stage 2 Student + frozen Teacher + optimizer state). At inference we disable the training-only
GT Teacher (task_config['with_distillation']=False) and strictly load all camera-only Student weights.

Official test path (projects/configs/stage2/distilldrive_stage2_distribution.py, Student) -> this adapter:
  cameras   6 nuScenes cameras at 704x256 (SparseDrive rig), 4-keyframe temporal replay.
  command   3-way nuScenes command gt_ego_fut_cmd (Right, Left, Straight).
  model     DistillDrive(task_role='Student', with_distillation=False) in FP32, pure-PyTorch deformable aggregation
            and plain softmax attention via adapters/sparsedrive_ops.py.
  output    final_planning (1, 6, 2) in LiDAR frame -> (1, 6, 3) poses at 0.5 s (3.0 s horizon) in NAVSIM ego frame.
"""

from __future__ import annotations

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
from adapters import sparsedrive as S
from adapters import sparsedrive_ops as O
from adapters import vad as V
from adapters.base import legacy_single_command

REPO = "https://github.com/YuruiAI/DistillDrive.git"
REPO_SHA = "461f0722ffac5df7c5a2247bfda67ecdcb8b7952"
CONFIG_FILE = Path("projects/configs/stage2/distilldrive_stage2_distribution.py")
CKPT_FILE = "distilldrive_stage2_distribution.pth"
CKPT_BYTES = 1084600798
CKPT_SHA256 = "13467f2fe799b11b341d4f9ba94465b5dc34c2a927fdf79cdfb22ae80a6032f8"

MODEL_MODULES = (
    "core.box3d",
    "models.attention",
    "models.blocks",
    "models.instance_bank",
    "models.detection3d.detection3d_blocks",
    "models.detection3d.decoder",
    "models.detection3d.detection3d_head",
    "models.map.map_blocks",
    "models.map.decoder",
    "models.motion.instance_queue",
    "models.motion.motion_blocks",
    "models.motion.decoder",
    "models.dlp.modules.dqn_model",
    "models.motion.motion_planning_head",
    "models.distilldrive_head",
    "models.distilldrive",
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
            cmd = [sys.executable, "-m", "pip", "install", "--no-deps", "--quiet", "--target", str(deps_dir), "einops==0.8.1", "opencv-python-headless==4.10.0.84"]
        elif shutil.which("uv"):
            cmd = ["uv", "pip", "install", "--python", sys.executable, "--no-deps", "--quiet", "--target", str(deps_dir), "einops==0.8.1", "opencv-python-headless==4.10.0.84"]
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
            f"DistillDrive weight missing or not {CKPT_BYTES} bytes: {path}. "
            "Run ROVER=distilldrive bash gpu_jobs/mars-three/download_weights.sh first."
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
    plugin = repo / S.PLUGIN
    S._package("projects", repo / "projects")
    S._package("projects.mmdet3d_plugin", plugin)
    for sub in ("core", "datasets", "models", "models.detection3d", "models.map", "models.motion", "models.dlp", "models.dlp.modules"):
        S._package(f"projects.mmdet3d_plugin.{sub}", plugin.joinpath(*sub.split(".")))
    daf = S._real_module(
        "projects.mmdet3d_plugin.ops.deformable_aggregation",
        DeformableAggregationFunction=types.SimpleNamespace(apply=O.apply),
    )
    mods = {}
    with warnings.catch_warnings(), contextlib.redirect_stdout(sys.stderr):
        warnings.simplefilter("ignore")
        ops = importlib.import_module("projects.mmdet3d_plugin.ops")
        for m in MODEL_MODULES:
            mods[m] = importlib.import_module(f"projects.mmdet3d_plugin.{m}")
    if ops.deformable_aggregation_function.__module__ != "projects.mmdet3d_plugin.ops" or daf.__name__ not in sys.modules:
        raise RuntimeError("DistillDrive ops not wired to pure-torch DeformableAggregation")
    mods["models.attention"].FlashAttention.forward = O.plain_flash_forward
    _IMPORTED.clear()
    _IMPORTED.update({"key": key, "mods": mods, "ops": ops, "shim": shim, "lib": imp})
    return _IMPORTED


def model_config(repo: Path) -> dict:
    ns: dict = {}
    exec(compile((Path(repo) / CONFIG_FILE).read_text(), str(CONFIG_FILE), "exec"), ns)
    cfg = copy.deepcopy(ns["model"])
    # Inference uses camera-only Student only (never GT Teacher distillation_head)
    cfg["head"]["task_config"]["with_distillation"] = False
    cfg["head"].pop("distillation_head", None)
    return cfg


class DistillDriveNet(S.SparseDriveNet):
    def __init__(self, repo: Path, imp: dict) -> None:
        torch.nn.Module.__init__(self)
        cfg = model_config(repo)
        self.cfg = cfg
        with tempfile.TemporaryDirectory() as d:
            from mmcv.utils import ConfigDict
            def _to_cfg(x):
                if isinstance(x, dict):
                    return ConfigDict({k: _to_cfg(v) for k, v in x.items()})
                if isinstance(x, list):
                    return [_to_cfg(v) for v in x]
                return x
            raw_icfg = S.inference_config(cfg, Path(d))
            def _drop_losses(d):
                if isinstance(d, dict):
                    for k in list(d):
                        if "loss" in k and isinstance(d[k], dict):
                            d[k] = None
                        else:
                            _drop_losses(d[k])
                elif isinstance(d, list):
                    for v in d:
                        _drop_losses(v)
            _drop_losses(raw_icfg.get("head", {}).get("motion_plan_head", {}))
            icfg = _to_cfg(raw_icfg)
            det = imp["mods"]["models.distilldrive"].DistillDrive
            self.net = det(**{k: v for k, v in icfg.items() if k != "type"})
        self.net.head.det_head.sampler = S.InferenceSampler()
        self.net.head.map_head.sampler = S.InferenceSampler()


def load_model(repo: Path, lib: Path, ckpt_path: Path) -> tuple[DistillDriveNet, dict]:
    imp = import_official(repo, lib)
    with warnings.catch_warnings(), contextlib.redirect_stdout(sys.stderr):
        warnings.simplefilter("ignore")
        model = DistillDriveNet(repo, imp)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    # Drop training-only frozen teacher head weights
    state = {k: v for k, v in raw.items() if not k.startswith("head.distillation_head.")}
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if missing or unexpected or wrong:
        raise RuntimeError(
            f"DistillDrive Student checkpoint mismatch: {len(state)} tensors, missing={len(missing)} {missing[:5]}, "
            f"unexpected={len(unexpected)} {unexpected[:5]}, wrong={len(wrong)} {wrong[:5]}"
        )
    model.load_state_dict(state, strict=True)
    model.float().eval()
    info = {
        "model": "DistillDrive Student stage2_distribution (SparseDrive-based, camera-only)",
        "weights_matched": f"{len(state)}/{len(own)}",
        "teacher_weights_dropped": len(raw) - len(state),
        "params": int(sum(p.numel() for p in model.parameters())),
        "num_poses": S.NUM_POSES,
        "dtype": "torch.float32",
        "deformable_aggregation": "pure torch (adapters/sparsedrive_ops.py)",
    }
    return model, info


class DistillDriveAdapter(S.SparseDriveAdapter):
    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "DistillDrive")
        self.deps = ensure_deps(self.cache / "pydeps" / self.rover)
        self.lib = V.ensure_lib(self.cache / "bench2drivezoo-vad")
        self.ckpt = ensure_weights(self.cache / "weights" / self.rover)

    def load(self) -> None:
        self.model, info = load_model(self.repo, self.lib, self.ckpt)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, "device": self.device}
