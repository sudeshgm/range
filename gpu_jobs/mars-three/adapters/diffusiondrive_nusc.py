"""DiffusionDrive on nuScenes (Liao, Chen, Yin et al., CVPR 2025, arXiv 2411.15139), the official nuScenes stage-2
checkpoint: hustvl/DiffusionDrive branch nusc @ae54fd87 (MIT), config projects/configs/diffusiondrive_configs/
diffusiondrive_small_stage2.py, HF hustvl/DiffusionDrive diffusiondrive_nusc_stage2.pth (1,104,646,785 B, sha256
632eb413...; 1434 model tensors + optimizer state + meta). CPU/GPU FP32. Camera only (six cameras, no LiDAR).

The model is SparseDrive (adapters/sparsedrive.py) with the motion / planning head replaced: V1SparseDrive /
V1SparseDriveHead (renamed copies of SparseDrive / SparseDriveHead) and V13MotionPlanningHead, which runs SparseDrive's
interaction layers and then a truncated diffusion planner: the command's 6 plan anchors (gt_ego_fut_cmd.argmax, the
3-way command: the ONLY place the command is read, as in SparseDrive) are noised to t=8 and denoised in 2 DDIM steps by
a decoder that pools image features along each trajectory and attends to the detected agents and the anchor queries;
HierarchicalPlanningDecoder (use_rescore=True, as SparseDrive) picks the best of the 6 denoised modes after collision
rescoring against the model's own detections + motion forecasts. Output: final_planning, 6 positions 0.5 s apart in the
LiDAR frame (x right, y forward), mapped to the NAVSIM ego frame as for sparsedrive.

Everything else (inputs, rig, T_global from the rover's own pose, timestamps, projection, the 4-keyframe replay, the
mmcv / mmdet aliases, the pure-torch deformable aggregation and flash-attention stand-ins, the NaN k-means placeholders
overwritten by the checkpoint) is sparsedrive's, reused from adapters/sparsedrive.py; see its docstring. Additions:
  - DiffusionDrive's extra model modules are imported unmodified from the pinned checkout (sparsedrive_v1,
    sparsedrive_head_v1, motion/motion_blocks_v11, motion/diff_motion_blocks, motion/modules/conditional_unet1d,
    motion/motion_planning_head_v13); diffusers' DDIMScheduler (0.30.3, cache/dddeps as for diffusiondrive).
  - torch.manual_seed(0) before each call: the truncated-diffusion noise (the official test does not seed), as the
    diffusiondrive adapter does, so a call is deterministic.
  - training-only configs (losses, samplers) -> None, as for sparsedrive (V13's constructor builds None as None).
  - torchmetrics stand-in while the vendored mmcv imports (_torchmetrics_standin): mmcv.models pulls in
    mmcv/metrics/metric.py (occupancy eval only, never called here), and a real torchmetrics imports transformers, which
    needs a newer huggingface_hub than the 0.24.7 that cache/dddeps puts first on sys.path for diffusers 0.30.3 (Kaggle:
    ImportError ResolvedRevision). The stand-in is what the merged library's own finder gives when torchmetrics is not
    installed (vad._Stub), so this is the same import as a CPU box without torchmetrics; it is removed from sys.modules
    afterwards. This rover only; vad / uniad / sparsedrive / ssr import mmcv unchanged.
"""

from __future__ import annotations

import contextlib
import copy
import importlib
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import torch

import registry
from adapters import diffusiondrive as DD
from adapters import law as L
from adapters import sparsedrive as S
from adapters import sparsedrive_ops as O
from adapters import vad as V
from adapters.base import run

SPEC = registry.get("diffusiondrive_nusc")
REPO, REPO_SHA = SPEC.repo, SPEC.repo_sha
CONFIG_FILE = Path("projects") / "configs" / "diffusiondrive_configs" / "diffusiondrive_small_stage2.py"
CKPT_FILE = SPEC.weights[0].files[0]  # diffusiondrive_nusc_stage2.pth
CKPT_BYTES = 1_104_646_785
CKPT_SHA256 = dict(SPEC.weights[0].known_sha256)[CKPT_FILE]
WEIGHTS_EXPECTED = 1434
SEED = 0
EXTRA_MODULES = ("models.sparsedrive_v1", "models.sparsedrive_head_v1", "models.motion.motion_blocks_v11",
                 "models.motion.modules.conditional_unet1d", "models.motion.diff_motion_blocks",
                 "models.motion.motion_planning_head_v13")
MODEL_MODULES = S.MODEL_MODULES + EXTRA_MODULES


def ensure_repo(dest: Path) -> Path:
    if not (dest / CONFIG_FILE).exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            run(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", "--branch", "nusc", REPO, str(dest)])
    if V._git_sha(dest) != REPO_SHA:
        run(["git", "fetch", "--depth", "1", "origin", REPO_SHA], cwd=dest)
        run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", REPO_SHA], cwd=dest)
    if V._git_sha(dest) != REPO_SHA:
        raise SystemExit(f"DiffusionDrive (nusc) HEAD {V._git_sha(dest)} is not {REPO_SHA}")
    return dest


def ensure_weights(folder: Path) -> Path:
    path = folder / CKPT_FILE
    if not path.is_file():
        raise FileNotFoundError(f"DiffusionDrive nuScenes weight missing: {path}. Run ROVER=diffusiondrive_nusc bash "
                                "gpu_jobs/mars-three/download_weights.sh first. No command invented.")
    if path.stat().st_size != CKPT_BYTES:
        raise RuntimeError(f"{path} is {path.stat().st_size} bytes, expected exactly {CKPT_BYTES}")
    return path


_IMPORTED: dict = {}
TORCHMETRICS_STANDIN = ("torchmetrics", "torchmetrics.metric")  # the two names the vendored mmcv/metrics imports


@contextlib.contextmanager
def _torchmetrics_standin():
    """vad._Stub as torchmetrics while the vendored mmcv imports; yields the record for adapter_info.

    No-op if a real torchmetrics is already imported (then transformers already resolved its hub). Afterwards only our
    stand-ins are removed (any earlier sys.modules entry is put back), so a later 'import torchmetrics' is the real one."""
    have = sys.modules.get("torchmetrics")
    if have is not None and not isinstance(have, V._Stub):
        yield "real (already imported)"
        return
    saved = {n: sys.modules.get(n) for n in TORCHMETRICS_STANDIN}
    root = V._Stub("torchmetrics")
    ours = {"torchmetrics": root, "torchmetrics.metric": root.metric}
    sys.modules.update(ours)
    try:
        yield "stand-in (vendored mmcv.metrics only; transformers not imported)"
    finally:
        for n, m in ours.items():
            if sys.modules.get(n) is m:
                if saved[n] is None:
                    del sys.modules[n]
                else:
                    sys.modules[n] = saved[n]


def import_official(repo: Path, lib: Path) -> dict:
    """sparsedrive.import_official with DiffusionDrive's extra modules (once per process)."""
    key = (str(Path(repo).resolve()), str(Path(lib).resolve()))
    if _IMPORTED.get("key") == key:
        return _IMPORTED
    repo = Path(repo).resolve()
    with _torchmetrics_standin() as torchmetrics_source:
        imp = V.import_official(lib)
    shim = S._install_aliases()
    for name in [m for m in sys.modules if m == "projects" or m.startswith("projects.")]:
        del sys.modules[name]
    plugin = repo / S.PLUGIN
    S._package("projects", repo / "projects")
    S._package("projects.mmdet3d_plugin", plugin)
    for sub in ("core", "datasets", "models", "models.detection3d", "models.map", "models.motion",
                "models.motion.modules"):
        S._package(f"projects.mmdet3d_plugin.{sub}", plugin.joinpath(*sub.split(".")))
    import types
    daf = S._real_module("projects.mmdet3d_plugin.ops.deformable_aggregation",
                         DeformableAggregationFunction=types.SimpleNamespace(apply=O.apply))
    mods = {}
    with warnings.catch_warnings(), contextlib.redirect_stdout(sys.stderr):
        warnings.simplefilter("ignore")
        ops = importlib.import_module("projects.mmdet3d_plugin.ops")
        for m in MODEL_MODULES:
            mods[m] = importlib.import_module(f"projects.mmdet3d_plugin.{m}")
    for m in (ops, *mods.values()):
        if not str(m.__file__).startswith(str(repo)):
            raise RuntimeError(f"{m.__name__} imported from {m.__file__}, not {repo}")
    if ops.deformable_aggregation_function.__module__ != "projects.mmdet3d_plugin.ops" or daf.__name__ not in sys.modules:
        raise RuntimeError("DiffusionDrive ops not wired to the pure-torch DeformableAggregation")
    if getattr(mods["models.blocks"], "DAF", None) is None or not getattr(mods["models.sparsedrive_v1"], "DAF_VALID", False):
        raise RuntimeError("DiffusionDrive blocks did not pick up the deformable aggregation function")
    mods["models.attention"].FlashAttention.forward = O.plain_flash_forward
    _IMPORTED.clear()
    _IMPORTED.update({"key": key, "mods": mods, "ops": ops, "shim": shim, "lib": imp, "aliases": shim["aliases"],
                      "stubbed_modules": imp["stubbed_modules"], "torchmetrics": torchmetrics_source})
    return _IMPORTED


def model_config(repo: Path) -> dict:
    ns: dict = {}
    exec(compile((Path(repo) / CONFIG_FILE).read_text(), str(CONFIG_FILE), "exec"), ns)
    return copy.deepcopy(ns["model"])


class DiffusionDriveNuscNet(S.SparseDriveNet):
    def __init__(self, repo: Path, imp: dict) -> None:
        torch.nn.Module.__init__(self)
        cfg = model_config(repo)
        if cfg["type"] != "V1SparseDrive" or cfg["head"]["motion_plan_head"]["type"] != "V13MotionPlanningHead":
            raise RuntimeError(f"unexpected config {cfg['type']} / {cfg['head']['motion_plan_head']['type']}")
        self.cfg = cfg
        with tempfile.TemporaryDirectory() as d:
            icfg = S.inference_config(cfg, Path(d))
            det = imp["mods"]["models.sparsedrive_v1"].V1SparseDrive
            self.net = det(**{k: v for k, v in icfg.items() if k != "type"})
        self.net.head.det_head.sampler = S.InferenceSampler()
        self.net.head.map_head.sampler = S.InferenceSampler()


def build_model(repo: Path, lib: Path):
    imp = import_official(repo, lib)
    with warnings.catch_warnings(), contextlib.redirect_stdout(sys.stderr):
        warnings.simplefilter("ignore")
        model = DiffusionDriveNuscNet(repo, imp)
    return model, imp


def load_model(repo: Path, lib: Path, ckpt_path: Path, check_sha: bool = True):
    size = Path(ckpt_path).stat().st_size
    sha = L.sha256_file(ckpt_path) if check_sha else ""
    if check_sha and sha != CKPT_SHA256:
        raise RuntimeError(f"{ckpt_path} sha256 {sha} != {CKPT_SHA256}")
    model, imp = build_model(repo, lib)
    before = {n: bool(torch.isnan(model.state_dict()[n]).all()) for n in S.placeholder_names()}
    if not all(before.values()):
        raise RuntimeError(f"anchor placeholders are not NaN before the load: {before}")
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
    state = blob["state_dict"]
    L.check_strict(L.shapes_of(model.state_dict()), L.shapes_of(state), "DiffusionDrive nuScenes checkpoint",
                   expected=WEIGHTS_EXPECTED)
    model.load_state_dict(state, strict=True)
    anchors = S.check_placeholders_overwritten(model, state)
    model.float().eval()
    meta = blob.get("meta", {}) or {}
    info = {"weights_matched": f"{len(state)}/{len(model.state_dict())}", "checkpoint_bytes": size,
            "checkpoint_sha256": sha, "params": int(sum(p.numel() for p in model.parameters())),
            "config": str(CONFIG_FILE), "anchors_from_checkpoint": anchors, "ckpt_mmdet": meta.get("mmdet_version"),
            "stubbed_modules": imp["stubbed_modules"], "aliases": imp["aliases"], "seed_per_call": SEED,
            "torchmetrics": imp["torchmetrics"],
            "attention": "flash_attn stand-in: plain fp32 softmax attention (official run: fp16 flash)",
            "deformable_aggregation": "pure torch (adapters/sparsedrive_ops.py)",
            "temporal": f"replay: banks reset, {S.QUEUE}-keyframe clip per call ({S.FRAME_DT} s apart)"}
    return model, info


_SD_FORWARD = S.forward


def forward(model, images, T_globals, timestamps, projection, cmd):
    torch.manual_seed(SEED)
    return _SD_FORWARD(model, images, T_globals, timestamps, projection, cmd)


class DiffusionDriveNuscAdapter(S.SparseDriveAdapter):
    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "diffusiondrive-nusc-repo")
        S.ensure_einops(self.cache)
        self.deps = DD.ensure_deps(self.cache)
        self.lib = V.ensure_lib(self.cache / "bench2drivezoo-vad")
        self.ckpt = ensure_weights(self.cache / "weights" / SPEC.weights[0].subdir)

    def load(self) -> None:
        self.model, info = load_model(self.repo, self.lib, self.ckpt)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, **self.deps, "checkpoint": CKPT_FILE, "repo_sha": REPO_SHA, "lib_repo": V.LIB_REPO,
                     "lib_sha": V.LIB_SHA, "device": f"{self.device} fp32", "queue": S.QUEUE,
                     "inputs": "6 cameras + camera calibration + the rover's own pose (T_global) and timestamps + 3-way "
                               "command (no ego status / velocity input, no target point, no centreline value)",
                     "plan": "final_planning (command's 6 diffusion-denoised modes, collision rescored)",
                     "command_map": "navsim right->Right, left->Left, straight/unknown->Straight"}

    def forward(self, inputs: dict):
        torch.manual_seed(SEED)
        return super().forward(inputs)

    def single(self) -> dict:
        """MODE=single: sparsedrive's load check (four identical gradient frames, Straight, at rest), seeded."""
        real = S.forward
        S.forward = forward  # SparseDriveAdapter.single calls the module-level forward: seed it
        try:
            return super().single()
        finally:
            S.forward = real
