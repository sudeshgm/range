"""ActWorld-JEPA (arXiv:2611.16579), action-conditioned JEPA world model on the Drive-JEPA / iPad planner, NAVSIM v1 R383.

Official code: adept-thu/ActWorld-JEPA @a62f3f6d76faf60430a4b006676bfccd8c0ab329.
Official weights: Hugging Face shengkaizhang/ActWorld-JEPA
  actworld_jepa_navsim_v1_r383_bundle.tar.gz (1,767,893,625 B, sha256 996774c1...) with the inference checkpoint
  actworld_jepa_navsim_v1_r383.ckpt and the four deployed selectors (r383 selector, ridge verifier, candidate-set
  scorer, tree-meta scorer), plus the Drive-JEPA V-JEPA 2 init file vitl_merge_3dataset_e50.pt from the public
  dataset LinhanWang/Drive-JEPA (5,127,748,765 B), which the encoder loads at construction before the checkpoint
  overwrites every tensor.

Official test path (navsim/scripts/evaluation/eval_actworld_jepa_r383.sh overrides, AbstractAgent.compute_trajectory):
  cameras   cam_f0 of the previous and current frame, crop rows [28:-28], cv2.resize (512, 256), /255.
            lidar_pc=[]. lidar2img / img_shape from the BEV builder are passed through as img_metas only.
  ego       ego_status (1, 4, 11) = [pose(3), velocity(2), acceleration(2), driving command(4)] per history frame;
            the model reads the last (current) row only.
  model     ActWorldJEPAAgent(ActWorldJEPAConfig) with the R383 selector settings, FP32 (pure-torch deformable
            attention, no compiled mmcv ops, no BF16).
  output    predictions["trajectory"] (1, 8, 3), 0.5 s poses in the NAVSIM ego frame.

Selector pickles were written by scikit-learn <= 1.2 (tree node dtype without missing_go_to_left, HGB without
_preprocessor). Python 3.13 has no wheels for those versions, so they are loaded with scikit-learn 1.5.2 plus a
compatibility unpickler that restores the old tree layout (missing_go_to_left = 0) and _preprocessor = None.
"""

from __future__ import annotations

import importlib
import importlib.machinery
import pickle
import subprocess
import sys
import tarfile
import types
from pathlib import Path

import numpy as np
import torch

import navsim_path
import pinned_fetch
from adapters.base import Adapter, legacy_single_command
from adapters.distutils_compat import prepare_distutils_for_mmcv

REPO = "https://github.com/adept-thu/ActWorld-JEPA.git"
REPO_SHA = "a62f3f6d76faf60430a4b006676bfccd8c0ab329"
BUNDLE = "actworld_jepa_navsim_v1_r383_bundle.tar.gz"
BUNDLE_BYTES = 1767893625
VITL = "vitl_merge_3dataset_e50.pt"
VITL_BYTES = 5127748765
CKPT = "actworld_jepa_navsim_v1_r383.ckpt"
SELECTORS = {
    "actworld_latent_verifier_path": "ridge_strict_verifier.pkl",
    "actworld_candidate_set_scorer_path": "multidomain_safe_oracle_set_head.pt",
    "actworld_tree_meta_scorer_path": "aggressive_setwise_cascade_scorer.pkl",
    "actworld_post_r94_selector_path": "actworld_jepa_navsim_v1_r383_selector.pkl",
}
# eval_actworld_jepa_r383.sh overrides
R383 = {
    "actworld_selection_mode": "conservative",
    "actworld_candidate_set_max_proxy_acceleration": 6.1125,
    "actworld_candidate_set_max_proxy_jerk": 16.74,
    "actworld_latent_risk_veto": False,
    "actworld_risk_aware_v3_selection": False,
    "actworld_current_future_rank_selection": True,
    "actworld_current_future_rank_cascade_on_candidate_set": True,
    "actworld_current_future_rank_top_k": 8,
    "actworld_current_future_rank_probability_weight": 0.0,
    "actworld_current_future_rank_min_probability": 0.5,
    "actworld_current_future_rank_min_gain": 0.0,
    "actworld_current_future_rank_min_safety_probability": 0.2,
    "actworld_current_future_rank_max_candidate_gap": 0.01,
    "actworld_current_future_rank_min_frozen_critical": -0.02,
    "actworld_current_future_rank_min_frozen_progress": 0.0,
    "actworld_current_future_rank_min_frozen_safety": -0.05,
    "actworld_current_future_rank_min_frozen_ttc": -1.0,
    "actworld_current_future_rank_max_initial_lateral_acceleration_increase": 1.0e9,
    "actworld_current_future_rank_min_positive_factor_count": 0,
    "actworld_current_future_rank_positive_factor_floor": -1.0e9,
    "actworld_decoupled_current_future_branch": True,
    "actworld_post_r94_selector_allow_navtest_tuning": False,
}
IMG_W, IMG_H = 512, 256
POSES = 8

DEPS_MARKER = ".actworld_jepa_deps_v1"
ACTWORLD_DEPS = (
    "scikit-learn==1.5.2", "scipy", "joblib", "threadpoolctl", "cloudpickle", "narwhals",
    "opencv-python-headless==4.10.0.84", "timm==1.0.15", "einops==0.8.1", "PyYAML==6.0.2",
    "pytorch_lightning", "lightning-utilities", "torchmetrics", "pyquaternion", "shapely",
    "matplotlib", "pycocotools", "mmdet==2.28.2", "yapf", "addict", "packaging", "platformdirs", "terminaltables", "tomli", "six", "tqdm",
)
MMCV_URL = "https://files.pythonhosted.org/packages/88/ef/862b968b07ae49c21e4d71984e5e9da887d24ab117e40980405b8e228d1d/mmcv-1.7.2.tar.gz"
MMCV_SHA256 = "2116a1609f9d3f59824074774366fd8b9410437bc95a24d535669b35d55352be"


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_weights(folder: Path) -> Path:
    folder = Path(folder)
    for name, size in ((BUNDLE, BUNDLE_BYTES), (VITL, VITL_BYTES)):
        p = folder / name
        if not (p.is_file() and p.stat().st_size == size):
            raise FileNotFoundError(
                f"ActWorld-JEPA weight missing or not {size} bytes: {p}. "
                "Run ROVER=actworld_jepa bash gpu_jobs/mars-three/download_weights.sh first.")
    out = folder / "bundle"
    if not (out / CKPT).is_file():
        out.mkdir(parents=True, exist_ok=True)
        with tarfile.open(folder / BUNDLE) as tf:
            try:
                tf.extractall(out, filter="data")
            except TypeError:
                tf.extractall(out)
    hits = sorted(out.rglob(CKPT))
    if not hits:
        raise FileNotFoundError(f"{CKPT} not found after extracting {folder / BUNDLE}")
    return hits[0].parent


def _pip_install_target(deps_dir: Path, pkgs) -> None:
    import importlib.util, shutil
    if importlib.util.find_spec("pip") is not None:
        cmd = [sys.executable, "-m", "pip", "install", "--no-deps", "--quiet", "--target", str(deps_dir), *pkgs]
    elif shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--python", sys.executable, "--no-deps", "--quiet", "--target", str(deps_dir), *pkgs]
    else:
        raise RuntimeError("Neither pip nor uv is available to install rover-local dependencies")
    subprocess.run(cmd, check=True)


def _install_compat_unpickler() -> None:
    """Old scikit-learn tree / HGB pickles -> scikit-learn 1.5.x layout."""

    def fix_tree_state(state):
        if isinstance(state, dict) and "nodes" in state:
            nodes = state["nodes"]
            names = list(getattr(nodes.dtype, "names", None) or [])
            if names and "missing_go_to_left" not in names:
                new = np.zeros(nodes.shape, dtype=np.dtype(nodes.dtype.descr + [("missing_go_to_left", "u1")]))
                for n in names:
                    new[n] = nodes[n]
                state = dict(state)
                state["nodes"] = new
        return state

    class CompatUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            cls = super().find_class(module, name)
            if module.startswith("sklearn.tree") and name == "Tree":
                class _Tree(cls):
                    def __setstate__(self, state):
                        return super().__setstate__(fix_tree_state(state))
                return _Tree
            if "hist_gradient_boosting" in module and name.startswith("HistGradientBoosting"):
                class _HGB(cls):
                    def __setstate__(self, state):
                        if hasattr(super(), "__setstate__"):
                            super().__setstate__(state)
                        else:
                            self.__dict__.update(state)
                        if not hasattr(self, "_preprocessor"):
                            self._preprocessor = None
                return _HGB
            return cls

    pickle.load = lambda f, **k: CompatUnpickler(f).load()


def _install_nuplan_stubs() -> None:
    navsim_path.stub_nuplan()

    class _Any:
        def __init__(self, *a, **k):
            pass

        def __call__(self, *a, **k):
            return _Any()

        def __getattr__(self, n):
            if n.startswith("__"):
                raise AttributeError(n)
            return _Any()

    class _Stub(types.ModuleType):
        def __getattr__(self, n):
            if n.startswith("__"):
                raise AttributeError(n)
            return _Any()

    class _Finder:
        def find_spec(self, fullname, path, target=None):
            if (fullname == "nuplan" or fullname.startswith("nuplan.")) and fullname not in sys.modules:
                return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
            return None

        def create_module(self, spec):
            m = _Stub(spec.name)
            m.__path__ = []
            return m

        def exec_module(self, module):
            pass

    if not any(type(f).__name__ == "_Finder" and type(f).__module__ == __name__ for f in sys.meta_path):
        sys.meta_path.append(_Finder())


def ensure_deps(deps_dir: Path) -> dict:
    import hashlib
    import urllib.request
    marker = deps_dir / DEPS_MARKER
    if not marker.is_file():
        deps_dir.mkdir(parents=True, exist_ok=True)
        _pip_install_target(deps_dir, ACTWORLD_DEPS)
        # matplotlib's own runtime deps (pyparsing, contourpy, fonttools, kiwisolver, pillow, cycler)
        if importlib.util.find_spec("pip") is not None:
            subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--target", str(deps_dir), "matplotlib"], check=True)
        elif shutil.which("uv"):
            subprocess.run(["uv", "pip", "install", "--python", sys.executable, "--quiet", "--target", str(deps_dir), "matplotlib"], check=True)
        marker.write_text("ok\n")
    mmcv_src = deps_dir / "mmcv-1.7.2"
    if not (mmcv_src / "mmcv" / "__init__.py").is_file():
        tar = deps_dir / "mmcv-1.7.2.tar.gz"
        urllib.request.urlretrieve(MMCV_URL, tar)
        digest = hashlib.sha256(tar.read_bytes()).hexdigest()
        if digest != MMCV_SHA256:
            raise RuntimeError(f"mmcv-1.7.2.tar.gz sha256 {digest} != {MMCV_SHA256}")
        with tarfile.open(tar) as handle:
            try:
                handle.extractall(deps_dir, filter="data")
            except TypeError:
                handle.extractall(deps_dir)
        tar.unlink(missing_ok=True)
    # scikit-learn 1.5.2 first so the selector pickles see one consistent version
    for p in (str(deps_dir), str(mmcv_src)):
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    importlib.invalidate_caches()
    try:
        import torchvision  # noqa: F401
    except ImportError:
        raise RuntimeError("ActWorld-JEPA needs torchvision (the Drive-JEPA feature builder imports torchvision.transforms)")

    prepare_distutils_for_mmcv()
    import mmcv
    import mmcv.utils.ext_loader as ext_loader
    from adapters import fastworld as FW

    real = ext_loader.load_ext

    def _load_ext(name, funcs):
        try:
            return real(name, funcs)
        except Exception:
            return _MissingExt(name)

    ext_loader.load_ext = _load_ext
    FW._install_mmcv_ops_msda()
    m = types.ModuleType("mmcv.ops.multi_scale_deform_attn")
    m.multi_scale_deformable_attn_pytorch = FW._multi_scale_deformable_attn_pytorch
    m.MultiScaleDeformableAttention = object
    sys.modules["mmcv.ops.multi_scale_deform_attn"] = m
    _install_nuplan_stubs()
    _install_compat_unpickler()
    _force_pytorch_msda()
    import sklearn
    return {"torch": torch.__version__, "mmcv": mmcv.__version__, "sklearn": sklearn.__version__}


def _ms_deform_attn_forward(value, value_spatial_shapes, value_level_start_index,
                            sampling_locations, attention_weights, im2col_step=64):
    """Drop-in pure-torch replacement for mmcv's compiled ms_deform_attn_forward."""
    from adapters import fastworld as FW
    return FW._multi_scale_deformable_attn_pytorch(
        value, value_spatial_shapes, sampling_locations, attention_weights)


class _PytorchMSDA:
    @staticmethod
    def apply(value, value_spatial_shapes, value_level_start_index,
              sampling_locations, attention_weights, im2col_step=64):
        return _ms_deform_attn_forward(
            value, value_spatial_shapes, value_level_start_index,
            sampling_locations, attention_weights, im2col_step)


class _MissingExt:
    def __init__(self, name):
        self._name = name

    def __getattr__(self, attr):
        if attr == "ms_deform_attn_forward":
            return _ms_deform_attn_forward
        raise RuntimeError(f"compiled mmcv op {self._name}.{attr} is not built")


def _mmcv_ext_missing() -> bool:
    try:
        ext = importlib.import_module("mmcv._ext")
    except Exception:
        return True
    return not hasattr(ext, "ms_deform_attn_forward")


def _force_pytorch_msda(repo: Path | None = None) -> None:
    """Route ActWorld and mmcv deformable attention to pure torch when _ext is unavailable."""
    if not _mmcv_ext_missing():
        return
    names = {
        "MultiScaleDeformableAttnFunction",
        "MultiScaleDeformableAttnFunction_fp32",
        "MultiScaleDeformableAttnFunction_fp16",
        "MSDeformAttnFunction",
    }
    root = Path(repo).resolve() if repo is not None else None
    modules = []
    seen = set()
    for name, mod in list(sys.modules.items()):
        if mod is None or id(mod) in seen:
            continue
        seen.add(id(mod))
        try:
            d = vars(mod)
        except TypeError:
            continue
        relevant = name.split(".")[0] in ("navsim", "mmcv", "mmdet", "mmdet3d")
        f = d.get("__file__")
        if not relevant and root is not None and isinstance(f, str):
            relevant = str(Path(f).resolve()).startswith(str(root) + "/")
        if relevant or any(isinstance(v, _MissingExt) for v in list(d.values())):
            modules.append((name, mod, d))

    originals = {}
    for _, _, d in modules:
        for k in names:
            v = d.get(k)
            if isinstance(v, type) and v is not _PytorchMSDA:
                originals[id(v)] = v

    for name, mod, d in modules:
        for k, v in list(d.items()):
            if id(v) in originals:
                setattr(mod, k, _PytorchMSDA)
        if name in ("mmcv.ops.multi_scale_deform_attn", "mmcv.ops.multi_scale_deformable_attn"):
            mod.MultiScaleDeformableAttnFunction = _PytorchMSDA
            mod.ms_deform_attn_forward = _ms_deform_attn_forward
            mod.ext_module = _MissingExt("_ext")


def load_model(repo: Path, bundle_dir: Path, vitl: Path):
    import os
    os.environ["VJEPA2_CHECKPOINT"] = str(vitl)
    navsim_path.use_navsim(Path(repo) / "navsim")
    _install_nuplan_stubs()
    from navsim.agents.actworld_jepa.actworld_config import ActWorldJEPAConfig
    from navsim.agents.actworld_jepa.actworld_agent import ActWorldJEPAAgent

    _force_pytorch_msda(Path(repo))
    cfg = ActWorldJEPAConfig()
    for k, v in R383.items():
        setattr(cfg, k, v)
    for k, fname in SELECTORS.items():
        hits = sorted(Path(bundle_dir).rglob(fname))
        if not hits:
            raise FileNotFoundError(f"ActWorld-JEPA selector {fname} missing under {bundle_dir}")
        setattr(cfg, k, str(hits[0]))
    ckpt = sorted(Path(bundle_dir).rglob(CKPT))[0]
    agent = ActWorldJEPAAgent(config=cfg, lr=1e-4, checkpoint_path=str(ckpt))
    agent.initialize()
    _force_pytorch_msda(Path(repo))
    agent.float().eval()
    info = {
        "model": "ActWorld-JEPA NAVSIM v1 R383 (Drive-JEPA V-JEPA 2 ViT-L planner + latent rollout selectors)",
        "params": int(sum(p.numel() for p in agent.parameters())),
        "selectors": sorted(SELECTORS.values()),
        "dtype": "torch.float32",
    }
    return agent, info


def front_feature(img: np.ndarray) -> torch.Tensor:
    crop = np.ascontiguousarray(img[28:-28])
    try:
        import cv2
        resized = cv2.resize(crop, (IMG_W, IMG_H))
    except ImportError:  # stub lifecycle only: cv2 is installed by ensure_deps on every real run
        from PIL import Image
        resized = np.asarray(Image.fromarray(crop).resize((IMG_W, IMG_H), Image.BILINEAR))
    return torch.from_numpy(np.ascontiguousarray(resized)).permute(2, 0, 1).float() / 255.0


def ego_tensor(ego: dict) -> torch.Tensor:
    hist = list(ego.get("history") or [])[-4:]
    while len(hist) < 4:
        hist.insert(0, hist[0] if hist else [0.0, 0.0, 0.0])
    rows = [[float(h[0]), float(h[1]), float(h[2]), *[float(v) for v in ego["velocity"]],
             *[float(a) for a in ego["acceleration"]], *[float(c) for c in ego["command"]]] for h in hist]
    return torch.tensor([rows], dtype=torch.float32)


def forward(agent, cam_prev: torch.Tensor, cam_cur: torch.Tensor, ego_status: torch.Tensor):
    device = next(agent.parameters()).device
    feats = {
        "camera_feature_1": cam_cur[None].to(device),
        "camera_feature_2": cam_prev[None].to(device),
        "ego_status": ego_status.to(device),
        "lidar2img": torch.eye(4)[None, None].repeat(1, 4, 1, 1).to(device),
        "img_shape": torch.tensor([[[448, 768, 3]] * 4], dtype=torch.float32).to(device),
    }
    with torch.no_grad():
        out = agent.forward(feats)
    traj = out["trajectory"].detach().float().cpu()
    if traj.ndim == 2:
        traj = traj[None]
    traj = traj[:, :POSES, :]
    if not torch.isfinite(traj).all():
        raise RuntimeError("ActWorld-JEPA trajectory has non-finite values")
    extra = {}
    if "selected_proposal" in out:
        extra["selected_proposal"] = int(out["selected_proposal"].reshape(-1)[0])
    return traj, extra


class ActWorldJepaAdapter(Adapter):
    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "ActWorld-JEPA")
        self.deps = ensure_deps(self.cache / "pydeps" / self.rover)
        folder = self.cache / "weights" / self.rover
        self.bundle = ensure_weights(folder)
        self.vitl = folder / VITL

    def load(self) -> None:
        self.model, info = load_model(self.repo, self.bundle, self.vitl)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, "device": self.device, "deps": self.deps}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        cur = frames[-1]["cam_f0"]
        prev = frames[-2]["cam_f0"] if len(frames) > 1 else cur
        return {"cam_prev": front_feature(prev), "cam_cur": front_feature(cur), "ego_status": ego_tensor(ego)}

    def forward(self, inputs: dict):
        return forward(self.model, inputs["cam_prev"], inputs["cam_cur"], inputs["ego_status"])

    def single(self) -> dict:
        self.open()
        grad = np.linspace(50, 200, 1920, dtype=np.float64)[None, :, None].repeat(1080, 0).repeat(3, 2).astype(np.uint8)
        f = front_feature(grad)
        ego = {"velocity": [0.0, 0.0], "acceleration": [0.0, 0.0], "command": [0.0, 1.0, 0.0, 0.0], "history": []}
        traj, extra = forward(self.model, f, f, ego_tensor(ego))
        return {
            "state": "loaded",
            **self.info,
            "input": "gradient 1920x1080 front camera x2 frames, straight command, zero speed",
            "poses": int(traj.shape[1]),
            "first_pose": [round(float(x), 4) for x in traj[0, 0]],
            "last_pose": [round(float(x), 4) for x in traj[0, -1]],
            **extra,
            "command": legacy_single_command(traj),
        }
