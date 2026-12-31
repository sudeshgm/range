"""HybridDriveVLA ResNet-50 vision policy (Ang, Yang, Dang et al., NeurIPS 2026, arXiv:2602.10719), built on ReCogDrive.

Official code: WilliamXuanYu/HybridDriveVLA @374c7c26a939e3d7212ab709a22baeb39dcd1bf5.
Official weights: Hugging Face XuanYuer/HybridDriveVLA checkpoints/resnet50_grpo_8602.ckpt (232,576,888 B,
sha256 a84bee30...; 665 self-contained tensors: ResNet-50 backbone + small DiT DDIM diffusion planner, GRPO-tuned).

Official test path (navsim/agents/recogdrive/recogdrive_agent.py, recogdrive_features.py) -> this adapter:
  camera    front camera cam_f0, resized to 224x224 (bicubic), ImageNet mean/std norm -> (1, 3, 224, 224).
  ego       status_feature (1, 8) = [driving_command(4), vx, vy, ax, ay],
            history_trajectory (1, 4, 3) = 4 past ego poses in current ego frame (0s on first call / MODE=single).
  model     RecogDriveBackbone("resnet50") + ReCogDriveDiffusionPlanner(dit_type="small", sampling_method="ddim").
            FP32 on CPU/GPU (no BF16, no FlashAttention). Deterministic torch.manual_seed(0) per step.
  output    (1, 8, 3) poses at 0.5 s in the NAVSIM ego frame.
"""

from __future__ import annotations

import importlib
import importlib.machinery
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import navsim_path
import pinned_fetch
from adapters.base import Adapter, legacy_single_command

REPO = "https://github.com/WilliamXuanYu/HybridDriveVLA.git"
REPO_SHA = "374c7c26a939e3d7212ab709a22baeb39dcd1bf5"
CKPT_FILE = "checkpoints/resnet50_grpo_8602.ckpt"
CKPT_BYTES = 232576888
WEIGHTS_EXPECTED = 665

IMG_SIZE = 224
POSES = 8
HIST_LEN = 4
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DEPS_MARKER = ".hybriddrive_r50_deps_v1"
HYBRID_DEPS = (
    "diffusers==0.30.3",
    "huggingface-hub==0.25.2",
    "safetensors==0.5.3",
    "einops==0.8.1",
    "timm==1.0.15",
    "regex==2024.11.6",
    "requests==2.32.3",
    "urllib3==2.2.3",
    "certifi==2024.8.30",
    "charset-normalizer==3.4.0",
    "idna==3.10",
    "packaging==24.2",
    "filelock==3.16.1",
    "tqdm==4.67.1",
    "PyYAML==6.0.2",
    "fsspec==2024.10.0",
)


class _BatchFeature(dict):
    """Minimal stand-in for transformers.feature_extraction_utils.BatchFeature (just a dict)."""

    def __init__(self, data=None, **kwargs):
        super().__init__(data or {}, **kwargs)

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_weights(folder: Path) -> Path:
    path = folder / CKPT_FILE
    if not (path.is_file() and path.stat().st_size == CKPT_BYTES):
        raise FileNotFoundError(
            f"HybridDriveVLA weight missing or not {CKPT_BYTES} bytes: {path}. "
            "Run ROVER=hybriddrive_r50 bash gpu_jobs/mars-three/download_weights.sh first."
        )
    return path


def _pip_install_target(deps_dir: Path, pkgs: tuple[str, ...] | list[str]) -> None:
    import importlib.util, shutil
    if importlib.util.find_spec("pip") is not None:
        cmd = [sys.executable, "-m", "pip", "install", "--no-deps", "--quiet", "--target", str(deps_dir), *pkgs]
    elif shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--python", sys.executable, "--no-deps", "--quiet", "--target", str(deps_dir), *pkgs]
    else:
        raise RuntimeError("Neither pip nor uv is available to install rover-local dependencies")
    subprocess.run(cmd, check=True)


def ensure_deps(deps_dir: Path) -> dict:
    marker = deps_dir / DEPS_MARKER
    if not marker.is_file():
        deps_dir.mkdir(parents=True, exist_ok=True)
        pkgs = list(HYBRID_DEPS)
        # Never install mismatched torchvision over global torch; on GCP/Kaggle torchvision is preinstalled.
        _pip_install_target(deps_dir, pkgs)
        marker.write_text("ok\n")
    s = str(deps_dir)
    while s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)
    importlib.invalidate_caches()

    # Stub transformers.feature_extraction_utils.BatchFeature if transformers isn't installed
    try:
        import transformers  # noqa: F401
        tf_ver = transformers.__version__
    except ImportError:
        tf_pkg = types.ModuleType("transformers")
        tf_pkg.__path__ = []
        tf_pkg.__spec__ = importlib.machinery.ModuleSpec("transformers", None, is_package=True)
        class _PretrainedConfig:
            def __init__(self, **kwargs):
                for k, v in kwargs.items():
                    setattr(self, k, v)
        tf_pkg.BatchFeature = _BatchFeature
        tf_pkg.PretrainedConfig = _PretrainedConfig
        feu = types.ModuleType("transformers.feature_extraction_utils")
        feu.__spec__ = importlib.machinery.ModuleSpec("transformers.feature_extraction_utils", None)
        feu.BatchFeature = _BatchFeature
        tf_pkg.feature_extraction_utils = feu
        sys.modules["transformers"] = tf_pkg
        sys.modules["transformers.feature_extraction_utils"] = feu
        tf_ver = "stub (BatchFeature)"

    import diffusers
    import torchvision

    return {
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "diffusers": diffusers.__version__,
        "transformers": tf_ver,
    }


def preprocess_image(rgb: np.ndarray) -> torch.Tensor:
    """cam_f0 uint8 RGB -> (1, 3, 224, 224) bicubic resize + ImageNet norm (recogdrive_features._load_resnet_image_fast)."""
    im = Image.fromarray(rgb).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
    arr = (np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())[None]


def status_tensor(velocity, acceleration, command) -> torch.Tensor:
    """(1, 8): [driving_command(4), velocity(2), acceleration(2)] (recogdrive_features.py)."""
    vec = torch.tensor([*command, *velocity, *acceleration], dtype=torch.float32)
    if vec.numel() != 8:
        raise ValueError(f"status_feature has {vec.numel()} values, expected 8")
    return vec[None]


def history_tensor(ego_history: list | None) -> torch.Tensor:
    """(1, 4, 3): 4 past ego poses [x, y, heading] in current ego frame (oldest first, current last)."""
    if not ego_history:
        return torch.zeros((1, HIST_LEN, 3), dtype=torch.float32)
    pts = []
    for h in ego_history[-HIST_LEN:]:
        pose = h.get("pose", (0.0, 0.0, 0.0)) if isinstance(h, dict) else h
        pts.append([float(pose[0]), float(pose[1]), float(pose[2])])
    while len(pts) < HIST_LEN:
        pts.insert(0, pts[0] if pts else [0.0, 0.0, 0.0])
    return torch.tensor([pts], dtype=torch.float32)


def load_model(repo: Path, ckpt_path: Path, device: str) -> tuple[dict, dict]:
    s = str(repo)
    while s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)
    for k in list(sys.modules):
        if k == "navsim" or k.startswith("navsim."):
            del sys.modules[k]
    for pkg_name, pkg_dir in (
        ("navsim", repo / "navsim"),
        ("navsim.agents", repo / "navsim" / "agents"),
        ("navsim.agents.recogdrive", repo / "navsim" / "agents" / "recogdrive"),
    ):
        m = types.ModuleType(pkg_name)
        m.__path__ = [str(pkg_dir)]
        m.__spec__ = importlib.machinery.ModuleSpec(pkg_name, None, is_package=True)
        sys.modules[pkg_name] = m
    sys.modules["navsim"].agents = sys.modules["navsim.agents"]
    sys.modules["navsim.agents"].recogdrive = sys.modules["navsim.agents.recogdrive"]
    nc = types.ModuleType("navsim.common")
    nc.__path__ = []
    nc.__spec__ = importlib.machinery.ModuleSpec("navsim.common", None, is_package=True)
    ndc = types.ModuleType("navsim.common.dataclasses")
    ndc.__spec__ = importlib.machinery.ModuleSpec("navsim.common.dataclasses", None)
    ndc.Trajectory = object
    ndc.TrajectorySampling = object
    ndc.AgentInput = object
    ndc.SensorConfig = object
    nc.dataclasses = ndc
    sys.modules["navsim.common"] = nc
    sys.modules["navsim.common.dataclasses"] = ndc
    sys.modules["navsim"].common = nc
    class _AnyObj:
        def __init__(self, *args, **kwargs):
            pass
    class _AttrStub(types.ModuleType):
        def __getattr__(self, item):
            if item.startswith("__"):
                raise AttributeError(item)
            return _AnyObj
    for sub in ("navsim.common.dataloader", "navsim.evaluate", "navsim.evaluate.pdm_score",
                "navsim.planning", "navsim.planning.simulation", "navsim.planning.simulation.planner",
                "navsim.planning.simulation.planner.pdm_planner",
                "navsim.planning.simulation.planner.pdm_planner.scoring",
                "navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer",
                "navsim.planning.simulation.planner.pdm_planner.simulation",
                "navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator",
                "nuplan", "nuplan.planning", "nuplan.planning.simulation",
                "nuplan.planning.simulation.trajectory",
                "nuplan.planning.simulation.trajectory.trajectory_sampling",
                "hydra", "hydra.utils"):
        m = _AttrStub(sub)
        m.__path__ = []
        m.__spec__ = importlib.machinery.ModuleSpec(sub, None, is_package=True)
        sys.modules[sub] = m

    from navsim.agents.recogdrive.recogdrive_backbone import RecogDriveBackbone
    from navsim.agents.recogdrive.recogdrive_diffusion_planner import ReCogDriveDiffusionPlanner, ReCogDriveDiffusionPlannerConfig
    import ast
    _ag_src = (repo / "navsim/agents/recogdrive/recogdrive_agent.py").read_text()
    _ag_tree = ast.parse(_ag_src)
    _fn_node = next(n for n in _ag_tree.body if isinstance(n, ast.FunctionDef) and n.name == "make_recogdrive_config")
    _ns = {"ReCogDriveDiffusionPlannerConfig": ReCogDriveDiffusionPlannerConfig}
    exec(compile(ast.Module(body=[_fn_node], type_ignores=[]), "recogdrive_agent.py", "exec"), _ns)
    make_recogdrive_config = _ns["make_recogdrive_config"]

    backbone = RecogDriveBackbone(
        model_type="resnet50",
        checkpoint_path="",
        device=device,
        trainable=False,
        pretrained=False,
    )
    cfg = make_recogdrive_config(
        "small",
        action_dim=3,
        action_horizon=POSES,
        grpo=False,
        input_embedding_dim=384,
        sampling_method="ddim",
    )
    cfg.vlm_size = "resnet50"
    action_head = ReCogDriveDiffusionPlanner(cfg)

    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    state = {k.removeprefix("agent."): v for k, v in raw.items() if not k.removeprefix("agent.").startswith("action_head.old_policy.")}
    bb_state = {k.removeprefix("backbone."): v for k, v in state.items() if k.startswith("backbone.")}
    ah_state = {k.removeprefix("action_head."): v for k, v in state.items() if k.startswith("action_head.")}

    backbone.load_state_dict(bb_state, strict=True)
    action_head.load_state_dict(ah_state, strict=True)
    backbone.float().eval().to(device)
    action_head.float().eval().to(device)

    total_params = sum(p.numel() for p in backbone.parameters()) + sum(p.numel() for p in action_head.parameters())
    info = {
        "model": "HybridDriveVLA ResNet-50 vision policy (GRPO, small DiT DDIM)",
        "weights_matched": f"{len(bb_state) + len(ah_state)}/{len(raw)}",
        "params": int(total_params),
        "num_poses": POSES,
        "dtype": "torch.float32",
        "device": device,
    }
    return {"backbone": backbone, "action_head": action_head}, info


def forward(bundle: dict, pixel_values: torch.Tensor, status_feature: torch.Tensor,
            history_trajectory: torch.Tensor) -> tuple[torch.Tensor, dict]:
    backbone = bundle["backbone"]
    action_head = bundle["action_head"]
    device = next(action_head.parameters()).device
    px = pixel_values.to(device=device, dtype=torch.float32)
    st = status_feature.to(device=device, dtype=torch.float32)
    ht = history_trajectory.to(device=device, dtype=torch.float32).reshape(st.shape[0], -1)
    input_state = torch.cat([st, ht], dim=1)

    torch.manual_seed(0)
    with torch.inference_mode():
        hidden = backbone(px).hidden_states[-1]
        if hidden.ndim == 2:
            hidden = hidden.unsqueeze(0)
        action_inputs = _BatchFeature({
            "state": input_state,
            "his_traj": ht,
            "status_feature": st,
        })
        out = action_head.get_action(hidden.float(), action_inputs)
    traj = out["pred_traj"].detach().float().cpu()
    if traj.ndim == 2:
        traj = traj[None]
    traj = traj[:, :POSES, :]
    return traj, {}


class HybridDriveR50Adapter(Adapter):
    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "HybridDriveVLA")
        self.deps = ensure_deps(self.cache / "pydeps" / self.rover)
        self.ckpt = ensure_weights(self.cache / "weights" / self.rover)

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, info = load_model(self.repo, self.ckpt, self.device)
        self.info = {**info, "deps": self.deps}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        return {
            "pixel_values": preprocess_image(frames[-1]["cam_f0"]),
            "status_feature": status_tensor(ego["velocity"], ego["acceleration"], ego["command"]),
            "history_trajectory": history_tensor(ego.get("history")),
        }

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.model, inputs["pixel_values"], inputs["status_feature"], inputs["history_trajectory"])

    def single(self) -> dict:
        self.open()
        grad = np.linspace(50, 200, 1024, dtype=np.float64)[None, :, None].repeat(576, 0).repeat(3, 2).astype(np.uint8)
        px = preprocess_image(grad)
        st = status_tensor([0.0, 0.0], [0.0, 0.0], [0.0, 1.0, 0.0, 0.0])
        ht = history_tensor(None)
        traj, extra = forward(self.model, px, st, ht)
        return {
            "state": "loaded",
            **self.info,
            "input": "gradient cam_f0 -> 224x224, straight command, zero speed",
            "poses": int(traj.shape[1]),
            "first_pose": [round(float(x), 4) for x in traj[0, 0]],
            "last_pose": [round(float(x), 4) for x in traj[0, -1]],
            **extra,
            "command": legacy_single_command(traj),
        }
