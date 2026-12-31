"""AD-E2E-JEPA downstream imitation planner (arXiv:2609.34085), DINOv3 ViT-L/16 + JEPA visual projector + transformer decoder.

Official code: HaoranZhuExplorer/AD-E2E-JEPA @dc122f69e1ad1bd5553d4ffbc74da20a047089ee.
DINOv3 backbone code: facebookresearch/dinov3 @6876159a11b4df116f30f667f8c9888617df0751 (built with pretrained=False;
all backbone weights come from the planner checkpoint, so no gated DINOv3 download is needed).
Official weights: Hugging Face HaoranZhu/AD-E2E-JEPA
  transfer_imitation_learning/with-pretrained-proj/model.ckpt (3,850,852,572 B, sha256 83090ccd...; FP32, includes
  optimizer state; the planner tensors are agent._model.*).

Official test path (vit_perception_free_agent_v2, configs .../vit_perception_free_agent_v2.yaml) -> this adapter:
  cameras   cam_f0 of 4 history frames (0.5 s apart, current last), rows [28:-28] cropped, PIL resize to 512x256,
            ImageNet norm. lidar_pc=False.
  status    per history frame (K, 8) = [driving_command(4), ego_velocity(2), ego_acceleration(2)]. The Mars ego dict
            carries poses for past frames but velocity/acceleration only for the current one, so past velocities are
            finite differences of the history poses and past accelerations differences of those velocities; the
            current frame uses the given velocity/acceleration; the current command is used for every frame.
  model     ViTPerceptionFreeModel in FP32 on CPU / FP16 on CUDA (no BF16).
  output    (1, 8, 3) poses at 0.5 s in the NAVSIM ego frame.
"""

from __future__ import annotations

import importlib
import importlib.machinery
import sys
import types
from pathlib import Path

import numpy as np
import torch

import pinned_fetch
from adapters.base import Adapter, legacy_single_command

REPO = "https://github.com/HaoranZhuExplorer/AD-E2E-JEPA.git"
REPO_SHA = "dc122f69e1ad1bd5553d4ffbc74da20a047089ee"
DINO_REPO = "https://github.com/facebookresearch/dinov3.git"
DINO_SHA = "6876159a11b4df116f30f667f8c9888617df0751"
CKPT_REL = "transfer_imitation_learning/with-pretrained-proj/model.ckpt"
CKPT_BYTES = 3850852572

HIST = 4
IMG_W, IMG_H = 512, 256
POSES = 8
DT = 0.5
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

MODEL_CFG = {
    "img_size": [256, 512],
    "grid_size": [16, 32],
    "projected_grid_size": [4, 8],
    "unfreeze_encoder": False,
    "with_proj": True,
    "unfreeze_projector": True,
    "num_history_frames": 4,
    "visual_encoder": {
        "enc_type": "dino",
        "enc_version": "dinov3_vitl16",
        "pretrained": True,
        "embed_dim": 1024,
        "projector_checkpoint_path": None,
        "projector_config": {
            "norm_type": "layer",
            "conv_layers": [
                {"kernel_size": 3, "stride": 2, "padding": 1, "in_dim": 1024, "out_dim": 1024},
                {"kernel_size": 3, "stride": 2, "padding": 1, "in_dim": 1024, "out_dim": 256},
            ],
        },
    },
    "trajectory_decoder": {"d_model": 256, "d_ffn": 1024, "num_layers": 3, "num_heads": 8, "dropout": 0.0},
}


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_dino(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, DINO_REPO, DINO_SHA)


def ensure_weights(folder: Path) -> Path:
    folder = Path(folder)
    for p in (folder / CKPT_REL, folder / "ad_e2e_jepa" / CKPT_REL, folder / "model.ckpt"):
        if p.is_file() and p.stat().st_size == CKPT_BYTES:
            return p
    raise FileNotFoundError(
        f"AD-E2E-JEPA weight missing or not {CKPT_BYTES} bytes under {folder}. "
        "Run ROVER=ad_e2e_jepa bash gpu_jobs/mars-three/download_weights.sh first."
    )


def _stub(name: str, **attrs) -> types.ModuleType:
    m = types.ModuleType(name)
    m.__spec__ = importlib.machinery.ModuleSpec(name, None)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


def _prepare_imports(repo: Path, dino: Path) -> None:
    # nuplan is only needed for the TrajectorySampling type / agent base classes, which the adapter does not use.
    try:
        import nuplan  # noqa: F401
    except ImportError:
        class _TS:
            def __init__(self, num_poses=8, time_horizon=4, interval_length=0.5):
                self.num_poses = num_poses
        for n in ("nuplan", "nuplan.planning", "nuplan.planning.simulation", "nuplan.planning.simulation.trajectory"):
            if n not in sys.modules:
                m = _stub(n)
                m.__path__ = []
        _stub("nuplan.planning.simulation.trajectory.trajectory_sampling", TrajectorySampling=_TS)
    try:
        import einops  # noqa: F401
    except ImportError:
        def rearrange(x, pattern, **kw):
            p = pattern.replace(" ", "").replace("_", "").replace("(", "").replace(")", "")
            if p == "BKCHW->BKCHW":
                b, k = x.shape[:2]
                return x.reshape(b * k, *x.shape[2:])
            if p == "BKHpWpD->BKDHpWp":
                bk, hw, d = x.shape
                b, k, h, w = kw["B"], kw["K"], kw["H_p"], kw["W_p"]
                return x.reshape(b, k, h, w, d).permute(0, 1, 4, 2, 3)
            if p == "BKDHpWp->BKDHpWp":
                if x.ndim == 5:  # B K D H_p W_p -> (B K) D H_p W_p
                    b, k = x.shape[:2]
                    return x.reshape(b * k, *x.shape[2:])
                b, k = kw["B"], kw["K"]  # (B K) D H_p W_p -> B K D H_p W_p
                return x.reshape(b, k, *x.shape[1:])
            if p == "BKDHW->BKHWD":
                b, k, d, h, w = x.shape
                return x.reshape(b, k, d, h * w).permute(0, 1, 3, 2)
            if p == "BKPD->BKPD":
                b, k = x.shape[:2]
                return x.reshape(b, k * x.shape[2], x.shape[3])
            raise ValueError(f"unsupported rearrange pattern {pattern}")
        _stub("einops", rearrange=rearrange)
    for p in (str(repo), str(dino)):
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    importlib.invalidate_caches()


def load_model(repo: Path, dino: Path, ckpt_path: Path, device: str) -> tuple[torch.nn.Module, dict]:
    _prepare_imports(Path(repo), Path(dino))
    from navsim.agents.vit_perception_free_agent_v2 import vit_model
    from navsim.agents.vit_perception_free_agent_v2.vit_config import ViTPerceptionFreeConfig
    from dinov3.hub.backbones import dinov3_vitl16

    class _LocalDinoV3(torch.nn.Module):
        def __init__(self, name, feature_key="x_norm_patchtokens", causal_enc=False):
            super().__init__()
            self.base_model = dinov3_vitl16(pretrained=False)
            self.emb_dim = self.base_model.num_features

        def forward(self, x):
            return self.base_model.forward_features(x)["x_norm_patchtokens"]

    vit_model.DinoEncoder = _LocalDinoV3
    # StateSE2Index exposes X/Y/HEADING as @classmethod @property, which Python 3.13 turns into a bound method.
    from navsim.common.enums import StateSE2Index
    for _name, _val in (("X", 0), ("Y", 1), ("HEADING", 2)):
        if not isinstance(getattr(StateSE2Index, _name), int):
            setattr(StateSE2Index, _name, _val)

    class _TS:
        num_poses = POSES

    cfg = ViTPerceptionFreeConfig(model=MODEL_CFG)
    model = vit_model.ViTPerceptionFreeModel(_TS(), cfg)
    sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False, mmap=True)["state_dict"]
    pre = "agent._model."
    sub = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
    missing, unexpected = model.load_state_dict(sub, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"AD-E2E-JEPA checkpoint mismatch: missing {missing[:5]} unexpected {unexpected[:5]}")
    dtype = torch.float16 if device == "cuda" else torch.float32
    model.to(device=device, dtype=dtype).eval()
    info = {
        "model": "AD-E2E-JEPA imitation planner (DINOv3 ViT-L/16 + JEPA projector + transformer decoder)",
        "params": int(sum(p.numel() for p in model.parameters())),
        "checkpoint_tensors": f"{len(sub)}/{len(sub)}",
        "weights": "real HaoranZhu/AD-E2E-JEPA transfer_imitation_learning/with-pretrained-proj",
        "dtype": str(dtype),
    }
    return model, info


def image_tensor(images: list[np.ndarray]) -> torch.Tensor:
    from PIL import Image

    if len(images) != HIST:
        raise ValueError(f"{len(images)} frames, expected {HIST}")
    out = []
    for im in images:
        if im.ndim != 3 or im.shape[2] != 3:
            raise ValueError(f"bad image shape {im.shape}")
        f0 = im[28:-28] if im.shape[0] > 56 else im
        img = Image.fromarray(np.ascontiguousarray(f0)).resize((IMG_W, IMG_H))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        out.append(((arr - MEAN) / STD).transpose(2, 0, 1))
    return torch.from_numpy(np.stack(out).astype(np.float32))[None, :, None]


def status_tensor(ego: dict, n: int = HIST) -> torch.Tensor:
    cmd = [float(c) for c in ego["command"]][:4]
    vel = [float(v) for v in ego["velocity"]][:2]
    acc = [float(a) for a in ego["acceleration"]][:2]
    hist = [[float(v) for v in p[:3]] for p in (ego.get("history") or [])]
    if len(hist) < n:
        hist = [hist[0] if hist else [0.0, 0.0, 0.0]] * (n - len(hist)) + hist
    hist = hist[-n:]
    vels = []
    for i in range(n):
        if i == n - 1:
            vels.append(vel)
        elif i == 0:
            a, b = hist[0], hist[1]
            vels.append([(b[0] - a[0]) / DT, (b[1] - a[1]) / DT])
        else:
            a, b = hist[i - 1], hist[i + 1]
            vels.append([(b[0] - a[0]) / (2 * DT), (b[1] - a[1]) / (2 * DT)])
    rows = []
    for i in range(n):
        if i == n - 1:
            a_i = acc
        elif i == 0:
            a_i = [(vels[1][0] - vels[0][0]) / DT, (vels[1][1] - vels[0][1]) / DT]
        else:
            a_i = [(vels[i + 1][0] - vels[i - 1][0]) / (2 * DT) if i + 1 < n - 1 else (vels[n - 1][0] - vels[i - 1][0]) / (2 * DT),
                   (vels[i + 1][1] - vels[i - 1][1]) / (2 * DT) if i + 1 < n - 1 else (vels[n - 1][1] - vels[i - 1][1]) / (2 * DT)]
        rows.append([*cmd, *vels[i], *a_i])
    return torch.tensor(rows, dtype=torch.float32)[None]


def forward(model, camera: torch.Tensor, status: torch.Tensor) -> tuple[torch.Tensor, dict]:
    p = next(model.parameters())
    with torch.inference_mode():
        out = model({"camera_feature": camera.to(p.device, p.dtype), "status_feature": status.to(p.device, p.dtype)})
    traj = out["trajectory"].detach().float().cpu()
    if traj.ndim == 2:
        traj = traj[None]
    return traj[:, :POSES, :], {"finite": bool(torch.isfinite(traj).all())}


class ADE2EJEPAAdapter(Adapter):
    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "AD-E2E-JEPA")
        self.dino = ensure_dino(self.cache / "repos" / "dinov3")
        self.ckpt = ensure_weights(self.cache / "weights" / self.rover)

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, info = load_model(self.repo, self.dino, self.ckpt, self.device)
        self.info = {**info, "device": f"{self.device} {'fp16' if self.device == 'cuda' else 'fp32'}"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        fr = list(frames)[-HIST:]
        if len(fr) < HIST:
            fr = [fr[0]] * (HIST - len(fr)) + fr
        return {"camera": image_tensor([f["cam_f0"] for f in fr]), "status": status_tensor(ego)}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.model, inputs["camera"], inputs["status"])

    def to_plan(self, raw: torch.Tensor):
        return super().to_plan(raw)

    def single(self) -> dict:
        self.open()
        grad = np.linspace(50, 200, 1920, dtype=np.float64)[None, :, None].repeat(1080, 0).repeat(3, 2).astype(np.uint8)
        cam = image_tensor([grad] * HIST)
        ego = {"velocity": [6.0, 0.0], "acceleration": [0.0, 0.0], "command": [0.0, 1.0, 0.0, 0.0],
               "history": [[-3.0 * i, 0.0, 0.0] for i in (3, 2, 1, 0)]}
        traj, extra = forward(self.model, cam, status_tensor(ego))
        return {
            "state": "loaded",
            **self.info,
            "input": "gradient 1920x1080 front camera x4 history frames, straight command, 6 m/s",
            "poses": int(traj.shape[1]),
            "first_pose": [round(float(x), 4) for x in traj[0, 0]],
            "last_pose": [round(float(x), 4) for x in traj[0, -1]],
            **extra,
            "command": legacy_single_command(traj),
        }
