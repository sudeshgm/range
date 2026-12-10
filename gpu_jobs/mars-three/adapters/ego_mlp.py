"""NAVSIM EgoStatusMLP (navsim devkit-v1.1 0811876c, autonomousvision/navsim_baselines ego_status_mlp_seed_0.ckpt), the
official BLIND baseline: it reads no sensor at all (EgoStatusMLPAgent.get_sensor_config = SensorConfig.build_no_sensors)
and applies a 4-layer MLP to the ego state: velocity (2), acceleration (2), driving command (4), in that order
(EgoStatusFeatureBuilder: torch.cat([velocity, acceleration, driving_command])). Output: 8 poses x 0.5 s (x, y, heading)
in the NAVSIM ego frame, so to_plan is the identity.

Why it is in the line-up: a control. Anything a camera model scores above this number is not coming from the ego
status and the turn command alone. Fairness statement: inputs are the rover's own velocity / acceleration (from its own
pose and motion) and the turn-level command; no camera, LiDAR, target point or route geometry exists in this model.

The MLP is rebuilt from the official class body (nn.Sequential of Linear 8-512, 512-512, 512-512, 512-24 with ReLU); the
checkpoint's 8 tensors (`agent._mlp.{0,2,4,6}.{weight,bias}`) are loaded strictly. test_ego_mlp.py compares this layout
and the feature order with the pinned official source text. The navsim import is avoided on purpose (it pulls nuplan).
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

import registry
from adapters.base import Adapter, legacy_single_command
from adapters.ltf import ensure_repo

SPEC = registry.get("ego_mlp")
HF_REPO = SPEC.weights[0].repo
CKPT_FILE = SPEC.weights[0].files[0]
CKPT_BYTES = 6_518_594
HIDDEN, POSES, STATUS_DIM = 512, 8, 8
CKPT_PREFIX = "agent."
AGENT_FILE = Path("navsim") / "agents" / "ego_status_mlp_agent.py"


def build_mlp(hidden: int = HIDDEN, poses: int = POSES) -> torch.nn.Sequential:
    """EgoStatusMLPAgent.__init__, num_poses * 3 outputs."""
    return torch.nn.Sequential(
        torch.nn.Linear(STATUS_DIM, hidden), torch.nn.ReLU(),
        torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
        torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
        torch.nn.Linear(hidden, poses * 3))


def status_feature(ego: dict) -> torch.Tensor:
    """EgoStatusFeatureBuilder.compute_features: cat([velocity, acceleration, driving_command]) -> (1, 8)."""
    vel = torch.tensor(ego["velocity"], dtype=torch.float32)
    acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
    cmd = torch.tensor(ego["command"], dtype=torch.float32)
    return torch.cat([vel, acc, cmd])[None]


def load_state(ckpt_path: Path) -> tuple[torch.nn.Sequential, dict]:
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = blob["state_dict"]
    state = {k[len(CKPT_PREFIX + "_mlp."):]: v for k, v in raw.items() if k.startswith(CKPT_PREFIX + "_mlp.")}
    model = build_mlp()
    own = model.state_dict()
    bad = [k for k in own if k not in state or tuple(state[k].shape) != tuple(own[k].shape)]
    extra = [k for k in raw if not k.startswith(CKPT_PREFIX + "_mlp.")] + [k for k in state if k not in own]
    if bad or extra or len(state) != 8:
        raise RuntimeError(f"EgoStatusMLP checkpoint matched badly: {len(state)} tensors, mismatched {bad}, extra {extra}")
    model.load_state_dict(state, strict=True)
    model.float().eval()
    info = {"weights_matched": f"{len(state)}/{len(own)}", "checkpoint_tensors": len(raw),
            "params": int(sum(p.numel() for p in model.parameters())), "ckpt_epoch": blob.get("epoch"),
            "ckpt_global_step": blob.get("global_step"), "pytorch_lightning_version": blob.get("pytorch-lightning_version")}
    return model, info


class EgoMlpAdapter(Adapter):
    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "navsim-ltf")  # the same pinned devkit-v1.1 clone as ltf (source reference)
        path = self.cache / "weights" / SPEC.weights[0].subdir / CKPT_FILE
        if not (path.is_file() and path.stat().st_size == CKPT_BYTES):
            raise FileNotFoundError(f"EgoStatusMLP weight missing or not {CKPT_BYTES} bytes: {path}. Run ROVER=ego_mlp "
                                    "bash gpu_jobs/mars-three/download_weights.sh first.")
        self.ckpt = path

    def load(self) -> None:
        torch.manual_seed(0)
        self.model, info = load_state(self.ckpt)
        self.device = "cuda" if torch.cuda.is_available() and os.environ.get("EGO_MLP_DEVICE", "") == "cuda" else "cpu"
        self.model.to(self.device)  # 1.6 M parameters: CPU is the default on any machine
        self.info = {**info, "checkpoint": CKPT_FILE, "checkpoint_bytes": CKPT_BYTES, "repo_sha": SPEC.repo_sha,
                     "device": f"{self.device} fp32", "sensors": "none (blind baseline)"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        return {"ego_status": status_feature(ego)}  # frames are ignored: the model has no sensor input

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        with torch.no_grad():
            out = self.model(inputs["ego_status"].to(self.device)).reshape(-1, POSES, 3).detach().float().cpu()
        if out.shape != (1, POSES, 3) or not torch.isfinite(out).all():
            raise RuntimeError(f"EgoStatusMLP trajectory {tuple(out.shape)} or non-finite")
        return out, {}

    def single(self) -> dict:
        """MODE=single: one forward at 4.2 m/s straight, no acceleration."""
        self.open()
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [4.2, 0.0], "acceleration": [0.0, 0.0]}
        trajectory, _ = self.forward(self.preprocess([], ego))
        return {"state": "loaded", **self.info, "input": "velocity (4.2, 0), acceleration 0, straight command",
                "poses": int(trajectory.shape[1]), "first_pose": [round(float(x), 4) for x in trajectory[0, 0]],
                "last_pose": [round(float(x), 4) for x in trajectory[0, -1]],
                "command": legacy_single_command(trajectory)}
