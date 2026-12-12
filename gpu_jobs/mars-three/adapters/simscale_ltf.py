"""SimScale LTF, camera only (Tian, Yang, Li et al., "SimScale: Learning to Drive via Real-World Simulation at Scale",
OpenDriveLab/SimScale @07c3305c navsim/agents/transfuser, Apache-2.0): the NAVSIM Latent TransFuser (TransfuserModel with
latent=True: the LiDAR branch reads a learned constant, lidar_latent; no LiDAR input) re-trained by the SimScale authors
on NAVSIM navtrain + their simulated (pseudo-expert) scenes, on SimScale's 2048x512 stitch. Checkpoint
ltf_sim_navtest.ckpt from HF dataset OpenDriveLab/SimScale SimScale_ckpts/LTF/ (linked from the README, 224,560,669 B,
sha256 9c1a1765...; README EPDMS 84.4 NAVSIM v2 navtest).

Official inference path (SimScale navsim/agents/transfuser, transfuser_agent.yaml: latent True, 8 x 0.5 s):
  TransfuserFeatureBuilder.compute_features (SimScale) -> preprocess():
    camera_feature (1, 3, 512, 2048)  l0[28:-28, 416:-416] | f0[28:-28] | r0[28:-28, 416:-416] stitched,
                                      cv2.resize (2048, 512), ToTensor = hydra_mdp's stitch and rig exactly
    status_feature (1, 8)             driving_command(4), ego_velocity(2), ego_acceleration(2)
    (no lidar_feature: the builder skips it when latent=True; the model passes lidar None -> lidar_latent)
  TransfuserModel.forward -> trajectory (1, 8, 3) x, y, heading, NAVSIM ego frame, 0.5 s apart.
Deviation (none changes a weight): timm's ImageNet / bkb_path load for the image encoder is skipped (pretrained=False);
every tensor then comes from the checkpoint (strict, lidar_latent included). Deterministic (no sampling).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

import navsim_path
import registry
from adapters import hydra_mdp as H
from adapters import simscale_dd as SD
from adapters.base import Adapter, legacy_single_command

SPEC = registry.get("simscale_ltf")
CKPT_REL = SPEC.weights[0].files[0]  # SimScale_ckpts/LTF/ltf_sim_navtest.ckpt
CKPT_BYTES = 224_560_669
CKPT_SHA256 = dict(SPEC.weights[0].known_sha256)[CKPT_REL]
AGENT_DIR = Path("navsim") / "agents" / "transfuser"
FEATURES_FILE = AGENT_DIR / "transfuser_features.py"
CONFIG_YAML = Path("navsim") / "planning" / "script" / "config" / "common" / "agent" / "transfuser_agent.yaml"
CKPT_PREFIX = "agent._transfuser_model."
NUM_POSES = 8


def build_model(repo: Path):
    import adapters.ltf as ltf

    navsim_path.use_navsim(repo)
    navsim_path.stub_nuplan_for_pad()
    ltf.install_features_module(repo, FEATURES_FILE)
    from navsim.agents.transfuser.transfuser_config import TransfuserConfig
    from navsim.agents.transfuser.transfuser_model import TransfuserModel
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    config = TransfuserConfig()  # SimScale defaults: latent=True
    config.latent = True
    sampling = TrajectorySampling(time_horizon=4, interval_length=0.5)  # transfuser_agent.yaml
    with ltf.no_pretrained_download():
        model = TransfuserModel(sampling, config)
    return model, config, sampling


def load_model(repo: Path, ckpt_path: Path) -> tuple[torch.nn.Module, dict]:
    model, config, sampling = build_model(repo)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    state = {k[len(CKPT_PREFIX):]: v for k, v in raw.items() if k.startswith(CKPT_PREFIX)}
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in raw if not k.startswith(CKPT_PREFIX)] + [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if missing or unexpected or wrong or len(state) != len(own):
        raise RuntimeError(f"SimScale LTF checkpoint matched badly: {len(state)} tensors (model {len(own)}), "
                           f"missing {missing[:6]}, unexpected {unexpected[:6]}, wrong shape {wrong[:6]}")
    model.load_state_dict(state, strict=True)
    model.float().eval()
    if getattr(model._backbone, "lidar_latent", None) is None or not config.latent:
        raise RuntimeError("expected the camera-only model (latent=True, lidar_latent in the checkpoint)")
    info = {"weights_matched": f"{len(state)}/{len(own)}", "checkpoint_tensors": len(raw),
            "params": int(sum(p.numel() for p in model.parameters())), "latent": True, "lidar_input": "none (lidar_latent)",
            "num_poses": int(sampling.num_poses), "interval_length": float(sampling.interval_length),
            "ckpt_epoch": blob.get("epoch"), "ckpt_global_step": blob.get("global_step")}
    if info["num_poses"] != NUM_POSES:
        raise RuntimeError(f"unexpected poses {info['num_poses']}")
    return model, info


def forward(model: torch.nn.Module, camera: torch.Tensor, status: torch.Tensor) -> tuple[torch.Tensor, dict]:
    device = next(model.parameters()).device
    feats = {"camera_feature": camera.to(device), "status_feature": status.to(device)}
    with torch.no_grad():
        out = model(feats)
    trajectory = out["trajectory"].detach().float().cpu()
    if trajectory.shape != (1, NUM_POSES, 3) or not torch.isfinite(trajectory).all():
        raise RuntimeError(f"SimScale LTF trajectory {tuple(trajectory.shape)} or non-finite")
    labels = out["agent_labels"].detach().float().cpu()
    return trajectory, {"agents_above_0.5": int((labels.sigmoid() > 0.5).sum())}


class SimscaleLtfAdapter(Adapter):
    def setup(self) -> None:
        self.repo = SD.ensure_repo(self.cache / "simscale-repo")
        if SPEC.repo_sha != SD.SPEC.repo_sha:
            raise RuntimeError("simscale_ltf and simscale_dd must pin the same SimScale commit")
        path = self.cache / "weights" / SPEC.weights[0].subdir / CKPT_REL
        if not (path.is_file() and path.stat().st_size == CKPT_BYTES):
            got = path.stat().st_size if path.is_file() else "missing"
            raise FileNotFoundError(f"SimScale LTF weight {path}: size {got}, expected {CKPT_BYTES}. Run "
                                    "ROVER=simscale_ltf bash gpu_jobs/mars-three/download_weights.sh first. No command invented.")
        self.sha = H.sha256_file(path)
        if self.sha != CKPT_SHA256:
            raise RuntimeError(f"{path} sha256 {self.sha} != {CKPT_SHA256}")
        self.ckpt = path

    def load(self) -> None:
        self.model, info = load_model(self.repo, self.ckpt)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, "checkpoint": Path(CKPT_REL).name, "checkpoint_bytes": CKPT_BYTES,
                     "checkpoint_sha256": self.sha, "repo_sha": SPEC.repo_sha, "device": f"{self.device} fp32"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        cmd = torch.tensor(ego["command"], dtype=torch.float32)
        vel = torch.tensor(ego["velocity"], dtype=torch.float32)
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        return {"camera_feature": H.camera_feature([frames[-1][n] for n in H.CAMS]),
                "status_feature": torch.cat([cmd, vel, acc])[None]}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.model, inputs["camera_feature"], inputs["status_feature"])

    def single(self) -> dict:
        self.open()
        grad = np.linspace(50, 200, H.CAM_W, dtype=np.float64)[None, :, None].repeat(H.CAM_H, 0).repeat(3, 2)
        camera = (torch.from_numpy(grad.astype(np.uint8)).float().permute(2, 0, 1) / 255.0)[None]
        status = torch.tensor([[0, 1, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)
        trajectory, extra = forward(self.model, camera, status)
        return {"state": "loaded", **self.info, "input": "gradient 2048x512 stitch, straight command, zero speed",
                "poses": int(trajectory.shape[1]), "first_pose": [round(float(x), 4) for x in trajectory[0, 0]],
                "last_pose": [round(float(x), 4) for x in trajectory[0, -1]], **extra,
                "command": legacy_single_command(trajectory)}
