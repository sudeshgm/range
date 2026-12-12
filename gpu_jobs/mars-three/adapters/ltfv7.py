"""LTFv7 (BeyondDrive, wjl2244/BeyondDrive @f0c6abe7, navsim/agents/transfuser): NAVSIM's Latent TransFuser (latent=True:
the LiDAR branch reads a learned constant, lidar_latent; the LiDAR raster is never read) with BeyondDrive's delta
trajectory head (use_delta_traj=True: the MLP predicts per-step deltas, cumsum_traj integrates them) and BeyondDrive's
negative-sample training. Checkpoint LTFv7-PDMS_89.841.ckpt from the README's Google Drive link (id
1ctVDgZf5yAr0oHiUKUe0CSOWWv3fRdZA, 223,716,515 B; README PDMS 89.8, NAVSIM v1 navtest).

Official inference path (scripts/evaluation/run_evaluation_transfuser.sh: agent=transfuser_agent,
agent.config.use_delta_traj=True, agent.config.latent=True): TransfuserFeatureBuilder = navsim v1.1's ->
the ltf adapter's preprocess exactly (l0 | f0 | r0 cropped, 1024x256 stitch, status = command(4) + velocity(2) +
acceleration(2)); the builder's lidar_feature is replaced by lidar_latent in the backbone (only its batch size is read),
so zeros are passed as the ltf adapter does. Output trajectory (1, 8, 3) x, y, heading, NAVSIM ego frame, 0.5 s apart.
Deviation (none changes a weight): timm's ImageNet init is skipped (pretrained=False); every tensor then comes from the
checkpoint (strict). Deterministic.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import torch

import navsim_path
import registry
from adapters import hydra_mdp as H
from adapters import ltf as LTF
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("ltfv7")
CKPT_FILE = SPEC.weights[0].files[0]  # LTFv7-PDMS_89.841.ckpt
CKPT_BYTES = 223_716_515
CKPT_SHA256 = dict(SPEC.weights[0].known_sha256)[CKPT_FILE]
CKPT_PREFIX = "agent._transfuser_model."
NUM_POSES = 8


def ensure_repo(dest: Path) -> Path:
    if not (dest / "navsim" / "agents" / "transfuser" / "transfuser_model.py").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--filter=blob:none", "--no-checkout", SPEC.repo, str(dest)])
        run(["git", "sparse-checkout", "set", "--no-cone", "/navsim/", "/scripts/"], cwd=dest)
        run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", SPEC.repo_sha], cwd=dest)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != SPEC.repo_sha:
        raise SystemExit(f"BeyondDrive HEAD {sha} is not {SPEC.repo_sha}")
    return dest


def load_model(repo: Path, ckpt_path: Path) -> tuple[torch.nn.Module, dict]:
    navsim_path.use_navsim(repo)
    navsim_path.stub_nuplan_for_pad()
    LTF.install_features_module(repo)
    from navsim.agents.transfuser.transfuser_config import TransfuserConfig
    from navsim.agents.transfuser.transfuser_model import TransfuserModel

    config = TransfuserConfig()
    config.latent = True  # run_evaluation_transfuser.sh: agent.config.latent=True
    config.use_delta_traj = True  # agent.config.use_delta_traj=True (also the BeyondDrive default)
    with LTF.no_pretrained_download():
        model = TransfuserModel(config)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    state = {k[len(CKPT_PREFIX):]: v for k, v in raw.items() if k.startswith(CKPT_PREFIX)}
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in raw if not k.startswith(CKPT_PREFIX)] + [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if missing or unexpected or wrong or len(state) != len(own):
        raise RuntimeError(f"LTFv7 checkpoint matched badly: {len(state)} tensors (model {len(own)}), missing "
                           f"{missing[:6]}, unexpected {unexpected[:6]}, wrong shape {wrong[:6]}")
    model.load_state_dict(state, strict=True)
    model.float().eval()
    if getattr(model._backbone, "lidar_latent", None) is None:
        raise RuntimeError("expected the latent (camera-only) model")
    info = {"weights_matched": f"{len(state)}/{len(own)}", "checkpoint_tensors": len(raw),
            "params": int(sum(p.numel() for p in model.parameters())), "latent": True, "use_delta_traj": True,
            "lidar_input": "none (lidar_latent)", "num_poses": int(config.trajectory_sampling.num_poses),
            "ckpt_epoch": blob.get("epoch"), "ckpt_global_step": blob.get("global_step")}
    if info["num_poses"] != NUM_POSES:
        raise RuntimeError(f"unexpected poses {info['num_poses']}")
    return model, info


class Ltfv7Adapter(Adapter):
    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "beyonddrive-repo")
        path = self.cache / "weights" / SPEC.weights[0].subdir / CKPT_FILE
        if not (path.is_file() and path.stat().st_size == CKPT_BYTES):
            got = path.stat().st_size if path.is_file() else "missing"
            raise FileNotFoundError(f"LTFv7 weight {path}: size {got}, expected {CKPT_BYTES}. Run "
                                    "ROVER=ltfv7 bash gpu_jobs/mars-three/download_weights.sh first. No command invented.")
        self.sha = H.sha256_file(path)
        if self.sha != CKPT_SHA256:
            raise RuntimeError(f"{path} sha256 {self.sha} != {CKPT_SHA256}")
        self.ckpt = path

    def load(self) -> None:
        self.model, info = load_model(self.repo, self.ckpt)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, "checkpoint": CKPT_FILE, "checkpoint_bytes": CKPT_BYTES, "checkpoint_sha256": self.sha,
                     "repo_sha": SPEC.repo_sha, "device": f"{self.device} fp32"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        cmd = torch.tensor(ego["command"], dtype=torch.float32)
        vel = torch.tensor(ego["velocity"], dtype=torch.float32)
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        return {"camera_feature": LTF.camera_feature([frames[-1][n] for n in LTF.CAMS]),
                "status_feature": torch.cat([cmd, vel, acc])[None]}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return LTF.forward(self.model, inputs["camera_feature"], inputs["status_feature"])

    def single(self) -> dict:
        self.open()
        grad = np.linspace(50, 200, LTF.CAM_W, dtype=np.float64)[None, :, None].repeat(LTF.CAM_H, 0).repeat(3, 2)
        camera = (torch.from_numpy(grad.astype(np.uint8)).float().permute(2, 0, 1) / 255.0)[None]
        status = torch.tensor([[0, 1, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)
        trajectory, extra = LTF.forward(self.model, camera, status)
        return {"state": "loaded", **self.info, "input": "gradient 1024x256 stitch, straight command, zero speed",
                "poses": int(trajectory.shape[1]), "first_pose": [round(float(x), 4) for x in trajectory[0, 0]],
                "last_pose": [round(float(x), 4) for x in trajectory[0, -1]], **extra,
                "command": legacy_single_command(trajectory)}
