"""MeanFuser (CVPR 2026, arXiv 2602.20060; wjl2244/MeanFuser @8de8ba62, Apache-2.0) and MeanFuser + BeyondDrive
(ECCV 2026, arXiv 2605.19771; wjl2244/BeyondDrive @f0c6abe7, its navsim/agents/meanfuser). Camera only, NAVSIM v1.

Rovers (same adapter class, one registry entry each):
  meanfuser    meanfuser_pdms_89.0.ckpt, Google Drive id 16989kIYhM3wQgxjSKvRFfK9cdKZfuU2P (222,791,999 B, 752 tensors,
               epoch 71), README PDMS 89.0.
  beyonddrive  MeanFuser + BeyondDrive, Google Drive id 1yXXlCLWfywht1S1wGliNow5e56_0-9YN (222,797,305 B, 752 tensors,
               epoch 85), README PDMS 90.3. The MeanFuser README links the same weights under id
               1ztGNrSHNuxQBQf9HVzyV9lwCHb9B0aKn (222,800,337 B): all 752 tensors are bit-identical.
  BeyondDrive's own FlowPolicy checkpoint (FlowPolicy-PDMS_87.0.ckpt) is NOT built: it is a LiDAR model (see below).

Official inference path (scripts/evaluation/run_meanfuser_evaluation.sh: agent=meanfuser_agent, num_proposals=8,
noise_type=multi_gaussian; the yaml sets lidar_seq_len=4):
  MFFeatureBuilder: cam_l0[28:-28, 416:-416] | cam_f0[28:-28] | cam_r0[28:-28, 416:-416] stitched (1024x4096) and
    cv2.resize to (camera_width, camera_height) = (1024, 256), transforms.ToTensor -> (3, 256, 1024) RGB in [0, 1].
    Rendered here directly at each camera's share of the stitch (272 + 480 + 272 wide, 256 high), as the ltf adapter.
  status_feature = driving_command(4) + ego_velocity(2) + ego_acceleration(2) of the current frame (num_ego_status=1).
  latent=True: the backbone replaces lidar_feature with the learned lidar_latent (1, 4, 256, 256 in the checkpoints);
    no LiDAR is read (sensor config lidar_pc=[]).
  MeanfuserModel.forward: encoder -> one-step MeanFlow sampling of 8 proposals from multi-Gaussian noise -> ARM head
    reconstructs the trajectory. Output trajectory (1, 8, 3) x, y, heading, NAVSIM ego frame, 0.5 s apart.
Fairness: cameras + command + velocity + acceleration only. The official compute_trajectory hands the cached targets
(including the ground-truth future trajectory) to forward; forward passes targets['trajectory'] to
MeanFlowHead.sample(encoder_output, gt_trajectorys=None), whose body never reads gt_trajectorys. The adapter passes a
zero dummy and test_wave1_adapters checks that a different dummy leaves the plan bit-identical.
BeyondDrive only adds a training loss (use_beyonddrive, rde_loss against negative samples, training only); its
MeanFuser inference is the same code path.
Deviations (none changes a weight): timm's ImageNet init is skipped (pretrained=False); the strict load overwrites
every tensor. The multi-Gaussian anchors come from the repo's tools/gaussian_mixed_noise/navtrain_8_mean_std.pkl and
are then overwritten by the checkpoint's own cluster_trajs / gaussian_mean / gaussian_std.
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

AGENT_DIR = Path("navsim") / "agents" / "meanfuser"
GMN_REL = Path("tools") / "gaussian_mixed_noise" / "navtrain_8_mean_std.pkl"
CKPT_PREFIX = "agent.meanfuser_model."
WEIGHTS_EXPECTED = 752
LIDAR_SEQ_LEN = 4  # meanfuser_agent.yaml: config.lidar_seq_len: 4 (lidar_latent is (1, 4, 256, 256))
NUM_POSES = 8
CAMS = LTF.CAMS


def ensure_repo(dest: Path, spec: registry.RoverSpec) -> Path:
    if not (dest / AGENT_DIR / "meanfuser_model.py").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--filter=blob:none", "--no-checkout", spec.repo, str(dest)])
        run(["git", "sparse-checkout", "set", "--no-cone", "/navsim/", "/scripts/", "/tools/"], cwd=dest)
        run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", spec.repo_sha], cwd=dest)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != spec.repo_sha:
        raise SystemExit(f"{spec.name}: repo HEAD {sha} is not {spec.repo_sha}")
    return dest


def load_model(repo: Path, ckpt_path: Path) -> tuple[torch.nn.Module, dict]:
    navsim_path.use_navsim(repo)
    navsim_path.stub_nuplan_for_pad()
    from navsim.agents.meanfuser.meanfuser_config import MeanfuserConfig
    from navsim.agents.meanfuser.meanfuser_model import MeanfuserModel

    config = MeanfuserConfig()
    config.lidar_seq_len = LIDAR_SEQ_LEN
    config.navtrain_mean_std_path = str(repo / GMN_REL)
    if not config.latent:
        raise RuntimeError("MeanFuser config.latent is not True: the model would read LiDAR")
    with LTF.no_pretrained_download():
        model = MeanfuserModel(config)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    state = {k[len(CKPT_PREFIX):]: v for k, v in raw.items() if k.startswith(CKPT_PREFIX)}
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in raw if not k.startswith(CKPT_PREFIX)] + [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if missing or unexpected or wrong or len(state) != WEIGHTS_EXPECTED or len(own) != WEIGHTS_EXPECTED:
        raise RuntimeError(f"MeanFuser checkpoint matched badly: {len(state)} tensors (model {len(own)}), missing "
                           f"{missing[:6]}, unexpected {unexpected[:6]}, wrong shape {wrong[:6]}")
    model.load_state_dict(state, strict=True)
    model.float().eval()
    if getattr(model._backbone, "lidar_latent", None) is None:
        raise RuntimeError("expected the latent (camera-only) MeanFuser")
    info = {"weights_matched": f"{len(state)}/{len(own)}", "checkpoint_tensors": len(raw),
            "params": int(sum(p.numel() for p in model.parameters())), "latent": True,
            "lidar_seq_len": LIDAR_SEQ_LEN, "noise_type": config.noise_type,
            "num_proposals": int(config.num_proposals), "num_sample_steps": int(config.num_sample_steps),
            "lidar_input": "none (lidar_latent)", "num_poses": int(config.trajectory_sampling.num_poses),
            "ckpt_epoch": blob.get("epoch"), "ckpt_global_step": blob.get("global_step")}
    if info["num_poses"] != NUM_POSES:
        raise RuntimeError(f"unexpected poses {info['num_poses']}")
    return model, info


def forward(model: torch.nn.Module, camera: torch.Tensor, status: torch.Tensor,
            dummy_target: torch.Tensor | None = None) -> tuple[torch.Tensor, dict]:
    device = next(model.parameters()).device
    dummy = torch.zeros(1, NUM_POSES, 3) if dummy_target is None else dummy_target
    feats = {"camera_feature": camera.to(device), "status_feature": status.to(device)}
    with torch.no_grad():
        out = model(feats, {"trajectory": dummy.to(device)})
    trajectory = out["trajectory"].detach().float().cpu()
    if trajectory.shape != (1, NUM_POSES, 3) or not torch.isfinite(trajectory).all():
        raise RuntimeError(f"MeanFuser trajectory {tuple(trajectory.shape)} or non-finite")
    extra = {}
    if "pred_trajectorys" in out:
        extra["proposals"] = int(out["pred_trajectorys"].shape[1])
    return trajectory, extra


class MeanfuserAdapter(Adapter):
    def setup(self) -> None:
        w = self.spec.weights[0]
        self.repo = ensure_repo(self.cache / f"{self.rover}-repo", self.spec)
        path = self.cache / "weights" / w.subdir / w.files[0]
        size = CKPT_BYTES[self.rover]
        if not (path.is_file() and path.stat().st_size == size):
            got = path.stat().st_size if path.is_file() else "missing"
            raise FileNotFoundError(f"{self.rover} weight {path}: size {got}, expected {size}. Run "
                                    f"ROVER={self.rover} bash gpu_jobs/mars-three/download_weights.sh first.")
        self.sha = H.sha256_file(path)
        want = dict(w.known_sha256)[w.files[0]]
        if self.sha != want:
            raise RuntimeError(f"{path} sha256 {self.sha} != {want} (a Google Drive quota page would not match)")
        self.ckpt = path

    def load(self) -> None:
        self.model, info = load_model(self.repo, self.ckpt)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        w = self.spec.weights[0]
        self.info = {**info, "checkpoint": w.files[0], "checkpoint_bytes": CKPT_BYTES[self.rover],
                     "checkpoint_sha256": self.sha, "repo_sha": self.spec.repo_sha, "device": f"{self.device} fp32"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        cmd = torch.tensor(ego["command"], dtype=torch.float32)
        vel = torch.tensor(ego["velocity"], dtype=torch.float32)
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        return {"camera_feature": LTF.camera_feature([frames[-1][n] for n in CAMS]),
                "status_feature": torch.cat([cmd, vel, acc])[None]}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.model, inputs["camera_feature"], inputs["status_feature"])

    def single(self) -> dict:
        self.open()
        grad = np.linspace(50, 200, LTF.CAM_W, dtype=np.float64)[None, :, None].repeat(LTF.CAM_H, 0).repeat(3, 2)
        camera = (torch.from_numpy(grad.astype(np.uint8)).float().permute(2, 0, 1) / 255.0)[None]
        status = torch.tensor([[0, 1, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)
        trajectory, extra = forward(self.model, camera, status)
        return {"state": "loaded", **self.info, "input": "gradient 1024x256 stitch, straight command, zero speed",
                "poses": int(trajectory.shape[1]), "first_pose": [round(float(x), 4) for x in trajectory[0, 0]],
                "last_pose": [round(float(x), 4) for x in trajectory[0, -1]], **extra,
                "command": legacy_single_command(trajectory)}


CKPT_BYTES = {"meanfuser": 222_791_999, "beyonddrive": 222_797_305}
