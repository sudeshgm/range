"""ZTRS (Zero-Imitation End-to-end Autonomous Driving with Trajectory Scoring; Li, Yao, Wang et al., ECCV 2026,
arXiv 2510.24108), the official release woxihuanjiangguo/ZTRS (Apache-2.0, a fork of NVlabs/GTRS with
navsim/agents/ztrs added). Checkpoint ztrs_vov.ckpt from HF Zzxxxxxxxx/ZTRS (linked from the ZTRS README; revision
ec9216f1, 958,286,509 B, sha256 26d45c0e...; epoch 12, step 3120, PL 2.2.1): V2-99 backbone, trained with reinforcement
learning only (Exhaustive Policy Optimization over the vocabulary, no imitation target). README EPDMS 45.5 (navhard).

The same Hydra trunk as adapters/hydra_mdp.py (HydraBackbone VoV V-99-eSE on the 2048x512 l0 | f0 | r0 stitch, 16x64
image tokens, HydraTrajHead over a fixed trajectory vocabulary), but the official class is ztrs.hydra_model.HydraRLModel
with the ztrs_vov.yaml config: extra_feat (vocabulary embedded with its normalised per-step differences, dp_model.diff_traj),
an 'rl' policy head and a 'history_comfort' head instead of 'imi', and the ZTRS inference score
    0.05 log softmax(rl) + 0.5 (log s(TL) + log s(NC) + log s(DAC) + log s(DDC)) + 8 log(5 s(TTC) + 5 s(EP) + 5 s(LK)).
Inputs are hydra_mdp's exactly: camera_feature = the stitch (ToTensor, RGB in [0, 1]) and status_feature = command(4) +
velocity(2) + acceleration(2) (num_ego_status=1). No LiDAR (get_sensor_config: lidar_pc=[]), no target / goal / route
point. Output: the argmax vocabulary trajectory, 40 poses (x, y, heading) 0.1 s apart in the NAVSIM ego frame.

Choices (each checked in test_ztrs.py):
  - Vocabulary = the checkpoint's own 16384 trajectories (== traj_final/16384.npy, the ztrs_vov.yaml vocab_path and the
    paper's default |A| = 16384 for training and inference, its best navtest setting). The repo's docs/ztrs_inference.md
    navhard command overrides vocab_path to traj_final/8192.npy (ZTRSAgent.initialize drops the stored vocabulary);
    that 8192 set is not a subset of the 16384 one. Here the stored 16384 one is loaded strictly (801/801).
  - ec_target: ztrs_vov.yaml sets ec_target=True with no_cond=True. Then HydraRLModel.forward also runs
    prev_frame_inference on the previous frame (camera_feature[-2], status_feature[1]) under no_grad and only stores the
    result as output['prev_trajs'] (a training-loss input): with no_cond=True it never reaches the keyval tokens, the
    scores or the selected trajectory, and it creates no parameters. The adapter builds the model with ec_target=False,
    so one frame is read (history_frames=1); test_ztrs.py checks on the real weights that the trajectory, index and all
    head outputs are identical with ec_target=True fed a different previous frame.
  - dp_model.diff_traj is taken from the pinned navsim/agents/dp/dp_model.py source (its module constants and the
    function, executed from the file's AST) so diffusers, which only the diffusion-policy classes in that file need, is not
    imported. VoVNet.init_weights (the DD3D init download) is skipped: every tensor comes from the checkpoint.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import torch

import navsim_path
import registry
from adapters import hydra_mdp as H
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("ztrs")
REPO = SPEC.repo
REPO_SHA = SPEC.repo_sha
CKPT_FILE = SPEC.weights[0].files[0]  # ztrs_vov.ckpt
CKPT_BYTES = 958_286_509
CKPT_PREFIX = "agent.model."
WEIGHTS_EXPECTED = 801  # 800 parameters / buffers + _trajectory_head.vocab (16384, 40, 3)
VOCAB_FILE = Path("traj_final") / "16384.npy"
VOCAB_SHA256 = H.VOCAB_SHA256  # the same 16384.npy as NVlabs/GTRS 92a740d
VOCAB_SHAPE = (16384, 40, 3)
NUM_POSES, DT = SPEC.plan.poses, SPEC.plan.dt  # 40, 0.1
MODEL_FILE = Path("navsim") / "agents" / "ztrs" / "hydra_model.py"
DP_MODEL_FILE = Path("navsim") / "agents" / "dp" / "dp_model.py"
CONFIG_YAML = Path("navsim") / "planning" / "script" / "config" / "common" / "agent" / "ztrs_vov.yaml"
HEADS = ("no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "ego_progress",
         "driving_direction_compliance", "lane_keeping", "traffic_light_compliance", "history_comfort")


def ensure_repo(dest: Path) -> Path:
    """woxihuanjiangguo/ZTRS at the pinned commit (shallow clone, then fetch of the SHA)."""
    if not (dest / MODEL_FILE).exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", REPO, str(dest)])
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        run(["git", "fetch", "--depth", "1", "origin", REPO_SHA], cwd=dest)
        run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", REPO_SHA], cwd=dest)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        raise SystemExit(f"ZTRS HEAD {sha} is not {REPO_SHA}")
    return dest


def install_diff_traj(repo: Path) -> None:
    """navsim.agents.dp.dp_model with only its module constants and diff_traj, executed from the pinned source (the
    file's other classes need diffusers; HydraRLModel imports diff_traj alone)."""
    path = repo / DP_MODEL_FILE
    tree = ast.parse(path.read_text(), filename=str(path))
    keep = [n for n in tree.body if isinstance(n, ast.Assign) or (isinstance(n, ast.FunctionDef) and n.name == "diff_traj")]
    if not any(isinstance(n, ast.FunctionDef) for n in keep):
        raise RuntimeError(f"diff_traj not found in {path}")
    mod = types.ModuleType("navsim.agents.dp.dp_model")
    mod.__file__ = str(path)
    mod.__dict__["torch"] = torch
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), mod.__dict__)
    import navsim.agents  # noqa: F401  (the real package from use_navsim)
    pkg = types.ModuleType("navsim.agents.dp")
    pkg.__path__ = [str(repo / "navsim" / "agents" / "dp")]
    sys.modules.setdefault("navsim.agents.dp", pkg)
    sys.modules["navsim.agents.dp.dp_model"] = mod


def import_official(repo: Path):
    import adapters.ltf as ltf

    navsim_path.use_navsim(repo)
    navsim_path.stub_nuplan_for_pad()
    ltf.install_features_module(repo)
    install_diff_traj(repo)
    from navsim.agents.ztrs.hydra_config import HydraRLConfig
    from navsim.agents.ztrs.hydra_model import HydraRLModel

    return HydraRLConfig, HydraRLModel


def config_overrides(repo: Path) -> dict:
    """ztrs_vov.yaml config values (vov_ckpt / ckpt_path / pdm_gt_path are training-only paths). ec_target=False: see the
    module docstring (with no_cond=True it only adds the unused prev_trajs output)."""
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    return dict(vocab_path=str(repo / VOCAB_FILE), vocab_size=16384, lidar_seq_len=4, sigma=0.5,
                trajectory_imi_weight=1.0, progress_weight=2.0, vocab_dropout=False, pg_loss=True,
                normalize_vocab_pos=True, ec_target=False, no_cond=True, extra_feat=True,
                camera_width=H.CAM_W, camera_height=H.CAM_H, img_vert_anchors=16, img_horz_anchors=64,
                backbone_type="vov", vov_ckpt="", lr_mult_backbone=1.0,
                trajectory_sampling=TrajectorySampling(time_horizon=4, interval_length=0.1))


def load_model(repo: Path, ckpt_path: Path) -> tuple[torch.nn.Module, dict]:
    vocab_path = repo / VOCAB_FILE
    if H.sha256_file(vocab_path) != VOCAB_SHA256:
        raise RuntimeError(f"{vocab_path} sha256 is not {VOCAB_SHA256}")
    HydraRLConfig, HydraRLModel = import_official(repo)
    config = HydraRLConfig(**config_overrides(repo))
    with H.no_dd3d_init():
        model = HydraRLModel(config)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    state = {k[len(CKPT_PREFIX):]: v for k, v in raw.items() if k.startswith(CKPT_PREFIX)}
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in raw if not k.startswith(CKPT_PREFIX)] + [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if missing or unexpected or wrong or len(state) != WEIGHTS_EXPECTED or len(own) != WEIGHTS_EXPECTED:
        raise RuntimeError(f"ZTRS checkpoint matched badly: {len(state)} tensors (model {len(own)}), missing "
                           f"{len(missing)} {missing[:6]}, unexpected {len(unexpected)} {unexpected[:6]}, wrong shape "
                           f"{len(wrong)} {wrong[:6]}")
    vocab_key = "_trajectory_head.vocab"
    if not torch.equal(state[vocab_key], own[vocab_key]):
        raise RuntimeError("checkpoint vocabulary differs from traj_final/16384.npy")
    model.load_state_dict(state, strict=True)
    model.float().eval()
    info = {"weights_matched": f"{len(state)}/{len(own)}", "checkpoint_tensors": len(raw),
            "params": int(sum(p.numel() for p in model.parameters())),
            "vocab": f"{VOCAB_FILE} {tuple(model._trajectory_head.vocab.shape)} == checkpoint",
            "backbone": "vov V-99-eSE", "ec_target": bool(config.ec_target), "no_cond": bool(config.no_cond),
            "extra_feat": bool(config.extra_feat), "top_k": int(config.top_k),
            "num_poses": int(config.trajectory_sampling.num_poses),
            "interval_length": float(config.trajectory_sampling.interval_length),
            "ckpt_epoch": blob.get("epoch"), "ckpt_global_step": blob.get("global_step"),
            "pytorch_lightning_version": blob.get("pytorch-lightning_version")}
    if tuple(model._trajectory_head.vocab.shape) != VOCAB_SHAPE or info["num_poses"] != NUM_POSES:
        raise RuntimeError(f"unexpected vocabulary {tuple(model._trajectory_head.vocab.shape)} / poses")
    return model, info


def forward(model: torch.nn.Module, camera: torch.Tensor, status: torch.Tensor) -> tuple[torch.Tensor, dict]:
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    # the official builder's lists: camera_feature[-1] and status_feature[0] are the current frame
    feats = {"camera_feature": [camera.to(device)], "status_feature": [status.to(device)]}
    with torch.no_grad():
        out = model(feats)
    trajectory = out["trajectory"].detach().float().cpu()
    if trajectory.shape != (1, NUM_POSES, 3) or not torch.isfinite(trajectory).all():
        raise RuntimeError(f"ZTRS trajectory {tuple(trajectory.shape)} or non-finite")
    idx = int(out["selected_indices"][0])
    extra = {"selected_index": idx, "rl_logit": round(float(out["rl"][0, idx]), 4)}
    extra.update({f"p_{k}": round(float(out[k][0, idx].sigmoid()), 4) for k in HEADS})
    if cuda:
        extra["cuda_max_mem_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
    return trajectory, extra


class ZtrsAdapter(Adapter):
    def setup(self) -> None:
        self.deps = H.ensure_deps(self.cache)
        self.repo = ensure_repo(self.cache / "ztrs-repo")
        path = self.cache / "weights" / SPEC.weights[0].subdir / CKPT_FILE
        if not (path.is_file() and path.stat().st_size == CKPT_BYTES):
            raise FileNotFoundError(f"ZTRS weight missing or not {CKPT_BYTES} bytes: {path}. Run ROVER=ztrs bash "
                                    "gpu_jobs/mars-three/download_weights.sh first. No command invented.")
        self.ckpt = path

    def load(self) -> None:
        torch.backends.cuda.enable_flash_sdp(False)  # FP16/BF16-only kernel; FP32 never used it
        self.model, info = load_model(self.repo, self.ckpt)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, **self.deps, "checkpoint": CKPT_FILE, "checkpoint_bytes": CKPT_BYTES,
                     "repo_sha": REPO_SHA, "device": f"{self.device} fp32"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        cmd = torch.tensor(ego["command"], dtype=torch.float32)
        vel = torch.tensor(ego["velocity"], dtype=torch.float32)
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        return {"camera_feature": H.camera_feature([frames[-1][n] for n in H.CAMS]),
                "status_feature": torch.cat([cmd, vel, acc])[None]}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.model, inputs["camera_feature"], inputs["status_feature"])

    def single(self) -> dict:
        """MODE=single: one forward on a gradient stitch, straight command, zero speed (as hydra_mdp)."""
        self.open()
        grad = np.linspace(50, 200, H.CAM_W, dtype=np.float64)[None, :, None].repeat(H.CAM_H, 0).repeat(3, 2)
        camera = (torch.from_numpy(grad.astype(np.uint8)).float().permute(2, 0, 1) / 255.0)[None]
        status = torch.tensor([[0, 1, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)
        trajectory, extra = forward(self.model, camera, status)
        return {"state": "loaded", **self.info, "input": "gradient 2048x512 stitch, straight command, zero speed",
                "poses": int(trajectory.shape[1]), "first_pose": [round(float(x), 4) for x in trajectory[0, 0]],
                "last_pose": [round(float(x), 4) for x in trajectory[0, -1]], **extra,
                "command": legacy_single_command(trajectory[:, 4::5])}
