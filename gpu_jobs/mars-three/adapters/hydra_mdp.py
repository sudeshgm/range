"""Hydra-MDP (img only), the official NVlabs release in the GTRS repo (NVlabs/GTRS; Hydra-MDP authors Zhenxin Li,
Shiyi Lan et al. NVlabs/Hydra-MDP itself only has a README: "Delay in code and model release due to company policy").
Checkpoint hydra_mdp_vov.ckpt (HF Zzxxxxxxxx/gtrs, linked from the GTRS README), V2-99 backbone, 16384-trajectory
vocabulary, trained on NAVSIM navtrain with the NAVSIM v2 sub-scores (README: EPDMS 37.5 on navhard). Camera only:
the agent's SensorConfig asks for no LiDAR (lidar_pc=[]), so no sensor is faked. CPU/GPU FP32.

Official inference path (docs/gtrs_inference.md "Hydra-MDP": run_pdm_score_gpu_v2.py agent=hydra_mdp_vov
+combined_inference=false trainer.params.precision=32 agent.config.vocab_path=traj_final/16384.npy):
  HydraFeatureBuilder.compute_features -> preprocess() here:
    camera_feature  [(1, 3, 512, 2048)]  l0[28:-28, 416:-416] | f0[28:-28] | r0[28:-28, 416:-416] stitched (4096x1024),
                                         cv2.resize (2048, 512), transforms.ToTensor (RGB in [0, 1], no normalisation).
                                         The builder stacks seq_len=2 frames; HydraModel.forward reads only [-1].
    status_feature  [(1, 8)]             num_ego_status=1: driving_command(4), ego_velocity(2), ego_acceleration(2)
  HydraModel.forward -> forward() here: VoVNet V-99-eSE (RGB->BGR inside) -> 16x64 pool -> 1x1 conv to 256 ->
    + keyval embedding (1024 tokens; use_back_view=False, so front only) -> HydraTrajHead: the 16384 vocabulary
    trajectories embedded, MemoryEffTransformer, 3 decoder layers over the image tokens, + status encoding, 8 heads
    (imi + 7 PDM sub-scores) combined into one score; argmax picks trajectory = vocab[index], (1, 40, 3) x, y,
    heading in the NAVSIM ego frame, 0.1 s apart (TrajectorySampling(time_horizon=4, interval_length=0.1)).
The cameras are rendered directly at their share of the 2048x512 stitch (544 + 960 + 544, 512 high: each exactly 2x
down from the official 1088x1024 / 1920x1024 crops), so the official cv2.resize is the identity here, the same
approximation as LTF; test_hydra_mdp.py checks it against the official function on the equivalent 1920x1080 frames.
Deviations (none changes the weights or what the model sees):
  - VoVNet.init_weights (loads dd3d_det_final.pth, the V2-99 DD3D init) is skipped while building: every tensor is
    then overwritten by the checkpoint (strict 797/797 load, vocabulary buffer included and checked equal to
    traj_final/16384.npy). The official GTRSAgent.initialize drops the vocab key and loads with strict=False.
  - The official builder returns None for an all-black cam_l0 (and the model would then fail); here a black stitch is
    passed through (only the sanity blank-camera test feeds one).
  - Flash SDPA is disabled (it is FP16/BF16 only, so FP32 never used it anyway). Memory: the decoder self-attention
    runs over 16384 vocabulary tokens. On CUDA, nn.MultiheadAttention's inference fast path uses fused SDPA
    (memory-efficient kernel in FP32, O(N)); the CPU path materialises the 8 x 16384^2 FP32 scores (8 GiB, CPU peak
    RSS ~9 GiB). Each call logs cuda_max_mem_gib so the T4 peak is on record.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import navsim_path
import registry
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("hydra_mdp")
REPO = SPEC.repo
REPO_SHA = SPEC.repo_sha
HF_REPO = SPEC.weights[0].repo
CKPT_FILE = SPEC.weights[0].files[0]  # hydra_mdp_vov.ckpt
CAMS = tuple(c.name for c in SPEC.cams)  # ("cam_l0", "cam_f0", "cam_r0"), stitch order
CAM_W, CAM_H = 2048, 512  # hydra_mdp_vov.yaml camera_width / camera_height
VOCAB_FILE = Path("traj_final") / "16384.npy"
VOCAB_SHA256 = "e8c29cfc25add59ae8b64769a4554c6518878726178c0bd889fc8518ebe1261d"  # at GTRS 92a740d
VOCAB_SHAPE = (16384, 40, 3)
NUM_POSES, DT = SPEC.plan.poses, SPEC.plan.dt  # 40, 0.1
WEIGHTS_EXPECTED = 797
CKPT_PREFIX = "agent.model."
FEATURES_FILE = Path("navsim") / "agents" / "gtrs_dense" / "hydra_features.py"
MODEL_FILE = Path("navsim") / "agents" / "gtrs_dense" / "hydra_model.py"
CONFIG_YAML = Path("navsim") / "planning" / "script" / "config" / "common" / "agent" / "hydra_mdp_vov.yaml"
DEPS_PIP = ("einops==0.8.1",)  # navsim/agents/utils/attn.py; installed --no-deps only if missing
HEADS = ("no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "ego_progress",
         "driving_direction_compliance", "lane_keeping", "traffic_light_compliance")


def config_overrides(repo: Path) -> dict:
    """hydra_mdp_vov.yaml config values (vov_ckpt / pdm_gt_path / ckpt_path are training-only paths, not used)."""
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    return dict(vocab_path=str(repo / VOCAB_FILE), vocab_size=16384, lidar_seq_len=4, sigma=0.5,
                trajectory_imi_weight=1.0, progress_weight=2.0, vocab_dropout=False, normalize_vocab_pos=True,
                camera_width=CAM_W, camera_height=CAM_H, img_vert_anchors=16, img_horz_anchors=64,
                backbone_type="vov", vov_ckpt="", lr_mult_backbone=1.0,
                trajectory_sampling=TrajectorySampling(time_horizon=4, interval_length=0.1))


def ensure_repo(dest: Path) -> Path:
    """NVlabs/GTRS at the pinned master commit (shallow clone, then fetch of the SHA)."""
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
        raise SystemExit(f"GTRS HEAD {sha} is not {REPO_SHA}")
    return dest


def ensure_weights(folder: Path) -> Path:
    """cache/weights/hydra_mdp/hydra_mdp_vov.ckpt from `ROVER=hydra_mdp bash download_weights.sh`. Never fetched here."""
    path = folder / CKPT_FILE
    if not (path.is_file() and path.stat().st_size > 1_000_000):
        raise FileNotFoundError(f"Hydra-MDP weight missing: {path}. Run ROVER=hydra_mdp bash "
                                "gpu_jobs/mars-three/download_weights.sh first. No command invented.")
    return path


def ensure_deps(cache: Path) -> dict:
    """einops (attn.py) and timm (imported by transfuser_backbone via transfuser_model; unused by Hydra). Installed
    --no-deps into cache/hydradeps only when missing; torch is never touched."""
    torch_before = torch.__version__
    try:
        import einops  # noqa: F401
    except ImportError:
        target = cache / "hydradeps"
        if not (target / "einops").is_dir():
            target.mkdir(parents=True, exist_ok=True)
            run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--target", str(target), *DEPS_PIP])
        sys.path.insert(0, str(target))
    import einops
    import timm

    if torch.__version__ != torch_before:
        raise RuntimeError(f"torch changed {torch_before} -> {torch.__version__}; refusing")
    return {"torch": torch.__version__, "einops": einops.__version__, "timm": timm.__version__}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@contextlib.contextmanager
def no_dd3d_init():
    """VoVNet.init_weights loads config.vov_ckpt (dd3d_det_final.pth). Every tensor is overwritten by the checkpoint
    (strict 797/797 below), so skip it while the model is built."""
    from navsim.agents.backbones import vov

    real = vov.VoVNet.init_weights
    vov.VoVNet.init_weights = lambda self: None
    try:
        yield
    finally:
        vov.VoVNet.init_weights = real


def import_official(repo: Path):
    import adapters.ltf as ltf

    navsim_path.use_navsim(repo)
    navsim_path.stub_nuplan_for_pad()  # HydraConfig / TransfuserConfig import three nuplan names for type defaults
    ltf.install_features_module(repo)  # transfuser_model -> BoundingBox2DIndex only (no nuplan maps / shapely)
    from navsim.agents.gtrs_dense.hydra_config import HydraConfig
    from navsim.agents.gtrs_dense.hydra_model import HydraModel

    return HydraConfig, HydraModel


def load_model(repo: Path, ckpt_path: Path, expected: int = WEIGHTS_EXPECTED,
               vocab_in_ckpt: bool = True) -> tuple[torch.nn.Module, dict]:
    """`vocab_in_ckpt=False` (gtrs_dense_vov.ckpt): the checkpoint has no vocabulary buffer; it is the repo's
    traj_final/16384.npy (the official GTRSAgent.initialize also drops that key), so `expected` is 796."""
    vocab_path = repo / VOCAB_FILE
    if sha256_file(vocab_path) != VOCAB_SHA256:
        raise RuntimeError(f"{vocab_path} sha256 is not {VOCAB_SHA256}")
    HydraConfig, HydraModel = import_official(repo)
    config = HydraConfig(**config_overrides(repo))
    with no_dd3d_init():
        model = HydraModel(config)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    state = {k[len(CKPT_PREFIX):]: v for k, v in raw.items() if k.startswith(CKPT_PREFIX)}
    own = model.state_dict()
    if not vocab_in_ckpt:
        state["_trajectory_head.vocab"] = own["_trajectory_head.vocab"]
        expected += 1
    missing = [k for k in own if k not in state]
    unexpected = [k for k in raw if not k.startswith(CKPT_PREFIX)] + [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if missing or unexpected or wrong or len(state) != expected:
        raise RuntimeError(f"Hydra-MDP checkpoint matched badly: {len(state)} tensors, missing {len(missing)} "
                           f"{missing[:6]}, unexpected {len(unexpected)} {unexpected[:6]}, wrong shape {len(wrong)} "
                           f"{wrong[:6]}")
    vocab_key = "_trajectory_head.vocab"
    if not torch.equal(state[vocab_key], own[vocab_key]):
        raise RuntimeError("checkpoint vocabulary differs from traj_final/16384.npy")
    model.load_state_dict(state, strict=True)
    model.float().eval()
    info = {"weights_matched": f"{len(state)}/{len(own)}", "checkpoint_tensors": len(raw), "vocab_from": "checkpoint" if vocab_in_ckpt else "repo file (not in the checkpoint)",
            "params": int(sum(p.numel() for p in model.parameters())),
            "vocab": f"{VOCAB_FILE} {tuple(model._trajectory_head.vocab.shape)} == checkpoint",
            "backbone": "vov V-99-eSE", "use_back_view": bool(config.use_back_view),
            "num_poses": int(config.trajectory_sampling.num_poses),
            "interval_length": float(config.trajectory_sampling.interval_length),
            "ckpt_epoch": blob.get("epoch"), "ckpt_global_step": blob.get("global_step"),
            "pytorch_lightning_version": blob.get("pytorch-lightning_version")}
    if tuple(model._trajectory_head.vocab.shape) != VOCAB_SHAPE or info["num_poses"] != NUM_POSES:
        raise RuntimeError(f"unexpected vocabulary {tuple(model._trajectory_head.vocab.shape)} / poses")
    return model, info


def camera_feature(images: list[np.ndarray]) -> torch.Tensor:
    """l0, f0, r0 RGB uint8 at 544x512, 960x512, 544x512 (already cropped and 2x down) -> (1, 3, 512, 2048) in [0, 1]:
    np.concatenate(axis=1), cv2.resize to (2048, 512) (identity at this size), transforms.ToTensor."""
    stitched = np.concatenate(images, axis=1)
    if stitched.shape != (CAM_H, CAM_W, 3) or stitched.dtype != np.uint8:
        raise ValueError(f"Hydra stitch is {stitched.shape} {stitched.dtype}, expected ({CAM_H}, {CAM_W}, 3) uint8")
    return (torch.from_numpy(stitched.copy()).float().permute(2, 0, 1) / 255.0)[None]


def combined_scores(out: dict) -> torch.Tensor:
    """(B, 16384) the official HydraTrajHead.forward combined score (GTRS hydra_model.py, inference branch), recomputed
    from the head outputs it returns; its argmax is the model's selected_indices (checked in export_topk)."""
    return (0.03 * out["imi"].softmax(-1).log() +
            0.1 * out["traffic_light_compliance"].sigmoid().log() +
            0.1 * out["no_at_fault_collisions"].sigmoid().log() +
            0.9 * out["drivable_area_compliance"].sigmoid().log() +
            0.2 * out["driving_direction_compliance"].sigmoid().log() +
            6.0 * (7.0 * out["time_to_collision_within_bound"].sigmoid() +
                   7.0 * out["ego_progress"].sigmoid() +
                   3.0 * out["lane_keeping"].sigmoid()).log())


def export_topk(out: dict, topk: int, sink: dict) -> None:
    """R1.2 TOAD (TOAD=1 only): the top-k vocabulary trajectories by the combined score, best first, into sink."""
    scores = combined_scores(out)[0]
    best = torch.topk(scores, topk)
    idx = best.indices
    if int(idx[0]) != int(out["selected_indices"][0]):
        raise RuntimeError(f"recomputed Hydra score argmax {int(idx[0])} != selected {int(out['selected_indices'][0])}")
    vocab = out["trajectory_vocab"]
    sink.clear()
    sink.update({"indices": idx.detach().cpu(), "scores": best.values.detach().float().cpu(),
                 "trajectories": vocab[idx].detach().float().cpu()[None]})


def forward(model: torch.nn.Module, camera: torch.Tensor, status: torch.Tensor, topk: int = 0,
            sink: dict | None = None) -> tuple[torch.Tensor, dict]:
    """topk > 0 (TOAD=1 only): also put the top-k candidates into sink (export_topk); the return is unchanged."""
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    feats = {"camera_feature": [camera.to(device)], "status_feature": [status.to(device)]}
    with torch.no_grad():
        out = model(feats)
    trajectory = out["trajectory"].detach().float().cpu()
    if trajectory.shape != (1, NUM_POSES, 3) or not torch.isfinite(trajectory).all():
        raise RuntimeError(f"Hydra-MDP trajectory {tuple(trajectory.shape)} or non-finite")
    idx = int(out["selected_indices"][0])
    extra = {"selected_index": idx, "imi_logit": round(float(out["imi"][0, idx]), 4)}
    extra.update({f"p_{k}": round(float(out[k][0, idx].sigmoid()), 4) for k in HEADS})
    if topk:
        export_topk(out, topk, sink)
    if cuda:
        extra["cuda_max_mem_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
    return trajectory, extra


class HydraMdpAdapter(Adapter):
    def setup(self) -> None:
        self.deps = ensure_deps(self.cache)
        self.repo = ensure_repo(self.cache / "gtrs-hydra")
        self.ckpt = ensure_weights(self.cache / "weights" / SPEC.weights[0].subdir)

    def load(self) -> None:
        torch.backends.cuda.enable_flash_sdp(False)  # FP16/BF16-only kernel; FP32 never used it
        self.model, info = load_model(self.repo, self.ckpt)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        sdpa = {"flash": torch.backends.cuda.flash_sdp_enabled(),
                "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
                "math": torch.backends.cuda.math_sdp_enabled()}
        self.info = {**info, **self.deps, "checkpoint": CKPT_FILE, "repo_sha": REPO_SHA,
                     "device": f"{self.device} fp32", "sdpa_backends_enabled": sdpa}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        cmd = torch.tensor(ego["command"], dtype=torch.float32)
        vel = torch.tensor(ego["velocity"], dtype=torch.float32)
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        return {"camera_feature": camera_feature([frames[-1][n] for n in CAMS]),
                "status_feature": torch.cat([cmd, vel, acc])[None]}

    # R1.2 TOAD: infer.run_mars sets export_topk = toad_refiner.TOPK; 0 (default) = the forward is exactly as before
    export_topk = 0

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        if self.export_topk:
            self.topk_out = {}
            return forward(self.model, inputs["camera_feature"], inputs["status_feature"], topk=self.export_topk,
                           sink=self.topk_out)
        return forward(self.model, inputs["camera_feature"], inputs["status_feature"])

    def single(self) -> dict:
        """MODE=single: one forward on a gradient stitch, straight command, zero speed."""
        self.open()
        grad = np.linspace(50, 200, CAM_W, dtype=np.float64)[None, :, None].repeat(CAM_H, 0).repeat(3, 2)
        camera = (torch.from_numpy(grad.astype(np.uint8)).float().permute(2, 0, 1) / 255.0)[None]
        status = torch.tensor([[0, 1, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)
        trajectory, extra = forward(self.model, camera, status)
        # legacy_single_command reads a 0.5 s plan: give it the 8 poses at 0.5 s (every 5th of the 0.1 s poses)
        return {"state": "loaded", **self.info, "input": "gradient 2048x512 stitch, straight command, zero speed",
                "poses": int(trajectory.shape[1]), "first_pose": [round(float(x), 4) for x in trajectory[0, 0]],
                "last_pose": [round(float(x), 4) for x in trajectory[0, -1]], **extra,
                "command": legacy_single_command(trajectory[:, 4::5])}
