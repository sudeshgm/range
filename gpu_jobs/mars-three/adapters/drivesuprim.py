"""DriveSuprim (Yao, Li, Lan et al., AAAI 2026, arXiv 2506.06659), the official release William-Yao-2000/DriveSuprim
(Apache-2.0), V2-99 model: checkpoint drivesuprim_vov.ckpt from HF alkaid-2000/DriveSuprim model_ckpt/ (linked from the
README, revision bd58ece0, 1,370,514,646 B, sha256 4be6312f...; epoch 9, step 13300; README EPDMS 86.0 on NAVSIM v2).

Model: DriveSuprimModel = the Hydra trunk (VoVNet V-99-eSE on the 2048x512 l0 | f0 | r0 stitch, 16x64 image tokens) +
HydraTrajHead scoring an 8192-trajectory vocabulary (traj_final/test_8192_kmeans.npy) with 8 PDM sub-score heads + imi,
then the coarse-to-fine RefineTrajHead: the top 256 vocabulary trajectories are re-scored by a 3-layer decoder over the
backbone's patch features and the best one is the plan (final_traj). The checkpoint is a DINO-style SSLMetaArch with
two copies of that model (agent.model.student.model.*, agent.model.teacher.model.*, 846 tensors each). The official
inference config (drivesuprim_agent_vov.yaml inference.model=teacher, use_first_stage_traj_in_infer=false;
agent_lightning_module_ssl.predict_step) runs the TEACHER on the clean 'ori_teacher' image (ToTensor only) and returns
final_traj. That is the default here; DRIVESUPRIM_PLAN=first_stage returns the first-stage vocabulary argmax instead
(both are computed every call and their end-point gap is logged).

Inputs: camera_feature = the stitch, identical to hydra_mdp's (rig, renderer and camera_feature() are hydra_mdp's),
status_feature = driving command(4) + velocity(2) + acceleration(2) (num_ego_status=1, status_feature[0] = current).
SensorConfig asks for cameras only (no lidar_pc); no target / goal / route point, nothing from the centreline.
Output: 40 poses (x, y, heading) 0.1 s apart, NAVSIM ego frame (identity to_plan).

Vocabulary: like GTRS-Aug, the student's _trajectory_head.vocab must equal the file bit for bit; the teacher's copy is
EMA-updated with every other teacher parameter (SSLMetaArch.update_teacher), so it may differ by float32 rounding only.
The teacher half is loaded strictly with its own stored vocabulary, as DriveSuprimAgent.initialize does.

Import-time stand-ins (none changes a weight or the computation of the vov model):
  - backbones/vov.py subclasses mmcv's BaseModule and registers with mmdet's BACKBONES: a minimal BaseModule (an
    nn.Module that keeps init_cfg; init_weights() is a no-op, so the DD3D pretrained download is skipped; every tensor
    comes from the checkpoint) and a no-op register_module.
  - drivesuprim_backbone_pe.py imports the EVA / InternImage / Swin / DAViT backbones (mmcv, scipy, DCNv3) at module top;
    only VoVNet is built for backbone_type 'vov', so those names are empty placeholder classes.
  - sklearn KMeans (imported by the model file, unused at inference) is stubbed if scikit-learn is missing.
  - The config module's dataclass defaults are rejected by Python 3.11+; imported with unsafe_hash=True (as gtrs_aug).
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import navsim_path
import registry
from adapters import gtrs_aug as GA
from adapters import hydra_mdp as H
from adapters.base import Adapter, legacy_single_command

SPEC = registry.get("drivesuprim")
CKPT_FILE = Path(SPEC.weights[0].files[0]).name  # drivesuprim_vov.ckpt
CKPT_REL = SPEC.weights[0].files[0]  # model_ckpt/drivesuprim_vov.ckpt
CKPT_BYTES = 1_370_514_646
CKPT_SHA256 = dict(SPEC.weights[0].known_sha256)[CKPT_REL]
HALF_TENSORS = 846
HALVES = ("teacher", "student")
VOCAB_FILE = Path("traj_final") / "test_8192_kmeans.npy"
VOCAB_SHAPE = (8192, 40, 3)
EMA_DRIFT_REL = 1e-4
NUM_POSES, DT = SPEC.plan.poses, SPEC.plan.dt  # 40, 0.1
MODEL_FILE = Path("navsim") / "agents" / "drivesuprim" / "drivesuprim_model.py"
CONFIG_YAML = Path("navsim") / "planning" / "script" / "config" / "common" / "agent" / "drivesuprim_agent_vov.yaml"
HEADS = ("no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "ego_progress",
         "driving_direction_compliance", "lane_keeping", "traffic_light_compliance", "history_comfort")


def plan_source() -> str:
    src = os.environ.get("DRIVESUPRIM_PLAN", "final")
    if src not in ("final", "first_stage"):
        raise SystemExit(f"DRIVESUPRIM_PLAN={src!r}: expected final or first_stage")
    return src


def ensure_repo(dest: Path) -> Path:
    import subprocess
    from adapters.base import run

    if not (dest / MODEL_FILE).exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", SPEC.repo, str(dest)])
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != SPEC.repo_sha:
        run(["git", "fetch", "--depth", "1", "origin", SPEC.repo_sha], cwd=dest)
        run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", SPEC.repo_sha], cwd=dest)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != SPEC.repo_sha:
        raise SystemExit(f"DriveSuprim HEAD {sha} is not {SPEC.repo_sha}")
    return dest


class _BaseModule(nn.Module):
    """mmcv.runner.BaseModule as VoVNet uses it: keeps init_cfg; init_weights is a no-op (checkpoint overwrites all)."""

    def __init__(self, init_cfg=None):
        super().__init__()
        self.init_cfg = init_cfg

    def init_weights(self):
        return None


def install_stubs() -> None:
    runner = navsim_path._stub_module("mmcv.runner")
    if not hasattr(runner, "BaseModule"):
        runner.BaseModule = _BaseModule
    builder = navsim_path._stub_module("mmdet.models.builder")
    if not hasattr(builder, "BACKBONES"):
        builder.BACKBONES = types.SimpleNamespace(register_module=lambda *a, **k: (lambda cls: cls))
    for mod, cls in (("navsim.agents.backbones.eva", "EVAViT"), ("navsim.agents.backbones.internimage", "InternImage"),
                     ("navsim.agents.backbones.swin", "SwinTransformerBEVFT"), ("navsim.agents.utils.vit", "DAViT")):
        m = types.ModuleType(mod)
        setattr(m, cls, type(cls, (nn.Module,), {"__doc__": "placeholder: not built for backbone_type 'vov'"}))
        sys.modules[mod] = m
    try:
        import sklearn.cluster  # noqa: F401
    except ImportError:
        navsim_path._stub_module("sklearn.cluster").KMeans = object


def import_official(repo: Path):
    import adapters.ltf as ltf

    navsim_path.use_navsim(repo)
    navsim_path.stub_nuplan_for_pad()
    ltf.install_features_module(repo)
    install_stubs()
    with GA.relaxed_dataclass_defaults():
        from navsim.agents.drivesuprim import drivesuprim_config as cfgmod
    from navsim.agents.drivesuprim.drivesuprim_model import DriveSuprimModel

    return cfgmod, DriveSuprimModel


def build_config(repo: Path, cfgmod):
    """drivesuprim_agent_vov.yaml + inference (training=false; the yaml's inference block)."""
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    return cfgmod.DriveSuprimConfig(
        trajectory_imi_weight=1.0, vocab_size=8192, vocab_path=str(repo / VOCAB_FILE), normalize_vocab_pos=True,
        sigma=0.5, vadv2_head_nlayers=3, trajectory_sampling=TrajectorySampling(time_horizon=4, interval_length=0.1),
        backbone_type="vov", vov_ckpt="", lr_mult_backbone=1.0, n_camera=3, camera_width=H.CAM_W,
        camera_height=H.CAM_H, img_vert_anchors=16, img_horz_anchors=64, training=False, only_ori_input=False,
        refinement=cfgmod.RefinementConfig(use_multi_stage=True, num_refinement_stage=1, stage_layers="3", topks="256",
                                           use_mid_output=True, use_separate_stage_heads=True,
                                           use_imi_learning_in_refinement=True),
        inference=cfgmod.InferConfig(model="teacher", use_first_stage_traj_in_infer=plan_source() == "first_stage"))


def build_model(repo: Path):
    cfgmod, DriveSuprimModel = import_official(repo)
    config = build_config(repo, cfgmod)
    model = DriveSuprimModel(config)
    return model, config


def check_vocab(raw: dict, file_vocab: np.ndarray) -> dict:
    keys = {h: f"agent.model.{h}.model._trajectory_head.vocab" for h in HALVES}
    v = {h: raw[k].float() for h, k in keys.items() if k in raw}
    if set(v) != set(HALVES) or any(tuple(t.shape) != VOCAB_SHAPE for t in v.values()):
        raise RuntimeError(f"DriveSuprim vocab: expected both halves {VOCAB_SHAPE}")
    f = torch.from_numpy(np.asarray(file_vocab, dtype=np.float32))
    if not torch.equal(v["student"], f):
        raise RuntimeError(f"checkpoint student vocabulary differs from {VOCAB_FILE} "
                           f"(max {float((v['student'] - f).abs().max()):.3g} m): not trained on this vocabulary")
    drift = (v["teacher"] - f).abs()
    bound = EMA_DRIFT_REL * f.abs().clamp_min(1.0)
    if not torch.isfinite(v["teacher"]).all() or bool((drift > bound).any()):
        raise RuntimeError(f"checkpoint teacher vocabulary differs from {VOCAB_FILE} by more than EMA rounding "
                           f"(max {float(drift.max()):.3g} m)")
    return {"source": "checkpoint teacher half (official: loaded as-is)", "student_equals_file": True,
            "teacher_max_abs_drift_m": round(float(drift.max()), 7), "teacher_sha256": GA.vocab_sha256(v["teacher"]),
            "file": f"{VOCAB_FILE} {VOCAB_SHAPE}"}


def load_model(repo: Path, ckpt_path: Path) -> tuple[torch.nn.Module, dict]:
    model, config = build_model(repo)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)  # mmap: student half never read
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    prefix, other = "agent.model.teacher.model.", "agent.model.student.model."
    state = {k[len(prefix):]: v for k, v in raw.items() if k.startswith(prefix)}
    ignored = [k for k in raw if k.startswith(other)]
    stray = [k for k in raw if not k.startswith((prefix, other))]
    own = model.state_dict()
    rep = GA.match_report({k: v.shape for k, v in state.items()}, {k: v.shape for k, v in own.items()})
    if rep["missing"] or rep["unexpected"] or rep["wrong_shape"] or stray or len(state) != HALF_TENSORS \
            or len(own) != HALF_TENSORS:
        raise RuntimeError(f"DriveSuprim teacher half matched badly: {len(state)} tensors (model {len(own)}), missing "
                           f"{rep['missing'][:6]}, unexpected {rep['unexpected'][:6]}, wrong shape "
                           f"{rep['wrong_shape'][:6]}, stray {stray[:6]}")
    vocab_info = check_vocab(raw, np.load(repo / VOCAB_FILE))
    model.load_state_dict(state, strict=True)
    model.float().eval()
    info = {"weights_half": "teacher", "weights_matched": f"{len(state)}/{len(own)}", "other_half_ignored": len(ignored),
            "checkpoint_tensors": len(raw), "vocab": vocab_info,
            "params": int(sum(p.numel() for p in model.parameters())), "backbone": "vov V-99-eSE",
            "n_camera": int(config.n_camera), "num_poses": int(config.trajectory_sampling.num_poses),
            "interval_length": float(config.trajectory_sampling.interval_length),
            "refinement": f"{config.refinement.num_refinement_stage} stage, top{config.refinement.topks}, "
                          f"{config.refinement.stage_layers} layers",
            "ckpt_epoch": blob.get("epoch"), "ckpt_global_step": blob.get("global_step"),
            "pytorch_lightning_version": blob.get("pytorch-lightning_version")}
    if info["num_poses"] != NUM_POSES:
        raise RuntimeError(f"unexpected poses {info['num_poses']}")
    return model, info


def forward(model: torch.nn.Module, camera: torch.Tensor, status: torch.Tensor, source: str) -> tuple[torch.Tensor, dict]:
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    feats = {"camera_feature": [camera.to(device)], "status_feature": [status.to(device)]}
    with torch.no_grad():
        out = model(feats)
    first = out["trajectory"].detach().float().cpu()
    final = out["final_traj"].detach().float().cpu()
    for name, t in (("trajectory", first), ("final_traj", final)):
        if t.shape != (1, NUM_POSES, 3) or not torch.isfinite(t).all():
            raise RuntimeError(f"DriveSuprim {name} {tuple(t.shape)} or non-finite")
    idx = int(out["selected_indices"][0])
    extra = {"plan_source": source, "selected_index": idx, "imi_logit": round(float(out["imi"][0, idx]), 4),
             "first_vs_final_end_gap_m": round(float(torch.linalg.norm(first[0, -1, :2] - final[0, -1, :2])), 4)}
    extra.update({f"p_{k}": round(float(out[k][0, idx].sigmoid()), 4) for k in HEADS})
    if cuda:
        extra["cuda_max_mem_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
    return (final if source == "final" else first), extra


class DriveSuprimAdapter(Adapter):
    def setup(self) -> None:
        self.deps = H.ensure_deps(self.cache)
        self.repo = ensure_repo(self.cache / "drivesuprim-repo")
        path = self.cache / "weights" / SPEC.weights[0].subdir / CKPT_REL
        if not (path.is_file() and path.stat().st_size == CKPT_BYTES):
            got = path.stat().st_size if path.is_file() else "missing"
            raise FileNotFoundError(f"DriveSuprim weight {path}: size {got}, expected {CKPT_BYTES}. Run "
                                    "ROVER=drivesuprim bash gpu_jobs/mars-three/download_weights.sh first. No command invented.")
        self.sha = H.sha256_file(path)
        if self.sha != CKPT_SHA256:
            raise RuntimeError(f"{path} sha256 {self.sha} != {CKPT_SHA256}")
        self.ckpt = path

    def load(self) -> None:
        torch.backends.cuda.enable_flash_sdp(False)
        self.source = plan_source()
        self.model, info = load_model(self.repo, self.ckpt)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, **self.deps, "checkpoint": CKPT_FILE, "checkpoint_bytes": CKPT_BYTES,
                     "checkpoint_sha256": self.sha, "repo_sha": SPEC.repo_sha, "plan_source": self.source,
                     "device": f"{self.device} fp32"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        cmd = torch.tensor(ego["command"], dtype=torch.float32)
        vel = torch.tensor(ego["velocity"], dtype=torch.float32)
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        return {"camera_feature": H.camera_feature([frames[-1][n] for n in H.CAMS]),
                "status_feature": torch.cat([cmd, vel, acc])[None]}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.model, inputs["camera_feature"], inputs["status_feature"], self.source)

    def single(self) -> dict:
        self.open()
        grad = np.linspace(50, 200, H.CAM_W, dtype=np.float64)[None, :, None].repeat(H.CAM_H, 0).repeat(3, 2)
        camera = (torch.from_numpy(grad.astype(np.uint8)).float().permute(2, 0, 1) / 255.0)[None]
        status = torch.tensor([[0, 1, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)
        trajectory, extra = forward(self.model, camera, status, self.source)
        return {"state": "loaded", **self.info, "input": "gradient 2048x512 stitch, straight command, zero speed",
                "poses": int(trajectory.shape[1]), "first_pose": [round(float(x), 4) for x in trajectory[0, 0]],
                "last_pose": [round(float(x), 4) for x in trajectory[0, -1]], **extra,
                "command": legacy_single_command(trajectory[:, 4::5])}
