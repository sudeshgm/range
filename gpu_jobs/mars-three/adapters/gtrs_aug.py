"""GTRS-Aug (NVlabs/GTRS navsim/agents/gtrs_aug), camera only. Checkpoint gtrs_aug_vov.ckpt (HF Zzxxxxxxxx/gtrs revision
ee629749, 692,722,574 bytes, sha256 c1c433be...): a DINO-style student / EMA-teacher pair of the same `HydraModel`
(V2-99-eSE, 8192-trajectory vocabulary, 8 score heads, plus the offset-refinement decoder), trained with rotated and
photometrically augmented camera views on NAVSIM navtrain.

Which half is used (answer to "student weights only"): the checkpoint holds BOTH, `agent.model.student.model.*` and
`agent.model.teacher.model.*` (846 tensors each, identical names and shapes; checked over HTTP Range on the zip index,
ckpt_shapes/gtrs_aug_vov.json). The official inference config is `agent.config.inference.model=teacher` (docs/
gtrs_inference.md "GTRS-Aug"; AugMetaArch.forward runs `self.teacher.model` when not training), and the features it feeds
are the clean `ori_teacher` image either way (torchvision ToTensor only; the student's colour-jitter / blur / solarize
pipeline is a training augmentation). So the default here is the teacher (the official path); GTRS_AUG_WEIGHTS=student
loads the student half instead. Exactly one half (846 tensors) is loaded, strictly; the other is ignored.

Inputs (HydraAugFeatureBuilder, n_camera=3 default, use_back_view false): l0[28:-28, 416:-416] | f0[28:-28] |
r0[28:-28, 416:-416] stitched, cv2.resize (2048, 512), ToTensor in [0, 1] (identical to hydra_mdp's stitch, so the rig,
renderer and camera_feature() are hydra_mdp's) and status_feature = driving command(4) + velocity(2) + acceleration(2).
No LiDAR (SensorConfig lidar_pc=[]), no target / goal / route point, nothing from the centreline.

Output: `trajectory` = vocabulary argmax of the first-stage score (40 x (x, y, heading), 0.1 s, NAVSIM ego frame), which
is what the repo's documented navhard command uses (`lab.use_first_stage_traj_in_infer=true`: "the trajectories output
before the Refinement Decoder yield the best result"). GTRS_AUG_PLAN=final uses the refined `final_traj` instead (the
yaml default). Both are computed on every call and their gap is logged.

DP candidates: the official GTRS-Aug headline numbers score the 100 diffusion-policy proposals together with the
vocabulary (`+combined_inference=true`, env DP_PREDS=<pickle>). This adapter runs the repo's no-DP variant (the
vocabulary alone, `combined_inference=false`, the documented Hydra-MDP command); DP_PREDS is removed from the
environment before the model is built because HydraTrajHead would otherwise try to open it.

Deviations (none changes weights or what the model sees):
  - The repo's config module declares `x: RotationConfig = RotationConfig()` style dataclass defaults, which Python 3.11+
    rejects ("mutable default ... use default_factory"). It is imported with dataclasses' hash check relaxed
    (unsafe_hash=True while that one module is imported), values unchanged.
  - scikit-learn is imported at module top for KMeans (only used by the disabled `traj_expansion_in_infer`); a stub is
    registered when it is not installed.
  - VoVNet.init_weights (dd3d_det_final.pth) is skipped while building: the checkpoint overwrites every tensor.
  - Flash SDPA disabled, FP32 (trainer.params.precision=32).
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

import navsim_path
import registry
from adapters import hydra_mdp as H

SPEC = registry.get("gtrs_aug")
CKPT_FILE = SPEC.weights[0].files[0]  # gtrs_aug_vov.ckpt
CKPT_BYTES = 692_722_574
CKPT_SHA256 = dict(SPEC.weights[0].known_sha256)[CKPT_FILE]
HALF_TENSORS = 846
HALVES = ("teacher", "student")
VOCAB_FILE = Path("traj_final") / "8192.npy"
VOCAB_SHAPE = (8192, 40, 3)
NUM_POSES, DT = SPEC.plan.poses, SPEC.plan.dt  # 40, 0.1
SHAPES_JSON = Path(__file__).resolve().parent.parent / "ckpt_shapes" / "gtrs_aug_vov.json"
AUG_DIR = Path("navsim") / "agents" / "gtrs_aug"
MODEL_FILE = AUG_DIR / "hydra_model.py"
CONFIG_YAML = Path("navsim") / "planning" / "script" / "config" / "common" / "agent" / "gtrs_aug_vov.yaml"
HEADS = H.HEADS


def weights_half() -> str:
    half = os.environ.get("GTRS_AUG_WEIGHTS", "teacher")
    if half not in HALVES:
        raise SystemExit(f"GTRS_AUG_WEIGHTS={half!r}: expected one of {HALVES}")
    return half


def plan_source() -> str:
    src = os.environ.get("GTRS_AUG_PLAN", "first_stage")
    if src not in ("first_stage", "final"):
        raise SystemExit(f"GTRS_AUG_PLAN={src!r}: expected first_stage or final")
    return src


@contextlib.contextmanager
def relaxed_dataclass_defaults():
    """Import-time only: dataclass(unsafe_hash=True) makes an instance default hashable, which is all the Python 3.11+
    "mutable default" check looks at. No field value changes."""
    real = dataclasses.dataclass

    def dc(cls=None, /, **kw):
        kw.setdefault("unsafe_hash", True)
        return real(cls, **kw) if cls is not None else real(**kw)

    dataclasses.dataclass = dc
    try:
        yield
    finally:
        dataclasses.dataclass = real


def import_official(repo: Path):
    """HydraConfigAug + the sub-configs + HydraModel (gtrs_aug)."""
    import adapters.ltf as ltf

    navsim_path.use_navsim(repo)
    navsim_path.stub_nuplan_for_pad()
    ltf.install_features_module(repo)
    try:
        import sklearn.cluster  # noqa: F401
    except ImportError:
        navsim_path._stub_module("sklearn.cluster").KMeans = object  # only traj_expansion_in_infer (off) uses it
    with relaxed_dataclass_defaults():
        from navsim.agents.gtrs_aug import hydra_config_aug as cfgmod
    from navsim.agents.gtrs_aug.hydra_model import HydraModel

    return cfgmod, HydraModel


def build_config(repo: Path, cfgmod, half: str):
    """gtrs_aug_vov.yaml + the documented inference overrides (training=false, only_ori_input=true, inference.model)."""
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    return cfgmod.HydraConfigAug(
        vocab_path=str(repo / VOCAB_FILE), vocab_size=8192, lidar_seq_len=4, sigma=0.5, trajectory_imi_weight=1.0,
        progress_weight=2.0, normalize_vocab_pos=True, camera_width=H.CAM_W, camera_height=H.CAM_H,
        img_vert_anchors=16, img_horz_anchors=64, backbone_type="vov", vov_ckpt="", lr_mult_backbone=1.0,
        trajectory_sampling=TrajectorySampling(time_horizon=4, interval_length=0.1), training=False, only_ori_input=True,
        refinement=cfgmod.RefinementConfig(use_multi_stage=True, num_refinement_stage=1, stage_layers=3, topks=256,
                                           use_mid_output=True, use_offset_refinement=True,
                                           use_separate_stage_heads=True),
        inference=cfgmod.InferConfig(model=half, use_aug=True),
        lab=cfgmod.LabConfig(use_first_stage_traj_in_infer=plan_source() == "first_stage"))


def build_model(repo: Path, half: str):
    os.environ.pop("DP_PREDS", None)  # HydraTrajHead.__init__ would pickle.load it
    cfgmod, HydraModel = import_official(repo)
    config = build_config(repo, cfgmod, half)
    with H.no_dd3d_init():
        model = HydraModel(config)
    return model, config


def expected_shapes() -> dict[str, tuple]:
    blob = json.load(open(SHAPES_JSON))
    return {k: tuple(v) for k, v in blob["shapes"].items()}


def match_report(own: dict[str, tuple], other: dict[str, tuple]) -> dict:
    return {"missing": [k for k in other if k not in own], "unexpected": [k for k in own if k not in other],
            "wrong_shape": [k for k in own if k in other and tuple(own[k]) != tuple(other[k])]}


def load_model(repo: Path, ckpt_path: Path, half: str) -> tuple[torch.nn.Module, dict]:
    vocab_path = repo / VOCAB_FILE
    model, config = build_model(repo, half)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    prefix = f"agent.model.{half}.model."
    other = "student" if half == "teacher" else "teacher"
    state = {k[len(prefix):]: v for k, v in raw.items() if k.startswith(prefix)}
    ignored = [k for k in raw if k.startswith(f"agent.model.{other}.model.")]
    stray = [k for k in raw if not k.startswith((prefix, f"agent.model.{other}.model."))]
    own = model.state_dict()
    rep = match_report({k: v.shape for k, v in state.items()}, {k: v.shape for k, v in own.items()})
    if rep["missing"] or rep["unexpected"] or rep["wrong_shape"] or stray or len(state) != HALF_TENSORS:
        raise RuntimeError(f"GTRS-Aug {half} half matched badly: {len(state)} tensors, missing {rep['missing'][:6]}, "
                           f"unexpected {rep['unexpected'][:6]}, wrong shape {rep['wrong_shape'][:6]}, stray {stray[:6]}")
    vkey = "_trajectory_head.vocab"
    if tuple(state[vkey].shape) != VOCAB_SHAPE or not np.array_equal(state[vkey].numpy(), np.load(vocab_path)):
        raise RuntimeError(f"checkpoint vocabulary differs from {VOCAB_FILE}")
    model.load_state_dict(state, strict=True)
    model.float().eval()
    info = {"weights_half": half, "weights_matched": f"{len(state)}/{len(own)}", "other_half_ignored": len(ignored),
            "checkpoint_tensors": len(raw), "vocab": f"{VOCAB_FILE} {VOCAB_SHAPE} == checkpoint",
            "params": int(sum(p.numel() for p in model.parameters())), "backbone": "vov V-99-eSE",
            "use_back_view": bool(config.use_back_view), "n_camera": int(config.n_camera),
            "num_poses": int(config.trajectory_sampling.num_poses),
            "interval_length": float(config.trajectory_sampling.interval_length),
            "refinement": f"{config.refinement.num_refinement_stage} stage, top{config.refinement.topks}",
            "ckpt_epoch": blob.get("epoch") if isinstance(blob, dict) else None,
            "ckpt_global_step": blob.get("global_step") if isinstance(blob, dict) else None}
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
            raise RuntimeError(f"GTRS-Aug {name} {tuple(t.shape)} or non-finite")
    idx = int(out["selected_indices"][0])
    extra = {"plan_source": source, "selected_index": idx, "imi_logit": round(float(out["imi"][0, idx]), 4),
             "first_vs_final_end_gap_m": round(float(torch.linalg.norm(first[0, -1, :2] - final[0, -1, :2])), 4)}
    extra.update({f"p_{k}": round(float(out[k][0, idx].sigmoid()), 4) for k in HEADS})
    if cuda:
        extra["cuda_max_mem_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
    return (first if source == "first_stage" else final), extra


class GtrsAugAdapter(H.HydraMdpAdapter):
    def setup(self) -> None:
        self.deps = H.ensure_deps(self.cache)
        self.repo = H.ensure_repo(self.cache / "gtrs-hydra")  # the same pinned NVlabs/GTRS checkout
        path = self.cache / "weights" / SPEC.weights[0].subdir / CKPT_FILE
        if not (path.is_file() and path.stat().st_size == CKPT_BYTES):
            got = path.stat().st_size if path.is_file() else "missing"
            raise FileNotFoundError(f"GTRS-Aug weight {path}: size {got}, expected {CKPT_BYTES}. Run ROVER=gtrs_aug "
                                    "bash gpu_jobs/mars-three/download_weights.sh first. No command invented.")
        self.sha = H.sha256_file(path)
        if self.sha != CKPT_SHA256:
            raise RuntimeError(f"{path} sha256 {self.sha} != {CKPT_SHA256}")
        print(f"gtrs_aug checkpoint {CKPT_FILE}: {CKPT_BYTES} bytes, sha256 {self.sha} (matches the HF LFS oid)",
              file=sys.stderr, flush=True)
        self.ckpt = path

    def load(self) -> None:
        torch.backends.cuda.enable_flash_sdp(False)
        self.half, self.source = weights_half(), plan_source()
        self.model, info = load_model(self.repo, self.ckpt, self.half)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        sdpa = {"flash": torch.backends.cuda.flash_sdp_enabled(),
                "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
                "math": torch.backends.cuda.math_sdp_enabled()}
        self.info = {**info, **self.deps, "checkpoint": CKPT_FILE, "checkpoint_bytes": CKPT_BYTES,
                     "checkpoint_sha256": self.sha, "repo_sha": SPEC.repo_sha, "plan_source": self.source,
                     "dp_candidates": "none (vocabulary only, DP_PREDS removed)", "device": f"{self.device} fp32",
                     "sdpa_backends_enabled": sdpa}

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
                "command": H.legacy_single_command(trajectory[:, 4::5])}
