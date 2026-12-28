"""RAP-DINO (vita-epfl/RAP @5fd8630, navsim/agents/rap_dino) as a Range rover: ROVER=rapdino (NAVSIM checkpoint) and
ROVER=rapdino_waymo (Waymo checkpoint). Plain zero-shot inference of the released checkpoints, no adaptation.

Model (RAPModel at the pinned sha): 4 cameras (b0 f0 l0 r0) -> DINOv3-H+/16 (840 M, 32 layers, 1280-d, 4 register
tokens, SwiGLU) -> FPN -> 64 trajectory proposals x 10 poses refined by 4 BEV-former decoders that cross-attend to the
image tokens -> a learned PDM-style scorer; the best-scoring proposal is the plan (argmax of pdm_score).
Inputs read from RAPFeatureBuilder / _get_bev_feature: camera_feature (4 RGB images, mean/std 123.675.. / 58.395..,
no channel flip, 0.4 x 1920 wide, padded to a multiple of 32), lidar2img + img_shape per camera (the camera rig), and
ego_status = pose (3, zero: the current frame) + velocity (2) + acceleration (2) + driving command one-hot (4:
left, straight, right, unknown). The LiDAR builder is commented out in the official feature builder. NO goal point, NO
route polyline, NO map, NO navigation text: the only route information is the turn-level command, as in NAVSIM.

Plan: 10 poses 0.5 s apart (x forward, y left, heading, ego frame at the current pose). The two checkpoints share
one architecture (926 tensors, 956.8 M parameters, identical shapes; checked against the checkpoint headers).

rapdino_waymo ensemble: upstream's Waymo submission (navsim/planning/script/run_waymo_submission.py) runs every *.ckpt in
the checkpoint folder, concatenates all proposals and their scores over the checkpoints (nms_trajectories, which does no
suppression) and returns the single highest-scoring proposal. HF Lanl11/RAP_ckpts releases two Waymo seeds, so
rapdino_waymo loads RAP_DINO_waymo_seed1.ckpt and RAP_DINO_waymo_seed2.ckpt and does the same selection (rap_ensemble_forward).
Both stay on the GPU in fp32 (about 3.8 GB of tensors each; the previous single-seed lap peaked at 6839 MiB on a 16 GB T4).
The forward extra records which seed and proposal won. rapdino (NAVSIM) keeps its single checkpoint.

Checkpoints (huggingface.co/Lanl11/RAP_ckpts, Apache-2.0, not gated; README: RAP-DINO 888M):
  RAP_DINO_navsimv1.ckpt   3 936 976 557 B   NAVSIM v1 (navtrain, nuPlan) + RAP rasterization-augmented data, epoch 17
  RAP_DINO_waymo_seed1.ckpt 10 618 394 439 B Waymo Open Dataset end-to-end driving (the 2025 challenge entry); the file
                           also holds optimizer state (the model tensors are 3.8 GB fp32). Starts from the NAVSIM model
                           and is fine-tuned on Waymo E2E (11 epochs, 264 steps at lr 1e-5; backbone 2e-6).
  RAP_DINO_waymo_seed2.ckpt 10 618 394 119 B the second released Waymo seed, ensembled with seed1 (see above).
Deviations from the official loader (none changes a weight):
  * ImgEncoder calls AutoModel.from_pretrained("facebook/dinov3-vith16plus-pretrain-lvd1689m"), a gated repo. The
    checkpoints already contain every backbone weight (615 tensors), so the backbone is built from its config
    (DINO_CONFIG below, hidden 1280, 32 layers, 20 heads, gated MLP; the built module's keys and shapes equal the
    checkpoint's, 926/926 apart from the training-only domain_classifier) and the checkpoint fills it. No gated
    download. Needs transformers >= 4.56 and < 5 (5.x nests the layers under .model and the keys would not match).
  * mmcv's compiled MultiScaleDeformableAttention op is not built: the official layers' own pure PyTorch fallback
    (mmcv.ops.multi_scale_deform_attn.multi_scale_deformable_attn_pytorch) replaces the CUDA function on every device.
    Same math (grid_sample); the CUDA kernel would give the same numbers up to float rounding.
  * nuplan-devkit is not installed: navsim_path.stub_nuplan_for_pad gives RAPConfig its type defaults.
  * RAPModel.forward reads self.progress / self.batch_size for a training-only domain classifier (not in the
    checkpoints, 6 tensors left at init, its output unused).
fp32 everywhere (GPU too). The official code uses PyTorch Lightning 16-mixed for training only.
"""

from __future__ import annotations

import hashlib
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import navsim_path
import registry
from adapters.base import Adapter, run

REPO = "https://github.com/vita-epfl/RAP.git"
REPO_SHA = "5fd8630ae54442dd41827de4a9afe1690e3f02bb"
CAMS = ("cam_b0", "cam_f0", "cam_l0", "cam_r0")  # bev_feature_build.LoadMultiViewImageFromFiles order
MEAN = (123.675, 116.28, 103.53)  # NormalizeMultiviewImage(to_rgb=False): NAVSIM / Waymo arrays are RGB already
STD = (58.395, 57.12, 57.375)
CKPT_PREFIX = "agent._rap_model."
NUM_POSES = 10  # README: agent.config.trajectory_sampling.time_horizon=5 at 0.5 s
PROPOSALS = 64
TENSORS = 926  # model tensors without the training-only domain_classifier
DINO_CONFIG = dict(patch_size=16, hidden_size=1280, intermediate_size=5120, num_hidden_layers=32,
                   num_attention_heads=20, hidden_act="silu", layerscale_value=1.0, rope_theta=100.0,
                   query_bias=True, key_bias=False, value_bias=True, proj_bias=True, mlp_bias=True,
                   use_gated_mlp=True, num_register_tokens=4)
PIP_PACKAGES = ("mmengine", "mmcv-lite==2.1.0", "mmdet==3.3.0", "transformers>=4.56,<5", "shapely", "scipy",
                "matplotlib", "pycocotools", "terminaltables", "timm")
PIP_MODULES = ("mmengine", "mmcv", "mmdet", "transformers", "shapely", "scipy", "matplotlib", "pycocotools",
               "terminaltables", "timm")

# Waymo rig, the four cameras RAP feeds (dataset.return_cameras order [FRONT_LEFT, FRONT, FRONT_RIGHT, REAR], stored
# as l0 f0 r0 b0): 1920x1280 images (the rear 1920x886, padded top and bottom with zeros to 1280), scaled by 0.4.
# UNVERIFIED: the Waymo calibration files are licence-gated and not on this box. The numbers below are the approximate
# published layout (pinhole f ~ 2060 px at 1920 wide for the front cameras, side cameras at about +-45 deg, rear at 180
# deg, roof level ~2.1 m, vehicle frame = rear axle on the ground). They set where Mars renders the cameras AND the
# lidar2img the model reads, so any error shows up as a small yaw/FOV mismatch, not as a different input type.
WAYMO_W, WAYMO_H = 768, 512  # 0.4 x 1920x1280
WAYMO_REAR_H = 354  # 0.4 x 886; padded to WAYMO_H by pad_rear()


def cam_pose(cam: registry.CamSpec, origin_height: float) -> tuple[float, float, tuple[float, float, float]]:
    return cam.yaw_deg, cam.pitch_deg, (cam.forward, cam.left, round(cam.up - origin_height, 6))


def rig_matrices(cams, origin_height: float, shape: tuple[int, int], pad_top: dict | None = None):
    """lidar2img (1, 4, 4, 4) and img_shape (1, 4, 3) the way LoadMultiViewImageFromFiles builds them
    (lidar2img = viewpad @ lidar2cam, camera axes right / down / forward), for pinholes with explicit intrinsics
    (fx, fy, cx, cy at the rendered width x height). pad_top[name] rows are added above the image (rear camera)."""
    mats = []
    for c in cams:
        fx, fy, cx, cy = c.intrinsics
        cy = cy + (pad_top or {}).get(c.name, 0)
        k = torch.tensor([[fx, 0.0, cx, 0.0], [0.0, fy, cy, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
                         dtype=torch.float64)
        yaw_deg, pitch_deg, tr = cam_pose(c, origin_height)
        yaw, pitch = math.radians(yaw_deg), math.radians(pitch_deg)
        fwd = torch.tensor([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), -math.sin(pitch)],
                           dtype=torch.float64)
        right = torch.tensor([math.sin(yaw), -math.cos(yaw), 0.0], dtype=torch.float64)
        down = torch.linalg.cross(fwd, right)
        s2l = torch.eye(4, dtype=torch.float64)
        s2l[:3, 0], s2l[:3, 1], s2l[:3, 2] = right, down, fwd
        s2l[:3, 3] = torch.tensor(list(tr), dtype=torch.float64)
        mats.append(k @ torch.linalg.inv(s2l))
    lidar2img = torch.stack(mats).float()[None]
    img_shape = torch.tensor([[shape[0], shape[1], 3]] * len(cams), dtype=torch.float32)[None]
    return lidar2img, img_shape


def navsim_cams_as_pinholes(cams):
    """The NAVSIM rig CamSpecs (1920x1080 f=1545 cropped/resized to width x height) as explicit pinholes."""
    out = []
    for c in cams:
        sx, sy = c.width / 1920.0, c.height / 1080.0
        out.append(registry.CamSpec(c.name, c.width, c.height, yaw_deg=c.yaw_deg, forward=c.forward, up=c.up,
                                    pitch_deg=c.pitch_deg, left=c.left,
                                    intrinsics=(1545.0 * sx, 1545.0 * sy, 960.0 * sx, 560.0 * sy)))
    return tuple(out)


def camera_feature(images: list, pad_top: list[int] | None = None, target_h: int | None = None,
                   pad_before_norm: bool = False) -> torch.Tensor:
    """(1, 4, 3, H, W): (x - mean) / std on the RGB arrays (no flip), then zero padding (bottom / right to a multiple
    of 32, as PadMultiViewImage). pad_top: rows added above an image to centre it in target_h rows (the Waymo rear
    camera). pad_before_norm=False pads those rows with 0.0 after normalization (mean gray); pad_before_norm=True pads
    them with black pixels (0) before normalization, as upstream does: dataset.return_cameras pads cam_b0 with
    constant_values=0 before _get_bev_feature's NormalizeMultiviewImage, so the strips enter the backbone as
    (0 - mean) / std. rapdino_waymo uses pad_before_norm=True; rapdino (NAVSIM, no rear padding) is unchanged."""
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    tensors = []
    for i, img in enumerate(images):
        t = torch.from_numpy(np.ascontiguousarray(img)).float().permute(2, 0, 1)
        top = (pad_top or [0] * len(images))[i]
        rear_pad = bool(top or (target_h and t.shape[1] < target_h))
        if rear_pad and pad_before_norm:
            bottom = (target_h or t.shape[1] + top) - t.shape[1] - top
            t = torch.nn.functional.pad(t, (0, 0, top, bottom), value=0.0)  # black, before normalization
        t = (t - mean) / std
        if rear_pad and not pad_before_norm:
            bottom = (target_h or t.shape[1] + top) - t.shape[1] - top
            t = torch.nn.functional.pad(t, (0, 0, top, bottom), value=0.0)
        tensors.append(t)
    h = max(t.shape[1] for t in tensors)
    w = max(t.shape[2] for t in tensors)
    ph, pw = -(-h // 32) * 32, -(-w // 32) * 32
    tensors = [torch.nn.functional.pad(t, (0, pw - t.shape[2], 0, ph - t.shape[1]), value=0.0) for t in tensors]
    return torch.stack(tensors)[None].contiguous()


# ------------------------------------------------------------------------------------------------ environment
def ensure_repo(dest: Path) -> Path:
    if not (dest / "navsim" / "agents" / "rap_dino" / "rap_model.py").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", REPO, str(dest)])
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        run(["git", "fetch", "--depth", "1", "origin", REPO_SHA], cwd=dest)
        run(["git", "checkout", "--quiet", REPO_SHA], cwd=dest)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        raise SystemExit(f"RAP HEAD {sha} is not {REPO_SHA}")
    return dest


def ensure_deps(cache: Path) -> dict:
    """mmengine + mmcv-lite 2.1 (no compiled ops) + mmdet 3.3 + transformers 4.x + timm. Never touches torch or numpy."""
    import importlib.util

    torch_before = torch.__version__
    pins = cache / "pip_constraints_rap.txt"
    pins.parent.mkdir(parents=True, exist_ok=True)
    pins.write_text(f"torch=={torch_before}\nnumpy=={np.__version__}\n")
    need = [pkg for mod, pkg in zip(PIP_MODULES, PIP_PACKAGES) if importlib.util.find_spec(mod) is None]
    if need:
        run([sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), *need])
    if torch.__version__ != torch_before:
        raise RuntimeError(f"torch changed {torch_before} -> {torch.__version__}; refusing")
    import mmcv
    import mmdet
    import transformers

    if not mmcv.__version__.startswith("2."):
        raise RuntimeError(f"mmcv {mmcv.__version__} is not 2.x (RAP uses mmengine registries and mmcv 2 bricks)")
    if transformers.__version__.startswith("5."):
        raise RuntimeError("transformers 5.x nests DINOv3 layers under .model; the RAP checkpoints need 4.56 - 4.x")
    return {"torch": torch.__version__, "mmcv": mmcv.__version__, "mmdet": mmdet.__version__,
            "transformers": transformers.__version__}


def install_shims() -> None:
    """Call after navsim_path.use_navsim / stub_nuplan_for_pad and before importing rap_model."""
    import mmcv.utils.ext_loader as ext_loader

    real_load_ext = ext_loader.load_ext

    class MissingExt:
        def __init__(self, name: str) -> None:
            self._name = name

        def __getattr__(self, attr: str):
            raise RuntimeError(f"compiled mmcv op {self._name}.{attr} is not built (RAP uses the PyTorch fallback)")

    def load_ext(name, funcs):
        try:
            return real_load_ext(name, funcs)
        except (ImportError, AssertionError):
            return MissingExt(name)

    ext_loader.load_ext = load_ext
    import navsim.agents.rap_dino.bevformer.multi_scale_deformable_attn_function as msd
    from mmcv.ops.multi_scale_deform_attn import multi_scale_deformable_attn_pytorch

    class PurePytorch:
        @staticmethod
        def apply(value, spatial_shapes, level_start_index, sampling_locations, attention_weights, im2col_step):
            return multi_scale_deformable_attn_pytorch(value, spatial_shapes, sampling_locations, attention_weights)

    msd.MultiScaleDeformableAttnFunction_fp32 = PurePytorch
    msd.MultiScaleDeformableAttnFunction_fp16 = PurePytorch
    from transformers import DINOv3ViTConfig, DINOv3ViTModel
    import navsim.agents.rap_dino.bevformer.image_encoder as image_encoder

    class OfflineAutoModel:  # the checkpoint holds the backbone weights; the gated repo is never contacted
        @staticmethod
        def from_pretrained(*_a, **_k):
            return DINOv3ViTModel(DINOv3ViTConfig(**DINO_CONFIG))

    image_encoder.AutoModel = OfflineAutoModel


def build_model(repo: Path):
    """RAPModel with the official code at the pinned sha (random init; load_rap fills it)."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    if "navsim.agents.rap_dino.rap_model" not in sys.modules:  # a second build in one process reuses the first import
        navsim_path.use_navsim(repo)
        navsim_path.stub_nuplan_for_pad()
        install_shims()
    from navsim.agents.rap_dino.navsim_config import RAPConfig
    from navsim.agents.rap_dino.rap_model import RAPModel
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    config = RAPConfig()
    config.trajectory_sampling = TrajectorySampling(time_horizon=5, interval_length=0.5)  # README, both benchmarks
    config.b2d = False
    config.cache_data = False
    model = RAPModel(config)
    model.progress = 0.0  # training-only domain classifier inputs, see the module docstring
    model.batch_size = 1
    return model, config


def tensor_fingerprint(shapes: dict) -> str:
    lines = [f"{k} {tuple(v)}" for k, v in sorted(shapes.items())]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def load_rap(repo: Path, ckpt_path: Path, device: str) -> tuple[torch.nn.Module, dict]:
    model, config = build_model(repo)
    blob = torch.load(ckpt_path, map_location="cpu", mmap=True, weights_only=False)
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    state = {k[len(CKPT_PREFIX):] if k.startswith(CKPT_PREFIX) else k: v for k, v in raw.items()}
    own = {k for k in model.state_dict() if not k.startswith("domain_classifier.")}
    missing, unexpected = sorted(own - set(state)), sorted(set(state) - own)
    if missing or unexpected:
        raise RuntimeError(f"RAP checkpoint does not match RAPModel: missing {len(missing)} {missing[:6]}, "
                           f"unexpected {len(unexpected)} {unexpected[:6]}")
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys or any(not k.startswith("domain_classifier.") for k in result.missing_keys):
        raise RuntimeError(f"RAP load_state_dict: missing {result.missing_keys[:6]}, unexpected {result.unexpected_keys[:6]}")
    del blob, raw, state
    model.to(device).eval()
    info = {"tensors": len(own), "weights_matched": f"{len(own)}/{len(own)}",
            "domain_classifier_tensors_not_in_checkpoint": len(result.missing_keys),
            "poses": config.trajectory_sampling.num_poses, "proposals": config.proposal_num,
            "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1)}
    return model, info


def rap_forward(model: torch.nn.Module, features: dict, device: str) -> tuple[torch.Tensor, dict]:
    features = {k: v.to(device) for k, v in features.items()}
    with torch.no_grad():
        out = model(features, None, False)
    trajectory = out["trajectory"].detach().float().cpu()
    if trajectory.shape[-2:] != (NUM_POSES, 3):
        raise RuntimeError(f"RAP trajectory shape {tuple(trajectory.shape)} is not (B, {NUM_POSES}, 3)")
    if not torch.isfinite(trajectory).all():
        raise RuntimeError("RAP trajectory has non-finite values")
    score = out["pdm_score"].detach().float().cpu()
    best = int(torch.argmax(score[0]).item())
    return trajectory, {"proposal": best, "proposals": int(score.shape[1]), "pdm_score": round(float(score[0, best]), 4)}


def seed_name(ckpt_name: str) -> str:
    """'RAP_DINO_waymo_seed2.ckpt' -> 'seed2'."""
    stem = Path(ckpt_name).stem
    return stem.rsplit("_", 1)[-1]


def rap_ensemble_forward(models: list, names: list[str], features: dict, device: str) -> tuple[torch.Tensor, dict]:
    """Upstream run_waymo_submission: every checkpoint returns all proposals and scores (forward return_score=True,
    agent_lightning_module.predict_step); nms_trajectories concatenates them over the checkpoints (dim=1) and takes
    scores.argmax over all of them. Models run one after another on the same inputs. The winning proposal keeps its
    heading, as the single-checkpoint path does (upstream drops it and interpolates x, y only)."""
    feats = {k: v.to(device) for k, v in features.items()}
    props, scores = [], []
    with torch.no_grad():
        for m in models:
            out = m(feats, None, True)
            props.append(out["trajectory"].detach().float().cpu())
            scores.append(out["score"].detach().float().cpu())
    trajs = torch.cat(props, dim=1)
    sc = torch.cat(scores, dim=1)
    if trajs.shape[-2:] != (NUM_POSES, 3) or sc.shape != trajs.shape[:2]:
        raise RuntimeError(f"RAP ensemble shapes {tuple(trajs.shape)} / {tuple(sc.shape)} unexpected")
    best = int(sc.argmax(dim=1)[0].item())
    trajectory = trajs[torch.arange(trajs.size(0)), best]
    if not torch.isfinite(trajectory).all():
        raise RuntimeError("RAP trajectory has non-finite values")
    per = int(props[0].shape[1])
    winner = best // per
    extra = {"proposal": best % per, "proposals": per, "pdm_score": round(float(sc[0, best]), 4),
             "ensemble": {"checkpoints": list(names), "winning_seed": seed_name(names[winner]),
                          "winning_checkpoint": names[winner],
                          "best_score_per_checkpoint": {seed_name(n): round(float(s[0].max()), 4)
                                                       for n, s in zip(names, scores)},
                          "selection": "highest pdm score across all proposals of all checkpoints "
                                       "(run_waymo_submission.nms_trajectories)"}}
    return trajectory, extra


class RapdinoAdapter(Adapter):
    """Shared by rapdino (NAVSIM rig, 768x432 padded to 448) and rapdino_waymo (Waymo rig, 768x512)."""

    def weights_files(self) -> list[Path]:
        """Every checkpoint of the rover: one for rapdino, seed1 + seed2 for rapdino_waymo (the upstream ensemble)."""
        w = self.spec.weights[0]
        paths = []
        for f in w.files:
            path = self.cache / "weights" / w.subdir / f
            if not path.exists() or path.stat().st_size < 1_000_000_000:
                raise FileNotFoundError(f"RAP weight missing: expected {path}. Run bash gpu_jobs/mars-three/download_weights.sh "
                                        f"with ROVER={self.rover} first. No command invented.")
            paths.append(path)
        return paths

    def weights_file(self) -> Path:
        return self.weights_files()[0]

    def setup(self) -> None:
        self.ckpts = self.weights_files()
        self.ckpt = self.ckpts[0]
        self.versions = ensure_deps(self.cache)
        self.repo = ensure_repo(self.cache / "RAP")

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.models, cfgs = [], []
        for p in self.ckpts:  # loaded one after another (mmap), each blob freed before the next
            m, cfg = load_rap(self.repo, p, self.device)
            self.models.append(m)
            cfgs.append(cfg)
        self.model = self.models[0]
        cfg = cfgs[0]
        self.prepare_preprocess()
        self.info = {"checkpoint": self.ckpt.name, "repo_sha": REPO_SHA, "device": f"{self.device} fp32",
                     "deps": self.versions, "config": cfg, "weights_matched": cfg["weights_matched"]}
        if len(self.models) > 1:
            self.info["checkpoints"] = [p.name for p in self.ckpts]
            self.info["ensemble"] = ("highest-scoring proposal across all checkpoints "
                                     "(run_waymo_submission.nms_trajectories)")
            self.info["weights_matched"] = {p.name: c["weights_matched"] for p, c in zip(self.ckpts, cfgs)}

    def prepare_preprocess(self) -> None:
        self.waymo = self.rover == "rapdino_waymo"
        if self.waymo:
            # rear camera centred in 512 rows; cy is NOT shifted by the pad: upstream return_cameras pads cam_b0
            # without updating K[1, 2], and the 0.4 scale then scales that unshifted K.
            self.pad_top = [(WAYMO_H - c.height) // 2 for c in self.spec.cams]
            self.rig = rig_matrices(self.spec.cams, 0.0, (WAYMO_H, WAYMO_W))
        else:
            self.pad_top = [0] * 4
            self.rig = rig_matrices(navsim_cams_as_pinholes(self.spec.cams), registry.NAVSIM_EGO_ORIGIN_HEIGHT, (448, 768))

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        cmd = torch.tensor(ego["command"], dtype=torch.float32)
        vel = torch.tensor(ego["velocity"], dtype=torch.float32)
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        camera = camera_feature([frames[-1][n] for n in CAMS], self.pad_top, WAYMO_H if self.waymo else None,
                                pad_before_norm=self.waymo)
        ego_t = torch.cat([torch.zeros(3), vel, acc, cmd])[None, None]  # pose of the current frame = 0
        return {"camera_feature": camera, "ego_status": ego_t, "lidar2img": self.rig[0], "img_shape": self.rig[1]}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        if len(getattr(self, "models", [self.model])) > 1:
            return rap_ensemble_forward(self.models, [p.name for p in self.ckpts], inputs, self.device)
        return rap_forward(self.model, inputs, self.device)

    def single(self) -> dict:
        self.open()
        gray = np.full((1, 1), 128, dtype=np.uint8)
        frames = [{c.name: np.tile(gray[:, :, None], (c.height, c.width, 3)) for c in self.spec.cams}]
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [0.0, 0.0], "acceleration": [0.0, 0.0]}
        plan, extra, _rec = self.step(frames, ego)
        first = [round(float(x), 4) for x in plan.trajectory[0, 0].tolist()]
        return {"state": "loaded", **self.info, "input": "uniform grey, straight command, zero speed",
                "poses": int(plan.trajectory.shape[1]), "first_pose": first, **extra}
