"""DA-WAM Bench2Drive 4-camera variant (LeapWM/da-wam @2a97caf) as a Range rover: ROVER=da_wam_b2d. Plain zero-shot
inference of the released Bench2Drive checkpoint checkpoints/bench2drive_4cam_score11.ckpt, no adaptation. This is a
checkpoint / camera variant of da_wam, not a new outside model.

Model (bench2drive/evaluation/final_4cam, sources/4cam, 4cam_score11/hydra_config.yaml): Drive-JEPA perception-based
backbone (V-JEPA 2.1 ViT-L/16) run on each of 4 CARLA cameras as a 2-frame clip [t-0.5 s, t], order front,
front_left, front_right, back -> multiview fusion -> trajectory proposals + candidate future latents + scorer; the
plan is the model's own selected trajectory, 6 poses at 0.5 s (x, y, heading), NAVSIM-local frame (x forward,
y left; controller.trajectory_to_world subtracts y * right).
Inputs (sources/4cam/multiview_inputs.build_online_features): each camera JPEG q90 round trip -> crop rows [28:-28]
-> cv2.resize 512x256; ego_status (1, 1, 12) = pose (3 zeros) + scalar speed + acceleration (x forward, y left)
+ 6-way Bench2Drive command one-hot (LEFT 0, RIGHT 1, STRAIGHT 2, LANEFOLLOW 3, CHANGELANELEFT 4, CHANGELANERIGHT 5);
target_point (1, 2) local x forward, y left, with target_point_valid = 1; the fixed front lidar2img repeated 4x.
Command: CARLA semantics through adapters/carla_commands.py: LANEFOLLOW unless ego["junction_command"] signals a
junction. The NAVSIM command ego["command"] is not translated.
Target point: ego["target_point"] from route.carla_target_point (route_target="carla"), ego frame x forward, y left,
passed WITHOUT the y flip that TCP applies (DA-WAM's online agent builds y = -(delta . right), i.e. left-positive).
Cameras (sources/4cam/camera_contract.py, CARLA axes y right / yaw clockwise -> Range left / yaw left):
  front       x 0.80 y 0     yaw 0    fov 70
  front_left  x 0.27 left 0.55 yaw +55 fov 70
  front_right x 0.27 left -0.55 yaw -55 fov 70
  back        x -2.00 y 0    yaw 180  fov 110
  all z 1.60, 1600x900.
Checkpoint: https://huggingface.co/Ruiguo1/DA-WAM checkpoints/bench2drive_4cam_score11.ckpt, 2 664 097 496 B,
sha256 7feba563...96af (repo manifest). 1195 tensors, 631.4 M parameters.
Deviations (none changes a weight): vendored vjepa2 lacks app/, added from facebookresearch/vjepa2 @204698b (as
da_wam); mmcv compiled ops stubbed, PyTorch deformable attention; the training-only Bench2Drive map / scorer caches
are not shipped, so the agent is built with empty placeholder pickles that inference never reads.
fp32 on every device.
"""

from __future__ import annotations

import gzip
import importlib.util
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import navsim_path
import registry
from adapters.base import Adapter, legacy_single_command
from adapters.carla_commands import carla_command_index
from adapters.da_wam import VJEPA2_REPO, VJEPA2_SHA, _clone_pinned, ensure_deps, install_shims

SPEC = registry.get("da_wam_b2d")
REPO = SPEC.repo
REPO_SHA = SPEC.repo_sha
CAMS = ("cam_f0", "cam_l0", "cam_r0", "cam_b0")  # front, front_left, front_right, back
IMG_H, IMG_W = 256, 512
TENSORS = 1195
NUPLAN_CANDIDATES = ("/tmp/nonexistent/repos/wam_flow/nuplan-devkit", "/workspace/range-adapters-src/iPad/nuplan-devkit")
FRONT_LIDAR2IMG = np.asarray([[365.605889726, 256.0, 0.0, -304.64],
                              [0.0, 136.492890995, -346.545867039, -254.090439369],
                              [0.0, 1.0, 0.0, -1.19],
                              [0.0, 0.0, 0.0, 1.0]], dtype=np.float32)


def ensure_repo(cache: Path) -> Path:
    repo = _clone_pinned(REPO, REPO_SHA, cache / "da-wam", "bench2drive/evaluation/final_4cam/sources/4cam")
    vend = repo / "bench2drive" / "dependencies" / "Drive-JEPA-V2-EMA-JQTF" / "navsim_v1" / "vjepa2"
    if not (vend / "app" / "vjepa_2_1" / "models" / "vision_transformer.py").exists():
        up = _clone_pinned(VJEPA2_REPO, VJEPA2_SHA, cache / "vjepa2-upstream", "app/vjepa_2_1/models/vision_transformer.py")
        if not (vend / "app").exists():
            shutil.copytree(up / "app", vend / "app")
    return repo


def _placeholder_caches(cache: Path) -> dict:
    d = cache / "da_wam_b2d_placeholders"
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in ("map", "train", "val"):
        p = d / f"{name}.pkl.gz"
        if not p.exists():
            with gzip.open(p, "wb") as f:
                pickle.dump({}, f)
        out[name] = str(p)
    return out


NUPLAN_REPO = "https://github.com/motional/nuplan-devkit.git"
NUPLAN_SHA = "e9241677997dd86bfc0bcd44817ab04fe631405b"  # same pinned checkout as scaledrive


def ensure_nuplan(cache: Path) -> Path:
    """Real nuplan source on a clean image: the Bench2Drive dataclasses need StateSE2 and nuplan maps."""
    own = cache / "repos" / "da_wam_b2d-nuplan-devkit"
    marker = own / "nuplan" / "common" / "actor_state" / "state_representation.py"

    def git(args: list[str]) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=str(own), text=True, capture_output=True)

    if (own / ".git").exists():
        head = git(["rev-parse", "HEAD"])
        if head.returncode == 0 and head.stdout.strip() == NUPLAN_SHA and marker.exists():
            return own
    else:
        if own.exists() and any(own.iterdir()):
            raise RuntimeError(f"{own} exists but is not a git checkout")
        own.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "--quiet", str(own)], check=True)
        subprocess.run(["git", "remote", "add", "origin", NUPLAN_REPO], cwd=str(own), check=True)
    for args in (["sparse-checkout", "set", "nuplan"],
                 ["fetch", "--quiet", "--depth", "1", "--filter=blob:none", "origin", NUPLAN_SHA],
                 ["-c", "advice.detachedHead=false", "checkout", "--quiet", "--detach", NUPLAN_SHA]):
        r = git(args)
        if r.returncode != 0:
            raise RuntimeError(f"nuplan-devkit git {args[0]} failed: {r.stderr.strip()}")
    head = git(["rev-parse", "HEAD"])
    if head.returncode != 0 or head.stdout.strip() != NUPLAN_SHA or not marker.exists():
        raise RuntimeError(f"nuplan-devkit under {own} is not at {NUPLAN_SHA}")
    return own


def _force_pytorch_deform_attn_b2d() -> None:
    import navsim.agents.drive_jepa_perception_based.bevformer.decoder as dec
    import navsim.agents.drive_jepa_perception_based.bevformer.spatial_cross_attention as sca
    import navsim.agents.drive_jepa_perception_based.bevformer.temporal_self_attention as tsa
    from mmcv.ops.multi_scale_deform_attn import multi_scale_deformable_attn_pytorch

    class PytorchFn:
        @staticmethod
        def apply(value, spatial_shapes, level_start_index, sampling_locations, attention_weights, im2col_step=64):
            return multi_scale_deformable_attn_pytorch(value, spatial_shapes, sampling_locations, attention_weights)

    patched = 0
    for mod in (sca, tsa, dec):
        for name in ("MultiScaleDeformableAttnFunction_fp32", "MultiScaleDeformableAttnFunction_fp16"):
            if hasattr(mod, name):
                setattr(mod, name, PytorchFn)
                patched += 1
    if patched == 0:
        raise RuntimeError("no deformable-attention call site patched")


def build_agent(repo: Path, cache: Path):
    b2d = repo / "bench2drive"
    dep = b2d / "dependencies" / "Drive-JEPA-V2-EMA-JQTF"
    src = b2d / "evaluation" / "final_4cam" / "sources" / "4cam"
    for p in (src, b2d / "dependencies" / "geometry" / "src", b2d / "dependencies" / "dense_data" / "src", dep,
              dep / "navsim_v1", dep / "navsim_v1" / "vjepa2", b2d / "dependencies" / "data_support" / "src"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    # The Bench2Drive config and vendored Drive-JEPA / NAVSIM code need more than da_wam's shared ensure_deps
    # (NAVSIM variant) installs. Install everything missing in one constrained pip call, before importing them.
    b2d_deps = (
        ("hydra", "hydra-core==1.3.2"),
        ("omegaconf", "omegaconf==2.3.0"),
        ("pytorch_lightning", "pytorch-lightning==2.2.1"),
        # lightning_fabric imports pkg_resources, which setuptools>=81 removed (L4 image has none usable).
        ("pkg_resources", "setuptools==80.9.0"),
        ("antlr4", "antlr4-python3-runtime==4.9.3"),
        ("pyquaternion", "pyquaternion==0.9.9"),
        ("geopandas", "geopandas==1.0.1"),
        ("rasterio", "rasterio==1.4.3"),
        ("aioboto3", "aioboto3==15.5.0"),
        ("retry", "retry==0.9.2"),
        ("pytest", "pytest==8.4.2"),
    )
    need = [req for mod, req in b2d_deps if importlib.util.find_spec(mod) is None]
    if need:
        from importlib.metadata import PackageNotFoundError, version

        pins = cache / "pip_constraints_da_wam_b2d.txt"
        constraints = [f"torch=={torch.__version__}", f"numpy=={np.__version__}"]
        try:
            constraints.append(f"torchvision=={version('torchvision')}")
        except PackageNotFoundError:
            pass
        pins.write_text("\n".join(constraints) + "\n")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), *need])
        importlib.invalidate_caches()
    # dataclasses.py imports StateSE2 from nuplan: import a real nuplan-devkit checkout BEFORE the stubs, which
    # otherwise shadow the nuplan package with an empty path.
    real_nuplan = "nuplan" in sys.modules and sys.modules["nuplan"].__file__ is not None
    if not real_nuplan and importlib.util.find_spec("nuplan") is not None:
        real_nuplan = True
    if not real_nuplan:
        for cand in NUPLAN_CANDIDATES:
            if (Path(cand) / "nuplan" / "common" / "actor_state" / "state_representation.py").exists():
                sys.path.append(str(cand))
                break
        else:
            sys.path.append(str(ensure_nuplan(cache)))
            importlib.invalidate_caches()
        try:
            import nuplan  # noqa: F401

            real_nuplan = True
        except ImportError:
            real_nuplan = False
    if not real_nuplan:
        navsim_path.stub_nuplan_for_pad()
    install_shims(dep)
    # Same as da_wam (NAVSIM variant): no compiled mmcv ops, so every deformable-attention call site takes
    # mmcv's multi_scale_deformable_attn_pytorch on CUDA too (the B2D code also calls it from decoder.py).
    _force_pytorch_deform_attn_b2d()
    import navsim.agents.drive_jepa_perception_free.vjepa_encoder as ve

    ve._load_checkpoint_state = lambda path, key: {}
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(b2d / "evaluation" / "final_4cam" / "4cam_score11" / "hydra_config.yaml")
    ph = _placeholder_caches(cache)
    cfg.agent.config.pretrain_pt_path = "/nonexistent/vjepa.pt"
    cfg.agent.config.anchor_trajectory_path = str(repo / "navsim_v1" / "data" / "8192.npy")
    cfg.agent.checkpoint_path = ""
    cfg.agent.config.b2d_map_cache_path = ph["map"]
    cfg.agent.config.b2d_train_scorer_cache_path = ph["train"]
    cfg.agent.config.b2d_val_scorer_cache_path = ph["val"]
    prev = os.getcwd()
    os.chdir(dep / "navsim_v1")
    try:
        agent = instantiate(cfg.agent)
    finally:
        os.chdir(prev)
    return agent


def load_model(repo: Path, cache: Path, ckpt: Path, device: str):
    agent = build_agent(repo, cache)
    blob = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)
    sd = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    mapped = {k.replace("agent._pad_model", "_pad_model", 1): v for k, v in sd.items()}
    own = agent.state_dict()
    missing = sorted(set(own) - set(mapped))
    unexpected = sorted(set(mapped) - set(own))
    bad = [k for k in own if k in mapped and tuple(mapped[k].shape) != tuple(own[k].shape)]
    if missing or unexpected or bad or len(own) != TENSORS:
        raise RuntimeError(f"DA-WAM B2D checkpoint matched {len(own) - len(missing)}/{len(own)}: missing {len(missing)} "
                           f"{missing[:6]}, unexpected {len(unexpected)} {unexpected[:6]}, wrong shape {len(bad)} {bad[:6]}")
    agent.load_state_dict(mapped, strict=True)
    del blob, sd, mapped
    agent.to(device).float().eval()
    return agent, {"weights_matched": f"{len(own)}/{len(own)}", "tensors": len(own),
                   "params_m": round(sum(p.numel() for p in agent.parameters()) / 1e6, 1)}


def camera_feature(img: np.ndarray) -> torch.Tensor:
    """CARLA BGRA frame -> JPEG q90 -> decode RGB -> rows [28:-28] -> resize 512x256 -> float / 255 (CHW)."""
    import cv2

    bgr = cv2.cvtColor(np.asarray(img, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("DA-WAM B2D JPEG round trip failed")
    rgb = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    rgb = rgb[28:-28]
    rgb = cv2.resize(rgb, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float() / 255.0


class DaWamB2DAdapter(Adapter):
    def weights_file(self) -> Path:
        w = self.spec.weights[0]
        path = self.cache / "weights" / w.subdir / w.files[0]
        if not path.exists() or path.stat().st_size < 1_000_000_000:
            raise FileNotFoundError(f"DA-WAM B2D weight missing: expected {path}. Run bash gpu_jobs/mars-three/"
                                    f"download_weights.sh with ROVER={self.rover} first. No command invented.")
        return path

    def setup(self) -> None:
        self.ckpt = self.weights_file()
        self.versions = ensure_deps(self.cache)
        self.repo = ensure_repo(self.cache)

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, cfg = load_model(self.repo, self.cache, self.ckpt, self.device)
        self.info = {"checkpoint": self.ckpt.name, "repo_sha": REPO_SHA, "device": f"{self.device} fp32",
                     "deps": self.versions, **cfg,
                     "command_map": "LANEFOLLOW unless ego.junction_command signals a junction"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        cur = torch.stack([camera_feature(frames[-1][c]) for c in CAMS])[None]
        prev_frame = frames[-2] if len(frames) > 1 else frames[-1]
        prev = torch.stack([camera_feature(prev_frame[c]) for c in CAMS])[None]
        idx = carla_command_index(ego.get("junction_command"))
        cmd = [0.0] * 6
        cmd[idx] = 1.0
        speed = float(ego["velocity"][0])
        acc = [float(ego["acceleration"][0]), float(ego["acceleration"][1])]
        status = torch.tensor([[0.0, 0.0, 0.0, speed] + acc + cmd], dtype=torch.float32).view(1, 1, 12)
        if "target_point" not in ego:
            raise KeyError("da_wam_b2d needs ego['target_point'] (registry route_target='carla')")
        tp = ego["target_point"]
        return {"camera_feature_1": cur, "camera_feature_2": prev, "ego_status": status,
                "target_point": torch.tensor([[float(tp[0]), float(tp[1])]], dtype=torch.float32),
                "target_point_valid": torch.tensor([1.0]),
                "lidar2img": torch.from_numpy(np.repeat(FRONT_LIDAR2IMG[None], 4, 0))[None],
                "img_shape": torch.tensor([[[256.0, 512.0, 3.0]] * 4]),
                "_carla_command": idx}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        idx = inputs.pop("_carla_command")
        feats = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            out = self.model(feats)
        traj = out["trajectory"].detach().float().cpu()
        if tuple(traj.shape[-2:]) != (6, 3):
            raise RuntimeError(f"DA-WAM B2D trajectory shape {tuple(traj.shape)} is not (B, 6, 3)")
        if not torch.isfinite(traj).all():
            raise RuntimeError("DA-WAM B2D trajectory has non-finite values")
        tp = inputs["target_point"][0].tolist()
        return traj, {"carla_command": idx, "target_point": [round(float(v), 3) for v in tp]}

    def single(self) -> dict:
        self.open()
        gray = np.full((900, 1600, 3), 128, dtype=np.uint8)
        frames = [{c: gray for c in CAMS}] * 2
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [3.0, 0.0], "acceleration": [0.0, 0.0],
               "target_point": [8.0, 0.0]}
        plan, extra, _rec = self.step(frames, ego)
        return {"state": "loaded", "command": legacy_single_command(plan.trajectory), **self.info,
                "input": "uniform grey 1600x900 x4 CARLA cams x2 frames, LANEFOLLOW, 3 m/s, target point (8, 0)",
                "poses": int(plan.trajectory.shape[1]),
                "first_pose": [round(float(x), 4) for x in plan.trajectory[0, 0].tolist()],
                "last_pose": [round(float(x), 4) for x in plan.trajectory[0, -1].tolist()], **extra}
