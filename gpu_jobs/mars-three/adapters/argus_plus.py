"""Argus+ (valeoai/Argus @b85aed61, Apache-2.0; "Argus: From Rasterized-Camera Self-Play to Real-Camera Driving",
arXiv 2611.37876), camera policy, ROVER=argus_plus.

Argus+ is the release argus_dinov2_vitb14: DINOv2 ViT-B/14 (reg4) + LoRA, 16 scene tokens per camera, adapter and scene
pooler, a frozen read-out transformer from Argus-Raster (a policy trained by self-play RL in simulation) and a
flow-matching trajectory head. Inputs (argus/inputs.py, argus/model.py):
  images        (1, 4, 3, 672, 1148) uint8, the "nuplan" rig: CAM_F0, CAM_B0, CAM_L0, CAM_R0 (= the NAVSIM rig, f=1545 px
                at 1920x1080, stretched whole to 1148x672 as the release was aligned)
  ego           (1, 10)  speed, box width, box length, front-wheel steer, a_long, a_lat, speed limit, agent one-hot
  conditioning  (1, 27)  the release's 18 training constants + THREE GOALS (x, y, dz) 40, 60 and 80 m ahead
Plan: 10 poses (x, y, yaw) of the ego's bounding-box centre, 0.3 s apart, in the box-centre frame at the call. The
adapter moves them to the rear axle with the release's own tractrix (argus/geometry.py rear_axle_plan, vendored below).

GOAL (Sudesh, 16 Dec 2026 00:31 IST: "constant straight-ahead goal ... fine; route, target and centreline-derived
points are still banned"): the three goals are the named constant ARGUS_CONSTANT_GOALS = (40, 0, 0), (60, 0, 0),
(80, 0, 0) in the box-centre frame, the same numbers argus.inputs.route_goals returns when it is given no route at all.
They never come from the route, the centreline, the command or the scene, and they are logged on every call
(extra["goals"], inputs["goals"]). Argus has no command input, so the turn-level command is not fed to the model
(logged as command_used=false): with a constant straight goal it will not be told to turn.

Ego block: speed from the simulated body velocity, steer estimated from the lateral acceleration exactly as the
AlpaSim evaluation estimated it (argus.inputs.steer_from_yaw_rate with a_lat = ego acceleration y), the Pacifica box
(5.176 x 2.297 m, centre 1.461 m ahead of the rear axle: NAVSIM's own ego, the rig the cameras are mounted on) and the
evaluation speed limit 40 m/s. Nothing about the road.

The flow head starts from noise; every call seeds a private generator (ARGUS_SEED, default 0, plus the call index), so a
lap is reproducible. Weights: argus_dinov2_vitb14.pth (93,230,101 B, GitHub release v1.0.0 asset) and DINOv2's
vit_base_patch14_reg4_dinov2.lvd142m.safetensors (346,344,168 B, timm on Hugging Face at the pinned revision), both
checked by sha256; the Argus loader reads the second from $ARGUS_CACHE, which this adapter points at the weights folder.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import registry
from adapters.base import Adapter, run
import plan as plan_mod

SPEC = registry.get("argus_plus")
CKPT_FILE, BACKBONE_FILE = (w.files[0] for w in SPEC.weights)
SHA = {**dict(SPEC.weights[0].known_sha256), **dict(SPEC.weights[1].known_sha256)}
CKPT_BYTES, BACKBONE_BYTES = 93_230_101, 346_344_168
CAMS = ("cam_f0", "cam_b0", "cam_l0", "cam_r0")  # policy.cameras["nuplan"] = CAM_F0, CAM_B0, CAM_L0, CAM_R0
RIG = "nuplan"
IMAGE_H, IMAGE_W = 672, 1148
PLAN_DT, NUM_POSES = 0.3, 10

#: The ONLY goal input: a constant straight-ahead goal. (x, y, dz) in metres in the box-centre frame, x forward, y left.
#: Equal to argus.inputs.route_goals(<empty route>) with the paper's offsets (40, 60, 80 m). Never derived from anything.
ARGUS_CONSTANT_GOALS = ((40.0, 0.0, 0.0), (60.0, 0.0, 0.0), (80.0, 0.0, 0.0))
#: NAVSIM's own ego (argus.geometry PACIFICA_*): length, width, box centre ahead of the rear axle (all m).
VEH_LENGTH, VEH_WIDTH, REAR_AXLE_TO_CENTER = 5.176, 2.297, 1.461
WHEELBASE_LENGTH_RATIO, MAX_STEER = 0.6, 0.55  # argus.inputs
SPEED_LIMIT = 40.0  # m/s, the paper's evaluations
JERK_LONG, JERK_LAT = (-15.0, -4.0, 0.0, 4.0), (-4.0, 0.0, 4.0)  # argus.model
#: argus_dinov2_vitb14.pth config (release): the numbers ego_features / conditioning_features normalise with.
RELEASE = {"obs_norm_speed_mps": 60.0, "max_veh_width": 5.0, "max_veh_len": 10.0, "steering_max": 0.667,
           "max_goal_position": 200.0, "max_goal_z": 12.0}


def ego_block(velocity, acceleration) -> np.ndarray:
    """argus.inputs.ego_features for our ego status: speed, Pacifica box, steer estimated from a_lat, a_long, a_lat."""
    speed = float(math.hypot(velocity[0], velocity[1]))
    a_long, a_lat = float(acceleration[0]), float(acceleration[1])
    wheelbase = WHEELBASE_LENGTH_RATIO * VEH_LENGTH
    steer = float(np.clip(math.atan(a_lat * wheelbase / max(abs(speed), 1.0) ** 2), -MAX_STEER, MAX_STEER))
    v = RELEASE["obs_norm_speed_mps"]
    return np.array([speed / v, VEH_WIDTH / RELEASE["max_veh_width"], VEH_LENGTH / RELEASE["max_veh_len"],
                     steer / RELEASE["steering_max"],
                     a_long / (-JERK_LONG[0]) if a_long < 0 else a_long / JERK_LONG[3],
                     float(np.clip(a_lat / JERK_LAT[2], -1.0, 1.0)),
                     SPEED_LIMIT / v, 1.0, 0.0, 0.0], dtype=np.float32)


def conditioning_block(constants, goals=ARGUS_CONSTANT_GOALS) -> np.ndarray:
    """argus.inputs.conditioning_features: the release's 18 constants + the goals (x/200, y/200, dz/12)."""
    g = np.asarray(goals, dtype=np.float64).reshape(3, 3)
    g = np.stack([g[:, 0] / RELEASE["max_goal_position"], g[:, 1] / RELEASE["max_goal_position"],
                  g[:, 2] / RELEASE["max_goal_z"]], axis=1)
    return np.concatenate([np.asarray(constants, dtype=np.float32), g.reshape(-1).astype(np.float32)])


def rear_axle_plan(centre_plan: np.ndarray, offset: float) -> np.ndarray:
    """argus/geometry.py rear_axle_plan @b85aed61 (vendored, so a CPU replay needs no clone): the box-centre plan
    (K, 3) in the box-centre frame -> rear-axle poses (x, y, yaw) in the rear-axle frame at the call (tractrix heading)."""
    centre = np.vstack([np.zeros(2), np.asarray(centre_plan, dtype=np.float64)[:, :2]])
    out = np.zeros((len(centre) - 1, 3))
    psi = 0.0
    for k in range(1, len(centre)):
        step = centre[k] - centre[k - 1]
        n_sub = max(1, int(math.ceil(np.linalg.norm(step) / (0.1 * offset))))
        for _ in range(n_sub):
            psi += float(step[0] * -math.sin(psi) + step[1] * math.cos(psi)) / (n_sub * offset)
        out[k - 1] = (centre[k, 0] - offset * math.cos(psi) + offset, centre[k, 1] - offset * math.sin(psi),
                      math.atan2(math.sin(psi), math.cos(psi)))
    return out


def ensure_repo(dest: Path) -> Path:
    if not (dest / "argus" / "model.py").exists():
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
        raise SystemExit(f"Argus HEAD {sha} is not {SPEC.repo_sha}")
    return dest


def ensure_deps(cache: Path) -> dict:
    """timm >= 1.0 and safetensors (Argus's requirements.txt). Never touches torch or numpy."""
    import importlib.util

    before = torch.__version__
    pins = cache / "pip_constraints_argus.txt"
    pins.parent.mkdir(parents=True, exist_ok=True)
    pins.write_text(f"torch=={before}\nnumpy=={np.__version__}\n")
    need = [p for m, p in (("timm", "timm>=1.0"), ("safetensors", "safetensors")) if importlib.util.find_spec(m) is None]
    if need:
        run([sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), *need])
    if torch.__version__ != before:
        raise RuntimeError(f"torch changed {before} -> {torch.__version__}; refusing")
    import timm

    return {"torch": torch.__version__, "timm": timm.__version__}


class ArgusPlusAdapter(Adapter):
    def weight_paths(self) -> tuple[Path, Path]:
        w = self.cache / "weights" / SPEC.weights[0].subdir
        return w / CKPT_FILE, w / BACKBONE_FILE

    def setup(self) -> None:
        import provenance as H

        for path, size in zip(self.weight_paths(), (CKPT_BYTES, BACKBONE_BYTES)):
            if not path.is_file() or path.stat().st_size != size:
                got = path.stat().st_size if path.is_file() else "missing"
                raise FileNotFoundError(f"Argus weight {path}: size {got}, expected {size}. Run "
                                        "ROVER=argus_plus bash gpu_jobs/mars-three/download_weights.sh first.")
            if H.sha256_file(path) != SHA[path.name]:
                raise RuntimeError(f"{path} sha256 does not match registry.py")
        self.versions = ensure_deps(self.cache)
        self.repo = ensure_repo(self.cache / "Argus")

    def load(self) -> None:
        ckpt, _ = self.weight_paths()
        os.environ["ARGUS_CACHE"] = str(ckpt.parent)  # argus.hub finds the DINOv2 file (sha256 checked again) here
        sys.path.insert(0, str(self.repo))
        from argus.models import load_policy

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = load_policy("argus_dinov2_vitb14", weights=str(ckpt), device=self.device)  # strict=True inside
        cfg = self.model.config["release"]
        for k, v in RELEASE.items():
            if abs(float(cfg[k]) - v) > 1e-9:
                raise RuntimeError(f"release config {k}={cfg[k]} differs from the adapter's {v}")
        self.constants = [float(x) for x in cfg["conditioning"]]
        if list(self.model.cameras[RIG]) != ["CAM_F0", "CAM_B0", "CAM_L0", "CAM_R0"]:
            raise RuntimeError(f"nuplan rig order {self.model.cameras[RIG]}")
        self.prepare_preprocess()
        n = sum(p.numel() for p in self.model.parameters())
        self.info = {"checkpoint": CKPT_FILE, "backbone": BACKBONE_FILE, "repo_sha": SPEC.repo_sha, "device": f"{self.device} fp32",
                     "deps": self.versions, "parameters": n, "rig": RIG, "cameras": list(self.model.cameras[RIG]),
                     "flow_steps": self.model.flow_steps, "goal_mode": "constant straight-ahead",
                     "constant_goals": [list(g) for g in ARGUS_CONSTANT_GOALS], "command_used": False,
                     "weights_matched": "strict load_state_dict (all tensors)"}

    def prepare_preprocess(self) -> None:
        if not hasattr(self, "constants"):  # CPU replay without weights: the release's constants from the shipped file
            ck = self.cache / "weights" / SPEC.weights[0].subdir / CKPT_FILE
            self.constants = ([float(x) for x in torch.load(ck, map_location="cpu", weights_only=True)["config"]["conditioning"]]
                              if ck.is_file() else [0.0] * 18)

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        from PIL import Image

        imgs = []
        for name in CAMS:
            arr = np.ascontiguousarray(frames[-1][name])
            if arr.shape[:2] != (IMAGE_H, IMAGE_W):  # the release stretches the whole image (PIL default filter)
                arr = np.asarray(Image.fromarray(arr).convert("RGB").resize((IMAGE_W, IMAGE_H)))
            imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
        goals = torch.tensor(ARGUS_CONSTANT_GOALS, dtype=torch.float32)  # constant; nothing from the route or the command
        return {"images": torch.stack(imgs)[None].contiguous(),
                "ego": torch.from_numpy(ego_block(ego["velocity"], ego["acceleration"]))[None],
                "conditioning": torch.from_numpy(conditioning_block(self.constants))[None],
                "goals": goals, "goal_mode": "constant straight-ahead (ARGUS_CONSTANT_GOALS)",
                "command": torch.tensor(ego["command"], dtype=torch.float32).reshape(1, 4)}  # logged only: not a model input

    @torch.no_grad()
    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        seed = int(os.environ.get("ARGUS_SEED", "0")) + self.forwards
        with torch.random.fork_rng(devices=[self.device] if self.device == "cuda" else []):
            torch.manual_seed(seed)
            out = self.model(inputs["images"].to(self.device), inputs["ego"].to(self.device),
                             inputs["conditioning"].to(self.device), rig=RIG)
        extra = {"goals": [list(g) for g in ARGUS_CONSTANT_GOALS], "goal_mode": "constant", "command_used": False,
                 "action": int(out["action"][0]), "value": round(float(out["value"][0]), 4), "seed": seed}
        return out["plan"].float().cpu(), extra  # (1, 10, 3) box-centre poses, 0.3 s apart

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        rear = rear_axle_plan(raw[0].double().numpy(), REAR_AXLE_TO_CENTER)
        return plan_mod.Plan(trajectory=torch.from_numpy(rear).float()[None], dt=PLAN_DT, frame="navsim_ego")

    def single(self) -> dict:
        self.open()
        gray = np.full((IMAGE_H, IMAGE_W, 3), 128, dtype=np.uint8)
        frames = [{n: gray for n in CAMS}]
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [0.0, 0.0], "acceleration": [0.0, 0.0]}
        plan, extra, _rec = self.step(frames, ego)
        return {"state": "loaded", **self.info, "input": "uniform grey x4 cams, zero speed, constant straight goal",
                "poses": int(plan.trajectory.shape[1]), "first_pose": [round(float(x), 4) for x in plan.trajectory[0, 0].tolist()], **extra}
