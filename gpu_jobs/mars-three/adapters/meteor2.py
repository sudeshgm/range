"""METEOR2, Gather form (tier4/METEOR, HF AutowareFoundation/meteor2 meteor2_gather.onnx), command-free.

Released ONNX contract (HF README "Inputs and outputs", meteor2_gather.param.yaml):
  imgs       uint8 [1, 8, 3, 648, 1152] RGB, order CAM_FRONT_WIDE, CAM_FRONT_LEFT, CAM_FRONT_RIGHT, CAM_BACK_WIDE,
             CAM_BACK_LEFT, CAM_BACK_RIGHT, CAM_FRONT_NARROW, CAM_BACK_NARROW
  K          float32 [1, 8, 3, 3] intrinsics at 1152x648
  T_cam_ego  float32 [1, 8, 4, 4] ego -> camera (ego x forward y left z up; camera x right y down z forward)
  v0         ego speed m/s; acc [1, 1] longitudinal acceleration; ego_hist [1, 32] 8 rows x (speed/10, lon acc/3,
             yaw rate/0.5, curvature/0.1), newest first, missing rows zero
  route      [1, 13]; all zeros = no route
  output     ego [1, 42]: 3 candidates x 6 waypoints (x, y) at 0.5 s, scores 36..38 (argmax), steer/accel/brake;
             ego_path_6s [1, 3, 12, 2] extends the candidates to 6 s.

Fairness: cameras + ego status only. route is all zeros (no route). No turn command, goal, LiDAR or map.
command_free: true.

Camera mapping (the renderer builds any CamSpec, so all 8 views are rendered):
  FRONT_WIDE  NAVSIM cam_f0 rig pose      FRONT_LEFT  NAVSIM cam_l0     FRONT_RIGHT NAVSIM cam_r0
  BACK_WIDE   NAVSIM cam_b0               BACK_LEFT   NAVSIM cam_l2     BACK_RIGHT  NAVSIM cam_r2
  FRONT_NARROW  cam_f0 pose, horizontal FOV 30 deg (tele)   BACK_NARROW  cam_b0 pose, horizontal FOV 30 deg
  All rendered natively at 1152x648.
Plan: the chosen candidate's ego_path_6s, 12 poses at 0.5 s, positions only; heading from the path tangent.
Ego-motion history: the rover keeps 4 poses 0.5 s apart, so rows 0..2 are filled from those poses (speed from the
displacement, yaw rate from the heading change, curvature = yaw rate / speed) and rows 3..7 are zero.
Runs with onnxruntime (CPU or CUDA provider) from cache/pydeps/meteor2.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import plan as plan_mod
from adapters.base import Adapter, legacy_single_command

REPO_SHA = "e791cdcf332c683e46ded0739ce64702f45d828c"
FILES = ("meteor2_gather.onnx", "meteor2_gather.param.yaml")
W, H = 1152, 648
EGO_ORIGIN_HEIGHT = 0.35  # registry.NAVSIM_EGO_ORIGIN_HEIGHT: rear-axle ego origin above the ground

# name, forward, left, up (above ground), yaw_deg, pitch_deg, hfov_deg (None = NAVSIM intrinsics)
RIG = (
    ("cam_f0", 1.656, -0.012, 1.523 + EGO_ORIGIN_HEIGHT, -0.02, 1.45, None),
    ("cam_l0", 1.641, 0.146, 1.521 + EGO_ORIGIN_HEIGHT, 54.90, 0.84, None),
    ("cam_r0", 1.626, -0.162, 1.525 + EGO_ORIGIN_HEIGHT, -55.46, 0.41, None),
    ("cam_b0", -0.487, 0.012, 1.478 + EGO_ORIGIN_HEIGHT, 179.79, 0.04, None),
    ("cam_l2", -0.486, 0.543, 1.387 + EGO_ORIGIN_HEIGHT, 140.86, 0.87, None),
    ("cam_r2", -0.497, -0.514, 1.391 + EGO_ORIGIN_HEIGHT, -141.31, 0.93, None),
    ("cam_front_narrow", 1.656, -0.012, 1.523 + EGO_ORIGIN_HEIGHT, -0.02, 1.45, 30.0),
    ("cam_back_narrow", -0.487, 0.012, 1.478 + EGO_ORIGIN_HEIGHT, 179.79, 0.04, 30.0),
)
CAM_NAMES = tuple(r[0] for r in RIG)


def ensure_repo(dest: Path) -> Path:
    return Path(dest)  # ONNX graph only; no source checkout needed


def ensure_weights(folder: Path) -> Path:
    folder = Path(folder)
    for d in (folder, folder / "meteor2"):
        if all((d / f).is_file() for f in FILES):
            return d
    raise FileNotFoundError(f"METEOR2 weights missing under {folder}. "
                            "Run ROVER=meteor2 bash gpu_jobs/mars-three/download_weights.sh first.")


def ensure_deps(deps_dir: Path) -> dict:
    deps_dir = Path(deps_dir)
    if not (deps_dir / "onnxruntime").is_dir():
        deps_dir.mkdir(parents=True, exist_ok=True)
        if shutil.which("uv"):
            cmd = ["uv", "pip", "install", "--python", sys.executable]
        else:
            cmd = [sys.executable, "-m", "pip", "install"]
        subprocess.run([*cmd, "--quiet", "--no-deps", "--target", str(deps_dir), "onnxruntime"], check=True)
    return {}


def _use_paths(deps_dir) -> None:
    p = str(deps_dir)
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)


def intrinsics(hfov) -> np.ndarray:
    if hfov is None:  # NAVSIM 1920x1080, f=1545, principal point (960, 560), scaled to 1152x648
        fx = fy = 1545.0 * W / 1920.0
        cx, cy = 960.0 * W / 1920.0, 560.0 * H / 1080.0
    else:
        fx = fy = W / (2.0 * math.tan(math.radians(hfov) / 2.0))
        cx, cy = W / 2.0, H / 2.0
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float32)


def t_cam_ego(fwd, left, up, yaw_deg, pitch_deg) -> np.ndarray:
    psi, th = math.radians(yaw_deg), math.radians(pitch_deg)
    fwd_axis = np.array([math.cos(th) * math.cos(psi), math.cos(th) * math.sin(psi), -math.sin(th)])
    right_axis = np.array([math.sin(psi), -math.cos(psi), 0.0])
    down_axis = np.cross(fwd_axis, right_axis)
    rot = np.stack([right_axis, down_axis, fwd_axis])  # rows: camera axes in ego coordinates
    pos = np.array([fwd, left, up - EGO_ORIGIN_HEIGHT])
    t = np.eye(4)
    t[:3, :3] = rot
    t[:3, 3] = -rot @ pos
    return t.astype(np.float32)


def calibration():
    k = np.stack([intrinsics(r[6]) for r in RIG])[None]
    t = np.stack([t_cam_ego(*r[1:6]) for r in RIG])[None]
    return k.astype(np.float32), t.astype(np.float32)


def load_model(weights: Path, device: str):
    import onnxruntime as ort
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(Path(weights) / "meteor2_gather.onnx"), providers=providers)
    n_par = 19400000
    return sess, {"params": n_par, "runtime": "onnxruntime " + ort.__version__}


def ego_hist_rows(hist: np.ndarray) -> np.ndarray:
    """4 ego poses 0.5 s apart (oldest first, current last) -> 8 rows newest first."""
    rows = np.zeros((8, 4), np.float32)
    n = len(hist)
    segs = []
    for i in range(n - 1, 0, -1):  # newest segment first
        d = hist[i, :2] - hist[i - 1, :2]
        dyaw = math.remainder(hist[i, 2] - hist[i - 1, 2], 2 * math.pi)
        speed = float(np.linalg.norm(d)) / 0.5
        segs.append([speed, dyaw / 0.5])
    for k, (speed, yr) in enumerate(segs[:8]):
        acc = 0.0
        if k + 1 < len(segs):
            acc = (speed - segs[k + 1][0]) / 0.5
        curv = yr / speed if speed > 0.5 else 0.0
        rows[k] = [speed / 10.0, np.clip(acc / 3.0, -8 / 3, 8 / 3), np.clip(yr / 0.5, -2, 2), np.clip(curv / 0.1, -0.5, 0.5)]
    return rows.reshape(1, 32)


class Meteor2Adapter(Adapter):
    rover_key = "meteor2"

    def setup(self) -> None:
        self.deps_dir = self.cache / "pydeps" / "meteor2"
        self.deps = ensure_deps(self.deps_dir)
        _use_paths(self.deps_dir)
        self.weights = ensure_weights(self.cache / "weights" / "meteor2")

    def load(self) -> None:
        _use_paths(self.deps_dir)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, info = load_model(self.weights, self.device)
        self.info = {**info, "device": self.device, "command_free": True}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        from PIL import Image
        f = frames[-1]
        imgs = []
        for name in CAM_NAMES:
            im = np.asarray(f[name])[..., :3].astype(np.uint8)
            if im.shape[:2] != (H, W):
                im = np.asarray(Image.fromarray(im).resize((W, H), Image.BILINEAR))
            imgs.append(im.transpose(2, 0, 1))
        k, t = calibration()
        vel = [float(v) for v in ego.get("velocity", (0.0, 0.0))]
        acc = [float(v) for v in ego.get("acceleration", (0.0, 0.0))]
        hist = np.array([[float(v) for v in p[:3]] for p in (ego.get("history") or [[0.0, 0.0, 0.0]] * 4)])
        return {
            "imgs": np.stack(imgs)[None].astype(np.uint8),
            "K": k, "T_cam_ego": t,
            "v0": np.array([math.hypot(vel[0], vel[1])], np.float32),
            "acc": np.array([[acc[0]]], np.float32),
            "ego_hist": ego_hist_rows(hist),
            "route": np.zeros((1, 13), np.float32),
        }

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        names = [o.name for o in self.model.get_outputs()]
        out = dict(zip(names, self.model.run(None, inputs)))
        ego = out["ego"][0]
        k = int(np.argmax(ego[36:39]))
        path = out["ego_path_6s"][0, k].astype(np.float32)
        xy = torch.from_numpy(path)[None]
        head = torch.tensor(plan_mod.derive_heading(xy[0].tolist()), dtype=torch.float32)[None, :, 2:3]
        return torch.cat([xy, head], dim=2), {"candidate": k, "scores": [round(float(s), 4) for s in ego[36:39]],
                                             "command_free": True}

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=raw, dt=0.5, heading_source="derived_tangent")

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, W)[None, :, None].repeat(H, 0).repeat(3, 2).astype(np.uint8)
        frame = {n: g for n in CAM_NAMES}
        ego = {"velocity": (0.0, 0.0), "acceleration": (0.0, 0.0), "history": [[0.0, 0.0, 0.0]] * 4}
        traj, extra = self.forward(self.preprocess([frame], ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 1152x648 x8 surround cameras, zero speed, no route (command-free)",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(v), 4) for v in traj[0, 0]],
                "last_pose": [round(float(v), 4) for v in traj[0, -1]],
                "plan_abs_sum": round(float(traj.abs().sum()), 4),
                "candidate": extra["candidate"], "scores": extra["scores"],
                "command": legacy_single_command(traj)}
