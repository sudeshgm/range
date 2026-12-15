"""openpilot driving model (comma.ai, `driving_supercombo.onnx`) as a Range rover: ROVER=openpilot.

Plain zero-shot inference of the model the openpilot repo ships (commaai/openpilot, MIT): a 70 MB ONNX graph, two
cameras (road + wide road), a recurrent state, a desire pulse, the traffic side (left / right hand traffic) and the
action delays. It has NO speed input, NO route, NO goal and NO map: speed comes from the image history, the plan comes
from the pictures. Nothing in this file steers, accelerates or brakes; the model's planned trajectory goes through the
same NAVSIM-style replanning and controller as every other rover.

Inputs (read from the ONNX graph, modeld.py and the model's own transform code at the pinned commit):
  new_img            uint8 (2, 6, 128, 256): camera 0 = road, camera 1 = wide road. 6 channels = YUV420 of a 512x256
                     frame: Y[0::2,0::2], Y[1::2,0::2], Y[0::2,1::2], Y[1::2,1::2], U, V (each 128x256).
  state_img_q        the last 5 frames (rolling); the graph looks at queue entries 0 and 4 only, i.e. frames 4 steps
                     (0.2 s at 20 Hz) apart.
  desire             (8,) pulse, none = zeros (the lane-keeping default; OPENPILOT_DESIRE=command sends the Range
                     LEFT / RIGHT command as a turnLeft / turnRight pulse on its rising edge).
  traffic_convention (1, 2) [left-hand-drive, right-hand-drive] = [1, 0]  (OPENPILOT_RHD=1 flips it).
  action_t           (1, 2) lateral and longitudinal action delays (modeld.py: lat_delay + 0.05 + 0.025 ...).
  state_desire_q (132,1,8), state_feat_q (128,1,512): recurrent state, zeros at the start, fed back by this adapter.
The model runs at 20 Hz in the car. infer.py (RoverSpec.sub_hz = 20) therefore hands this adapter every 20 Hz camera
frame the rover passed since the previous call (10 per 0.5 s replan), rendered by the same Mars renderer, and the
adapter steps the recurrent model once per frame. The plan of the last step is the model's answer for this call.

Cameras: the model does not look at the raw camera, it looks at a fixed virtual pinhole (the warp target of
common/transformations/model.py): road = 512x256, focal 910 px, principal point (256, 47.6) at calibration pitch 0
(medmodel_intrinsics), wide = 512x256, focal 455 px, principal point (256, 151.8) (sbigmodel_intrinsics). The
registry renders exactly those two virtual cameras (CamSpec.intrinsics) from the rover body: no resampling at all.
The physical comma 3X cameras (1928x1208, narrow focal 2648 px, wide fisheye 567 px) only matter through that warp.

Plan: `plan` output, 33 points at T_IDXS = 10 * (i / 32)^2 s, position (x forward, y right, z down) and the
Euler angles relative to the current pose (device frame), converted to the NAVSIM ego frame (x forward, y left,
heading left-positive), moved from the camera to the rear axle, and resampled at 0.5 .. 4.0 s (never beyond the
model's own points).
"""

from __future__ import annotations

import base64
import io
import math
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import plan as plan_mod
import provenance as H
import registry
from adapters.base import Adapter, legacy_single_command

SPEC = registry.get("openpilot")
ONNX_FILE = "driving_supercombo.onnx"
ONNX_BYTES = 69_699_274
ONNX_SHA256 = "586696c9557db8523c1bf47d21e6dcb6bfd7a6076eab39e550dbaa21cf80840c"
ORT_PIN = "onnxruntime"  # CPU wheel; the graph is 70 MB and runs fast enough on the Kaggle CPU cores (see JOB.md)

MODEL_W, MODEL_H = 512, 256
IDX_N = 33
T_IDXS = [10.0 * (i / 32.0) ** 2 for i in range(IDX_N)]
DESIRE_LEN = 8
DESIRE_TURN_LEFT, DESIRE_TURN_RIGHT = 1, 2  # cereal log.Desire: none 0, turnLeft 1, turnRight 2, laneChangeLeft 3, ...
PLAN_OFF, PLAN_N, PLAN_W = 917, 990, 15   # output_slices['plan'] = slice(917, 1907): 33 x 15 means then 33 x 15 stds
# plan columns (constants.py Plan): POSITION 0:3, VELOCITY 3:6, ACCELERATION 6:9, T_FROM_CURRENT_EULER 9:12
LANE_LINES = slice(0, 528)
LANE_PROB = slice(528, 536)
ROAD_EDGES = slice(536, 800)
NUM_POSES, DT = 8, 0.5
LAT_ACTION_T, LONG_ACTION_T = 0.275, 0.525  # modeld.py: (lateralDelay 0.2 + 0 smoothing) / (longitudinal delay 0.15 + 0.3) + 0.05 + 0.025


def run(cmd: list[str]) -> None:
    subprocess.check_call(cmd)


def ensure_deps() -> dict:
    """onnxruntime (CPU wheel) in the environment only. Never touches torch."""
    import importlib.util

    if importlib.util.find_spec("onnxruntime") is None:
        run([sys.executable, "-m", "pip", "install", "--quiet", ORT_PIN])
    import onnxruntime

    return {"onnxruntime": onnxruntime.__version__}


# ---------------------------------------------------------------- image -> the model's 6-channel YUV420 packing
def rgb_to_yuv420(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """RGB uint8 (H, W, 3) -> BT.601 limited-range Y (H, W), U and V (H/2, W/2), uint8, as a camera's NV12 stores them."""
    x = rgb.astype(np.float32)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    y = 16.0 + 65.481 / 255.0 * r + 128.553 / 255.0 * g + 24.966 / 255.0 * b
    u = 128.0 - 37.797 / 255.0 * r - 74.203 / 255.0 * g + 112.0 / 255.0 * b
    v = 128.0 + 112.0 / 255.0 * r - 93.786 / 255.0 * g - 18.214 / 255.0 * b
    h, w = y.shape
    u = u.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    v = v.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    q = lambda a: np.clip(np.rint(a), 0, 255).astype(np.uint8)  # noqa: E731
    return q(y), q(u), q(v)


def pack_yuv6(rgb: np.ndarray) -> np.ndarray:
    """RGB (256, 512, 3) -> uint8 (6, 128, 256): the packing of openpilot's frames_to_tensor."""
    if rgb.shape != (MODEL_H, MODEL_W, 3):
        raise ValueError(f"openpilot frame must be {MODEL_H}x{MODEL_W}x3, got {rgb.shape}")
    y, u, v = rgb_to_yuv420(rgb)
    return np.stack([y[0::2, 0::2], y[1::2, 0::2], y[0::2, 1::2], y[1::2, 1::2], u, v]).astype(np.uint8)


def pack_frame(road: np.ndarray, wide: np.ndarray) -> np.ndarray:
    return np.stack([pack_yuv6(road), pack_yuv6(wide)])  # (2, 6, 128, 256)


# ---------------------------------------------------------------- the ONNX model with its recurrent state
class _SliceUnpickler(pickle.Unpickler):
    def find_class(self, module, name):  # the metadata holds a dict of builtin slices and nothing else
        if module == "builtins" and name == "slice":
            return slice
        raise pickle.UnpicklingError(f"{module}.{name}")


class SuperCombo:
    """driving_supercombo.onnx run on onnxruntime, one 20 Hz step per call to step()."""

    def __init__(self, path: Path, threads: int = 0) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.slices = _SliceUnpickler(io.BytesIO(base64.b64decode(meta["output_slices"]))).load()
        self.checkpoint = meta.get("model_checkpoint", "")
        self.shapes = {i.name: list(i.shape) for i in self.sess.get_inputs()}
        self.reset()

    def reset(self) -> None:
        self.state = {n: np.zeros(self.shapes[n], np.uint8 if n == "state_img_q" else np.float32)
                      for n in ("state_img_q", "state_desire_q", "state_feat_q")}
        self.prev_desire = np.zeros(DESIRE_LEN, np.float32)
        self.steps = 0

    def step(self, img: np.ndarray, desire_pulse: np.ndarray, traffic_rhd: bool,
             action_t: tuple[float, float] = (LAT_ACTION_T, LONG_ACTION_T)) -> np.ndarray:
        """One model step. Returns the raw (2580,) output. The desire input is the rising edge of the pulse
        (modeld.py: np.where(pulse - prev > .99, pulse, 0)), index 0 (none) is always 0."""
        pulse = desire_pulse.astype(np.float32).copy()
        pulse[0] = 0.0
        desire = np.where(pulse - self.prev_desire > 0.99, pulse, 0.0).astype(np.float32)
        self.prev_desire = pulse
        conv = np.zeros((1, 2), np.float32)
        conv[0, int(traffic_rhd)] = 1.0
        out = self.sess.run(None, {"new_img": img, "desire": desire, "traffic_convention": conv,
                                   "action_t": np.array([action_t], np.float32), **self.state})
        raw = out[0][0]
        self.state = {"state_img_q": out[1], "state_desire_q": out[2], "state_feat_q": out[3]}
        self.steps += 1
        return raw

    def plan(self, raw: np.ndarray) -> np.ndarray:
        """(33, 15) plan means from a raw output (parse_mdn: the first half of the 990 plan values are the means)."""
        sl = self.slices["plan"]
        return raw[sl][: PLAN_N // 2].reshape(IDX_N, PLAN_W)

    def lanes(self, raw: np.ndarray) -> dict:
        s = self.slices
        return {"lane_lines": raw[s["lane_lines"]][: (s["lane_lines"].stop - s["lane_lines"].start) // 2].reshape(4, IDX_N, 2),
                "lane_lines_prob": 1.0 / (1.0 + np.exp(-raw[s["lane_lines_prob"]])),
                "road_edges": raw[s["road_edges"]][: (s["road_edges"].stop - s["road_edges"].start) // 2].reshape(2, IDX_N, 2)}


# ---------------------------------------------------------------- plan -> NAVSIM ego frame
def plan_to_navsim(plan: np.ndarray, cam_forward: float, horizon_poses: int = NUM_POSES, dt: float = DT) -> torch.Tensor:
    """plan (33, 15) in the model's device frame (x forward, y RIGHT, z down; yaw about z, so a right turn is a positive
    yaw) -> (1, horizon_poses, 3) NAVSIM ego poses of the REAR AXLE (x forward, y left, heading left-positive) at dt,
    2 dt ... The camera sits cam_forward metres ahead of the rear axle, so the rear axle trails it by that much along
    the body's heading. Times beyond the model's 10 s are never used (4 s plan)."""
    t = np.asarray(T_IDXS)
    out = []
    for k in range(1, horizon_poses + 1):
        tk = k * dt
        x = float(np.interp(tk, t, plan[:, 0]))
        y = float(np.interp(tk, t, plan[:, 1]))
        psi = float(np.interp(tk, t, np.unwrap(plan[:, 11])))  # yaw relative to now, right-positive
        xl, yl, hl = x, -y, -psi                               # -> left-positive frame
        # camera -> rear axle: the axle is cam_forward behind the camera along the heading; at t = 0 it is at (-f, 0)
        ax = xl - cam_forward * math.cos(hl) + cam_forward
        ay = yl - cam_forward * math.sin(hl)
        out.append([ax, ay, hl])
    return torch.tensor([out], dtype=torch.float32)


def command_pulse(command, mode: str) -> np.ndarray:
    pulse = np.zeros(DESIRE_LEN, np.float32)
    if mode == "command":
        if command[0] > 0.5:
            pulse[DESIRE_TURN_LEFT] = 1.0
        elif command[2] > 0.5:
            pulse[DESIRE_TURN_RIGHT] = 1.0
    return pulse


class OpenpilotAdapter(Adapter):
    sub_hz = 20

    def setup(self) -> None:
        self.deps = ensure_deps()
        self.path = self.cache / "weights" / SPEC.weights[0].subdir / ONNX_FILE
        if not (self.path.is_file() and self.path.stat().st_size == ONNX_BYTES):
            got = self.path.stat().st_size if self.path.is_file() else "missing"
            raise FileNotFoundError(f"openpilot weight {self.path}: size {got}, expected {ONNX_BYTES}. Run "
                                    "ROVER=openpilot bash gpu_jobs/mars-three/download_weights.sh first. No command invented.")
        self.sha = H.sha256_file(self.path)
        if self.sha != ONNX_SHA256:
            raise RuntimeError(f"{self.path} sha256 {self.sha} != {ONNX_SHA256}")
        self.desire_mode = os.environ.get("OPENPILOT_DESIRE", "none")
        if self.desire_mode not in ("none", "command"):
            raise SystemExit("OPENPILOT_DESIRE must be none or command")
        self.rhd = os.environ.get("OPENPILOT_RHD", "0") == "1"

    def load(self) -> None:
        self.net = SuperCombo(self.path, threads=int(os.environ.get("OPENPILOT_THREADS", "0")))
        self.device = "cpu"
        self.info = {"state": "loaded", "checkpoint": ONNX_FILE, "checkpoint_bytes": ONNX_BYTES,
                     "checkpoint_sha256": self.sha, "model_checkpoint": self.net.checkpoint, "repo_sha": SPEC.repo_sha,
                     "device": "onnxruntime-cpu", **self.deps, "desire_mode": self.desire_mode,
                     "traffic_convention": "RHD" if self.rhd else "LHD", "model_hz": 20,
                     "plan_source": "driving_supercombo.onnx plan output"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        """frames = every 20 Hz frame since the previous call, oldest first, the current one last (RoverSpec.sub_hz)."""
        imgs = np.stack([pack_frame(f["cam_f0"], f["cam_w0"]) for f in frames])  # (N, 2, 6, 128, 256) uint8
        pulse = command_pulse(ego["command"], getattr(self, "desire_mode", None) or os.environ.get("OPENPILOT_DESIRE", "none"))
        return {"imgs": torch.from_numpy(imgs), "desire_pulse": torch.from_numpy(pulse),
                "command": torch.tensor(ego["command"], dtype=torch.float32).reshape(1, 4)}  # logged; see OPENPILOT_DESIRE

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        imgs = inputs["imgs"].numpy()
        pulse = inputs["desire_pulse"].numpy()
        raw = None
        for i in range(imgs.shape[0]):
            raw = self.net.step(imgs[i], pulse, self.rhd)
        plan = self.net.plan(raw)
        lanes = self.net.lanes(raw)
        extra = {"model_steps": int(imgs.shape[0]), "model_steps_total": self.net.steps,
                 "lane_prob": [round(float(p), 3) for p in lanes["lane_lines_prob"][:4]],
                 "plan_x_4s": round(float(np.interp(4.0, T_IDXS, plan[:, 0])), 3),
                 "plan_y_right_4s": round(float(np.interp(4.0, T_IDXS, plan[:, 1])), 3)}
        return torch.from_numpy(np.ascontiguousarray(plan)).float()[None], extra  # raw = (1, 33, 15) plan means

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        traj = plan_to_navsim(raw[0].double().numpy(), SPEC.cams[0].forward)
        return plan_mod.Plan(trajectory=traj, dt=DT, frame="navsim_ego")

    def single(self) -> dict:
        """MODE=single: 10 steps on a gradient frame (a still scene), no desire."""
        self.open()
        grad = np.linspace(50, 200, MODEL_W)[None, :, None].repeat(MODEL_H, 0).repeat(3, 2).astype(np.uint8)
        frames = [{"cam_f0": grad, "cam_w0": grad} for _ in range(10)]
        ego = {"command": [0, 1, 0, 0]}
        raw, extra = self.forward(self.preprocess(frames, ego))
        poses = self.to_plan(raw).trajectory
        return {"state": "loaded", **self.info, "input": "gradient 512x256 road + wide, ten identical steps, no desire",
                "poses": int(poses.shape[1]), "first_pose": [round(float(x), 4) for x in poses[0, 0]],
                "last_pose": [round(float(x), 4) for x in poses[0, -1]], **extra,
                "command": legacy_single_command(poses)}
