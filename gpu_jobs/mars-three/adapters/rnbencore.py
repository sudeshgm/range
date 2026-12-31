"""R&B-EnCoRe iteration 1 (rnb-encore/RnB-EnCoRe-SelfDriving @3dd54548), command-free.

Checkpoint HF stanfordasl/nuscenes-rnbencore-reasoning-waypoints (Qwen3-VL-4B fine-tune, bf16 on disk, run FP16).

Released evaluation (Qwen3-VL/qwen-vl-finetune/scripts/inference_evaluate_nuscenes.sh, inference_qwen.py):
  input   one front-camera image (<image>) + the Agent-Driver planner system message + ego states text
          (Agent-Driver/agentdriver/execution/gen_drive_vla_data.py: user = "<image>" + system + ego split before
          "\nMission Goal:"). The mission goal is only part of the assistant answer, never of the input.
  ego     "*****Ego States:*****", velocity (vx, vy), heading angular velocity, acceleration (ax, ay), can bus,
          heading speed, steering, historical trajectory (last 2 s) 4 points. nuScenes ego frame: x right, y forward.
  decode  vLLM, temperature 0.1, max_tokens 6144.
  output  text with "Planned Trajectory:" followed by 6 (x, y) waypoints at 0.5 s, x right, y forward.

Fairness: front camera + ego status only. No mission goal, turn command, route, LiDAR or map. command_free: true.

Deviations: transformers generate instead of vLLM (same temperature 0.1 sampling, seeded). FP16.
Ego text mapping from the rover: nuScenes (vx, vy) = (-v_left, v_forward); heading angular velocity = -yaw_rate
(estimated from the last two history headings); acceleration likewise rotated; can bus (ax, ay) uses the same
acceleration; heading speed = forward speed; steering = curvature (yaw rate / speed) when moving, else 0.
Historical trajectory: the 4 rover history poses (x forward, y left) rotated to (x right, y forward) = (-y, x).
Output conversion to NAVSIM ego: (x_fwd, y_left) = (y, -x); heading from the path tangent.
"""

from __future__ import annotations

import ast
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import plan as plan_mod
from adapters.base import Adapter, legacy_single_command

REPO_SHA = "3dd54548e1451b28722d8bab19c5c5ebaa2ae8ef"
SYSTEM = """**Autonomous Driving Planner**
Role: You're an autonomous vehicle's brain. Given an image of the current scenario, plan a 3-second safe trajectory to avoid obstacles.

Context:
- Coordinates: X-axis is perpendicular, and Y-axis is parallel to the direction you're facing. You're at point (0,0). Units: meters.
- Goal: Plan a 3-second route using 6 waypoints (0.5s intervals).

Task:
- Based on inputs, plan a safe, feasible 3-second trajectory of 6 waypoints.

Output:
Planned Trajectory:\n[(x1,y1), (x2,y2), ... , (x6,y6)]
"""


def ensure_repo(dest: Path) -> Path:
    return Path(dest)


def ensure_weights(folder: Path) -> Path:
    folder = Path(folder)
    for d in (folder, folder / "rnbencore"):
        if (d / "model.safetensors.index.json").is_file() and (d / "config.json").is_file():
            return d
    raise FileNotFoundError(f"R&B-EnCoRe weights missing under {folder}. "
                            "Run ROVER=rnbencore bash gpu_jobs/mars-three/download_weights.sh first.")


def ensure_deps(deps_dir: Path) -> dict:
    deps_dir = Path(deps_dir)
    deps_dir.mkdir(parents=True, exist_ok=True)
    return {}


def _use_paths(deps_dir) -> None:
    for p in (str(deps_dir), "/var/tmp/rcb43b8/pydeps/qd"):
        if p in sys.path:
            sys.path.remove(p)
    # transformers 5.14.1 (Qwen3-VL) from the shared isolated dir, then this rover's small deps
    sys.path.insert(0, "/var/tmp/rcb43b8/pydeps/qd")
    sys.path.insert(0, "/var/tmp/rcb43b10/pydeps/tok")
    sys.path.insert(0, str(deps_dir))


def load_model(weights: Path, device: str):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    model = Qwen3VLForConditionalGeneration.from_pretrained(str(weights), dtype=torch.float16,
                                                            attn_implementation="sdpa")
    model.to(device).eval()
    proc = AutoProcessor.from_pretrained(str(weights))
    return (model, proc), {"params": int(sum(p.numel() for p in model.parameters()))}


def ego_text(ego: dict) -> str:
    vel = [float(v) for v in ego.get("velocity", (0.0, 0.0))]
    acc = [float(v) for v in ego.get("acceleration", (0.0, 0.0))]
    hist = [[float(v) for v in p[:3]] for p in (ego.get("history") or [[0.0, 0.0, 0.0]] * 4)]
    hist = [hist[0]] * (4 - len(hist)) + hist if len(hist) < 4 else hist[-4:]
    yaw_rate = math.remainder(hist[-1][2] - hist[-2][2], 2 * math.pi) / 0.5 if len(hist) >= 2 else 0.0
    vx, vy = -vel[1], vel[0]
    ax, ay = -acc[1], acc[0]
    v_yaw = -yaw_rate
    speed = vel[0]
    steer = (-yaw_rate / speed) if abs(speed) > 0.5 else 0.0
    s = "*****Ego States:*****\n"
    s += "Current State:\n"
    s += f" - Velocity (vx,vy): ({vx:.2f},{vy:.2f})\n"
    s += f" - Heading Angular Velocity (v_yaw): ({v_yaw:.2f})\n"
    s += f" - Acceleration (ax,ay): ({ax:.2f},{ay:.2f})\n"
    s += f" - Can Bus: ({ax:.2f},{ay:.2f})\n"
    s += f" - Heading Speed: ({speed:.2f})\n"
    s += f" - Steering: ({steer:.2f})\n"
    pts = ", ".join(f"({-p[1]:.2f},{p[0]:.2f})" for p in hist)
    s += f"Historical Trajectory (last 2 seconds): [{pts}]\n"
    return s


def parse_traj(text: str):
    parts = (text or "").split("Planned Trajectory:")
    if len(parts) < 2:
        return None
    body = parts[-1]
    m = re.search(r"\[[\s\S]*?\]", body)
    if m:
        try:
            arr = np.array(ast.literal_eval(m.group(0)), dtype=np.float32)
            if arr.ndim == 2 and arr.shape[1] == 2 and len(arr) >= 1:
                return arr
        except (ValueError, SyntaxError):
            pass
    nums = [float(v) for v in re.findall(r"-?\d+\.?\d*", body)]
    if len(nums) >= 2:
        return np.array(nums[: len(nums) // 2 * 2], dtype=np.float32).reshape(-1, 2)
    return None


class RnBEnCoReAdapter(Adapter):
    rover_key = "rnbencore"

    def setup(self) -> None:
        self.deps_dir = self.cache / "pydeps" / "rnbencore"
        self.deps = ensure_deps(self.deps_dir)
        _use_paths(self.deps_dir)
        self.weights = ensure_weights(self.cache / "weights" / "rnbencore")

    def load(self) -> None:
        _use_paths(self.deps_dir)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        (self.model, self.proc), info = load_model(self.weights, self.device)
        self.info = {**info, "device": f"{self.device} fp16", "command_free": True}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        from PIL import Image
        im = np.asarray(frames[-1]["cam_f0"])[..., :3].astype(np.uint8)
        return {"image": Image.fromarray(im), "ego_text": ego_text(ego)}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        text_in = "<image>\n" + SYSTEM + inputs["ego_text"]
        messages = [{"role": "user", "content": [{"type": "image", "image": inputs["image"]},
                                                 {"type": "text", "text": text_in.replace("<image>\n", "", 1)}]}]
        chat = self.proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        enc = self.proc(text=[chat], images=[inputs["image"]], return_tensors="pt").to(self.device)
        torch.manual_seed(0)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=1024, do_sample=True, temperature=0.1, top_p=1.0,
                                      top_k=0)
        text = self.proc.tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        arr = parse_traj(text)
        parsed = arr is not None
        if arr is None:
            arr = np.zeros((6, 2), np.float32)
        arr = arr[:6]
        if len(arr) < 6:
            arr = np.concatenate([arr, np.repeat(arr[-1:], 6 - len(arr), 0)])
        xy = np.stack([arr[:, 1], -arr[:, 0]], axis=1)
        head = plan_mod.derive_heading(xy.tolist())
        return torch.tensor(head, dtype=torch.float32)[None], {"text": text[:800], "parsed": parsed,
                                                                "command_free": True}

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=raw, dt=0.5, heading_source="derived_tangent")

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, 1600)[None, :, None].repeat(900, 0).repeat(3, 2).astype(np.uint8)
        ego = {"velocity": (0.0, 0.0), "acceleration": (0.0, 0.0), "history": [[0.0, 0.0, 0.0]] * 4}
        traj, extra = self.forward(self.preprocess([{"cam_f0": g}], ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 1600x900 front camera, zero speed, no mission goal (command-free)",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(v), 4) for v in traj[0, 0]],
                "last_pose": [round(float(v), 4) for v in traj[0, -1]],
                "plan_abs_sum": round(float(traj.abs().sum()), 4),
                "parsed": extra["parsed"], "text": extra["text"],
                "command": legacy_single_command(traj)}
