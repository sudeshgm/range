"""Curious-VLA (Chen et al., CVPR 2026 Findings, arXiv:2603.06049), official NAVSIM Qwen2.5-VL-3B planner.

Official code: Mashiroln/curious_vla (Apache-2.0) @692a6bb5934cc9b970e3cf2b5ecb2b30ac41b171.
Official weights: Hugging Face MashiroLn/Curious-VLA (Apache-2.0, ~8.15 GB FP32 safetensors, 2 shards).

Official test path (navsim_eval/navsim/agents/curious_vla/navsim_qwen_norm_agent_cot.py) -> this adapter:
  image    single front-view NAVSIM camera cam_f0 (1920x1080 rendered, resized by Qwen2.5-VL processor).
  ego      1.5-second past trajectory (3 steps at 2 Hz) + current t-0 (0.0, 0.0, 0.0), formatted as
           (x, y, heading) with format_number(), plus high-level driving command
           ('turn left', 'go straight', 'turn right', 'unknown').
  prompt   exact 4-task CoT prompt (Q1 critical objects, Q2 explanation, Q3 meta-behaviour, Q4 normalized
           4-second future trajectory JSON) with system message "You are an expert driver.".
  output   8 normalized [x, y, heading] poses at 2 Hz (4.0 s horizon), denormalized via
           stats/trajectory_stats_train.json (poses * std + mean) in the NAVSIM ego frame
           (+x forward, +y left, +heading CCW).

Deviations from upstream (none changes a weight):
  1. Loaded in FP16 with PyTorch SDPA (no BF16, no FlashAttention, no vLLM server) so it runs natively on a
     16 GB T4 (~6.5 GB VRAM).
  2. Greedy decoding (do_sample=False, max_new_tokens=512 default, CURIOUS_VLA_MAX_TOKENS to override).
  3. Isolated deps in cache/pydeps/curious_vla (transformers==4.57.1 matching config.json, without touching
     torch or numpy).
"""

from __future__ import annotations

import gc
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import plan as plan_mod
import pinned_fetch as provenance
import registry
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("curious_vla")
QWEN_SYSTEM_MESSAGE = "You are an expert driver."
NUM_HISTORY = 3  # 3 past steps (t-2, t-1, t-0 appended separately) matching NavsimCoTQwenAgent
NUM_FUTURE = 8
MAX_NEW_TOKENS = int(os.environ.get("CURIOUS_VLA_MAX_TOKENS", "512"))
IMAGE_MAX_PIXELS = int(os.environ.get("CURIOUS_VLA_MAX_PIXELS", "262144"))

# Exact stats/trajectory_stats_train.json from Mashiroln/curious_vla (navtrain 103,288 samples)
TRAJ_MEAN = np.array([
    [2.31000988527021, 0.013662558248390844, 0.011640506720386358],
    [4.606891981066388, 0.058003489302162814, 0.023355265772208485],
    [6.886518807491007, 0.13266977158454044, 0.03485367681035272],
    [9.14315288589981, 0.2360182307484342, 0.04579801649935848],
    [11.36963933818203, 0.36530378628307997, 0.05593551856649858],
    [13.558712476455257, 0.5171814004385925, 0.06514203534367734],
    [15.704015897751797, 0.6882382267309959, 0.0734515658824195],
    [17.800932056511083, 0.8750201330375723, 0.08096411683777281],
], dtype=np.float64)

TRAJ_STD = np.array([
    [1.5374898762751932, 0.07133818635027929, 0.058588732475928704],
    [3.025315414414952, 0.2894509843748429, 0.11593699886723137],
    [4.462777492979585, 0.6525738115432842, 0.17163369834446818],
    [5.85337468230413, 1.15190427278414, 0.22559214583737658],
    [7.207833350844001, 1.7763941286752147, 0.27758490133453184],
    [8.542386874300647, 2.513753350878372, 0.32713564203988915],
    [9.873612487638493, 3.3511656112196557, 0.37358010840102607],
    [11.215543072126291, 4.27579579389259, 0.41629580495346663],
], dtype=np.float64)

CURIOUS_VLA_DEPS = (
    "transformers==4.57.1",
    "tokenizers==0.22.1",
    "huggingface-hub==0.35.3",
    "safetensors==0.5.3",
    "accelerate==1.5.2",
    "packaging==24.2",
    "pyyaml==6.0.2",
    "requests==2.32.3",
    "urllib3==2.3.0",
    "charset-normalizer==3.4.1",
    "idna==3.10",
    "certifi==2025.1.31",
    "tqdm==4.67.1",
    "regex==2024.11.6",
    "hf-xet==1.1.10",
)
DEPS_MARKER = ".deps_v1_tf4571"


def ensure_deps(deps_dir: Path) -> Path:
    marker = deps_dir / DEPS_MARKER
    if not marker.is_file():
        deps_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, "-m", "pip", "install", "--no-deps", "--quiet",
            "--target", str(deps_dir), *CURIOUS_VLA_DEPS,
        ]
        subprocess.run(cmd, check=True)
        marker.write_text("ok\n")
    s = str(deps_dir)
    if s not in sys.path:
        sys.path.insert(0, s)
    return deps_dir


def format_number(n: float, decimal_places: int = 2) -> str:
    if abs(round(float(n), decimal_places)) <= 1e-2:
        return "0.0"
    return f"{float(n):+.{decimal_places}f}"


def denormalize(poses: np.ndarray) -> np.ndarray:
    return np.asarray(poses, dtype=np.float64) * TRAJ_STD + TRAJ_MEAN


def command_to_str(command: list[float] | tuple[float, ...]) -> str:
    nav_commands = ["turn left", "go straight", "turn right", "unknown"]
    if not command:
        return "unknown"
    idx = int(np.argmax(np.asarray(command[:4], dtype=np.float64)))
    return nav_commands[idx] if 0 <= idx < len(nav_commands) else "unknown"


def build_prompt(ego: dict) -> str:
    """Build the exact Curious-VLA 4-task CoT prompt from Range ego state."""
    raw_hist = list(ego.get("history") or [[0.0, 0.0, 0.0]])
    # Range history has up to 4 poses [t-1.5s, t-1.0s, t-0.5s, t-0.0s]; use the 3 past steps before t-0.
    past = raw_hist[:-1][-NUM_HISTORY:] if len(raw_hist) > 1 else [[0.0, 0.0, 0.0]] * NUM_HISTORY
    if len(past) < NUM_HISTORY:
        past = [list(past[0])] * (NUM_HISTORY - len(past)) + past
    status_lines: list[str] = []
    size = len(past)
    for i, p in enumerate(past):
        x, y = float(p[0]), float(p[1])
        h = float(p[2]) if len(p) >= 3 else 0.0
        status_lines.append(
            f"   - t-{size - i}: ({format_number(x)}, {format_number(y)}, {format_number(h)})"
        )
    status_lines.append(f"   - t-0: ({format_number(0.0)}, {format_number(0.0)}, {format_number(0.0)})")
    history_trajectory = ", ".join(status_lines)
    command_str = command_to_str(ego.get("command", [0.0, 1.0, 0.0, 0.0]))

    q1 = f"""Suppose you are driving. Let's complete the following tasks step by step.
Input:
- 1 frame of front-view image collected from the ego-vehicle at the present timestep
Picture 1: <image> the front view of the ego-vehicle
- Current high-level intent (string): {command_str}
- 1.5-second past trajectory(3 steps at 2 Hz): {history_trajectory}
Each trajectory point format: (x:float, y:float, heading:float)
Task 1: Critical Objects and Conditions Detection
Decide whether at least one critical instance of each class could influence the ego-vehicle's future path (no omissions). A vehicle can be a car, bus, truck, motorcyclist, scooter, etc. traffic_element includes traffic signs and traffic lights. road_hazard may include hazardous road conditions, road debris, obstacles, etc. A conflicting_vehicle is a vehicle that may potentially conflict with the ego's future path. Output "yes" or "no" for every class (no omissions).
   Object classes to audit:
     - nearby_vehicle
     - conflicting_pedestrian
     - cyclist
     - construction
     - traffic_element
     - weather_condition
     - road_hazard
     - emergency_vehicle
     - animal
     - special_vehicle
     - conflicting_vehicle
     - door_opening_vehicle
"""
    q2 = """Task 2: Natural Language Explanation
Compose a concise natural-language description of the optimal future 5-second trajectory for the ego vehicle that the expert driver (you) plans and explain why the expert driver plans to execute this trajectory.
   - Mention only the classes you marked "yes" in the previous task.
   - Describe how each of those critical objects or conditions influences the optimal trajectory.
   - Do not invent objects or conditions not present in the input.
"""
    q3 = """Task 3: Meta-Behaviour Selection
Assign exactly one category from each list. Choose the label that best summarises the overall behaviour of the optimal future trajectory:
   - speed ∈ { keep, accelerate, decelerate }
   - command ∈ { straight, yield, left_turn, right_turn, lane_follow, lane_change_left, lane_change_right, reverse }
   Choose the label that best summarises the overall behaviour of the optimal future trajectory.
   - If none fits, use 'other', but do this sparingly.
"""
    q4 = """Task 4: Future Trajectory Prediction
(answer output should be wrapped in ...)
Given the input, critical objects/conditions, natural language explanation, and meta-behaviour, predict the optimal 4-second normalized future trajectory (8 steps at 2 Hz) of the ego vehicle. Predict 8 normalized future trajectory points in [PT, ...] format. Each point is (x, y, heading).
Output format (strict JSON, no extra keys, no markdown codeblock chars(```), no commentary):
{
  "critical_objects": {
    "nearby_vehicle": "yes | no",
    "conflicting_pedestrian": "yes | no",
    "cyclist": "yes | no",
    "construction": "yes | no",
    "traffic_element": "yes | no",
    "weather_condition": "yes | no",
    "road_hazard": "yes | no",
    "emergency_vehicle": "yes | no",
    "animal": "yes | no",
    "special_vehicle": "yes | no",
    "conflicting_vehicle": "yes | no",
    "door_opening_vehicle": "yes | no"
  },
  "explanation": "100-word description that references only the classes marked 'yes'",
  "meta_behaviour": {
    "speed": "keep | accelerate | decelerate | other",
    "command": "straight | yield | left_turn | right_turn | lane_follow | lane_change_left | lane_change_right | reverse | other"
  },
  "future_trajectory": [PT, ...]
}
"""
    return f"{q1}\n{q2}\n{q3}\n{q4}"


def parse_trajectory(text: str, n_steps: int = NUM_FUTURE) -> tuple[np.ndarray, bool]:
    """Parse 8 normalized (x, y, heading) points from Curious-VLA output and denormalize.

    Returns (poses_8x3_float64, parsed_ok).
    """
    target = text
    if '"future_trajectory"' in text:
        after = text.split('"future_trajectory"')[-1]
        m = re.search(r"\[(.*?)\]", after, re.DOTALL)
        if m:
            target = m.group(1)

    coord_re = r"[\[\(]\s*([+-]?\d+\.?\d*)\s*,\s*([+-]?\d+\.?\d*)\s*,\s*([+-]?\d+\.?\d*)\s*[\]\)]"
    matches = re.findall(coord_re, target)
    if len(matches) < n_steps and target is not text:
        matches = re.findall(coord_re, text)

    pts: list[list[float]] = []
    for xs, ys, hs in matches:
        try:
            x, y, h = float(xs), float(ys), float(hs)
        except ValueError:
            continue
        if math.isfinite(x) and math.isfinite(y) and math.isfinite(h):
            pts.append([x, y, h])

    if not pts:
        return np.zeros((n_steps, 3), dtype=np.float64), False
    if len(pts) < n_steps:
        pts = pts + [list(pts[-1]) for _ in range(n_steps - len(pts))]
    norm = np.asarray(pts[:n_steps], dtype=np.float64)
    return denormalize(norm), True


def build_inputs(frames: list[dict], ego: dict) -> dict:
    if not frames or "cam_f0" not in frames[-1]:
        raise ValueError("curious_vla: expected cam_f0 in frames[-1]")
    img = np.asarray(frames[-1]["cam_f0"])
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"curious_vla: expected (H, W, 3) RGB image, got {img.shape}")
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return {
        "image": Image.fromarray(img, mode="RGB"),
        "prompt": build_prompt(ego),
        "command": [float(c) for c in ego.get("command", [0.0, 1.0, 0.0, 0.0])],
    }


def load_models(ckpt_root: Path, deps_dir: Path, device: str = "cpu") -> tuple[dict, dict]:
    ensure_deps(deps_dir)
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    processor = AutoProcessor.from_pretrained(
        str(ckpt_root), max_pixels=IMAGE_MAX_PIXELS, trust_remote_code=False
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(ckpt_root),
        torch_dtype=dtype,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    gc.collect()
    n_params = sum(p.numel() for p in model.parameters())
    info = {
        "model": "Curious-VLA (Qwen2.5-VL-3B)",
        "checkpoint": str(ckpt_root),
        "dtype": str(dtype),
        "device": device,
        "params": n_params,
        "max_pixels": IMAGE_MAX_PIXELS,
        "max_new_tokens": MAX_NEW_TOKENS,
    }
    return {"model": model, "processor": processor, "device": device, "dtype": dtype}, info


def run_forward(bundle: dict, inputs: dict) -> tuple[torch.Tensor, dict]:
    model = bundle["model"]
    processor = bundle["processor"]
    device = bundle["device"]

    user_text = inputs["prompt"]
    # Replace <image> placeholder with structured image content for Qwen2.5-VL chat template
    parts = user_text.split("<image>", 1)
    content: list[dict] = []
    if parts[0]:
        content.append({"type": "text", "text": parts[0]})
    content.append({"type": "image", "image": inputs["image"]})
    if len(parts) > 1 and parts[1]:
        content.append({"type": "text", "text": parts[1]})

    messages = [
        {"role": "system", "content": QWEN_SYSTEM_MESSAGE},
        {"role": "user", "content": content},
    ]
    text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    proc_inputs = processor(
        text=[text_prompt],
        images=[inputs["image"]],
        return_tensors="pt",
        padding=True,
    )
    proc_inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in proc_inputs.items()}
    in_len = int(proc_inputs["input_ids"].shape[1])

    with torch.no_grad():
        gen_ids = model.generate(
            **proc_inputs,
            do_sample=False,
            max_new_tokens=MAX_NEW_TOKENS,
            use_cache=True,
        )
    out_ids = gen_ids[:, in_len:]
    decoded = processor.batch_decode(out_ids, skip_special_tokens=True)[0]
    poses, ok = parse_trajectory(decoded, NUM_FUTURE)
    extra = {
        "parsed_ok": ok,
        "generated_tokens": int(out_ids.shape[1]),
        "raw_text": decoded[:400],
    }
    return torch.tensor(poses, dtype=torch.float32), extra


class CuriousVlaAdapter(Adapter):
    rover = "curious_vla"

    def setup(self) -> None:
        """Deps and weight files (download_weights.sh fetches the same files; idempotent)."""
        ensure_deps(Path(os.environ.get("CURIOUS_VLA_DEPS", str(self.cache / "pydeps" / self.rover))))
        if not os.environ.get("CURIOUS_VLA_CKPT"):
            provenance.ensure_weights(self.cache / "weights", SPEC.weights)

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt_root = Path(os.environ.get("CURIOUS_VLA_CKPT", str(self.cache / "weights" / "curious_vla")))
        deps_dir = Path(os.environ.get("CURIOUS_VLA_DEPS", str(self.cache / "pydeps" / self.rover)))
        self.model, self.info = load_models(ckpt_root, deps_dir, device=self.device)

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        return build_inputs(frames, ego)

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return run_forward(self.model, inputs)

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        poses = torch.as_tensor(raw, dtype=torch.float32).reshape(1, NUM_FUTURE, 3)
        return plan_mod.Plan(trajectory=poses, dt=self.spec.plan.dt, frame="navsim_ego", heading_source="model")

    def single(self) -> dict:
        img = np.zeros((576, 1024, 3), dtype=np.uint8)
        img[:260] = [180, 200, 220]
        img[260:] = [90, 85, 80]
        img[260:, 400:624] = [60, 60, 65]
        ego = {
            "command": [0.0, 1.0, 0.0, 0.0],
            "velocity": [8.0, 0.0],
            "acceleration": [0.0, 0.0],
            "history": [[-12.0, 0.0, 0.0], [-8.0, 0.0, 0.0], [-4.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        }
        self.open()
        p, extra, _rec = self.step([{"cam_f0": img}], ego)
        return {
            "state": "loaded",
            **self.info,
            "input": "synthetic 1024x576 CAM_F0, 1.5 s ego history at 8 m/s straight",
            "trajectory": p.trajectory[0].tolist(),
            "extra": extra,
            "command": legacy_single_command(p.trajectory),
        }


if __name__ == "__main__":
    run(CuriousVlaAdapter)
