"""DriveMA-2B (Zheng, Huang, Sun, Li, Zhao, arXiv:2605.31271), Driving VLA with Verifiable Meta-Actions
fine-tuned from Qwen3.5-2B.

Official code: Tsinghua-MARS-Lab/DriveMA (Apache-2.0) @de20e6c64878bc3413d26d69362c3be9b3a91533.
Official weights: Hugging Face zwc2003/DriveMA-2B (Apache-2.0, 4.43 GB safetensors).

Official two-turn planning interface (zwc2003/DriveMA_Datasets: total_434_RFS_RL.jsonl &
20pc_train_samples_mutil_turn_random_mask.jsonl) -> this adapter:
  images   3 front cameras: front_left_view (cam_l0), front_view (cam_f0), front_right_view (cam_r0).
  ego      high-level intent (GO_LEFT / GO_STRAIGHT / GO_RIGHT), current acceleration [ax, ay],
           current velocity [vx, vy], and 4-second past trajectory / acceleration / velocity (16 steps at 4 Hz,
           interpolated from Range's ego history). Coordinate frame: +x forward, +y left.
  turn 1   predicts verifiable meta-action: "longitudinal action: xx; lateral action: xx".
  turn 2   conditioned on turn 1, predicts 5-second future trajectory (5 steps at 1 Hz):
           "[x_1, y_1], [x_2, y_2], [x_3, y_3], [x_4, y_4], [x_5, y_5]".

Deviations from upstream (none changes a weight):
  1. Loaded in FP16 with PyTorch SDPA (no BF16, no FlashAttention) so it runs natively on a 16 GB T4 (~4.8 GB VRAM).
  2. Greedy decoding (do_sample=False, enable_thinking=False).
  3. Isolated deps in cache/pydeps/drivema_2b (transformers==5.3.0 matching config.json, without touching
     torch or numpy).
"""

from __future__ import annotations

import gc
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

SPEC = registry.get("drivema_2b")
NUM_PAST_4HZ = 16
NUM_FUTURE = 5
MAX_NEW_TOKENS_T1 = int(os.environ.get("DRIVEMA_T1_TOKENS", "48"))
MAX_NEW_TOKENS_T2 = int(os.environ.get("DRIVEMA_T2_TOKENS", "128"))

DRIVEMA_DEPS = (
    "transformers==5.3.0",
    "tokenizers==0.22.1",
    "huggingface-hub==1.5.0",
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
DEPS_MARKER = ".deps_v1_tf530"


def ensure_deps(deps_dir: Path) -> Path:
    marker = deps_dir / DEPS_MARKER
    if not marker.is_file():
        deps_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, "-m", "pip", "install", "--no-deps", "--quiet",
            "--target", str(deps_dir), *DRIVEMA_DEPS,
        ]
        subprocess.run(cmd, check=True)
        marker.write_text("ok\n")
    s = str(deps_dir)
    if s not in sys.path:
        sys.path.insert(0, s)
    return deps_dir


def command_to_intent(command: list[float] | tuple[float, ...]) -> str:
    if not command:
        return "GO_STRAIGHT"
    idx = int(np.argmax(np.asarray(command[:4], dtype=np.float64)))
    return {0: "GO_LEFT", 1: "GO_STRAIGHT", 2: "GO_RIGHT"}.get(idx, "GO_STRAIGHT")


def _fmt_pairs(pts: np.ndarray) -> str:
    return ", ".join(f"[{float(p[0]):.2f}, {float(p[1]):.2f}]" for p in pts)


def _resample_4hz(ego: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 16 steps at 4 Hz (t=-3.75s .. t=0.0s) for past trajectory, velocity, acceleration."""
    cur_v = np.asarray(ego.get("velocity", (0.0, 0.0))[:2], dtype=np.float64)
    cur_a = np.asarray(ego.get("acceleration", (0.0, 0.0))[:2], dtype=np.float64)

    raw_hist = list(ego.get("history") or [])
    if len(raw_hist) >= 2:
        # Range history is at 0.5 s intervals ending at t=0.0
        n = len(raw_hist)
        src_t = np.linspace(-0.5 * (n - 1), 0.0, n)
        src_xy = np.asarray([[float(p[0]), float(p[1])] for p in raw_hist], dtype=np.float64)
    else:
        src_t = np.array([-3.75, 0.0], dtype=np.float64)
        src_xy = np.array([[-3.75 * cur_v[0], -3.75 * cur_v[1]], [0.0, 0.0]], dtype=np.float64)

    tgt_t = np.linspace(-3.75, 0.0, NUM_PAST_4HZ)
    past_xy = np.zeros((NUM_PAST_4HZ, 2), dtype=np.float64)
    for d in range(2):
        # Extrapolate smoothly before earliest history using earliest velocity / constant-vel slope
        slope = (src_xy[1, d] - src_xy[0, d]) / max(src_t[1] - src_t[0], 1e-3)
        interp = np.interp(tgt_t, src_t, src_xy[:, d])
        early = tgt_t < src_t[0]
        interp[early] = src_xy[0, d] + slope * (tgt_t[early] - src_t[0])
        past_xy[:, d] = interp
    past_xy[-1] = 0.0

    can_frames = list(ego.get("can_bus_frames") or [])
    if len(can_frames) >= 2:
        m = len(can_frames)
        ct = np.linspace(-0.5 * (m - 1), 0.0, m)
        sv = np.asarray([[float(c["vel"][0]), float(c["vel"][1])] for c in can_frames], dtype=np.float64)
        sa = np.asarray([[float(c["acc"][0]), float(c["acc"][1])] for c in can_frames], dtype=np.float64)
        past_v = np.column_stack([np.interp(tgt_t, ct, sv[:, 0]), np.interp(tgt_t, ct, sv[:, 1])])
        past_a = np.column_stack([np.interp(tgt_t, ct, sa[:, 0]), np.interp(tgt_t, ct, sa[:, 1])])
    else:
        past_v = np.tile(cur_v, (NUM_PAST_4HZ, 1))
        past_a = np.tile(cur_a, (NUM_PAST_4HZ, 1))

    return past_xy, past_v, past_a


def build_turn1_prompt(ego: dict) -> str:
    intent = command_to_intent(ego.get("command", [0.0, 1.0, 0.0, 0.0]))
    cur_v = ego.get("velocity", (0.0, 0.0))
    cur_a = ego.get("acceleration", (0.0, 0.0))
    past_xy, past_v, past_a = _resample_4hz(ego)
    return (
        "You are an expert driver.\n"
        "Input:\n"
        "- 1 frame of multi-view images collected from the ego-vehicle at the present timestep: "
        "front_left_view: <image>; front_view:<image>; front_right_view:<image>\n"
        f"- Current high-level intent:{intent}\n"
        f"- Current acceleration is [{float(cur_a[0]):.2f}, {float(cur_a[1]):.2f}]\n"
        f"- Current velocity is [{float(cur_v[0]):.2f}, {float(cur_v[1]):.2f}]\n"
        f"- 4-second past trajectory (16 steps at 4 Hz):{_fmt_pairs(past_xy)}\n"
        f"- 4-second past acceleration (16 steps at 4 Hz):{_fmt_pairs(past_a)}\n"
        f"- 4-second past velocity (16 steps at 4 Hz):{_fmt_pairs(past_v)}\n"
        "Coordinate System Definition: X-axis: positive forward, negative backward; "
        "Y-axis: positive left, negative right.\n"
        "Task: Inspect the input and make the decision.\n"
        "Output format:\n"
        "longitudinal action: xx, lateral action: xx"
    )


TURN2_PROMPT = (
    "Task: Given the above information, predict the optimal 5-second future trajectory "
    "(5 steps at 1 Hz) of the ego vehicle.\n"
    "Output format:\n"
    "[x_1, y_1], [x_2, y_2], [x_3, y_3], [x_4, y_4], [x_5, y_5]"
)


def parse_waypoints(text: str, n_steps: int = NUM_FUTURE) -> tuple[np.ndarray, bool]:
    """Parse 5 [x, y] waypoints from DriveMA-2B turn-2 output (matches trajectory_reward.py)."""
    matches = re.findall(r"\[\s*([+-]?\d+\.?\d*)\s*,\s*([+-]?\d+\.?\d*)\s*\]", text)
    pts: list[list[float]] = []
    for xs, ys in matches:
        try:
            x, y = float(xs), float(ys)
        except ValueError:
            continue
        if math.isfinite(x) and math.isfinite(y):
            pts.append([x, y])
    if not pts:
        return np.zeros((n_steps, 2), dtype=np.float64), False
    if len(pts) < n_steps:
        pts = pts + [list(pts[-1]) for _ in range(n_steps - len(pts))]
    return np.asarray(pts[:n_steps], dtype=np.float64), True


def build_inputs(frames: list[dict], ego: dict) -> dict:
    if not frames:
        raise ValueError("drivema_2b: expected at least one frame")
    last = frames[-1]
    images: list[Image.Image] = []
    for key in ("cam_l0", "cam_f0", "cam_r0"):
        if key not in last:
            raise ValueError(f"drivema_2b: missing {key} in frames[-1]")
        img = np.asarray(last[key])
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"drivema_2b: expected (H, W, 3) RGB for {key}, got {img.shape}")
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        images.append(Image.fromarray(img, mode="RGB"))
    return {
        "images": images,
        "turn1_prompt": build_turn1_prompt(ego),
        "turn2_prompt": TURN2_PROMPT,
        "command": [float(c) for c in ego.get("command", [0.0, 1.0, 0.0, 0.0])],
    }


def load_models(ckpt_root: Path, deps_dir: Path, device: str = "cpu") -> tuple[dict, dict]:
    ensure_deps(deps_dir)
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    processor = AutoProcessor.from_pretrained(str(ckpt_root))
    model = AutoModelForMultimodalLM.from_pretrained(
        str(ckpt_root),
        dtype=dtype,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    gc.collect()
    n_params = sum(p.numel() for p in model.parameters())
    info = {
        "model": "DriveMA-2B (Qwen3.5-2B, 2-turn verifiable meta-actions)",
        "checkpoint": str(ckpt_root),
        "dtype": str(dtype),
        "device": device,
        "params": n_params,
    }
    return {"model": model, "processor": processor, "device": device, "dtype": dtype}, info


def _build_turn1_content(prompt: str, images: list[Image.Image]) -> list[dict]:
    parts = prompt.split("<image>")
    content: list[dict] = []
    for i, part in enumerate(parts):
        if part:
            content.append({"type": "text", "text": part})
        if i < len(images):
            content.append({"type": "image", "image": images[i]})
    return content


def run_forward(bundle: dict, inputs: dict) -> tuple[torch.Tensor, dict]:
    model = bundle["model"]
    processor = bundle["processor"]
    device = bundle["device"]
    images = inputs["images"]

    # Turn 1: predict verifiable meta-action
    messages_t1 = [{"role": "user", "content": _build_turn1_content(inputs["turn1_prompt"], images)}]
    text_t1 = processor.apply_chat_template(
        messages_t1, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    proc_t1 = processor(text=[text_t1], images=images, return_tensors="pt", padding=True)
    proc_t1 = {k: v.to(device) if torch.is_tensor(v) else v for k, v in proc_t1.items()}
    in_len_1 = int(proc_t1["input_ids"].shape[1])

    with torch.no_grad():
        gen_1 = model.generate(
            **proc_t1, do_sample=False, max_new_tokens=MAX_NEW_TOKENS_T1, use_cache=True
        )
    meta_action = processor.batch_decode(gen_1[:, in_len_1:], skip_special_tokens=True)[0].strip()

    # Turn 2: predict 5-second trajectory conditioned on meta-action
    messages_t2 = [
        {"role": "user", "content": _build_turn1_content(inputs["turn1_prompt"], images)},
        {"role": "assistant", "content": [{"type": "text", "text": meta_action}]},
        {"role": "user", "content": [{"type": "text", "text": inputs["turn2_prompt"]}]},
    ]
    text_t2 = processor.apply_chat_template(
        messages_t2, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    proc_t2 = processor(text=[text_t2], images=images, return_tensors="pt", padding=True)
    proc_t2 = {k: v.to(device) if torch.is_tensor(v) else v for k, v in proc_t2.items()}
    in_len_2 = int(proc_t2["input_ids"].shape[1])

    with torch.no_grad():
        gen_2 = model.generate(
            **proc_t2, do_sample=False, max_new_tokens=MAX_NEW_TOKENS_T2, use_cache=True
        )
    traj_text = processor.batch_decode(gen_2[:, in_len_2:], skip_special_tokens=True)[0].strip()
    xy, ok = parse_waypoints(traj_text, NUM_FUTURE)
    extra = {
        "parsed_ok": ok,
        "meta_action": meta_action[:200],
        "raw_traj_text": traj_text[:300],
    }
    return torch.tensor(xy, dtype=torch.float32), extra


class DriveMa2bAdapter(Adapter):
    rover = "drivema_2b"

    def setup(self) -> None:
        """Deps and weight files (download_weights.sh fetches the same files; idempotent)."""
        ensure_deps(Path(os.environ.get("DRIVEMA_2B_DEPS", str(self.cache / "pydeps" / self.rover))))
        if not os.environ.get("DRIVEMA_2B_CKPT"):
            provenance.ensure_weights(self.cache / "weights", SPEC.weights)

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt_root = Path(os.environ.get("DRIVEMA_2B_CKPT", str(self.cache / "weights" / "drivema_2b")))
        deps_dir = Path(os.environ.get("DRIVEMA_2B_DEPS", str(self.cache / "pydeps" / self.rover)))
        self.model, self.info = load_models(ckpt_root, deps_dir, device=self.device)

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        return build_inputs(frames, ego)

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return run_forward(self.model, inputs)

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        xy = np.asarray(raw.detach().cpu(), dtype=np.float64).reshape(NUM_FUTURE, 2).tolist()
        poses = plan_mod.derive_heading(xy)
        traj = torch.tensor([poses], dtype=torch.float32)
        return plan_mod.Plan(trajectory=traj, dt=self.spec.plan.dt, frame="navsim_ego", heading_source="derived_tangent")

    def single(self) -> dict:
        img = np.zeros((384, 672, 3), dtype=np.uint8)
        img[:175] = [180, 200, 220]
        img[175:] = [90, 85, 80]
        img[175:, 260:412] = [60, 60, 65]
        ego = {
            "command": [0.0, 1.0, 0.0, 0.0],
            "velocity": [8.0, 0.0],
            "acceleration": [0.0, 0.0],
            "history": [[-12.0, 0.0, 0.0], [-8.0, 0.0, 0.0], [-4.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            "can_bus_frames": [{"vel": [8.0, 0.0], "acc": [0.0, 0.0]}] * 4,
        }
        self.open()
        p, extra, _rec = self.step([{"cam_l0": img, "cam_f0": img, "cam_r0": img}], ego)
        return {
            "state": "loaded",
            **self.info,
            "input": "synthetic 3x 672x384 front cameras, 4 s history at 8 m/s straight",
            "trajectory": p.trajectory[0].tolist(),
            "extra": extra,
            "command": legacy_single_command(p.trajectory),
        }


if __name__ == "__main__":
    run(DriveMa2bAdapter)
