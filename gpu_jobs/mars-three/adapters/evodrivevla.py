"""EvoDriveVLA student (hey-cjj/EvoDriveVLA @23d3018f, arXiv 2603.09465), nuScenes planning.

Checkpoint HF Paipai-zxa/EvoDriveVLA student_model (3 shards, BF16). Class
model.language_models.modeling_qwen2_5_vl_kd.Qwen2_5_VLForConditionalGeneration_KD. The checkpoint also stores the
training-only encoder_teacher and anchor_former tensors (405 unexpected keys); every student tensor is present
(missing 0). Those teacher tensors are not used at inference.

Student input (data/gen_data.py else branch, data/prompt_message.py), no future frames:
  images   current CAM_FRONT, CAM_FRONT_LEFT, CAM_FRONT_RIGHT, CAM_BACK, CAM_BACK_LEFT, CAM_BACK_RIGHT
  text     historical trajectory (last 2 s, 5 points including current), historical ego (velocity, acc x, acc y, steer)
           at -2.0..0.0 s, "Mission Goal: LEFT|RIGHT|FORWARD", traffic rules, then the waypoint request.
  decode   greedy, max_new_tokens from eval (1024).
  output   6 waypoints at 0.5 s for 3 s. Model frame: X perpendicular, Y parallel to the facing direction
           (system prompt). Treated as x right, y forward, so NAVSIM x = y_model, y = -x_model. Heading from tangent.

Fairness: cameras + own velocity / acceleration / past poses + turn command. gt_ego_fut_cmd is the nuScenes
high-level command (RIGHT / LEFT / FORWARD); the rover turn command is mapped onto it, the logged future is not read.
No LiDAR, goal, route or target point. Teacher future frames are not used.

Deviations (none changes a weight):
  - FP16 instead of BF16.
  - The rover does not record steering-wheel angle; the steer field is written as 0.00.
  - Ego history has 4 poses including the current one, so the -2.0 s pose repeats the oldest available past pose.
  - Historical ego at past times uses the current velocity / acceleration (past velocity is not recorded separately
    unless CAN-bus frames are present; when they are, those frames are used).
  - sdpa attention, not flash_attention_2.
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import pinned_fetch
import plan as plan_mod
from adapters.base import Adapter, legacy_single_command

REPO = "https://github.com/hey-cjj/EvoDriveVLA.git"
REPO_SHA = "23d3018f42f424302f4726b53e985757750b4b2a"
FILES = ("added_tokens.json", "config.json", "generation_config.json", "merges.txt", "preprocessor_config.json",
         "pytorch_model-00001-of-00003.bin", "pytorch_model-00002-of-00003.bin", "pytorch_model-00003-of-00003.bin",
         "pytorch_model.bin.index.json", "special_tokens_map.json", "tokenizer_config.json", "vocab.json")
CAMS = (("CAM_FRONT", "cam_f0"), ("CAM_FRONT_LEFT", "cam_l0"), ("CAM_FRONT_RIGHT", "cam_r0"),
        ("CAM_BACK", "cam_b0"), ("CAM_BACK_LEFT", "cam_l2"), ("CAM_BACK_RIGHT", "cam_r2"))
SYSTEM = ("You're an autonomous vehicle's brain. Coordinates: X-axis is perpendicular, and Y-axis is parallel to the "
          "direction you're facing. You're at point (0,0). Units: meters. Based on the provided particulars, please "
          "output the plan waypoints (0.5s intervals) for the next 3 seconds.")
IMAGE_PREFIX = ("Here are current six images from the car: 'CAM_FRONT': <image>\n,'CAM_FRONT_LEFT': <image>\n, "
                "'CAM_FRONT_RIGHT': <image>\n,'CAM_BACK': <image>\n,'CAM_BACK_LEFT': <image>\n, "
                "'CAM_BACK_RIGHT': <image>\n")
TAIL = "Based on the provided particulars, please output the plan waypoints (0.5s intervals) for the next 3 seconds.\n"
MIN_PIXELS = 100352
MAX_PIXELS = 200704
DEPS = ("transformers==4.49.0", "tokenizers==0.21.4", "huggingface_hub==0.30.2", "qwen-vl-utils==0.0.14",
        "safetensors", "regex", "pillow", "accelerate")


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_weights(folder: Path) -> Path:
    d = Path(folder) / "student_model"
    missing = [f for f in FILES if not (d / f).is_file()]
    if missing:
        raise FileNotFoundError(f"EvoDriveVLA student weights missing under {d}: {missing}. "
                                "Run ROVER=evodrivevla bash gpu_jobs/mars-three/download_weights.sh first.")
    return d


def _install(deps_dir: Path, pkgs) -> None:
    if importlib.util.find_spec("pip") is not None:
        cmd = [sys.executable, "-m", "pip", "install"]
    elif shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--python", sys.executable]
    else:
        raise RuntimeError("neither pip nor uv available")
    subprocess.run([*cmd, "--quiet", "--no-deps", "--target", str(deps_dir), *pkgs], check=True)


def ensure_deps(deps_dir: Path) -> dict:
    deps_dir = Path(deps_dir)
    marker = deps_dir / ".ok"
    if not marker.is_file():
        deps_dir.mkdir(parents=True, exist_ok=True)
        _install(deps_dir, list(DEPS))
        marker.write_text("ok\n")
    return {}


def _use_paths(deps_dir, repo) -> None:
    for p in (str(repo), str(deps_dir)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)


def load_model(repo: Path, weights: Path):
    from model.language_models.modeling_qwen2_5_vl_kd import Qwen2_5_VLForConditionalGeneration_KD
    from transformers import AutoProcessor

    # get_input_embeds returns image_embeds, which is only assigned when pixel_values is given. Generation steps after
    # the first pass pixel_values=None, so the official code raises UnboundLocalError there. Initialise both to None;
    # they are only read by the training losses.
    import inspect
    import textwrap
    src = textwrap.dedent(inspect.getsource(Qwen2_5_VLForConditionalGeneration_KD.get_input_embeds))
    needle = "    if pixel_values is not None:" + chr(10)
    assert needle in src
    src = src.replace(needle, "    image_embeds = None" + chr(10) + "    image_mask = None" + chr(10) + needle, 1)
    ns = {}
    exec(compile(src, "get_input_embeds_init", "exec"), Qwen2_5_VLForConditionalGeneration_KD.get_input_embeds.__globals__, ns)
    Qwen2_5_VLForConditionalGeneration_KD.get_input_embeds = ns["get_input_embeds"]
    model, info = Qwen2_5_VLForConditionalGeneration_KD.from_pretrained(
        str(weights), torch_dtype=torch.float16, attn_implementation="sdpa", output_loading_info=True)
    if info.get("missing_keys"):
        raise RuntimeError(f"EvoDriveVLA student missing keys: {info['missing_keys'][:6]}")
    unexpected = [k for k in info.get("unexpected_keys", [])
                  if not (k.startswith(("encoder_teacher.", "anchor_former.", "teacher.")))]
    if unexpected:
        raise RuntimeError(f"EvoDriveVLA unexpected keys: {unexpected[:6]}")
    model.eval()
    proc = AutoProcessor.from_pretrained(str(weights), min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    return model, proc, {"params": int(sum(p.numel() for p in model.parameters())),
                         "missing_keys": 0,
                         "teacher_keys_unused": len(info.get("unexpected_keys", []))}


def mission(cmd) -> str:
    c = [float(x) for x in (cmd or [0.0, 1.0, 0.0, 0.0])][:3]
    i = max(range(3), key=lambda k: c[k])
    return ("LEFT", "FORWARD", "RIGHT")[i]


def parse_points(text: str) -> list[list[float]]:
    data = re.findall(r"\((\-?\d+\.\d+),(\-?\d+\.\d+)\)", text)
    if data:
        return [[float(y), -float(x)] for x, y in data]  # model x right, y forward -> NAVSIM x forward, y left
    data = re.findall(r"[\(\[]\s*(-?\d+\.\d+)\s*,\s*(-?\d+\.\d+)\s*[\)\]]", text)
    return [[float(x), float(y)] for x, y in data]


class EvoDriveVLAAdapter(Adapter):
    rover_key = "evodrivevla"

    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "EvoDriveVLA")
        self.deps = ensure_deps(self.cache / "pydeps" / "evodrivevla")
        _use_paths(self.cache / "pydeps" / "evodrivevla", self.repo)
        self.weights = ensure_weights(self.cache / "weights" / "evodrivevla")

    def load(self) -> None:
        _use_paths(self.cache / "pydeps" / "evodrivevla", self.repo)
        self.model, self.proc, info = load_model(self.repo, self.weights)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, "device": f"{self.device} fp16"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        from PIL import Image
        frame = frames[-1]
        images = [Image.fromarray(np.asarray(frame[k])[..., :3].astype(np.uint8)) for _, k in CAMS]
        hist = [[float(v) for v in p] for p in (ego.get("history") or [[0.0, 0.0, 0.0]] * 4)]
        past = hist[:-1] if len(hist) > 1 else hist
        while len(past) < 4:
            past = [past[0]] + past
        pts = past[-4:] + [[0.0, 0.0, 0.0]]
        # NAVSIM x forward, y left -> model X perpendicular (right positive), Y parallel (forward)
        traj = ", ".join(
            f"({t:.1f}s):({-p[1]:.2f},{p[0]:.2f})" for t, p in zip((-2.0, -1.5, -1.0, -0.5, 0.0), pts))
        vel = [float(v) for v in ego.get("velocity", (0.0, 0.0))]
        acc = [float(v) for v in ego.get("acceleration", (0.0, 0.0))]
        speed = float(np.hypot(vel[0], vel[1]))
        cbf = ego.get("can_bus_frames")
        ego_rows = []
        for i, t in enumerate((-2.0, -1.5, -1.0, -0.5, 0.0)):
            if cbf and len(cbf) >= 4 and i >= 1:
                f = cbf[-4:][i - 1]
                v = float(np.hypot(*f.get("vel", vel)))
                a = list(f.get("acc", acc))
            else:
                v, a = speed, acc
            ego_rows.append(f"({t:.1f}s):({v:.2f} m/s, {a[0]:.2f} m/s^2, {a[1]:.2f} m/s^2, 0.00)")
        text = ("Here's some information you'll need:\n"
                f"Historical Trajectory (last 2 seconds): [{traj}]\n"
                "Historical ego (last 2 seconds), Format: (Velocity, Acceleration_x, Acceleration_y, steer): "
                f"[{', '.join(ego_rows)}]\n"
                f"Mission Goal: {mission(ego.get('command'))}\n"
                "Traffic Rules: Avoid collision with other objects.\n- Always drive on drivable regions.\n"
                "- Avoid driving on occupied regions.\n")
        return {"images": images, "user": IMAGE_PREFIX + text + TAIL}

    @torch.no_grad()
    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        content = []
        parts = inputs["user"].split("<image>")
        for i, part in enumerate(parts):
            if part:
                content.append({"type": "text", "text": part})
            if i < len(parts) - 1:
                content.append({"type": "image", "image": inputs["images"][i]})
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]
        # The processor has no chat template; the tokenizer does (the training code templates with the tokenizer).
        prompt = self.proc.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        batch = self.proc(text=[prompt], images=inputs["images"], padding=True, return_tensors="pt").to(self.device)
        out = self.model.generate(**batch, max_new_tokens=1024, do_sample=False, num_beams=1)
        text = self.proc.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        pts = parse_points(text)
        if len(pts) < 2:
            raise RuntimeError(f"EvoDriveVLA output has no waypoints: {text[:200]!r}")
        poses = plan_mod.derive_heading(pts[:6])
        return torch.tensor([poses], dtype=torch.float32), {"text": text[:300]}

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=raw, dt=0.5, heading_source="derived_tangent")

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, 1600)[None, :, None].repeat(900, 0).repeat(3, 2).astype(np.uint8)
        frame = {k: g for _, k in CAMS}
        ego = {"velocity": (0.0, 0.0), "acceleration": (0.0, 0.0), "command": [0.0, 1.0, 0.0, 0.0],
               "history": [[0.0, 0.0, 0.0]] * 4}
        traj, extra = self.forward(self.preprocess([frame], ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 1600x900 x6 nuScenes cameras, straight command, zero speed",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(x), 4) for x in traj[0, 0]],
                "last_pose": [round(float(x), 4) for x in traj[0, -1]],
                "text": extra["text"],
                "command": legacy_single_command(traj)}
