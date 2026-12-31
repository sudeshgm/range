"""AutoDrive-P3 / Run-then-Walk (haha-yuki-haha/AutoDrive-P3_with_Run-then-walk @2f99d857).

Checkpoint HF yuki-hahaha/AutoDrive-P3_with_Run-then-walk RL_stage2_walk (Qwen2.5-VL, 2 shards).

Released inference (inference/generate_json.py, rl/examples/AutoDrive/prompt_noCoT.txt):
  video   4 NAVSIM frames at 2 Hz (t-1.5..t-0), each the horizontal stitch of CAM_L0, CAM_F0, CAM_R0 after crops
          L0/R0 [28:-28, 416:-416], F0 [:-56], resized to 672x168 (data_process/2_0_get_all_frames.py).
  prompt  prompt_noCoT with Ego Future Action = driving command text, ego state "vx: .. m/s, vy: .. m/s, ax: .. m/s^2,
          ay: .. m/s^2", historical trajectory JSON block with x_y_radian and labels -1.5s..0.0s.
  decode  greedy, response_length 2048.
  output  <planning> JSON list of {"x_y_radian": [x, y, heading], "label": "0.5s"..}; missing slots are zeros.

Fairness: three front cameras over 4 frames + ego velocity / acceleration + past poses + turn command.
No LiDAR, goal, route or map.

Deviations: FP16; transformers generate instead of vLLM (same greedy decoding); sdpa attention.
The 4 history frames come from the rover history (oldest repeated when fewer are rendered).
"""

from __future__ import annotations

import importlib.util
import json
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

REPO = "https://github.com/haha-yuki-haha/AutoDrive-P3_with_Run-then-walk.git"
REPO_SHA = "2f99d85782995f175d5a117eb45356bff34e343a"
FILES = ("added_tokens.json", "chat_template.json", "config.json", "generation_config.json", "merges.txt",
         "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "model.safetensors.index.json",
         "preprocessor_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
         "vocab.json")
DEPS = ("transformers==4.55.4", "tokenizers==0.21.4", "huggingface_hub==0.34.4", "safetensors", "regex", "pillow",
        "accelerate", "requests", "urllib3", "tqdm", "pyyaml", "idna", "charset_normalizer", "certifi")
MIN_PIXELS = 24 * 6 * 28 * 28
MAX_PIXELS = 4 * 24 * 6 * 28 * 28
FENCE = chr(96) * 3
PROMPT = ("You are an expert driving assistant. As an expert driving assistant, analyze the 4-second driving video "
          "context and answer the perception, prediction and planning question in the final frame.\n"
          "Output format is '<perception> </perception>\\n<prediction> </prediction>\\n<planning> </planning>'. \n"
          "Ego Future Action is [Ego_Future_Action]. Ego current state is [VEHICLE_SPEED], and the historical "
          "trajectory of the ego vehicle is [HISTORICAL_TRAJECTORY].")
HIST_LABELS = ["-1.5s", "-1.0s", "-0.5s", "0.0s"]


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_weights(folder: Path) -> Path:
    folder = Path(folder)
    for d in (folder / "RL_stage2_walk", folder):
        if all((d / f).is_file() for f in FILES):
            return d
    raise FileNotFoundError(f"AutoDrive-P3 weights missing under {folder}. "
                            "Run ROVER=autodrive_p3 bash gpu_jobs/mars-three/download_weights.sh first.")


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


def _use_paths(deps_dir) -> None:
    p = str(deps_dir)
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)


def load_model(weights: Path):
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(weights), torch_dtype=torch.float16,
                                                               attn_implementation="sdpa")
    model.eval()
    proc = AutoProcessor.from_pretrained(str(weights), min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    return model, proc, {"params": int(sum(p.numel() for p in model.parameters()))}


def stitch(frame: dict) -> np.ndarray:
    from PIL import Image
    l0 = np.asarray(frame["cam_l0"])[..., :3].astype(np.uint8)[28:-28, 416:-416]
    f0 = np.asarray(frame["cam_f0"])[..., :3].astype(np.uint8)[:-56]
    r0 = np.asarray(frame["cam_r0"])[..., :3].astype(np.uint8)[28:-28, 416:-416]
    h = min(l0.shape[0], f0.shape[0], r0.shape[0])
    stitched = np.concatenate([l0[:h], f0[:h], r0[:h]], axis=1)
    return np.asarray(Image.fromarray(stitched).resize((672, 168), Image.Resampling.BILINEAR))


def history_block(hist) -> str:
    items = []
    for p, label in zip(hist, HIST_LABELS):
        rounded = [round(float(v), 2) for v in p[:3]]
        items.append(f'\t{{"x_y_radian": {rounded}, "label": "{label}"}}')
    return FENCE + "json\n[\n" + ",\n".join(items) + "\n]\n" + FENCE


def parse_planning(text: str):
    m = re.search(r"<planning>(.*?)</planning>", text or "", flags=re.DOTALL | re.IGNORECASE)
    if not m:
        return None
    body = m.group(1).strip()
    if body.startswith(FENCE):
        body = body[3:]
        if body.startswith("json"):
            body = body[4:]
    if body.endswith(FENCE):
        body = body[:-3]
    try:
        raw = json.loads(body.strip())
    except json.JSONDecodeError:
        return None
    if not isinstance(raw, list):
        return None
    slots = {f"{i * 0.5:.1f}s": None for i in range(1, 9)}
    for item in raw:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label", ""))
        point = item.get("x_y_radian", item.get("point_x_y_heading"))
        if label in slots and isinstance(point, list) and len(point) == 3:
            try:
                slots[label] = [float(v) for v in point]
            except (TypeError, ValueError):
                continue
    return np.array([slots[f"{i * 0.5:.1f}s"] or [0.0, 0.0, 0.0] for i in range(1, 9)], dtype=np.float32)


class AutoDriveP3Adapter(Adapter):
    rover_key = "autodrive_p3"

    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "AutoDrive-P3")
        self.deps_dir = self.cache / "pydeps" / "autodrive_p3"
        self.deps = ensure_deps(self.deps_dir)
        _use_paths(self.deps_dir)
        self.weights = ensure_weights(self.cache / "weights" / "autodrive_p3")

    def load(self) -> None:
        _use_paths(self.deps_dir)
        self.model, self.proc, info = load_model(self.weights)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, "device": f"{self.device} fp16"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        fr = list(frames)
        fr = [fr[0]] * (4 - len(fr)) + fr if len(fr) < 4 else fr[-4:]
        video = np.stack([stitch(f) for f in fr])  # T H W C
        video = torch.from_numpy(video).permute(0, 3, 1, 2).contiguous()
        vel = [float(v) for v in ego.get("velocity", (0.0, 0.0))]
        acc = [float(v) for v in ego.get("acceleration", (0.0, 0.0))]
        state = (f"vx: {vel[0]:.2f} m/s, vy: {vel[1]:.2f} m/s, ax: {acc[0]:.2f} m/s\u00b2, ay: {acc[1]:.2f} m/s\u00b2")
        cmd = [float(x) for x in (ego.get("command") or [0.0, 1.0, 0.0, 0.0])][:3]
        label = ["turn left", "go straight", "turn right"][max(range(3), key=lambda k: cmd[k])]
        hist = [[float(v) for v in p] for p in (ego.get("history") or [[0.0, 0.0, 0.0]] * 4)]
        hist = [hist[0]] * (4 - len(hist)) + hist if len(hist) < 4 else hist[-4:]
        prompt = (PROMPT.replace("[Ego_Future_Action]", label).replace("[VEHICLE_SPEED]", state)
                  .replace("[HISTORICAL_TRAJECTORY]", history_block(hist)))
        return {"video": video, "prompt": prompt, "command_label": label}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        messages = [{"role": "user", "content": [{"type": "text", "text": inputs["prompt"]},
                                                 {"type": "video", "video": inputs["video"], "fps": 2.0}]}]
        chat = self.proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        enc = self.proc(text=[chat], videos=[inputs["video"]], return_tensors="pt").to(self.device)
        if "pixel_values_videos" in enc:
            enc["pixel_values_videos"] = enc["pixel_values_videos"].half()
        torch.manual_seed(0)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=2048, do_sample=False)
        text = self.proc.tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        traj = parse_planning(text)
        parsed = traj is not None
        if traj is None:
            traj = np.zeros((8, 3), dtype=np.float32)
        return torch.tensor(traj[None], dtype=torch.float32), {"text": text[:600], "parsed": parsed}

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=raw, dt=0.5, heading_source="model")

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, 1600)[None, :, None].repeat(900, 0).repeat(3, 2).astype(np.uint8)
        frame = {k: g for k in ("cam_f0", "cam_l0", "cam_r0")}
        ego = {"velocity": (0.0, 0.0), "acceleration": (0.0, 0.0), "command": [0.0, 1.0, 0.0, 0.0],
               "history": [[0.0, 0.0, 0.0]] * 4}
        traj, extra = self.forward(self.preprocess([frame] * 4, ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 1600x900 x3 NAVSIM front cameras x4 frames, straight command, zero speed",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(x), 4) for x in traj[0, 0]],
                "last_pose": [round(float(x), 4) for x in traj[0, -1]],
                "text": extra["text"], "parsed": extra["parsed"], "command": legacy_single_command(traj)}
