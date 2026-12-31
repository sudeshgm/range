"""NaviDrive (TAMU-CVRL/NaviDrive @f1065381, arXiv 2603.07901) with the released 8B Navigator, nuScenes.

Two released models:
  Navigator  Qwen/Qwen3-VL-8B-Instruct (the public model that wrote the released nuscenes_reasons_*_Qwen_8B reasoning
             set). The paper default reasoning set is the 32B Navigator (Qwen3-VL-32B-Instruct); this rover uses the
             released 8B set's Navigator.
  Driver     Ximeng0831/NaviDrive-Qwen3-VL-2B-SFT (Qwen3-VL-2B fine-tuned, configs/default.yaml: enable_reason True,
             enable_image True, image_indices [3] = CAM_FRONT, enable_command True).

Navigator (naviGen_Qwen.py reasonGen), every planner call:
  images   current 6 nuScenes cameras in order FRONT_LEFT, FRONT, FRONT_RIGHT, BACK_RIGHT, BACK, BACK_LEFT
  text     "Inputs: 6 images (Full Surround View) and Ego-Vehicle Status." + camera labels + Current Dynamics
           (velocity m/s, yaw rate rad/s, acceleration x/y, Past Trajectory (2Hz) = 4 own past poses, oldest first,
           excluding the current one) + "High-level Command: <...>" + task line. Processor min_pixels 128*28*28,
           max_pixels 224*28*28. do_sample True, temperature 1.0, top_p 1.0, max_new_tokens 2048.
  output   reasoning text, cached for this step and handed to the driver.

Driver (driverEngine.py inference / model card):
  image    CAM_FRONT
  text     <reasoning> + Current Dynamics (same ego fields) + "High-level Command: <...>" + driver_user_prompt
           ("Input one front image. Predict the next 12 waypoints ..."). do_sample True, temperature 0.7, top_p 0.8.
  output   12 waypoints (x, y) at 0.5 s, nuScenes ego frame x forward, y left = NAVSIM ego frame. Heading from the
           path tangent.

Fairness: cameras + own velocity / yaw rate / acceleration / own past poses + turn command. No LiDAR, goal, route or
ground truth. The released nuScenes command label is classify_command(future_waypoints), i.e. derived from the future
path; it is never computed here. The rover's turn command is mapped instead: left -> <Slight_Left>,
straight -> <Keep_Straight>, right -> <Slight_Right>.

Deviations (none changes a weight):
  - FP16 on CUDA and CPU (released code loads BF16).
  - One driver sample per call instead of 6 (the 6 are independent samples of the same prompt); torch seed 0 per call.
  - The ego history keeps 4 poses including the current one, so the 4 past poses are the 3 previous ones with the
    oldest repeated for t - 2.0 s.
  - Extra deps (transformers 5.1.0, qwen-vl-utils) in cache/pydeps/navidrive_nav8b; torch is never touched.
"""

from __future__ import annotations

import gc
import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

import os

import numpy as np
import torch

import pinned_fetch
import plan as plan_mod
from adapters.base import Adapter, legacy_single_command

REPO = "https://github.com/TAMU-CVRL/NaviDrive.git"
REPO_SHA = "f1065381686728f1168026ad9d2fc13c3df1f2e5"
DRIVER_FILES = ("model.safetensors", "config.json", "generation_config.json", "chat_template.json",
                "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json")
NAV_FILES = ("config.json", "generation_config.json", "chat_template.json", "preprocessor_config.json",
             "video_preprocessor_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
             "model.safetensors.index.json", "model-00001-of-00004.safetensors", "model-00002-of-00004.safetensors",
             "model-00003-of-00004.safetensors", "model-00004-of-00004.safetensors")
# Navigator image order: FRONT_LEFT, FRONT, FRONT_RIGHT, BACK_RIGHT, BACK, BACK_LEFT -> rendered frame keys
NAV_CAMS = ("cam_l0", "cam_f0", "cam_r0", "cam_r2", "cam_b0", "cam_l2")
DEPS = ("transformers==5.1.0", "tokenizers==0.22.2", "safetensors==0.8.0", "huggingface_hub==1.33.0",
        "qwen-vl-utils==0.0.14", "accelerate==1.12.0", "regex", "pillow", "pyyaml", "tqdm")

NAV_SYSTEM = (
    "You are an expert autonomous driving navigator. Your task is to analyze a 360-degree surround-view driving "
    "environment and provide concise, safety-oriented driving guidance.\n"
    "Guidelines:\n"
    "1. Coordinate System: The x-axis positive is forward, the y-axis positive is left.\n"
    "2. Attention Priority: Focus on 'Dynamic Hazards' (pedestrians, moving vehicles) and 'Traffic Regulators' "
    "(lights, signs, lane markings) on the front cameras.\n"
    "3. Output Format: Start with a concise 'Perception' summary, followed by 'Action', and a brief 'Reasoning'. "
    "Do not use '*' in the response."
)
DRIVER_SYSTEM = """You are an expert autonomous driving planning module (Driver). Your goal is to output a safe, smooth, and kinematically feasible future trajectory.
Rules:
1. Coordinate System: Current ego position is (0,0). X-axis positive is forward, Y-axis positive is left.
2. Trajectory Timing: Output exactly 12 waypoints (except origin (0,0)) representing the next 6 seconds (sampled at 2Hz, 0.5s intervals).
3. Kinematic Constraints: Ensure the gaps between waypoints are consistent with the current velocity and acceleration. Avoid sudden jumps or unrealistic lateral shifts.
4. Safety Alignment: The trajectory must strictly follow the Navigator's safety analysis.
"""
DRIVER_USER = """Input one front image.
Predict the next 12 waypoints: (x1, y1), (x2, y2), ..., (x12, y12).
"""


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_weights(folder: Path) -> tuple[Path, Path]:
    folder = Path(folder)
    driver, nav = folder / "driver", folder / "navigator"
    for d, files in ((driver, DRIVER_FILES), (nav, NAV_FILES)):
        missing = [f for f in files if not (d / f).is_file()]
        if missing:
            raise FileNotFoundError(f"NaviDrive weights missing under {d}: {missing}. "
                                    "Run ROVER=navidrive_nav8b bash gpu_jobs/mars-three/download_weights.sh first.")
    return driver, nav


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


def _load(path: Path, dtype):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    model = Qwen3VLForConditionalGeneration.from_pretrained(str(path), dtype=dtype, attn_implementation="sdpa")
    model.eval()
    return model


def load_models(driver_dir: Path, nav_dir: Path):
    from transformers import AutoProcessor
    driver = _load(driver_dir, torch.float16)
    tiny = not torch.cuda.is_available() and os.environ.get("NAVIDRIVE_FULL_NAV_CPU") != "1"
    if tiny:
        # The 8B Navigator (17.5 GB of BF16 weights, ~17.6 GB in FP16) does not fit 15 GiB RAM: on CPU use a tiny
        # random-init Navigator of the same architecture. CUDA runs always load the real 8B weights.
        from transformers import AutoConfig, Qwen3VLForConditionalGeneration
        cfg = AutoConfig.from_pretrained(str(nav_dir))
        t = cfg.text_config
        t.num_hidden_layers, t.hidden_size, t.intermediate_size = 2, 256, 512
        t.num_attention_heads, t.num_key_value_heads, t.head_dim = 4, 2, 64
        v = cfg.vision_config
        v.depth, v.hidden_size, v.intermediate_size, v.num_heads, v.out_hidden_size = 2, 128, 256, 4, 256
        v.deepstack_visual_indexes = [0, 1]
        nav = Qwen3VLForConditionalGeneration(cfg).half().eval()
    else:
        nav = _load(nav_dir, torch.float16)
    dproc = AutoProcessor.from_pretrained(str(driver_dir))
    nproc = AutoProcessor.from_pretrained(str(nav_dir), min_pixels=128 * 28 * 28, max_pixels=224 * 28 * 28)
    info = {"navigator": "tiny random-init (CPU test only)" if tiny else "Qwen3-VL-8B-Instruct",
            "params": int(sum(p.numel() for p in driver.parameters())),
            "navigator_params": int(sum(p.numel() for p in nav.parameters())),
            "driver_tensors": len(driver.state_dict()), "navigator_tensors": len(nav.state_dict())}
    return driver, dproc, nav, nproc, info


def command_label(cmd) -> str:
    c = [float(x) for x in (cmd or [0.0, 1.0, 0.0, 0.0])][:3]
    i = max(range(3), key=lambda k: c[k])
    return ("<Slight_Left>", "<Keep_Straight>", "<Slight_Right>")[i]


def parse_points(text: str) -> list[list[float]]:
    m = re.findall(r"\(([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\)", text)
    if not m:
        m = re.findall(r"\(([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\)", text)
    return [[float(v) for v in t[:2]] for t in m]


class NaviDriveNav8BAdapter(Adapter):
    rover_key = "navidrive_nav8b"

    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "NaviDrive")
        self.deps = ensure_deps(self.cache / "pydeps" / "navidrive_nav8b")
        _use_paths(self.cache / "pydeps" / "navidrive_nav8b")
        self.driver_dir, self.nav_dir = ensure_weights(self.cache / "weights" / "navidrive_nav8b")

    def load(self) -> None:
        _use_paths(self.cache / "pydeps" / "navidrive_nav8b")
        self.driver, self.dproc, self.nav, self.nproc, info = load_models(self.driver_dir, self.nav_dir)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.driver.to(self.device)
        self.nav.to(self.device)
        self.info = {**info, "device": f"{self.device} fp16"}
        self.reason_cache: dict = {}

    def _ego_text(self, ego: dict, navigator: bool) -> tuple[str, str]:
        vel = [float(v) for v in ego.get("velocity", (0.0, 0.0))]
        acc = [float(v) for v in ego.get("acceleration", (0.0, 0.0))]
        yaw_rate = 0.0
        cbf = ego.get("can_bus_frames")
        if cbf:
            yaw_rate = float(cbf[-1].get("yaw_rate", 0.0))
        hist = [[float(v) for v in p] for p in (ego.get("history") or [[0.0, 0.0, 0.0]] * 4)]
        past = hist[:-1] if len(hist) > 1 else hist
        past = [past[0]] * (4 - len(past)) + past if len(past) < 4 else past[-4:]
        wp_past = ", ".join(f"({p[0]:.2f}, {p[1]:.2f})" for p in past)
        label = command_label(ego.get("command"))
        speed = float(np.hypot(vel[0], vel[1]))
        if navigator:
            text = ("Current Dynamics:\n"
                    f"- Velocity: {round(speed, 2):.2f} m/s.\n"
                    f"- Yaw Rate: {round(yaw_rate, 2):.2f} rad/s.\n"
                    f"- Acceleration (Longitudinal x, Lateral y): ({round(acc[0], 2):.2f}, {round(acc[1], 2):.2f}) m/s^2.\n"
                    f"Past Trajectory (2Hz): {wp_past} m.\n"
                    f"High-level Command: {label}\n\n")
        else:
            text = ("Current Dynamics:\n"
                    f"- Velocity: {round(speed, 2):.2f} m/s\n"
                    f"- Yaw Rate: {round(yaw_rate, 2):.2f} rad/s\n"
                    f"- Acceleration (Longitudinal x, Lateral y): {[round(acc[0], 2), round(acc[1], 2)]}\n"
                    f"Past Trajectory (2Hz): {wp_past}\n"
                    f"High-level Command: {label}\n\n")
        return text, label

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        from PIL import Image
        frame = frames[-1]
        nav_imgs = [Image.fromarray(np.asarray(frame[k])[..., :3].astype(np.uint8)) for k in NAV_CAMS]
        front = Image.fromarray(np.asarray(frame["cam_f0"])[..., :3].astype(np.uint8))
        nav_ego, label = self._ego_text(ego, True)
        drv_ego, _ = self._ego_text(ego, False)
        nav_user = ("Inputs: 6 images (Full Surround View) and Ego-Vehicle Status.\n"
                    "1:FRONT_LEFT, 2:FRONT, 3:FRONT_RIGHT, 4:BACK_RIGHT, 5:BACK, 6:BACK_LEFT.\n"
                    f"{nav_ego}"
                    "Task: Analyze the current situation and provide the safest next action with reasons.")
        return {"nav_images": nav_imgs, "front": front, "nav_user": nav_user, "driver_ego": drv_ego,
                "command_label": label}

    def _generate(self, model, proc, system, images, text, **gen) -> str:
        content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": text}]
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        prompt = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[prompt], images=list(images) if images else None, padding=True,
                      return_tensors="pt").to(self.device)
        torch.manual_seed(0)
        with torch.no_grad():
            out = model.generate(**inputs, **gen)
        return proc.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        reason = self._generate(self.nav, self.nproc, NAV_SYSTEM, inputs["nav_images"], inputs["nav_user"],
                                do_sample=True, temperature=1.0, top_p=1.0, max_new_tokens=2048)
        self.reason_cache = {"reason": reason}
        driver_prompt = f"{reason}\n\n{inputs['driver_ego']}{DRIVER_USER}"
        text = self._generate(self.driver, self.dproc, DRIVER_SYSTEM, [inputs["front"]], driver_prompt,
                              do_sample=True, temperature=0.7, top_p=0.8, max_new_tokens=1024)
        pts = parse_points(text)
        if len(pts) < 2:
            raise RuntimeError(f"NaviDrive driver output has no waypoints: {text[:200]!r}")
        poses = plan_mod.derive_heading(pts[:12])
        return torch.tensor([poses], dtype=torch.float32), {"navigator_reason": reason[:600],
                                                            "driver_text": text[:400], "n_points": len(pts)}

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=raw, dt=0.5, heading_source="derived_tangent")

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, 1600)[None, :, None].repeat(900, 0).repeat(3, 2).astype(np.uint8)
        frame = {k: g for k in ("cam_f0", "cam_l0", "cam_r0", "cam_b0", "cam_l2", "cam_r2")}
        ego = {"velocity": (0.0, 0.0), "acceleration": (0.0, 0.0), "command": [0.0, 1.0, 0.0, 0.0],
               "history": [[0.0, 0.0, 0.0]] * 4}
        traj, extra = self.forward(self.preprocess([frame], ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 1600x900 x6 nuScenes cameras, straight command, zero speed",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(x), 4) for x in traj[0, 0]],
                "last_pose": [round(float(x), 4) for x in traj[0, -1]],
                "navigator_reason": extra["navigator_reason"][:300], "driver_text": extra["driver_text"][:200],
                "command": legacy_single_command(traj)}
