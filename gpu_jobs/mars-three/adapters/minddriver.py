"""MindDriver (CVPR 2026, arXiv:2602.21952), Progressive Multimodal Reasoning for Autonomous Driving.

Distinct from minddrive_05b (MindDrive, xiaomi-mlab, Qwen2-0.5B).
Official code: hotdogcheesewhite/MindDriver (Apache-2.0) @24e5d5aa7e1f22a58587ac55c8c655dc587574e5.
Official weights: Hugging Face zhangthu/minddrive (~8.3 GB Qwen2.5-VL-3B safetensors, inference files only).

Official SFT inference path (gen_data/convert_to_qwen_img.py & create_data/prompt_message.py) -> this adapter:
  images   4 past CAM_FRONT frames (t = -2.0, -1.5, -1.0, -0.5 s; rolling buffer cleared on reset())
           followed by 6 current nuScenes surround cameras (CAM_FRONT, CAM_FRONT_LEFT, CAM_FRONT_RIGHT,
           CAM_BACK, CAM_BACK_LEFT, CAM_BACK_RIGHT).
  ego      2 s historical trajectory (4 [x_right, y_forward] points in nuScenes ego frame), Mission Goal
           (LEFT / RIGHT / FORWARD), longitudinal velocity (m/s), longitudinal acceleration (m/s^2).
  output   <think>reasoning + future front visual tokens</think>\n<answer>[(x1,y1), ..., (x6,y6)]</answer>
           in nuScenes ego frame (x right, y forward, 6 steps at 2 Hz = 3.0 s), converted to NAVSIM ego frame
           (x_navsim = y_nusc, y_navsim = -x_nusc) with derive_heading().

Deviations from upstream (none changes a weight):
  1. Loaded in FP16 with PyTorch SDPA (no BF16, no FlashAttention) so it runs on a 16 GB T4 / 24 GB L4
     (~9.5-11.5 GB VRAM).
  2. Non-overlapping Conv3d patch embedding accelerated as an equivalent GEMM using the same weights.
  3. Greedy decoding (do_sample=False, max_new_tokens=768 default, MINDDRIVER_MAX_TOKENS to override)
     with image max_pixels capped (MINDDRIVER_IMAGE_MAX_PIXELS=131072 default) to keep 10-image KV cache
     within 16 GB VRAM.
  4. Isolated deps in cache/pydeps/minddriver (never touches torch or numpy).
"""

from __future__ import annotations

import gc
import math
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import pinned_fetch as provenance
import plan as plan_mod
import registry
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("minddriver")
SURROUND_CAMS = ("cam_f0", "cam_l0", "cam_r0", "cam_b0", "cam_l2", "cam_r2")
NUM_PAST_FRONT = 4
NUM_FUTURE = 6
MAX_NEW_TOKENS = int(os.environ.get("MINDDRIVER_MAX_TOKENS", "768"))
IMAGE_MAX_PIXELS = int(os.environ.get("MINDDRIVER_IMAGE_MAX_PIXELS", "131072"))

SYSTEM_PROMPT = (
    "You're an autonomous vehicle's brain. Coordinates: X-axis is perpendicular, and Y-axis is parallel "
    "to the direction you're facing. You're at point (0,0). Units: meters. Based on the provided "
    "particulars, please output the CAM_FRONT image at the 0.5 second in the future and plan waypoints "
    "(0.5s intervals) for the next 3 seconds."
)

OBJECTIVE_TAIL = (
    "1.Objective: You are controlling an autonomous vehicle in a complex urban traffic environment. "
    "Currently available inputs include: six camera view images, the ego vehicle's trajectory over the "
    "past 2 seconds, and historical images from the <CAM_FRONT> camera over the past 2 seconds. Your "
    "task is to generate a predicted front-view image for the next 0.5 seconds based on the navigation "
    "goal and perceptual information, and to plan a safe and reasonable trajectory for the ego vehicle "
    "over the next 3 seconds./n 2.Use the following standard format:"
    "<think>[Reasoning text][Image]</think>\n<answer>[Waypoints]</answer>"
)

MINDDRIVER_DEPS = (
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
            "--target", str(deps_dir), *MINDDRIVER_DEPS,
        ]
        subprocess.run(cmd, check=True)
        marker.write_text("ok\n")
    s = str(deps_dir)
    if s not in sys.path:
        sys.path.insert(0, s)
    return deps_dir


def command_to_goal(command: list[float] | tuple[float, ...]) -> str:
    if not command:
        return "FORWARD"
    idx = int(np.argmax(np.asarray(command[:4], dtype=np.float64)))
    return {0: "LEFT", 1: "FORWARD", 2: "RIGHT"}.get(idx, "FORWARD")


def _navsim_history_to_nuscenes(ego: dict) -> list[tuple[float, float]]:
    """Past 2 s ego trajectory as 4 nuScenes points (x_right=-y_left, y_forward=x_forward).

    Official prompt uses gt_ego_his_trajs[0..3] of a length-5 history whose last sample is the
    current origin, so the four printed points are t=-2.0, -1.5, -1.0, -0.5 s and exclude (0, 0).
    The rover ego history is 4 poses, oldest first and current last, i.e. about t=-1.5..0.
    Drop the current pose and prepend one linearly extrapolated step for t=-2.0 s.
    """
    raw_hist = list(ego.get("history") or [])
    if len(raw_hist) >= 2:
        past = raw_hist[:-1]
        a, b = past[0], past[1] if len(past) >= 2 else raw_hist[-1]
        if len(past) >= 2:
            extra = [2 * float(a[0]) - float(b[0]), 2 * float(a[1]) - float(b[1])]
        else:
            extra = [float(a[0]), float(a[1])]
        nav = [extra] + [[float(p[0]), float(p[1])] for p in past]
        nav = nav[-4:]
        if len(nav) < 4:
            nav = [nav[0]] * (4 - len(nav)) + nav
        return [(float(-p[1]), float(p[0])) for p in nav]
    vx = float(ego.get("velocity", (0.0, 0.0))[0])
    return [(0.0, -vx * dt) for dt in (2.0, 1.5, 1.0, 0.5)]


def _to_pil(arr: np.ndarray, key: str) -> Image.Image:
    a = np.asarray(arr)
    if a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"minddriver: expected (H, W, 3) RGB for {key}, got {a.shape}")
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    return Image.fromarray(a, mode="RGB")


def build_inputs(frames: list[dict], ego: dict, front_history: list[Image.Image] | None = None) -> dict:
    if not frames:
        raise ValueError("minddriver: expected at least one frame")
    last = frames[-1]
    surround: list[Image.Image] = []
    for key in SURROUND_CAMS:
        if key not in last:
            raise ValueError(f"minddriver: missing {key} in frames[-1]")
        surround.append(_to_pil(last[key], key))

    cur_front = surround[0]
    if front_history is not None and len(front_history) > 0:
        past = list(front_history)[-NUM_PAST_FRONT:]
        if len(past) < NUM_PAST_FRONT:
            past = [past[0]] * (NUM_PAST_FRONT - len(past)) + past
    elif len(frames) >= 2:
        past = [_to_pil(f["cam_f0"], "cam_f0") for f in frames[:-1]][-NUM_PAST_FRONT:]
        if len(past) < NUM_PAST_FRONT:
            past = [past[0]] * (NUM_PAST_FRONT - len(past)) + past
    else:
        past = [cur_front] * NUM_PAST_FRONT

    images = past + surround  # 4 past CAM_FRONT + 6 current surround = 10 images

    hist_pts = _navsim_history_to_nuscenes(ego)
    hist_str = ", ".join(f"({x:.2f},{y:.2f})" for x, y in hist_pts)
    goal = command_to_goal(ego.get("command", [0.0, 1.0, 0.0, 0.0]))
    vx = float(ego.get("velocity", (0.0, 0.0))[0])
    ax = float(ego.get("acceleration", (0.0, 0.0))[0])

    user_prompt = (
        f"Here's some information you'll need:\n"
        f"Historical Trajectory (last 2 seconds): [{hist_str}]\n"
        f"Mission Goal: {goal}\n"
        f"Traffic Rules: Avoid collision with other objects.\n"
        f"- Always drive on drivable regions.\n"
        f"- Avoid driving on occupied regions.\n"
        f"The current longitudinal velocity of the vehicle is{vx:.2f} m/s\n"
        f"The current longitudinal acceleration is{ax:.2f} m/s^2\n"
        f"These are the images from the vehicle's CAM_FRONT over the past 2.0s<image>\n "
        f"past 1.5s<image>\n past 1.0s<image>\n past 0.5s<image>\n"
        f"These are the six-view images of the vehicle for the current frame: "
        f"CAM_FRONT:<image>\nCAM_FRONT_LEFT:<image>\nCAM_FRONT_RIGHT:<image>\n"
        f"CAM_BACK:<image>\nCAM_BACK_LEFT:<image>\nCAM_BACK_RIGHT:<image>\n"
        f"{OBJECTIVE_TAIL}"
    )
    return {
        "images": images,
        "cur_front": cur_front,
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt": user_prompt,
        "mission_goal": goal,
    }


def parse_waypoints_nuscenes(text: str, n_steps: int = NUM_FUTURE) -> tuple[np.ndarray, bool]:
    """Parse 6 (x_right, y_forward) pairs from <answer>[(x1,y1), ...]</answer>."""
    m_ans = re.search(r"<answer>(.*?)</answer>", text, flags=re.DOTALL)
    region = m_ans.group(1) if m_ans else text
    matches = re.findall(r"\(\s*([+-]?\d+\.?\d*)\s*,\s*([+-]?\d+\.?\d*)\s*\)", region)
    if not matches and m_ans:
        matches = re.findall(r"\(\s*([+-]?\d+\.?\d*)\s*,\s*([+-]?\d+\.?\d*)\s*\)", text)
    pts: list[list[float]] = []
    for xs, ys in matches[-n_steps:]:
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


def _linear_patch_embed_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    proj = self.proj
    patches = hidden_states.view(
        -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
    )
    patches = patches.to(dtype=proj.weight.dtype).flatten(1)
    weight = proj.weight.reshape(proj.out_channels, -1)
    return torch.nn.functional.linear(patches, weight, proj.bias)


def _accelerate_patch_embedding(model: torch.nn.Module) -> None:
    visual = getattr(model, "visual", None) or getattr(getattr(model, "model", None), "visual", None)
    patch = getattr(visual, "patch_embed", None)
    proj = getattr(patch, "proj", None)
    if patch is None or not isinstance(proj, torch.nn.Conv3d):
        return
    kernel = (patch.temporal_patch_size, patch.patch_size, patch.patch_size)
    if (
        tuple(proj.kernel_size) == kernel
        and tuple(proj.stride) == kernel
        and proj.padding == (0, 0, 0)
        and proj.dilation == (1, 1, 1)
        and proj.groups == 1
    ):
        patch.forward = types.MethodType(_linear_patch_embed_forward, patch)


def _build_user_content(prompt: str, images: list[Image.Image]) -> list[dict]:
    parts = prompt.split("<image>")
    content: list[dict] = []
    for i, part in enumerate(parts):
        if part:
            content.append({"type": "text", "text": part})
        if i < len(images):
            content.append({"type": "image", "image": images[i]})
    return content



def _load_image_processor(ckpt_root: Path, max_pixels: int):
    """Load the Qwen2.5-VL image processor without AutoProcessor.

    transformers 4.57 AutoProcessor builds AutoVideoProcessor, which requires torchvision.
    The GCP image is not guaranteed to have torchvision, and these adapters only feed images.
    """
    import json
    import sys
    import types
    from importlib.machinery import ModuleSpec

    try:
        import torchvision  # noqa: F401
        torchvision_ok = True
    except Exception:
        torchvision_ok = False
    if not torchvision_ok:
        tv = types.ModuleType("torchvision")
        tv.__spec__ = ModuleSpec("torchvision", loader=None)
        tv.__version__ = "0.0.0"
        tr = types.ModuleType("torchvision.transforms")
        tr.__spec__ = ModuleSpec("torchvision.transforms", loader=None)
        v2 = types.ModuleType("torchvision.transforms.v2")
        v2.__spec__ = ModuleSpec("torchvision.transforms.v2", loader=None)
        fn = types.ModuleType("torchvision.transforms.v2.functional")
        fn.__spec__ = ModuleSpec("torchvision.transforms.v2.functional", loader=None)
        tv.transforms = tr
        tr.v2 = v2
        v2.functional = fn
        sys.modules["torchvision"] = tv
        sys.modules["torchvision.transforms"] = tr
        sys.modules["torchvision.transforms.v2"] = v2
        sys.modules["torchvision.transforms.v2.functional"] = fn

    import transformers
    from transformers import AutoTokenizer, Qwen2VLImageProcessor, Qwen2_5_VLProcessor
    from transformers import processing_utils
    from transformers.video_processing_utils import BaseVideoProcessor
    from transformers.models.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor

    processing_utils.transformers_module.BaseVideoProcessor = BaseVideoProcessor

    root = Path(ckpt_root)
    tok = AutoTokenizer.from_pretrained(str(root))
    image_processor = Qwen2VLImageProcessor.from_pretrained(str(root), max_pixels=max_pixels)
    chat = None
    jinja = root / "chat_template.jinja"
    js = root / "chat_template.json"
    if jinja.is_file():
        chat = jinja.read_text()
    elif js.is_file():
        raw = json.loads(js.read_text())
        chat = raw.get("chat_template") if isinstance(raw, dict) else raw
    processor = Qwen2_5_VLProcessor(
        image_processor=image_processor,
        tokenizer=tok,
        video_processor=Qwen2VLVideoProcessor(),
        chat_template=chat,
    )
    return processor


def load_models(ckpt_root: Path, deps_dir: Path, device: str = "cpu") -> tuple[dict, dict]:
    ensure_deps(deps_dir)
    from transformers import Qwen2_5_VLForConditionalGeneration

    dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
    processor = _load_image_processor(ckpt_root, IMAGE_MAX_PIXELS)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(ckpt_root),
        torch_dtype=dtype,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    _accelerate_patch_embedding(model)
    gc.collect()

    n_params = sum(p.numel() for p in model.parameters())
    info = {
        "model": "MindDriver (Qwen2.5-VL-3B progressive multimodal reasoning, transformers FP16)",
        "checkpoint": str(ckpt_root),
        "params": n_params,
        "device": device,
        "dtype": str(dtype),
    }
    return {
        "model": model,
        "processor": processor,
        "device": device,
        "dtype": dtype,
        "front_history": [],
    }, info


def run_forward(bundle: dict, inputs: dict) -> tuple[torch.Tensor, dict]:
    model = bundle["model"]
    processor = bundle["processor"]
    device = bundle["device"]
    images = inputs["images"]

    messages = [
        {"role": "system", "content": inputs["system_prompt"]},
        {"role": "user", "content": _build_user_content(inputs["user_prompt"], images)},
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    proc = processor(text=[text], images=images, return_tensors="pt", padding=True)
    proc = {k: v.to(device) if torch.is_tensor(v) else v for k, v in proc.items()}
    in_len = int(proc["input_ids"].shape[1])

    with torch.no_grad():
        gen = model.generate(**proc, do_sample=False, max_new_tokens=MAX_NEW_TOKENS, use_cache=True)
    raw_text = processor.batch_decode(gen[:, in_len:], skip_special_tokens=True)[0].strip()
    xy_nusc, ok = parse_waypoints_nuscenes(raw_text, NUM_FUTURE)

    # Update rolling past CAM_FRONT history for next 2 Hz step
    hist = bundle.setdefault("front_history", [])
    hist.append(inputs["cur_front"])
    if len(hist) > NUM_PAST_FRONT:
        del hist[:-NUM_PAST_FRONT]

    return torch.tensor(xy_nusc, dtype=torch.float32), {
        "parsed_ok": ok,
        "mission_goal": inputs["mission_goal"],
        "generated_tokens": int(gen.shape[1]) - in_len,
        "raw_tail": raw_text[-240:],
    }


class MindDriverAdapter(Adapter):
    rover = "minddriver"

    def setup(self) -> None:
        ensure_deps(Path(os.environ.get("MINDDRIVER_DEPS", str(self.cache / "pydeps" / self.rover))))
        provenance.ensure_repo(self.cache / "repos" / "MindDriver", SPEC.repo, SPEC.repo_sha)
        if not os.environ.get("MINDDRIVER_CKPT"):
            provenance.ensure_weights(self.cache / "weights", SPEC.weights)

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt_root = Path(os.environ.get("MINDDRIVER_CKPT", str(self.cache / "weights" / "minddriver")))
        deps_dir = Path(os.environ.get("MINDDRIVER_DEPS", str(self.cache / "pydeps" / self.rover)))
        self.model, self.info = load_models(ckpt_root, deps_dir, device=self.device)

    def reset(self) -> None:
        if isinstance(self.model, dict):
            self.model["front_history"] = []

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        hist = self.model.get("front_history") if isinstance(self.model, dict) else None
        return build_inputs(frames, ego, front_history=hist)

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return run_forward(self.model, inputs)

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        # nuScenes ego frame (x right, y forward) -> NAVSIM ego frame (x forward, y left)
        xy_nusc = np.asarray(raw.detach().cpu(), dtype=np.float64).reshape(NUM_FUTURE, 2)
        xy_navsim = [[float(y), float(-x)] for x, y in xy_nusc]
        poses = plan_mod.derive_heading(xy_navsim)
        traj = torch.tensor([poses], dtype=torch.float32)
        return plan_mod.Plan(trajectory=traj, dt=self.spec.plan.dt, frame="navsim_ego", heading_source="derived_tangent")

    def single(self) -> dict:
        img = np.zeros((315, 560, 3), dtype=np.uint8)
        img[:145] = [180, 200, 220]
        img[145:] = [90, 85, 80]
        img[145:, 210:350] = [60, 60, 65]
        frame = {c: img for c in SURROUND_CAMS}
        ego = {
            "command": [0.0, 1.0, 0.0, 0.0],
            "velocity": [8.0, 0.0],
            "acceleration": [0.0, 0.0],
            "history": [[-16.0, 0.0, 0.0], [-12.0, 0.0, 0.0], [-8.0, 0.0, 0.0], [-4.0, 0.0, 0.0]],
        }
        self.open()
        p, extra, _rec = self.step([frame], ego)
        return {
            "state": "loaded",
            **self.info,
            "input": "synthetic 4 past CAM_FRONT + 6 surround 560x315 cameras, 8 m/s straight",
            "trajectory": p.trajectory[0].tolist(),
            "extra": extra,
            "command": legacy_single_command(p.trajectory),
        }


if __name__ == "__main__":
    run(MindDriverAdapter)
