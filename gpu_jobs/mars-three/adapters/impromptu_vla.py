"""Impromptu-VLA 3B (Chi, Gao, Liu et al., arXiv 2505.23757), official 3B_AD_finetune (Base+Impromptu+nuScenes) adapter.

Official code: ahydchh/Impromptu-VLA @84f0f851 (Apache-2.0):
  - train/Qwen2_5-VL/example/3B_full_QA_train_bs8_b2.yaml (image_max_pixels: 262144, qwen2_vl template, 2 epochs)
  - nuscenes_train.json / nuscenes_test.json (28,130 train / 6,019 test prompts, single CAM_FRONT, 0.5 s ego history)
  - neuroncap_evaluation/Impromptu/inference/server.py (format_ego_status without steering angle, extract_trajectory)

Official weights: aaaaaap/ImpromptuVLAModel (Hugging Face, 3B_AD_finetune/):
  - model-00001-of-00002.safetensors (4,997,750,760 B)
  - model-00002-of-00002.safetensors (2,511,587,184 B)
  - 824/824 checkpoint tensors (+ tied lm_head.weight = 825 state_dict entries), 3,754,622,976 params (3.75B).
  - Stored as BF16 on disk; loaded directly into FP16 (no BF16, no FlashAttention; PyTorch SDPA).

Inputs (camera + ego status only; command-free, no LiDAR, no target/goal/route points):
  - Single nuScenes CAM_FRONT (nuscenes_rig_cam("CAM_FRONT", 0.5) -> 800x450; resized by Qwen2VLImageProcessor with
    max_pixels=262144 to 672x364 / grid [1, 26, 48] = 312 visual tokens, identical to native 1600x900).
  - 4 history frames (1.5 s at 0.5 s intervals: t-1.5s .. t-0.0s) of ego-frame [x, y] (x forward, y left),
    body acceleration (X, Y m/s^2), and scalar speed (m/s). Steering angle is omitted as in official closed-loop
    server.py (never invented). No navigation/turn command is read (0/28,130 training samples contain a command).

Output:
  - 6 NAVSIM ego FLU [x, y] waypoints at 0.5 s intervals (PlanSpec(poses=6, dt=0.5, fields="xy")), parsed from
    <PLANNING>...[x1, y1], ..., [x6, y6]</PLANNING> with upstream extract_trajectory() and tangent-derived headings.

Precision & VRAM:
  - Pure FP16 weights with SDPA attention (no BF16, no FlashAttention; RoPE inv_freq buffers stay FP32).
  - Measured 9.68 GB peak RSS on CPU; expected ~8.5-9.5 GB peak VRAM on a 16 GB T4.

Isolated deps:
  - Pins transformers==4.49.0 (matching config.json transformers_version 4.49.0.dev0) + tokenizers, huggingface-hub,
    safetensors, accelerate, and light deps into cache/pydeps/impromptu_vla without touching torch or numpy.

Deviations from upstream (none changes a weight):
  1. Loaded in FP16 with PyTorch SDPA instead of BF16 / FlashAttention / vLLM so it runs natively on a 16 GB T4.
  2. Greedy decoding (do_sample=False, repetition_penalty=1.05, max_new_tokens=192, use_cache=True), matching
     generation_config.json (top_k=1, repetition_penalty=1.05) deterministically.
  3. Instantiates Qwen2VLImageProcessor + AutoTokenizer + Qwen2_5_VLProcessor directly because
     preprocessor_config.json records image_processor_type="Qwen2_5_VLImageProcessor" from 4.49.0.dev0 while
     transformers==4.49.0 maps qwen2_5_vl to Qwen2VLImageProcessor.
"""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import plan as plan_mod
import pinned_fetch as provenance
import registry
from adapters.base import Adapter, run

SPEC = registry.get("impromptu_vla")
CKPT_SUBDIR = "3B_AD_finetune"
IMAGE_MAX_PIXELS = 262144  # train/Qwen2_5-VL/example/3B_full_QA_train_bs8_b2.yaml
NUM_HISTORY = 4            # 1.5 s at 0.5 s intervals (t-1.5s .. t-0.0s)
NUM_FUTURE = 6             # 3.0 s at 0.5 s intervals
MAX_NEW_TOKENS = 192
REPETITION_PENALTY = 1.05
VISION_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"

IMPROMPTU_VLA_DEPS = (
    "transformers==4.49.0",
    "tokenizers==0.21.4",
    "huggingface-hub==0.30.2",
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
)
DEPS_SENTINEL = ".impromptu_vla_deps_v1"

_TRAJ_RE = re.compile(r"\[([\-\d\.]+),\s*([\-\d\.]+)\]")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_deps(deps_dir: Path) -> Path:
    """Install pinned transformers==4.49.0 + inference deps into an isolated folder without touching torch or numpy."""
    deps_dir = Path(deps_dir).resolve()
    sentinel = deps_dir / DEPS_SENTINEL
    if sentinel.is_file():
        return deps_dir
    before_torch = torch.__version__
    deps_dir.mkdir(parents=True, exist_ok=True)
    if importlib.util.find_spec("pip") is not None:
        run([
            sys.executable, "-m", "pip", "install", "--quiet",
            "--only-binary=tokenizers,safetensors,regex", "--no-deps",
            "--target", str(deps_dir),
            *IMPROMPTU_VLA_DEPS,
        ])
    elif shutil.which("uv") is not None:
        run([
            "uv", "pip", "install", "--python", sys.executable,
            "--no-deps", "--target", str(deps_dir),
            *IMPROMPTU_VLA_DEPS,
        ])
    else:
        raise RuntimeError("impromptu_vla: neither pip nor uv is available to install isolated pydeps")
    if torch.__version__ != before_torch:
        raise RuntimeError(f"impromptu_vla: torch changed {before_torch} -> {torch.__version__}; refusing")
    sentinel.write_text("\n".join(IMPROMPTU_VLA_DEPS) + "\n")
    return deps_dir


def _prepend_path(p: Path) -> None:
    s = str(Path(p).resolve())
    if s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)


def extract_trajectory(answer: str, n_steps: int = NUM_FUTURE) -> list[list[float]]:
    """Official upstream trajectory parser (neuroncap_evaluation/Impromptu/inference/server.py)."""
    matches = _TRAJ_RE.findall(answer or "")
    traj: list[list[float]] = []
    for xs, ys in matches:
        try:
            x, y = float(xs), float(ys)
        except ValueError:
            continue
        if math.isfinite(x) and math.isfinite(y):
            traj.append([x, y])
    if not traj:
        return [[0.0, 0.0] for _ in range(n_steps)]
    if len(traj) < n_steps:
        traj = traj + [list(traj[-1]) for _ in range(n_steps - len(traj))]
    return traj[:n_steps]


def build_prompt(ego: dict) -> str:
    """Build the exact Impromptu-VLA nuScenes planning user prompt from Range ego state.

    Matches nuscenes_train.json / nuscenes_test.json prompt structure and official closed-loop server.py
    format_ego_status() (omitting steering angle rather than inventing one). Positive x is forward, positive y is left.
    """
    raw_hist = ego.get("history") or [[0.0, 0.0, 0.0]]
    hist = list(raw_hist)[-NUM_HISTORY:]
    n = len(hist)
    can_frames = list(ego.get("can_bus_frames") or [])[-n:]

    cur_v = ego.get("velocity", (0.0, 0.0))
    cur_a = ego.get("acceleration", (0.0, 0.0))
    if len(can_frames) < n:
        fallback = {"vel": [float(cur_v[0]), float(cur_v[1])], "acc": [float(cur_a[0]), float(cur_a[1])]}
        can_frames = [fallback] * (n - len(can_frames)) + can_frames

    time_period = (n - 1) * 0.5
    header = (
        "You are an autonomous driving agent. You have access to a front view camera image of a vehicle <image>. "
        "Your task is to do your best to predict future waypoints for the vehicle over the next 3 timesteps, "
        "given the vehicle's intent inferred from the images."
        f"Provided are the previous ego vehicle status recorded over the last {time_period:.1f} seconds "
        "(at 0.5-second intervals). This includes the x and y coordinates of the ego vehicle. "
        "Positive x means forward direction while positive y means leftwards. "
        "The data is presented in the format [x, y]:."
    )

    parts: list[str] = []
    for i, (pose, can) in enumerate(zip(hist, can_frames)):
        offset = (n - 1 - i) * 0.5
        x, y = float(pose[0]), float(pose[1])
        vx, vy = float(can["vel"][0]), float(can["vel"][1])
        ax, ay = float(can["acc"][0]), float(can["acc"][1])
        speed = math.hypot(vx, vy)
        parts.append(
            f"(t-{offset:.1f}s) [{x:.2f}, {y:.2f}], "
            f"Acceleration: X {ax:.2f}, Y {ay:.2f} m/s^2, "
            f"Velocity: {speed:.2f} m/s"
        )
    return header + ", ".join(parts)


def build_inputs(frames: list[dict], ego: dict) -> dict:
    """Build weight-free inputs from the rendered nuScenes CAM_FRONT frame and ego status history."""
    if not frames or "cam_f0" not in frames[-1]:
        raise ValueError("impromptu_vla: expected cam_f0 in frames[-1]")
    img = np.asarray(frames[-1]["cam_f0"])
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"impromptu_vla: expected (H, W, 3) RGB image, got {img.shape}")
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(img, mode="RGB")
    prompt = build_prompt(ego)
    return {
        "image": pil_img,
        "prompt": prompt,
        "command": [float(c) for c in ego.get("command", [0.0, 1.0, 0.0, 0.0])],
    }


def _check_known_shas(ckpt_root: Path) -> None:
    for ws in SPEC.weights:
        for rel, expected in ws.known_sha256:
            p = ckpt_root / rel
            if not p.is_file():
                raise FileNotFoundError(f"impromptu_vla: missing weight file {p}")
            got = _sha256(p)
            if got != expected:
                raise RuntimeError(f"impromptu_vla: sha256 mismatch for {rel}: got {got}, expected {expected}")


def load_models(ckpt_root: Path, deps_dir: Path, device: str = "cpu", check_sha: bool = False) -> tuple[dict, dict]:
    """Load official Qwen2.5-VL-3B Impromptu-VLA 3B_AD_finetune weights in FP16 with SDPA (no BF16, no FlashAttn)."""
    ckpt_root = Path(ckpt_root).resolve()
    ckpt_dir = ckpt_root / CKPT_SUBDIR if (ckpt_root / CKPT_SUBDIR / "config.json").is_file() else ckpt_root
    if check_sha:
        _check_known_shas(ckpt_dir.parent if ckpt_dir.name == CKPT_SUBDIR else ckpt_root)

    _prepend_path(deps_dir)
    import transformers
    from transformers import (
        AutoTokenizer,
        Qwen2_5_VLForConditionalGeneration,
        Qwen2_5_VLProcessor,
        Qwen2VLImageProcessor,
    )

    img_proc = Qwen2VLImageProcessor.from_pretrained(
        str(ckpt_dir), max_pixels=IMAGE_MAX_PIXELS, local_files_only=True
    )
    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir), local_files_only=True)
    chat_template = json.loads((ckpt_dir / "chat_template.json").read_text())["chat_template"]
    processor = Qwen2_5_VLProcessor(
        image_processor=img_proc, tokenizer=tokenizer, chat_template=chat_template
    )

    index_path = ckpt_dir / "model.safetensors.index.json"
    expected_keys = set(json.loads(index_path.read_text())["weight_map"].keys())

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(ckpt_dir),
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model.config.use_cache = True
    # Deterministic greedy decoding (matches generation_config.json top_k=1, repetition_penalty=1.05)
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    model.generation_config.repetition_penalty = REPETITION_PENALTY
    model.eval()
    if device != "cpu":
        model.to(device)
    gc.collect()

    sd_keys = set(model.state_dict().keys())
    missing = sorted(expected_keys - sd_keys)
    # tie_word_embeddings=true adds lm_head.weight tied to model.embed_tokens.weight
    unexpected = sorted(sd_keys - expected_keys - {"lm_head.weight"})
    if missing or unexpected:
        raise RuntimeError(
            f"impromptu_vla: weight key mismatch: missing={len(missing)} {missing[:5]}, "
            f"unexpected={len(unexpected)} {unexpected[:5]}"
        )
    bf16_params = [n for n, p in model.named_parameters() if p.dtype == torch.bfloat16]
    bf16_bufs = [n for n, b in model.named_buffers() if b.dtype == torch.bfloat16]
    if bf16_params or bf16_bufs:
        raise RuntimeError(f"impromptu_vla: BF16 tensors found: params={bf16_params[:3]} bufs={bf16_bufs[:3]}")

    n_params = sum(p.numel() for p in model.parameters())
    info = {
        "weights_matched": f"{len(expected_keys)}/{len(expected_keys)}",
        "state_dict_tensors": len(sd_keys),
        "params": n_params,
        "dtype": "float16",
        "attn_implementation": "sdpa",
        "transformers_version": transformers.__version__,
        "image_max_pixels": IMAGE_MAX_PIXELS,
        "device": device,
        "command_free": True,
    }
    bundle = {"model": model, "processor": processor, "device": device}
    return bundle, info


def run_forward(bundle: dict, inputs: dict, max_new_tokens: int = MAX_NEW_TOKENS) -> tuple[torch.Tensor, dict]:
    """Run one deterministic FP16 SDPA autoregressive generation and parse 6 [x, y] FLU waypoints."""
    model = bundle["model"]
    processor = bundle["processor"]
    device = bundle["device"]

    chat = processor.tokenizer.apply_chat_template(
        [{"role": "user", "content": inputs["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    chat = chat.replace("<image>", VISION_PLACEHOLDER, 1)
    proc_inputs = processor(text=[chat], images=[inputs["image"]], return_tensors="pt")
    if device != "cpu":
        proc_inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in proc_inputs.items()}

    prompt_len = int(proc_inputs["input_ids"].shape[1])
    with torch.no_grad():
        gen_ids = model.generate(
            **proc_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=REPETITION_PENALTY,
            use_cache=True,
        )
    new_tokens = gen_ids[0, prompt_len:]
    text = processor.tokenizer.decode(new_tokens, skip_special_tokens=True)
    xy = extract_trajectory(text, n_steps=NUM_FUTURE)
    traj = torch.tensor(xy, dtype=torch.float32)  # (6, 2)
    extra = {
        "generated_text": text,
        "generated_tokens": int(new_tokens.numel()),
        "prompt_tokens": prompt_len,
        "image_grid_thw": proc_inputs["image_grid_thw"][0].tolist(),
        "parsed_points": len(_TRAJ_RE.findall(text)),
    }
    return traj, extra


class ImpromptuVlaAdapter(Adapter):
    def setup(self) -> None:
        repo = self.cache / "repos" / self.rover
        provenance.ensure_repo(repo, self.spec.repo, self.spec.repo_sha)
        ensure_deps(self.cache / "pydeps" / self.rover)
        provenance.ensure_weights(self.cache / "weights", self.spec.weights)

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt_root = self.cache / "weights" / "impromptu_vla"
        deps_dir = self.cache / "pydeps" / self.rover
        bundle, info = load_models(ckpt_root, deps_dir, device=self.device, check_sha=False)
        self.model = bundle
        self.info = info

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
        """MODE=single: one forward on a synthetic 800x450 front frame at 8 m/s straight."""
        img = np.zeros((450, 800, 3), dtype=np.uint8)
        img[:210] = [180, 200, 220]
        img[210:] = [90, 85, 80]
        img[210:, 325:475] = [60, 60, 65]
        ego = {
            "command": [0.0, 1.0, 0.0, 0.0],
            "velocity": [8.0, 0.0],
            "acceleration": [0.0, 0.0],
            "history": [[-12.0, 0.0, 0.0], [-8.0, 0.0, 0.0], [-4.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            "can_bus_frames": [{"vel": [8.0, 0.0], "acc": [0.0, 0.0]}] * 4,
        }
        p, extra, _rec = self.step([{"cam_f0": img}], ego)
        return {
            "state": "loaded",
            **self.info,
            "input": "synthetic 800x450 CAM_FRONT, 1.5 s ego history at 8 m/s straight (command-free)",
            "trajectory": p.trajectory[0].tolist(),
            "extra": extra,
        }
