"""NoRD (CVPR 2026, arXiv:2602.21172), Data-Efficient Vision-Language-Action Model without Reasoning.

Official code: Applied-Intuition-Open-Source/nord (Apache-2.0) @a41506e4ed89906e1e5866d6c8c85d813abe2698.
Official weights: Hugging Face AppliedIntuitionResearch/nord (CC-BY-NC-SA-4.0, 8.15 GB safetensors + vocab.pkl).

Official NAVSIM inference path (nord/navsim_agent.py & nord/tokenizer.py) -> this adapter:
  images   3 front NAVSIM cameras in order [cam_l0 (front left), cam_f0 (front), cam_r0 (front right)].
  ego      past 1.5 s trajectory encoded via KDiscTokenizer into 3 TRAJ_XXXX tokens, current [vx, vy] m/s,
           current [ax, ay] m/s^2, driving command ('left' / 'straight' / 'right').
  output   8 discrete TRAJ_XXXX tokens decoded by KDiscTokenizer.decode() into 40 [x, y, heading] poses
           at 10 Hz (t = 0.1 .. 4.0 s) in the NAVSIM ego frame (+x forward, +y left).

Deviations from upstream (none changes a weight):
  1. Uses Hugging Face transformers (Qwen2_5_VLForConditionalGeneration) in FP16 with PyTorch SDPA instead
     of vLLM BF16, so it runs natively on a 16 GB T4 (~9-10.5 GB VRAM) with no BF16 and no FlashAttention.
  2. Replaces vLLM guided_regex with a transformers LogitsProcessor constraining generation to the exact
     8-token format (TRAJ_XXXX space)^7 TRAJ_XXXX (each TRAJ_XXXX is a single vocab token 151665..153712).
  3. Non-overlapping Conv3d patch embedding accelerated as an equivalent GEMM using the same weights.
  4. Greedy decoding (do_sample=False) for deterministic Mars laps.
  5. Isolated deps in cache/pydeps/nord (never touches torch or numpy).
"""

from __future__ import annotations

import gc
import importlib.util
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

SPEC = registry.get("nord")
CAMERA_NAMES = ("cam_l0", "cam_f0", "cam_r0")
IMAGE_MAX_PIXELS = int(os.environ.get("NORD_IMAGE_MAX_PIXELS", "262144"))
NUM_FUTURE_10HZ = 40

SYSTEM_PROMPT = (
    "You are an expert driver. The current position [x, y, yaw] of the vehicle is [0, 0, 0].\n"
    "Input:\n"
    "- 3 frames of multi-view images collected from the ego-vehicle at the present timestep. "
    "The images are in the order: 1. front left, 2. front, 3. front right.\n"
    "- 3 tokens of past 1.5 seconds trajectory\n"
    "- Current speed [x, y] m/s\n"
    "- Current acceleration [x, y] m/s^2\n"
    "- High level driving command (left, right, straight)\n"
    "Given the inputs, predict the optimal 4-second future trajectory at 10Hz containing exactly 8 tokens. "
    "Output format is raw text."
)

NORD_DEPS = (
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
            "--target", str(deps_dir), *NORD_DEPS,
        ]
        subprocess.run(cmd, check=True)
        marker.write_text("ok\n")
    s = str(deps_dir)
    if s not in sys.path:
        sys.path.insert(0, s)
    return deps_dir


def command_to_nord(command: list[float] | tuple[float, ...]) -> str:
    if not command:
        return "straight"
    idx = int(np.argmax(np.asarray(command[:4], dtype=np.float64)))
    return {0: "left", 1: "straight", 2: "right"}.get(idx, "straight")


def interpolate_to_10hz(traj_2hz: np.ndarray) -> np.ndarray:
    """Exact match to NordNavsimAgent._interpolate_to_10hz."""
    if len(traj_2hz) < 2:
        return traj_2hz
    t_2hz = np.arange(len(traj_2hz)) * 0.5
    t_10hz = np.arange(0.0, t_2hz[-1] + 1e-6, 0.1)
    x = np.interp(t_10hz, t_2hz, traj_2hz[:, 0])
    y = np.interp(t_10hz, t_2hz, traj_2hz[:, 1])
    h_interp = np.interp(t_10hz, t_2hz, np.unwrap(traj_2hz[:, 2]))
    h = np.arctan2(np.sin(h_interp), np.cos(h_interp))
    return np.stack([x, y, h], axis=1).astype(np.float32)


def encode_past_tokens(history: list | None, kdisc_tokenizer) -> list[int] | None:
    """Encode 4 ego history poses (2 Hz) to 3 K-Disc token IDs in the local frame of the earliest pose."""
    if kdisc_tokenizer is None or not history or len(history) < 2:
        return None
    poses_2hz = np.asarray(history[-4:], dtype=np.float32)
    if poses_2hz.ndim != 2 or poses_2hz.shape[1] < 3:
        return None
    origin = poses_2hz[0]
    cos_h, sin_h = float(np.cos(-origin[2])), float(np.sin(-origin[2]))
    rel = []
    for p in poses_2hz:
        dx, dy = float(p[0] - origin[0]), float(p[1] - origin[1])
        x_loc = dx * cos_h - dy * sin_h
        y_loc = dx * sin_h + dy * cos_h
        h_loc = float(np.arctan2(np.sin(p[2] - origin[2]), np.cos(p[2] - origin[2])))
        rel.append([x_loc, y_loc, h_loc])
    traj_10hz = interpolate_to_10hz(np.asarray(rel, dtype=np.float32))
    try:
        return kdisc_tokenizer.encode(traj_10hz) or None
    except Exception:
        return None


def format_past_tokens(token_ids: list[int] | None) -> str:
    if not token_ids:
        return "TRAJ_0000 TRAJ_0000 TRAJ_0000"
    ids = (list(token_ids) + [0, 0, 0])[:3]
    return " ".join(f"TRAJ_{int(tid):04d}" for tid in ids)


def parse_traj_tokens(text: str) -> tuple[list[int], bool]:
    matches = re.findall(r"TRAJ_(\d{4})", text)
    ok = len(matches) >= 8
    ids = [max(0, min(2047, int(m))) for m in matches[:8]]
    if len(ids) < 8:
        ids = ids + [0] * (8 - len(ids))
    return ids, ok


def build_inputs(frames: list[dict], ego: dict, kdisc_tokenizer=None) -> dict:
    if not frames:
        raise ValueError("nord: expected at least one frame")
    last = frames[-1]
    images: list[Image.Image] = []
    for key in CAMERA_NAMES:
        if key not in last:
            raise ValueError(f"nord: missing {key} in frames[-1]")
        arr = np.asarray(last[key])
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"nord: expected (H, W, 3) RGB for {key}, got {arr.shape}")
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        images.append(Image.fromarray(arr, mode="RGB"))

    vel = ego.get("velocity", (0.0, 0.0))
    acc = ego.get("acceleration", (0.0, 0.0))
    cmd = command_to_nord(ego.get("command", [0.0, 1.0, 0.0, 0.0]))
    past_ids = encode_past_tokens(ego.get("history"), kdisc_tokenizer)
    past_str = format_past_tokens(past_ids)
    user_text = (
        f"Past 1.5 seconds trajectory: {past_str}\n"
        f"Current [x, y] velocity: [{float(vel[0]):.3f}, {float(vel[1]):.3f}] m/s\n"
        f"Current [x, y] acceleration: [{float(acc[0]):.3f}, {float(acc[1]):.3f}] m/s^2\n"
        f"Driving command: {cmd}"
    )
    return {
        "images": images,
        "system_prompt": SYSTEM_PROMPT,
        "user_text": user_text,
        "driving_command": cmd,
        "past_token_ids": past_ids,
    }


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


def _load_kdisc_tokenizer(repo_dir: Path, vocab_path: Path):
    spec = importlib.util.spec_from_file_location("nord_kdisc_tokenizer", str(repo_dir / "nord" / "tokenizer.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.KDiscTokenizer.from_vocab_file(str(vocab_path))


def _build_guided_processor(hf_tokenizer, prompt_len: int):
    """Constrain generation to: TRAJ_XXXX (' ' TRAJ_XXXX){7} <eos>, matching vLLM guided_regex."""
    vocab = hf_tokenizer.get_vocab()
    traj_ids = [vocab[f"TRAJ_{i:04d}"] for i in range(2048) if f"TRAJ_{i:04d}" in vocab]
    space_ids = hf_tokenizer.encode(" ", add_special_tokens=False)
    eos_id = hf_tokenizer.eos_token_id
    if len(traj_ids) < 2048 or len(space_ids) != 1 or eos_id is None:
        return None
    space_id = space_ids[0]
    traj_tensor = torch.tensor(traj_ids, dtype=torch.long)

    class _TrajLogitsProcessor:
        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
            step = int(input_ids.shape[1]) - prompt_len
            mask = torch.full_like(scores, float("-inf"))
            if step < 15:
                if step % 2 == 0:
                    idx = traj_tensor.to(scores.device)
                    mask[:, idx] = scores[:, idx]
                else:
                    mask[:, space_id] = scores[:, space_id]
            else:
                mask[:, eos_id] = scores[:, eos_id]
            return mask

    return _TrajLogitsProcessor()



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


def load_models(repo_dir: Path, ckpt_root: Path, deps_dir: Path, device: str = "cpu") -> tuple[dict, dict]:
    ensure_deps(deps_dir)
    from transformers import Qwen2_5_VLForConditionalGeneration

    dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
    vocab_path = ckpt_root / "vocab.pkl"
    if not vocab_path.is_file():
        vocab_path = repo_dir / "nord" / "data" / "vocab.pkl"
    kdisc = _load_kdisc_tokenizer(repo_dir, vocab_path)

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
        "model": "NoRD (Qwen2.5-VL-3B + K-Disc 2048-token trajectory tokenizer, transformers FP16)",
        "checkpoint": str(ckpt_root),
        "vocab": str(vocab_path),
        "params": n_params,
        "device": device,
        "dtype": str(dtype),
    }
    return {
        "model": model,
        "processor": processor,
        "kdisc": kdisc,
        "device": device,
        "dtype": dtype,
    }, info


def run_forward(bundle: dict, inputs: dict) -> tuple[torch.Tensor, dict]:
    model = bundle["model"]
    processor = bundle["processor"]
    kdisc = bundle["kdisc"]
    device = bundle["device"]
    images = inputs["images"]

    messages = [
        {"role": "system", "content": inputs["system_prompt"]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": images[0]},
                {"type": "image", "image": images[1]},
                {"type": "image", "image": images[2]},
                {"type": "text", "text": inputs["user_text"]},
            ],
        },
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    proc = processor(text=[text], images=images, return_tensors="pt", padding=True)
    proc = {k: v.to(device) if torch.is_tensor(v) else v for k, v in proc.items()}
    in_len = int(proc["input_ids"].shape[1])

    gen_kw = dict(do_sample=False, max_new_tokens=16, use_cache=True)
    guided = _build_guided_processor(getattr(processor, "tokenizer", None), in_len) if hasattr(processor, "tokenizer") else None
    if guided is not None:
        gen_kw["logits_processor"] = [guided]

    with torch.no_grad():
        gen = model.generate(**proc, **gen_kw)
    raw_text = processor.batch_decode(gen[:, in_len:], skip_special_tokens=True)[0].strip()
    token_ids, ok = parse_traj_tokens(raw_text)
    poses = kdisc.decode(token_ids)  # (40, 3) float32 at 10 Hz
    traj = torch.tensor(poses, dtype=torch.float32).unsqueeze(0)  # (1, 40, 3)
    return traj, {
        "parsed_ok": ok,
        "token_ids": token_ids,
        "raw_text": raw_text[:160],
        "driving_command": inputs["driving_command"],
    }


class NordAdapter(Adapter):
    rover = "nord"

    def setup(self) -> None:
        ensure_deps(Path(os.environ.get("NORD_DEPS", str(self.cache / "pydeps" / self.rover))))
        provenance.ensure_repo(self.cache / "repos" / "nord", SPEC.repo, SPEC.repo_sha)
        if not os.environ.get("NORD_CKPT"):
            provenance.ensure_weights(self.cache / "weights", SPEC.weights)

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        repo_dir = self.cache / "repos" / "nord"
        ckpt_root = Path(os.environ.get("NORD_CKPT", str(self.cache / "weights" / "nord")))
        deps_dir = Path(os.environ.get("NORD_DEPS", str(self.cache / "pydeps" / self.rover)))
        self.model, self.info = load_models(repo_dir, ckpt_root, deps_dir, device=self.device)

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        kdisc = self.model.get("kdisc") if isinstance(self.model, dict) else None
        return build_inputs(frames, ego, kdisc_tokenizer=kdisc)

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return run_forward(self.model, inputs)

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        traj = raw.detach().float().cpu()
        if traj.ndim == 2:
            traj = traj.unsqueeze(0)
        return plan_mod.Plan(trajectory=traj, dt=self.spec.plan.dt, frame="navsim_ego")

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
        }
        self.open()
        p, extra, _rec = self.step([{"cam_l0": img, "cam_f0": img, "cam_r0": img}], ego)
        return {
            "state": "loaded",
            **self.info,
            "input": "synthetic 3x 672x384 front cameras, 1.5 s history at 8 m/s straight",
            "trajectory": p.trajectory[0].tolist(),
            "extra": extra,
            "command": legacy_single_command(p.trajectory),
        }


if __name__ == "__main__":
    run(NordAdapter)
