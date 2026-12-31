"""AutoVLA (NAVSIM PDMS 89.1), Qwen2.5-VL-3B vision-language-action model with a 2048-token action codebook.

Official code: ucla-mobility/AutoVLA @ba34eed74ce6729e7986592d0e66cbaca397b4fa.
Official weights: Hugging Face Zewei-Zhou/AutoVLA AutoVLA_PDMS_89.ckpt (16,292,664,780 B, sha256 58246773...).
Base processor/tokenizer/config: Qwen/Qwen2.5-VL-3B-Instruct @66285546d2b821cf421d4f5eb2576359d3770cd3 (small files only;
the checkpoint holds every model tensor, so the base weights are not downloaded).

Official NAVSIM path (navsim/scripts/evaluation/run_autovla_agent_pdm_score_evaluation.sh, config
qwen2.5-vl-3B-nuplan-grpo-cot.yaml, models/autovla.py get_prompt/predict) -> this adapter:
  cameras   front (cam_f0), front-left (cam_l0), front-right (cam_r0), each 4 sequential frames at 2 Hz
            (NAVSIM 0.5 s frames), passed as videos, min/max pixels 109760.
  text      speed and acceleration magnitudes plus "The driving instruction is: {instruction}." with
            instruction = turn left / keep forward / turn right / unknown from the turn command.
  prompt    use_cot: true (the GRPO config used for the NAVSIM evaluation), CoT system prompt.
  model     Qwen2.5-VL-3B + 2048 <action_i> tokens, FP16 on CUDA, FP32 on CPU (no BF16; BF16 checkpoint tensors
            are cast on load). generate: sampling temperature 0.01, top_k 0, top_p 1.0, max_length 2048.
  output    generated action tokens -> codebook -> rollout, poses at 0.5 s with heading; first 10 poses.
CPU check: the 16.3 GB checkpoint does not fit RAM, so on CPU a tiny random-init model of the same architecture
(2 language layers, 2 vision blocks) is used unless AUTOVLA_FULL_CPU=1.
"""

from __future__ import annotations

import importlib.util
import os
import pickle
import shutil
import subprocess
import sys
import types
import urllib.request
from pathlib import Path

import numpy as np
import torch

import pinned_fetch
from adapters.base import Adapter, legacy_single_command

REPO = "https://github.com/ucla-mobility/AutoVLA.git"
REPO_SHA = "ba34eed74ce6729e7986592d0e66cbaca397b4fa"
CKPT_FILE = "AutoVLA_PDMS_89.ckpt"
CKPT_BYTES = 16292664780
BASE_REPO = "Qwen/Qwen2.5-VL-3B-Instruct"
BASE_REV = "66285546d2b821cf421d4f5eb2576359d3770cd3"
BASE_FILES = ("config.json", "generation_config.json", "preprocessor_config.json", "tokenizer.json",
              "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.json")
CODEBOOK = "codebook_cache/agent_vocab.pkl"
ACTION_TOKENS = 2048
ACTION_START_ID = 151665
CAMS = ("cam_f0", "cam_l0", "cam_r0")
HIST = 4
POSES = 10
PIXELS = 109760
INSTRUCTIONS = {0: "turn left", 1: "keep forward", 2: "turn right", 3: "unknown"}

DEPS = ("transformers==4.49.0", "tokenizers==0.21.1", "qwen-vl-utils==0.0.10", "huggingface_hub<1.0",
        "regex", "pyyaml", "tqdm", "safetensors", "packaging", "filelock", "requests", "numpy")
DEPS_MARKER = ".autovla_deps_v1"


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def _install(deps_dir: Path, pkgs, idx=()) -> None:
    if importlib.util.find_spec("pip") is not None:
        cmd = [sys.executable, "-m", "pip", "install"]
    elif shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--python", sys.executable]
    else:
        raise RuntimeError("neither pip nor uv available")
    subprocess.run([*cmd, "--quiet", "--no-deps", "--target", str(deps_dir), *idx, *pkgs], check=True)


def ensure_deps(deps_dir: Path) -> str:
    deps_dir = Path(deps_dir)
    marker = deps_dir / DEPS_MARKER
    if not marker.is_file():
        deps_dir.mkdir(parents=True, exist_ok=True)
        _install(deps_dir, list(DEPS))
        tv = "torchvision==0.29.2+cpu" if torch.version.cuda is None else "torchvision==0.29.2"
        idx = ["--index-url", "https://download.pytorch.org/whl/cpu"] if torch.version.cuda is None else []
        _install(deps_dir, [tv], idx)
        for d in deps_dir.iterdir():
            if d.name == "torch" or d.name.startswith(("torch-", "nvidia", "cuda")):
                shutil.rmtree(d) if d.is_dir() else d.unlink()
        marker.write_text("ok\n")
    p = str(deps_dir)
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)
    return p


def ensure_base(folder: Path) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in BASE_FILES:
        dst = folder / name
        if dst.is_file() and dst.stat().st_size > 0:
            continue
        url = f"https://huggingface.co/{BASE_REPO}/resolve/{BASE_REV}/{name}"
        tmp = dst.with_suffix(dst.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dst)
    return folder


def ensure_weights(folder: Path) -> Path:
    folder = Path(folder)
    for path in (folder / CKPT_FILE, folder / "autovla" / CKPT_FILE):
        if path.is_file() and path.stat().st_size == CKPT_BYTES:
            return path
    raise FileNotFoundError(
        f"AutoVLA weight missing or not {CKPT_BYTES} bytes under {folder}. "
        "Run ROVER=autovla bash gpu_jobs/mars-three/download_weights.sh first."
    )


def _stub_lightning() -> None:
    if "pytorch_lightning" not in sys.modules:
        try:
            importlib.import_module("pytorch_lightning")
        except ImportError:
            m = types.ModuleType("pytorch_lightning")
            m.LightningModule = torch.nn.Module
            sys.modules["pytorch_lightning"] = m


def _random_init(model: torch.nn.Module) -> None:
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, prm in model.named_parameters():
            if "norm" in name.lower() and name.endswith("weight"):
                prm.fill_(1.0)
            elif name.endswith("bias"):
                prm.zero_()
            else:
                prm.normal_(0.0, 0.02, generator=gen)
        for _, buf in model.named_buffers():
            if buf.is_floating_point() and not torch.isfinite(buf.float()).all():
                buf.zero_()


def load_model(repo: Path, base: Path, ckpt: Path | None, device: str):
    from transformers import AutoProcessor, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

    _stub_lightning()
    repo = str(repo)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from models.action_tokenizer import ActionTokenizer

    tiny = device == "cpu" and os.environ.get("AUTOVLA_FULL_CPU") != "1"
    cfg = Qwen2_5_VLConfig.from_pretrained(str(base))
    cfg._attn_implementation = "sdpa"
    if tiny:
        cfg.num_hidden_layers = 2
        cfg.vision_config.depth = 2
        cfg.vision_config.fullatt_block_indexes = [1]
    proc = AutoProcessor.from_pretrained(str(base), use_fast=False)
    model_config = {"tokens": {"action_start_id": ACTION_START_ID}, "codebook_cache_path": str(Path(repo) / CODEBOOK)}
    action_tok = ActionTokenizer(proc.tokenizer, model_config=model_config)
    if int(action_tok.code_book.shape[0]) != ACTION_TOKENS:
        raise RuntimeError(f"unexpected codebook size {tuple(action_tok.code_book.shape)}")

    dtype = torch.float16 if device == "cuda" else torch.float32
    if tiny:
        model = Qwen2_5_VLForConditionalGeneration(cfg)
        model.resize_token_embeddings(len(proc.tokenizer))
        _random_init(model)
        loaded = "tiny random-init (CPU)"
        matched = "n/a"
    else:
        if ckpt is None:
            raise FileNotFoundError("AutoVLA checkpoint required")
        model = Qwen2_5_VLForConditionalGeneration(cfg)
        model.resize_token_embeddings(len(proc.tokenizer))
        saved = torch.load(str(ckpt), map_location="cpu", weights_only=False, mmap=True)
        sd = saved["state_dict"] if isinstance(saved, dict) and "state_dict" in saved else saved
        own = model.state_dict()
        new = {}
        for k, v in sd.items():
            kk = k
            for pre in ("autovla.", "vlm."):
                if kk.startswith(pre):
                    kk = kk[len(pre):]
            if kk in own:
                new[kk] = v.to(dtype) if v.is_floating_point() else v
        missing = [k for k in own if k not in new]
        tied = {"lm_head.weight"}
        missing_real = [k for k in missing if k not in tied]
        if missing_real:
            raise RuntimeError(f"AutoVLA checkpoint missing {len(missing_real)} tensors, e.g. {missing_real[:5]}")
        model.load_state_dict(new, strict=False)
        matched = f"{len(new)}/{len(own)}"
        loaded = "real Zewei-Zhou/AutoVLA AutoVLA_PDMS_89"
        del saved, sd, new
    model.to(device=device, dtype=dtype).eval().requires_grad_(False)
    info = {
        "model": "AutoVLA (Qwen2.5-VL-3B + 2048 action tokens)",
        "params": int(sum(p.numel() for p in model.parameters())),
        "weights": loaded,
        "checkpoint_tensors": matched,
        "dtype": str(dtype),
        "tiny": tiny,
    }
    return (model, proc, action_tok, tiny), info


def instruction_of(command) -> str:
    cmd = [float(x) for x in (command or [0.0, 1.0, 0.0, 0.0])][:4]
    return INSTRUCTIONS[int(np.argmax(cmd))] if any(cmd) else INSTRUCTIONS[1]


def build_messages(videos: dict, velocity, acceleration, command):
    from PIL import Image

    def mag(v):
        v = np.asarray(v, dtype=np.float64).reshape(-1)
        return float(np.sqrt((v[:2] ** 2).sum()))

    vel, acc = mag(velocity), mag(acceleration)
    instruction = instruction_of(command)

    def vid(cam):
        ims = [Image.fromarray(np.ascontiguousarray(im), mode="RGB") for im in videos[cam]]
        return {"type": "video", "min_pixels": PIXELS, "max_pixels": PIXELS, "video": ims}

    user = [
        {"type": "text", "text": (
            "The autonomous vehicle is equipped with three cameras mounted at the front, left, and right, "
            "enabling a comprehensive perception of the surrounding environment.")},
        {"type": "text", "text": "The first video presents the front view of the vehicle, comprising four sequential frames sampled at 2 Hz."},
        vid("cam_f0"),
        {"type": "text", "text": "The second video presents the front-left view of the vehicle, comprising four sequential frames sampled at 2 Hz."},
        vid("cam_l0"),
        {"type": "text", "text": "The third video presents the front-right view of the vehicle, comprising four sequential frames sampled at 2 Hz."},
        vid("cam_r0"),
        {"type": "text", "text": (
            f"The current velocity of the vehicle is {vel:.3f} m/s, and the current acceleration is {acc:.3f} m/s². "
            f"The driving instruction is: {instruction}. Based on this information, plan the action trajectory for the "
            "autonomous vehicle over the next five seconds.")},
    ]
    system = (
        "You are an Advanced Driver Assistance and Full Self-Driving System. "
        "You will receive visual observations from the ego vehicle’s cameras and dynamic information about the vehicle’s current state. "
        "Your task is to predict the optimal driving action for the next five seconds.\n\n"
        "First, carefully analyze the surrounding environment by considering traffic lights, the movements of other vehicles and pedestrians, lane markings, and any other relevant factors.\n\n"
        "If necessary, use step-by-step reasoning (Chain-of-Thought) to arrive at the best driving action. Otherwise, you may directly predict the final driving action.\n\n"
        "Structure your reasoning as follows:\n"
        "1. **Scene Analysis**: Describe the traffic situation, including relevant environmental cues such as traffic lights, lane markings, and the behaviors of surrounding vehicles or pedestrians.\n"
        "2. **Identification of Critical Objects**: Identify two to three critical road users or obstacles, specifying their relative positions to the ego vehicle.\n"
        "3. **Prediction of Critical Object Behavior**: Predict the potential movements of the identified critical objects.\n"
        "4. **Ego Vehicle Intent Reasoning**: Based on the observed environment and current vehicle state, reason about the desired intent of the ego vehicle.\n"
        "5. **Final Action Decision**: Select one lateral action and one longitudinal action:\n"
        "- **Lateral actions** (choose exactly one): [move forward, turn left, change lane to left, turn right, change lane to right]\n"
        "- **Longitudinal actions** (choose exactly one): [stop, deceleration to zero, maintain constant speed, quick deceleration, deceleration, quick acceleration, acceleration]\n\n"
        "Present the final action clearly after your reasoning steps."
    )
    return [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": user},
    ], instruction


def forward(bundle, videos: dict, velocity, acceleration, command):
    from qwen_vl_utils import process_vision_info

    model, proc, action_tok, tiny = bundle
    messages, instruction = build_messages(videos, velocity, acceleration, command)
    image_inputs, video_inputs = process_vision_info(messages)
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, add_vision_id=True)
    inputs = proc(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
    p = next(model.parameters())
    inputs = {k: (v.to(p.device, p.dtype) if torch.is_tensor(v) and v.is_floating_point() else v.to(p.device) if torch.is_tensor(v) else v)
              for k, v in inputs.items()}
    n_in = int(inputs["input_ids"].shape[1])
    torch.manual_seed(0)
    gen_kw = dict(do_sample=True, temperature=0.01, top_k=0, top_p=1.0)
    forced = False
    with torch.inference_mode():
        if tiny:
            # Random weights do not emit action tokens; decode POSES greedy action tokens instead.
            out = model.generate(**inputs, max_new_tokens=POSES, min_new_tokens=POSES,
                                 prefix_allowed_tokens_fn=lambda b, ids: list(range(ACTION_START_ID, ACTION_START_ID + ACTION_TOKENS)),
                                 **gen_kw)
            forced = True
        else:
            out = model.generate(**inputs, max_length=2048, **gen_kw)
    trimmed = out[0][n_in:][:-1].cpu() if not tiny else out[0][n_in:].cpu()
    actions = trimmed[trimmed >= ACTION_START_ID]
    n_actions = int(actions.numel())
    if n_actions == 0:
        raise RuntimeError("AutoVLA generated no action tokens")
    if n_actions < POSES:
        actions = torch.cat([actions, actions[-1:].repeat(POSES - n_actions)])
    traj = action_tok.decode_token_ids_to_trajectory(actions[:POSES])
    traj = torch.as_tensor(traj).float().cpu()
    if traj.ndim == 3:
        traj = traj[0]
    traj = traj[1:1 + POSES][None]
    if traj.shape[1] < POSES:
        raise RuntimeError(f"AutoVLA decoded only {traj.shape[1]} poses")
    return traj, {"finite": bool(torch.isfinite(traj).all()), "action_tokens": n_actions,
                  "generated_tokens": int(out.shape[1] - n_in), "instruction": instruction,
                  "prompt_tokens": n_in, "forced_action_tokens": forced}


class AutoVLAAdapter(Adapter):
    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "AutoVLA")
        ensure_deps(self.cache / "pydeps" / "autovla")
        self.base = ensure_base(self.cache / "weights" / "autovla" / "qwen2_5_vl_3b_base")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.ckpt = None
        if not (self.device == "cpu" and os.environ.get("AUTOVLA_FULL_CPU") != "1"):
            self.ckpt = ensure_weights(self.cache / "weights" / "autovla")

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.bundle, info = load_model(self.repo, self.base, self.ckpt, self.device)
        self.tiny = self.bundle[3] if isinstance(self.bundle, tuple) else False
        self.info = {**info, "device": f"{self.device} {'fp16' if self.device == 'cuda' else 'fp32'}"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        hist = list(frames[-HIST:])
        while len(hist) < HIST:
            hist.insert(0, hist[0])
        videos = {c: [np.asarray(f[c]) for f in hist] for c in CAMS}
        return {"videos": videos, "velocity": ego.get("velocity", (0.0, 0.0)),
                "acceleration": ego.get("acceleration", (0.0, 0.0)),
                "command": ego.get("command", [0.0, 1.0, 0.0, 0.0])}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.bundle, inputs["videos"], inputs["velocity"], inputs["acceleration"], inputs["command"])

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, 960)[None, :, None].repeat(540, 0).repeat(3, 2).astype(np.uint8)
        frame = {c: g for c in CAMS}
        ego = {"velocity": (6.0, 0.0), "acceleration": (0.0, 0.0), "command": [0.0, 1.0, 0.0, 0.0]}
        traj, extra = self.forward(self.preprocess([frame] * HIST, ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 960x540 front/front-left/front-right x4 history, straight command, 6 m/s",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(x), 4) for x in traj[0, 0]],
                "last_pose": [round(float(x), 4) for x in traj[0, -1]],
                **extra,
                "command": legacy_single_command(traj)}
