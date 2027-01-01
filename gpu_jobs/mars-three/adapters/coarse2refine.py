"""Coarse2Refine, official NAVSIM navtrain Qwen3-VL planner (coarse trajectory, then refined trajectory).

Official code: Mashiroln/Coarse2Refine @a5796bf1e1629805c372b57d9165185acb505967.
Official weights: Hugging Face MashiroLn/Coarse2Refine navtrain/ (Qwen3-VL, FP32 safetensors, 2 shards, ~9.65 GB).

Official agent (navsim_eval/navsim/agents/coarse2refine/agent.py) -> this adapter:
  image    current front camera cam_f0, saved as JPEG (PIL default) and decoded again, as the agent's base64 JPEG.
  ego      last 4 ego poses (1.5 s, current last) in the current ego frame, printed t-3 .. t-0 with two decimals.
  intent   driving command: turn left / go straight / turn right / unknown.
  prompt   prompt.txt filled by driving_prompt. The client puts the image before the text and removes <image>.
  decode   greedy, max_tokens 3072.
  output   refined_waypoints: text after the last </think>, last "future_trajectory", [PT ...] with 8 (x, y, heading);
           physical_waypoints navtrain: poses * std + mean.
  fallback official constant-velocity fallback when generation or parsing fails:
           x = (1..8) * 0.5 * ego forward velocity, y = 0, heading = 0.

Deviations: FP16 with PyTorch SDPA instead of a vLLM server (no BF16). Isolated deps cache/pydeps/coarse2refine.
CPU check: the released FP32 weights are ~9.65 GB and FP32 activations do not fit 15 GiB, so the CPU check builds a
small random-init Qwen3-VL of the same architecture family from the released config (fewer layers and width) and runs
the same prompt, generation, parser and fallback.
"""

from __future__ import annotations

import gc
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from string import Template

import numpy as np
import torch

import pinned_fetch
from adapters.base import Adapter, legacy_single_command
from adapters.system_torch import use_system_torch

REPO = "https://github.com/Mashiroln/Coarse2Refine.git"
REPO_SHA = "a5796bf1e1629805c372b57d9165185acb505967"
HF_REPO = "MashiroLn/Coarse2Refine"
ASSET_FILES = ("added_tokens.json", "chat_template.jinja", "config.json", "generation_config.json", "merges.txt",
               "preprocessor_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
               "video_preprocessor_config.json", "vocab.json")
SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
SHARD_BYTES = {"model-00001-of-00002.safetensors": 4817949400, "model-00002-of-00002.safetensors": 4832999568}
NUM_FUTURE = 8
MAX_NEW_TOKENS = int(os.environ.get("COARSE2REFINE_MAX_TOKENS", "3072"))
DEPS_MARKER = ".coarse2refine_deps_v1"
PROMPT = Template("You are an expert driver. Suppose you are driving. Let's complete the following tasks step by step.\nInput:\n- 1 frame of front-view image collected from the ego-vehicle at the present timestep\nPicture 1: <image> the front view of the ego-vehicle\n- Current high-level intent (string): $intent\n- 1.5-second past trajectory(3 steps at 2 Hz): $history\nEach trajectory point format: (x:float, y:float, heading:float)\nTask 1: Coarse Trajectory Planning\n(answer output should be wrapped in <answer>...</answer>)\nBased on the road geometry and intent, plan a naive \"Coarse Trajectory\" (8 steps at 2 Hz). Assume no dynamic obstacles (e.g., follow lane center, maintain speed).\nPredict 8 trajectory points in [PT, ...] format.\n\nTask 2: Critical Objects and Conditions Detection\nIdentify critical objects/conditions that might force a deviation from the Coarse Trajectory. Output \"yes\" or \"no\" for every class.\n   Object classes to audit:\n     - nearby_vehicle\n     - conflicting_pedestrian\n     - cyclist\n     - construction\n     - traffic_element\n     - weather_condition\n     - road_hazard\n     - emergency_vehicle\n     - animal\n     - special_vehicle\n     - conflicting_vehicle\n     - door_opening_vehicle\n\nTask 3: Meta-Behaviour Selection\nAssign exactly one category from each list to describe the *Refined* behavior:\n   - speed \u2208 { keep, accelerate, decelerate }\n   - command \u2208 { straight, yield, left_turn, right_turn, lane_follow, lane_change_left, lane_change_right, reverse }\n\n\nTask 4: Natural Language Explanation\n(thinking output should be wrapped in <thinking>...</thinking>)\nCompose a 100-word concise description explaining the refinement process.\n   - Contrast the Coarse Plan with the environment.\n   - Explain why the Coarse Plan must be adjusted to the Refined Plan based on the visual evidence.\n\nTask 5: Refined Future Trajectory Planning\n(answer output should be wrapped in <answer>...</answer>)\nBased on the reasoning in Task 4, plan the optimal \"Refined Future Trajectory\" (8 steps at 2 Hz) that accounts for all safety factors.\nPredict 8 trajectory points in [PT, ...] format.\n\nOutput format (strict JSON, no extra keys, no markdown codeblock chars(```), no commentary):\n{\n  \"coarse_trajectory\": \"<answer>[PT, ...]</answer>\",\n  \"critical_objects\": {\n    \"nearby_vehicle\": \"yes | no\",\n    \"conflicting_pedestrian\": \"yes | no\",\n    \"cyclist\": \"yes | no\",\n    \"construction\": \"yes | no\",\n    \"traffic_element\": \"yes | no\",\n    \"weather_condition\": \"yes | no\",\n    \"road_hazard\": \"yes | no\",\n    \"emergency_vehicle\": \"yes | no\",\n    \"animal\": \"yes | no\",\n    \"special_vehicle\": \"yes | no\",\n    \"conflicting_vehicle\": \"yes | no\",\n    \"door_opening_vehicle\": \"yes | no\"\n  },\n  \"meta_behaviour\": {\n    \"speed\": \"keep | accelerate | decelerate | other\",\n    \"command\": \"straight | yield | left_turn | right_turn | lane_follow | lane_change_left | lane_change_right | reverse | other\"\n  },\n  \"explanation\": \"100-word description of the refinement logic\",\n  \"future_trajectory\": \"<answer>[PT, ...]</answer>\"\n}\n")
MEAN = np.array([[2.3246333491512225, 0.014357198888231646, 0.011957504914824448], [4.661266911358673, 0.06073761124938122, 0.02402032752593114], [7.011515654809735, 0.1394783505553975, 0.036150650306514355], [9.369326547807027, 0.249017519054039, 0.0477064468956746], [11.726509021005942, 0.3867598465993559, 0.058185436620540834], [14.07244511374324, 0.5492915387520559, 0.06811478902565747], [16.396098064091877, 0.7336157138844925, 0.07641885937303454], [18.68882857668506, 0.9357315100861707, 0.08442513485507543]])
STD = np.array([[1.5420095575471988, 0.07363882838444576, 0.06061969384126088], [3.0408728756604706, 0.3030174368077821, 0.12070782919191063], [4.495652867491904, 0.6887952791436278, 0.17887251948920363], [5.914499722349197, 1.2234696049957385, 0.2344643053257349], [7.311014402380935, 1.896053467249976, 0.28691475857494964], [8.703846348982948, 2.6935700772778715, 0.3431845913959859], [10.109629666024224, 3.6026588753138937, 0.38049332984543266], [11.542145980046024, 4.60961064049153, 0.42073554507579536]])
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
POINT = re.compile(rf"\(\s*({NUMBER})\s*,\s*({NUMBER})\s*,\s*({NUMBER})\s*\)")


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


@use_system_torch
def ensure_deps(deps_dir: Path) -> Path:
    deps_dir = Path(deps_dir)
    marker = deps_dir / DEPS_MARKER
    if not marker.is_file():
        deps_dir.mkdir(parents=True, exist_ok=True)
        pkgs = ["transformers==4.57.1", "tokenizers==0.22.1", "accelerate", "safetensors", "huggingface_hub"]
        if importlib.util.find_spec("pip") is not None:
            cmd = [sys.executable, "-m", "pip", "install"]
        elif shutil.which("uv"):
            cmd = ["uv", "pip", "install", "--python", sys.executable]
        else:
            raise RuntimeError("neither pip nor uv available")
        subprocess.run([*cmd, "--quiet", "--target", str(deps_dir), *pkgs], check=True)
        for d in list(deps_dir.iterdir()):
            if d.name in ("torch", "triton", "functorch", "torchgen", "numpy", "numpy.libs") or d.name.startswith(
                    ("torch-", "nvidia", "cuda_", "triton-", "numpy-")):
                shutil.rmtree(d) if d.is_dir() else d.unlink()
        marker.write_text("ok\n")
    s = str(deps_dir)
    if s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)
    return deps_dir


def _find_dir(folder: Path) -> Path | None:
    folder = Path(folder)
    for cand in (folder / "navtrain", folder, folder / "coarse2refine" / "navtrain"):
        if (cand / "config.json").is_file() and (cand / "tokenizer.json").is_file():
            return cand
    return None


def fetch_assets(folder: Path) -> Path:
    """Tokenizer / processor / config files of navtrain (small; the shards come from download_weights.sh)."""
    dest = Path(folder) / "navtrain"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ASSET_FILES:
        if not (dest / name).is_file():
            urllib.request.urlretrieve(f"https://huggingface.co/{HF_REPO}/resolve/main/navtrain/{name}", dest / name)
    return dest


def ensure_weights(folder: Path) -> Path:
    d = _find_dir(folder)
    if d is None or not all((d / s).is_file() and (d / s).stat().st_size == SHARD_BYTES[s] for s in SHARDS):
        raise FileNotFoundError(f"Coarse2Refine navtrain shards missing under {folder}. "
                                "Run ROVER=coarse2refine bash gpu_jobs/mars-three/download_weights.sh first.")
    return d


def _tiny_config(cfg: dict) -> dict:
    cfg = json.loads(json.dumps(cfg))
    t = cfg["text_config"]
    t.update(hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
             head_dim=32)
    t["rope_scaling"] = {"mrope_interleaved": True, "mrope_section": [8, 4, 4], "rope_type": "default"}
    v = cfg["vision_config"]
    v.update(depth=2, hidden_size=64, intermediate_size=128, num_heads=4, out_hidden_size=128,
             deepstack_visual_indexes=[0, 1])
    cfg["hidden_size"] = 128
    return cfg


def load_model(weights_dir: Path, deps_dir: Path, device: str, tiny: bool):
    ensure_deps(deps_dir)
    from transformers import AutoProcessor, Qwen3VLConfig, Qwen3VLForConditionalGeneration

    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(str(weights_dir), trust_remote_code=False)
    if tiny:
        cfg = _tiny_config(json.loads((Path(weights_dir) / "config.json").read_text()))
        torch.manual_seed(0)
        model = Qwen3VLForConditionalGeneration(Qwen3VLConfig(**cfg)).to(dtype)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.ndim == 1:
                    p.fill_(1.0 if "norm" in name.lower() or "weight" in name and p.mean() > 0.5 else 0.0)
                else:
                    p.normal_(0.0, 0.02)
        loaded = "random-init small Qwen3-VL (CPU check)"
    else:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            str(weights_dir), torch_dtype=dtype, attn_implementation="sdpa", low_cpu_mem_usage=True)
        loaded = "real MashiroLn/Coarse2Refine navtrain"
    model.to(device).eval()
    gc.collect()
    info = {"model": "Coarse2Refine (Qwen3-VL)", "weights": loaded, "dtype": str(dtype), "device": device,
            "params": int(sum(p.numel() for p in model.parameters())), "max_new_tokens": MAX_NEW_TOKENS, "tiny": tiny}
    return {"model": model, "processor": processor, "device": device, "tiny": tiny}, info


def intent_of(command) -> str:
    intents = ("turn left", "go straight", "turn right", "unknown")
    if command is None:
        return "unknown"
    flags = [float(v) for v in list(command)[:4]]
    return next((name for name, flag in zip(intents, flags) if flag), "unknown")


def driving_prompt(intent: str, history) -> str:
    poses = np.asarray(history, dtype=np.float64)
    if poses.shape != (4, 3):
        raise ValueError("Expected four ego-frame history poses including the current pose.")
    lines = []
    for i, pose in enumerate(poses):
        coords = ", ".join("0.00" if abs(round(float(v), 2)) < 0.01 else f"{v:+.2f}" for v in pose)
        lines.append(f"   - t-{3 - i}: ({coords})")
    return PROMPT.substitute(intent=intent, history=" ".join(lines))


def refined_waypoints(response: str) -> np.ndarray:
    answer = response.rsplit("</think>", 1)[-1]
    _, key, field = answer.rpartition('"future_trajectory"')
    match = re.match(r'\s*:\s*"?\s*(?:<answer>\s*)?\[PT\b([^\]]*)\]', field, re.S) if key else None
    if not match:
        raise ValueError("Missing future_trajectory.")
    poses = np.array(POINT.findall(match.group(1)), dtype=np.float64)
    if poses.shape != (8, 3) or not np.isfinite(poses).all():
        raise ValueError("Expected eight finite (x, y, heading) waypoints in future_trajectory.")
    return poses


def jpeg_roundtrip(image: np.ndarray):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB").save(buf, format="JPEG")
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def build_inputs(frames: list[dict], ego: dict) -> dict:
    hist = [[float(v) for v in h[:3]] for h in (ego.get("history") or [])][-4:]
    while len(hist) < 4:
        hist.insert(0, hist[0] if hist else [0.0, 0.0, 0.0])
    vel = ego.get("velocity") or [0.0, 0.0]
    return {"image": jpeg_roundtrip(frames[-1]["cam_f0"]),
            "prompt": driving_prompt(intent_of(ego.get("command")), hist),
            "speed": float(vel[0])}


def forward(bundle: dict, inputs: dict) -> tuple[torch.Tensor, dict]:
    model, processor, device = bundle["model"], bundle["processor"], bundle["device"]
    text = inputs["prompt"]
    content = [{"type": "image", "image": inputs["image"]},
               {"type": "text", "text": text.replace("<image>", "").strip()}]
    messages = [{"role": "user", "content": content}]
    extra: dict = {}
    try:
        chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        proc = processor(text=[chat], images=[inputs["image"]], return_tensors="pt", padding=True)
        proc = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in proc.items()}
        n_in = int(proc["input_ids"].shape[1])
        limit = MAX_NEW_TOKENS
        if bundle.get("tiny"):
            limit = int(os.environ.get("COARSE2REFINE_TINY_TOKENS", "64"))
        with torch.no_grad():
            gen = model.generate(**proc, do_sample=False, max_new_tokens=limit, use_cache=True)
        decoded = processor.batch_decode(gen[:, n_in:], skip_special_tokens=True)[0]
        poses = refined_waypoints(decoded) * STD + MEAN
        extra.update(parsed_ok=True, generated_tokens=int(gen.shape[1] - n_in), raw_text=decoded[:400])
    except Exception as error:  # official constant-velocity fallback
        poses = np.zeros((8, 3))
        poses[:, 0] = np.arange(1, 9) * 0.5 * float(inputs["speed"])
        extra.update(parsed_ok=False, fallback="constant_velocity", error=f"{type(error).__name__}: {error}"[:300])
    return torch.tensor(np.asarray(poses, dtype=np.float32)).reshape(1, 8, 3), extra


class Coarse2RefineAdapter(Adapter):
    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "coarse2refine")
        ensure_deps(self.cache / "pydeps" / "coarse2refine")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tiny = self.device == "cpu" and os.environ.get("COARSE2REFINE_FULL_CPU") != "1"
        folder = self.cache / "weights" / "coarse2refine"
        if self.tiny:
            self.weights = _find_dir(folder) or fetch_assets(folder)
        else:
            self.weights = ensure_weights(folder)

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.bundle, self.info = load_model(self.weights, self.cache / "pydeps" / "coarse2refine", self.device, self.tiny)

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        return build_inputs(frames, ego)

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.bundle, inputs)

    def single(self) -> dict:
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        img[:500] = [180, 200, 220]
        img[500:] = [90, 85, 80]
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [8.0, 0.0],
               "history": [[-12.0, 0.0, 0.0], [-8.0, 0.0, 0.0], [-4.0, 0.0, 0.0], [0.0, 0.0, 0.0]]}
        self.open()
        traj, extra = self.forward(self.preprocess([{"cam_f0": img}], ego))
        return {"state": "loaded", **self.info,
                "input": "synthetic 1920x1080 CAM_F0, 1.5 s ego history at 8 m/s straight, go straight",
                "trajectory": traj[0].tolist(), **extra,
                "command": legacy_single_command(traj)}
