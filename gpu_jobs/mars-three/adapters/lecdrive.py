"""LECDrive (WJ-CV/LECDrive @1ce57afc, HF wang-jie825/LECDrive), a Qwen2.5-VL-7B trajectory model with motion tokens.

Released NAVSIM inference (run_scripts/inference_navsim.sh ->
open_r1/recipes/inference_rank_save_CoVT_dinov3_sam3_da3_lidardepth_motiontoken.py, dataset prompt json
navsim_test_4s_3v_1f_yaw_system_user_prompt.json):
  images   CAM_L0, CAM_F0, CAM_R0 of the current frame, each resized to 1120x560 (--re_weight/--re_height), each
           followed by the placeholder texts <DINO_TOKEN> x8, "In this view, the semantic segmentation masks ...
           <SAM_TOKEN> x8" and <DEPTH_TOKEN> x8 (--use_dinov3/--use_sam3/--use_depth True). The teacher models are
           not run at inference (their inputs are commented out in collate_fn).
  text     system prompt from the dataset; user text rewritten by motion_tokenizer_his: history motion tokens
           <MTxxx>+[dx, dy] for the last 3 steps from the 4 past/current ego poses (0.5 s apart), then steering
           angle, speed, acceleration and "6. Active navigation command: <Go Straight|Turn Left|Turn Right|...>".
  decode   greedy generate; motion_detokenizer turns <MTxxx> + [dx, dy] into 8 poses (x, y, heading) at 0.5 s.
The custom class CustomQwen2_5_VLForConditionalGeneration only adds the DINO/SAM/depth losses under
"if self.training"; at inference it runs the plain Qwen2.5-VL forward, so the adapter loads
Qwen2_5_VLForConditionalGeneration (the dino_model / *MapNet / DinoDecoer tensors are training heads).

Inputs: three front cameras + ego velocity / acceleration / past poses + turn command (route command, openscene
rule). No LiDAR, goal, route or map.
Precision: FP16 on CUDA. The real weights (18.3 GB, stored BF16) do not fit this 15 GiB RAM box, so on CPU the
check uses a tiny random-init FP32 model with the real tokenizer and processor.
"""

from __future__ import annotations

import importlib.util
import math
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import torch

import pinned_fetch
import plan as plan_mod
from adapters.base import Adapter, legacy_single_command

REPO = "https://github.com/WJ-CV/LECDrive.git"
REPO_SHA = "1ce57afc0eec436470cd7cb13e266504dbcb6e8d"
FILES = ("config.json", "model.safetensors.index.json", "model-00001-of-00004.safetensors",
         "model-00002-of-00004.safetensors", "model-00003-of-00004.safetensors", "model-00004-of-00004.safetensors",
         "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json")
DEPS = ("transformers==4.55.4", "tokenizers==0.21.4", "huggingface_hub==0.34.4", "safetensors", "regex", "pillow",
        "accelerate", "requests", "urllib3", "tqdm", "pyyaml", "idna", "charset_normalizer", "certifi")
CAMS = ("cam_l0", "cam_f0", "cam_r0")
W, H = 1120, 560
SYSTEM = ("You are a vehicle trajectory prediction model for autonomous driving. Your task is to predict the ego "
          "vehicle's 4-second trajectory based on the following inputs: left-front, front, and right-front camera "
          "views, ego vehicle states (position), and discrete navigation commands. The input provides a 2-second "
          "history, and your output should ensure a safe trajectory for the next 4 seconds. Your predictions must "
          "adhere to the following metrics:\n"
          "1. No at-fault Collisions (NC): Avoid collisions with other objects/vehicles.\n"
          "2. Drivable Area Compliance (DAC): Stay within the drivable area.\n"
          "3. Time to Collision (TTC): Maintain a safe distance from other vehicles.\n"
          "4. Ego Progress (EP): Ensure the ego vehicle moves forward without being stuck.\n"
          "5. Comfort (C): Avoid sharp turns and sudden decelerations.\n"
          "6. Driving Direction Compliance (DDC): Align with the intended driving direction.\n"
          "For evaluation, use the PDM Score, which combines these metrics: PDM Score = NC * DAC * (5*TTC + 5*EP + "
          "2*C + 0*DDC) / 12.\n"
          "Your predictions will be evaluated through a non-reactive 4-second simulation with an LQR controller and "
          "background actors following their recorded trajectories. The better your predictions, the higher your score.")
USER_TEXT = ("As an autonomous driving system, predict the vehicle's trajectory based on:\n"
             "1. Visual perception from front-left, front, and front-right camera views\n"
             "2. Historical motion context (last 4 timesteps): - t-3: [{h0}] - t-2: [{h1}] - t-1: [{h2}] - t-0: [{h3}] \n\n"
             "3. Steering: {steer} degrees\n4. Speed: {speed} m/s\n5. Acceleration: {acc} m/s\u00b2\n"
             "6. Active navigation command: {nav}\n"
             "Output requirements:\n- Predict 8 future trajectory points\n"
             "- Each point format: [x:float, y:float, heading:float]\n- Use [...] to encapsulate the trajectory\n"
             "- Maintain numerical precision to 2 decimal places")
NAV = {0: "Turn Left", 1: "Go Straight", 2: "Turn Right"}  # keyed by argmax of NAVSIM [left, straight, right]
SAM_TEXT = ("In this view, the semantic segmentation masks for Vehicles, Pedestrians, Traffic signs, Traffic Lights, "
            "Road Markings and Road edge is " + "<SAM_TOKEN>" * 8)


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_weights(folder: Path) -> Path:
    folder = Path(folder)
    for d in (folder, folder / "lecdrive"):
        if all((d / f).is_file() for f in FILES):
            return d
    raise FileNotFoundError(f"LECDrive weights missing under {folder}. "
                            "Run ROVER=lecdrive bash gpu_jobs/mars-three/download_weights.sh first.")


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


def _motion_module(repo: Path):
    """inject_utils.MotionTokenizer_deviation from the pinned repo (matplotlib is only used by its plotting code)."""
    if "matplotlib" not in sys.modules:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            m = types.ModuleType("matplotlib")
            plt = types.ModuleType("matplotlib.pyplot")
            m.pyplot = plt
            sys.modules["matplotlib"] = m
            sys.modules["matplotlib.pyplot"] = plt
    r = str(repo)
    if r not in sys.path:
        sys.path.insert(1, r)
    import inject_utils.MotionTokenizer_deviation as mtd
    mtd.MotionTokenizer.__init__.__globals__  # noqa: B018
    return mtd


def _with_vocab(mtd, repo: Path):
    """MotionTokenizer resolves 'inject_utils/motion_vocab.pkl' relative to the cwd; point it at the repo."""
    vocab = str(Path(repo) / "inject_utils" / "motion_vocab.pkl")
    base = mtd.MotionTokenizer

    class MT(base):
        def __init__(self, vocab_path=vocab, **kw):
            super().__init__(vocab_path=vocab, **kw)
    return MT


def steering_deg(hist: np.ndarray) -> float:
    """Steering angle (deg) from the last 3 ego poses, as covla/utils.calculate_steering_angle (wheelbase 2.5)."""
    pts = hist[-3:, :2]
    if len(pts) < 3:
        return 0.0
    p_prev, p_curr, p_next = (np.asarray(p, float) for p in pts)
    a = np.linalg.norm(p_curr - p_next)
    b = np.linalg.norm(p_prev - p_next)
    c = np.linalg.norm(p_prev - p_curr)
    if a == 0 or b == 0 or c == 0:
        return 0.0
    area = 0.5 * abs(p_prev[0] * (p_curr[1] - p_next[1]) + p_curr[0] * (p_next[1] - p_prev[1])
                     + p_next[0] * (p_prev[1] - p_curr[1]))
    if area < 1e-9:
        return 0.0
    v1, v2 = p_curr - p_prev, p_next - p_curr
    sign = 0.0 if (np.linalg.norm(v1) < 1e-9 or np.linalg.norm(v2) < 1e-9) else float(np.sign(v1[0] * v2[1] - v1[1] * v2[0]))
    kappa = sign * 4 * area / (a * b * c)
    return math.degrees(math.atan(2.5 * kappa))


def load_model(weights: Path, device: str):
    from transformers import (AutoTokenizer, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration,
                              Qwen2_5_VLProcessor, Qwen2VLImageProcessor, Qwen2VLVideoProcessor)
    weights = Path(weights)
    proc = Qwen2_5_VLProcessor(image_processor=Qwen2VLImageProcessor.from_pretrained(str(weights)),
                               tokenizer=AutoTokenizer.from_pretrained(str(weights)),
                               video_processor=Qwen2VLVideoProcessor.from_pretrained(str(weights)))
    ct = weights / "chat_template.jinja"
    if ct.is_file():
        proc.chat_template = ct.read_text()
    tiny = device == "cpu"
    if tiny:
        cfg = Qwen2_5_VLConfig.from_pretrained(str(weights))
        cfg.num_hidden_layers = 2
        cfg.hidden_size = 256
        cfg.intermediate_size = 512
        cfg.num_attention_heads = 2
        cfg.num_key_value_heads = 1
        cfg.vision_config.depth = 2
        cfg.vision_config.fullatt_block_indexes = [1]
        cfg.vision_config.hidden_size = 64
        cfg.vision_config.intermediate_size = 128
        cfg.vision_config.num_heads = 4
        cfg.vision_config.out_hidden_size = 256
        tc = cfg.text_config
        tc.hidden_size = 256
        tc.intermediate_size = 512
        tc.num_attention_heads = 2
        tc.num_key_value_heads = 1
        tc.num_hidden_layers = 2
        torch.manual_seed(0)
        with torch.device("meta"):
            model = Qwen2_5_VLForConditionalGeneration._from_config(cfg, attn_implementation="sdpa")
        model = model.to_empty(device="cpu")
        gen = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for name, prm in model.named_parameters():
                if name.endswith("norm.weight") or ".norm" in name and name.endswith("weight"):
                    prm.fill_(1.0)
                elif name.endswith("bias"):
                    prm.zero_()
                else:
                    prm.normal_(0.0, 0.02, generator=gen)
            for name, buf in model.named_buffers():
                if not torch.isfinite(buf.float()).all():
                    buf.zero_()
        for mod in model.modules():
            if hasattr(mod, "inv_freq") and hasattr(mod, "rope_init_fn"):
                inv, scale = mod.rope_init_fn(mod.config, "cpu")
                mod.inv_freq = inv.to(torch.float32)
                if hasattr(mod, "original_inv_freq"):
                    mod.original_inv_freq = mod.inv_freq
        model = model.float()
    else:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(weights), torch_dtype=torch.float16,
                                                                   attn_implementation="sdpa")
    model.to(device).eval()
    bad = [n for n, p in model.named_parameters() if p.dtype == torch.bfloat16]
    if bad:
        raise RuntimeError(f"BF16 parameters present: {bad[:5]}")
    return (model, proc, tiny), {"params": int(sum(p.numel() for p in model.parameters())),
                                 "weights": "tiny random-init FP32 (CPU)" if tiny else "real wang-jie825/LECDrive FP16"}


class LECDriveAdapter(Adapter):
    rover_key = "lecdrive"

    def setup(self) -> None:
        self.deps_dir = self.cache / "pydeps" / "lecdrive"
        self.deps = ensure_deps(self.deps_dir)
        _use_paths(self.deps_dir)
        self.repo = ensure_repo(self.cache / "repos" / "lecdrive")
        self.weights = ensure_weights(self.cache / "weights" / "lecdrive")

    def load(self) -> None:
        _use_paths(self.deps_dir)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        (self.model, self.proc, self.tiny), info = load_model(self.weights, self.device)
        self.info = {**info, "device": f"{self.device} {'fp32' if self.tiny else 'fp16'}"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        from PIL import Image
        f = frames[-1]
        images = []
        for cam in CAMS:
            im = Image.fromarray(np.asarray(f[cam])[..., :3].astype(np.uint8))
            images.append(im.resize((W, H), Image.BICUBIC))
        vel = [float(v) for v in ego.get("velocity", (0.0, 0.0))]
        acc = [float(v) for v in ego.get("acceleration", (0.0, 0.0))]
        cmd = [float(x) for x in (ego.get("command") or [0.0, 1.0, 0.0, 0.0])][:3]
        nav = NAV[max(range(3), key=lambda k: cmd[k])]
        hist = np.array([[float(v) for v in p[:3]] for p in (ego.get("history") or [[0.0, 0.0, 0.0]] * 4)])
        hist = np.concatenate([np.repeat(hist[:1], 4 - len(hist), 0), hist]) if len(hist) < 4 else hist[-4:]
        fmt = lambda p: ", ".join(f"{v:.2f}" for v in p)
        text = USER_TEXT.format(h0=fmt(hist[0]), h1=fmt(hist[1]), h2=fmt(hist[2]), h3=fmt(hist[3]),
                                steer=round(steering_deg(hist), 2),
                                speed=round(math.hypot(vel[0], vel[1]), 2),
                                acc=round(math.hypot(acc[0], acc[1]), 2), nav=nav)
        # motion_tokenizer_his (topk=1): replace the history line by history motion tokens
        self.mtd = _motion_module(self.repo)
        MT = _with_vocab(self.mtd, self.repo)
        orig = self.mtd.MotionTokenizer
        self.mtd.MotionTokenizer = MT
        try:
            text = self.mtd.motion_tokenizer_his(hist.tolist() + [[0.0, 0.0, 0.0]] * 8, {"type": "text", "text": text},
                                                 topk=1)["text"]
        finally:
            self.mtd.MotionTokenizer = orig
        content = []
        for im in images:
            content.append({"type": "image", "image": im, "resized_width": W, "resized_height": H})
            content.append({"type": "text", "text": "<DINO_TOKEN>" * 8})
            content.append({"type": "text", "text": SAM_TEXT})
            content.append({"type": "text", "text": "<DEPTH_TOKEN>" * 8})
        content.append({"type": "text", "text": text})
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]
        return {"messages": messages, "images": images, "nav": nav, "text": text}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        chat = self.proc.apply_chat_template(inputs["messages"], tokenize=False, add_generation_prompt=True)
        enc = self.proc(text=[chat], images=inputs["images"], return_tensors="pt").to(self.device)
        dtype = torch.float32 if self.tiny else torch.float16
        if "pixel_values" in enc:
            enc["pixel_values"] = enc["pixel_values"].to(dtype)
        torch.manual_seed(0)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=160, do_sample=False)
        text = self.proc.tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=False)
        self.mtd = _motion_module(self.repo)
        MT = _with_vocab(self.mtd, self.repo)
        orig = self.mtd.MotionTokenizer
        self.mtd.MotionTokenizer = MT
        try:
            dec = self.mtd.motion_detokenizer(text)
        finally:
            self.mtd.MotionTokenizer = orig
        traj = dec[0] if isinstance(dec, tuple) else dec
        traj = np.asarray(traj, dtype=np.float32) if traj is not None and len(traj) else np.zeros((0, 3), np.float32)
        parsed = traj.ndim == 2 and traj.shape[0] >= 8 and bool(np.isfinite(traj).all())
        if not parsed:
            traj = np.zeros((8, 3), np.float32)
        traj = traj[:8, :3]
        return torch.tensor(traj[None], dtype=torch.float32), {"text": text[:600], "parsed": parsed, "nav": inputs["nav"],
                                                             "prompt": inputs["text"][:900]}

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=raw, dt=0.5, heading_source="model")

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, 960)[None, :, None].repeat(540, 0).repeat(3, 2).astype(np.uint8)
        frame = {c: g for c in CAMS}
        ego = {"velocity": (0.0, 0.0), "acceleration": (0.0, 0.0), "command": [0.0, 1.0, 0.0, 0.0],
               "history": [[0.0, 0.0, 0.0]] * 4}
        traj, extra = self.forward(self.preprocess([frame], ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 960x540 x3 NAVSIM front cameras, straight command, zero speed",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(v), 4) for v in traj[0, 0]],
                "last_pose": [round(float(v), 4) for v in traj[0, -1]],
                "plan_abs_sum": round(float(traj.abs().sum()), 4),
                "parsed": extra["parsed"], "text": extra["text"], "prompt": extra.get("prompt"),
                "command": legacy_single_command(traj)}
