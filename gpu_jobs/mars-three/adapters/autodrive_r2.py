"""AutoDrive-R2-7B (AMAP-ML/AutoDrive-R2 @928d951a), command-free.

Checkpoint HF GD-ML/AutoDrive-R2-7B (Qwen2.5-VL-7B, 4 shards, FP16).

Released nuScenes evaluation (AScripts/eval_nuscene.py, AData/nuscenes_test.json):
  image   one front-camera image.
  text    QUESTION_TEMPLATE with {original_task} = item["task"] (null in the released test file, rendered "None"),
          {original_information} = item["information"], {original_problem} = item["problem"].
  info    "You are an autonomous driving agent. ... previous ego vehicle status recorded over the last N seconds
          (at 0.5-second intervals) ... format [x, y]:.(t-3.0s) [x, y], Acceleration: X a, Y a m/s^2, Velocity: v m/s,
          Steering angle: s (positive: left turn, negative: right turn), ..." x forward, y left.
  decode  vLLM temperature 0.8, top_p 0.001, max_tokens 4096.
  output  <answer>[x1, y1], ..., [x6, y6]</answer>, 6 waypoints at 0.5 s, x forward, y left.

Fairness: front camera + past ego status only. No turn command, goal, route, LiDAR or map. command_free: true.

Deviations: transformers generate instead of vLLM (temperature 0.8, top_p 0.001, seeded). The rover keeps 4 poses
0.5 s apart, so the status lists the last 1.5 s (a released history length: 176 test items use 1.5 s). Per past step:
position from the history pose, velocity from the displacement to the next pose (current step: rover speed),
acceleration = rover acceleration at the current step and the velocity change otherwise, steering = curvature
(heading change / distance) when moving.
CPU: the 7B FP16 weights (about 16.6 GB) do not fit 15 GiB RAM, so on CPU the adapter builds the same architecture
from the checkpoint config with fewer layers and random init (AUTODRIVE_R2_FULL_CPU=1 forces the real weights) and
caps generation at 96 new tokens. GPU loads the real checkpoint.
"""

from __future__ import annotations

import json
import math
import os
import sys
import re
from pathlib import Path

import numpy as np
import torch

import plan as plan_mod
from adapters.base import Adapter, legacy_single_command

REPO_SHA = "928d951abd317a84c5979f4abd4074205dd10bb1"

TEMPLATE = """
I will provide you with an image, a driving-related question. 
Please think about this question as if you were a human pondering deeply.
Engage in an internal dialogue using expressions such as 'let me think', 'wait', 'Hmm', 'oh, I see', 'let's break it down', etc, or other natural language thought expressions
It's encouraged to include self-reflection or verification in the reasoning process. 
Provide your detailed reasoning between the <think> </think> tags, and then give your final answer between the <answer> </answer> tags.

### **Input Format:**  
- **System Instructions**: {original_task}  
- **Past Vehicle Status**: {original_information}  
- **Prediction Task**: {original_problem}  

### **Output Format:**  

### **1. Visual Analysis**  
"Image analysis results:  
- Vehicle's intended direction: Left turn (steering wheel angle: \u03b8 rad)  
- Obstacles ahead:  
  * Car detected ahead (moving right/left/straight)  
  * Pedestrian crossing road (left/right side)  
- Traffic signal: signal_status detected (red / green / yellow)"  

### **2. Motion Modeling**  
"Using historical data in **Past Vehicle Status** with N time points:  
t\u2081: [x=x\u2081, y=y\u2081], v=v\u2081m/s, a=(a_x\u2081, a_y\u2081)m/s\u00b2  
t\u2082: [x=x\u2082, y=y\u2082], v=v\u2082m/s, a=(a_x\u2082, a_y\u2082)m/s\u00b2  
...  
t\u2099: [x=x\u2099, y=y\u2099], v=v\u2099m/s, a=(a_x\u2099, a_y\u2099)m/s\u00b2  

Calculations:  
- Average acceleration:  
  a_avg_x = (\u03a3a_x_i)/N \u2248 a_x_avgm/s\u00b2  
  a_avg_y = (\u03a3a_y_i)/N \u2248 a_y_avgm/s\u00b2  
- Velocity prediction:  
  v_x = v\u2099 + a_avg_x \u00d7 \u0394t \u2248 v_t0 + a_x_avg \u00d7 \u0394t  
  v_y = v\u2099 + a_avg_y \u00d7 \u0394t \u2248 v_t0 + a_y_avg \u00d7 \u0394t  
- Position prediction:  
  x(t+1) = x\u2099 + v_x \u00d7 \u0394t + 0.5 \u00d7 a_avg_x \u00d7 \u0394t\u00b2 \u2248 x_t0 + v_x \u00d7 \u0394t + 0.5 \u00d7 a_x_avg \u00d7 \u0394t\u00b2  
  y(t+1) = y\u2099 + v_y \u00d7 \u0394t + 0.5 \u00d7 a_avg_y \u00d7 \u0394t\u00b2 \u2248 y_t0 + v_y \u00d7 \u0394t + 0.5 \u00d7 a_avg_y \u00d7 \u0394t\u00b2  
- Lateral offset: \u0394y = v \u00d7 tan(\u03b8) = v_t0 \u00d7 tan(\u03b8)"  

### **3. Logical Deductions**  
"Safety check:  
- If following this trajectory, will the vehicle:  
  * Run a red light? \u2192 yes/no  
  * Collide with car ahead? \u2192 yes/no  
  * Hit pedestrian crossing? \u2192 yes/no  
- Conclusion: recommended_action (e.g., 'Stop immediately', 'Reduce speed to 5m/s')"  

### **4. Self-Reflection Validation**  
"Validation:  
- Assumption check:  
  * Predicted position (x=x_pred, y=y_pred) requires average speed of v_requiredm/s  
  * Is this speed achievable with vehicle's acceleration history? \u2192 yes/no  
- Adjustment:  
  * If not feasible \u2192 Modify trajectory by reducing speed or increasing stopping distance"  
</think>
<answer>(x1, y1), (x2, y2), (x3, y3), (x4, y4), (x5, y5), (x6, y6)</answer>
"""

PROBLEM = ("Predicted future movement details for the next 3 seconds (sampled at 0.5-second intervals), including BEV "
           "location in x and y directions (in meters). Positive x means forward direction while positive y means "
           "leftwards. The output is formatted as [x, y]")


def ensure_repo(dest: Path) -> Path:
    return Path(dest)


def ensure_weights(folder: Path) -> Path:
    folder = Path(folder)
    for d in (folder, folder / "autodrive_r2"):
        if (d / "config.json").is_file() and (d / "model.safetensors.index.json").is_file():
            return d
    raise FileNotFoundError(f"AutoDrive-R2 weights missing under {folder}. "
                            "Run ROVER=autodrive_r2 bash gpu_jobs/mars-three/download_weights.sh first.")


def ensure_deps(deps_dir: Path) -> dict:
    Path(deps_dir).mkdir(parents=True, exist_ok=True)
    return {}


def _use_paths(deps_dir) -> None:
    p = str(deps_dir)
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)


def load_model(weights: Path, device: str):
    from transformers import (AutoTokenizer, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration,
                              Qwen2_5_VLProcessor, Qwen2VLImageProcessor, Qwen2VLVideoProcessor)
    weights = Path(weights)
    # preprocessor_config.json names Qwen2_5_VLImageProcessor; transformers 4.55 implements it as Qwen2VLImageProcessor
    proc = Qwen2_5_VLProcessor(image_processor=Qwen2VLImageProcessor.from_pretrained(str(weights)),
                               tokenizer=AutoTokenizer.from_pretrained(str(weights)),
                               video_processor=Qwen2VLVideoProcessor.from_pretrained(str(weights)))
    chat = weights / "chat_template.json"
    if chat.is_file():
        import json as _json
        proc.chat_template = _json.loads(chat.read_text()).get("chat_template", proc.chat_template)
    tiny = device == "cpu" and os.environ.get("AUTODRIVE_R2_FULL_CPU") != "1"
    if tiny:
        cfg = Qwen2_5_VLConfig.from_pretrained(str(weights))
        # 7B-width embeddings alone are ~1.1B params (vocab 152064 x 3584, untied), too big for 15 GiB RAM,
        # so the tiny check also narrows the widths (head dim stays 128).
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
        tc = cfg.text_config  # transformers 4.55 keeps the language widths here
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
        # rotary buffers were created on meta; recompute them from each module's own rope_init_fn
        for mod in model.modules():
            if hasattr(mod, "inv_freq") and hasattr(mod, "rope_init_fn"):
                inv, scale = mod.rope_init_fn(mod.config, "cpu")
                mod.inv_freq = inv.to(torch.float32)
                if hasattr(mod, "original_inv_freq"):
                    mod.original_inv_freq = mod.inv_freq
        model = model.half()
    else:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(weights), torch_dtype=torch.float16,
                                                                   attn_implementation="sdpa")
    model.to(device).eval()
    return (model, proc, tiny), {"params": int(sum(p.numel() for p in model.parameters())),
                                 "weights": "tiny random-init (CPU)" if tiny else "real GD-ML/AutoDrive-R2-7B"}


def information_text(ego: dict) -> str:
    vel = [float(v) for v in ego.get("velocity", (0.0, 0.0))]
    acc = [float(v) for v in ego.get("acceleration", (0.0, 0.0))]
    hist = [[float(v) for v in p[:3]] for p in (ego.get("history") or [[0.0, 0.0, 0.0]] * 4)]
    hist = [hist[0]] * (4 - len(hist)) + hist if len(hist) < 4 else hist[-4:]
    n = len(hist)
    span = 0.5 * (n - 1)
    parts = []
    for i, p in enumerate(hist):
        if i < n - 1:
            d = math.hypot(hist[i + 1][0] - p[0], hist[i + 1][1] - p[1])
            v = d / 0.5
        else:
            v = math.hypot(vel[0], vel[1])
        if i == n - 1:
            ax, ay = acc[0], acc[1]
        elif i < n - 1:
            if i + 2 <= n - 1:
                d2 = math.hypot(hist[i + 2][0] - hist[i + 1][0], hist[i + 2][1] - hist[i + 1][1]) / 0.5
            else:
                d2 = math.hypot(vel[0], vel[1])
            ax, ay = (d2 - v) / 0.5, 0.0
        dyaw = math.remainder(hist[min(i + 1, n - 1)][2] - hist[max(i - 1, 0) if i == n - 1 else i][2], 2 * math.pi)
        dist = v * (0.5 if i < n - 1 else 0.5)
        steer = dyaw / dist if dist > 0.25 else 0.0
        t = 0.5 * (n - 1 - i)
        parts.append(f"(t-{t:.1f}s) [{p[0]:.1f}, {p[1]:.1f}], Acceleration: X {ax:.2f}, Y {ay:.2f} m/s^2, "
                     f"Velocity: {v:.2f} m/s, Steering angle: {steer:.2f} (positive: left turn, negative: right turn)")
    return ("You are an autonomous driving agent. You have access to a front view camera image of a vehicle <image>. "
            "Your task is to do your best to predict future waypoints for the vehicle over the next 3 timesteps, given "
            "the vehicle's intent inferred from the images.Provided are the previous ego vehicle status recorded over "
            f"the last {span:.1f} seconds (at 0.5-second intervals). This includes the x and y coordinates of the ego "
            "vehicle. Positive x means forward direction while positive y means leftwards. The data is presented in the "
            "format [x, y]:." + ", ".join(parts))


def parse_answer(text: str):
    m = re.search(r"<answer>(.*?)</answer>", text or "", flags=re.DOTALL)
    body = m.group(1) if m else (text or "")
    pairs = re.findall(r"\[\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*\]", body)
    if not pairs:
        pairs = re.findall(r"\(\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*\)", body)
    if not pairs:
        return None
    return np.array([[float(a), float(b)] for a, b in pairs], dtype=np.float32)


class AutoDriveR2Adapter(Adapter):
    rover_key = "autodrive_r2"

    def setup(self) -> None:
        self.deps_dir = self.cache / "pydeps" / "autodrive_r2"
        self.deps = ensure_deps(self.deps_dir)
        _use_paths(self.deps_dir)
        self.weights = ensure_weights(self.cache / "weights" / "autodrive_r2")

    def load(self) -> None:
        _use_paths(self.deps_dir)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        (self.model, self.proc, self.tiny), info = load_model(self.weights, self.device)
        self.info = {**info, "device": f"{self.device} fp16", "command_free": True}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        from PIL import Image
        im = np.asarray(frames[-1]["cam_f0"])[..., :3].astype(np.uint8)
        info = information_text(ego)
        text = TEMPLATE.format(original_task=None, original_information=info, original_problem=PROBLEM)
        return {"image": Image.fromarray(im), "text": text, "information": info}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        messages = [{"role": "user", "content": [{"type": "image", "image": inputs["image"]},
                                                 {"type": "text", "text": inputs["text"]}]}]
        chat = self.proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        enc = self.proc(text=[chat], images=[inputs["image"]], return_tensors="pt").to(self.device)
        if "pixel_values" in enc:
            enc["pixel_values"] = enc["pixel_values"].half()
        torch.manual_seed(0)
        max_new = 96 if getattr(self, "tiny", False) else 4096
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=0.8, top_p=0.001,
                                      top_k=0)
        text = self.proc.tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        arr = parse_answer(text)
        parsed = arr is not None
        if arr is None:
            arr = np.zeros((6, 2), np.float32)
        arr = arr[:6]
        if len(arr) < 6:
            arr = np.concatenate([arr, np.repeat(arr[-1:], 6 - len(arr), 0)])
        head = plan_mod.derive_heading(arr.tolist())
        return torch.tensor(head, dtype=torch.float32)[None], {"text": text[:800], "parsed": parsed,
                                                                "command_free": True}

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=raw, dt=0.5, heading_source="derived_tangent")

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, 1600)[None, :, None].repeat(900, 0).repeat(3, 2).astype(np.uint8)
        ego = {"velocity": (0.0, 0.0), "acceleration": (0.0, 0.0), "history": [[0.0, 0.0, 0.0]] * 4}
        traj, extra = self.forward(self.preprocess([{"cam_f0": g}], ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 1600x900 front camera, zero speed, no command (command-free)",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(v), 4) for v in traj[0, 0]],
                "last_pose": [round(float(v), 4) for v in traj[0, -1]],
                "plan_abs_sum": round(float(traj.abs().sum()), 4),
                "parsed": extra["parsed"], "text": extra["text"],
                "command": legacy_single_command(traj)}
