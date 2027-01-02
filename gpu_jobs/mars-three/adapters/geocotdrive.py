"""GeoCoTDrive (TabGuigui/GeoCoTDrive @fe1eda40), NAVSIM stage-2 checkpoint HF tabguigui/geocotdrive_stage2
checkpoint-1606 (Qwen2.5-VL-3B + Depth Anything 3 metric-large geometric encoder, BF16 shards).

Released NAVSIM eval (geocotdrive_navsim/scripts/evaluation/eval.sh, agent qwen_geocot_agent_scheduler_fix):
  cam_type single -> current front camera only; MAX_PIXELS 2073600; num_geo_tokens 192 = 3 boxes x 8 x 8 ROI.
  prompt: system text, front image, 4 history ego poses (t-3..t-0, x y heading), navigation command, current
  velocity and acceleration.
  stage 1: greedy, stop at <GEO_COT>; the text before it holds grounding boxes <x1, y1, x2, y2> in [0, 1].
  stage 2: continue after the stage-1 text + <GEO_COT> + 192 <GEO_TOKEN>; DA3 features of the front image
  (504x504) are ROI-sampled at the boxes (padded / cut to 3 boxes) and written into the <GEO_TOKEN> positions.
  output: [PT, (x, y, heading) x 8], 0.5 s apart. Unparsable output -> official zeros.

Fairness: front camera + ego history poses, velocity, acceleration + turn command. No LiDAR, goal, route or map.

Deviations (none changes a weight):
  - FP16 instead of BF16; sdpa attention instead of flash_attention_2.
  - The ms-swift fork is not installed. The GeoCoT model class, prompt and two-stage decoding are reproduced here
    from ms-swift/swift/llm/model/model/geocot.py, template/template/geocot.py and the agent.
  - DA3 is built from the vendored Depth-Anything-3 config (da3metric-large) instead of from_pretrained on the
    training path /data/pretrain/DA3METRIC-LARGE; the checkpoint holds every geometric_model tensor.
  - Both generation stages use the KV cache and compute only the last position's logits; the saved checkpoint
    config disables caching because it was written during training.
  - DA3 export-only imports (moviepy.editor, pycolmap, trimesh) are stubbed when missing.
"""

from __future__ import annotations

import importlib.util
import re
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

REPO = "https://github.com/TabGuigui/GeoCoTDrive.git"
REPO_SHA = "fe1eda4043e54b90fd3267e7fc0a3e472704d686"
FILES = ("added_tokens.json", "chat_template.jinja", "config.json", "generation_config.json", "merges.txt",
         "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "model.safetensors.index.json",
         "preprocessor_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
         "video_preprocessor_config.json", "vocab.json")
DEPS = ("transformers==4.55.4", "tokenizers==0.21.4", "huggingface_hub==0.34.4", "qwen-vl-utils==0.0.14",
        "safetensors", "regex", "pillow", "accelerate", "requests", "urllib3", "tqdm", "pyyaml", "omegaconf", "addict", "einops", "plyfile")
MAX_PIXELS = 2073600
GEO_COT = "<GEO_COT>"
GEO_TOKEN = "<GEO_TOKEN>"
NUM_GEO_TOKENS = 192
BOX_PATTERN = re.compile(r"<\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*>")
PT_PATTERN = re.compile(r"\[PT, ((?:\([-+]?\d*\.\d+, [-+]?\d*\.\d+, [-+]?\d*\.\d+\)(?:, )?){8,9})\]")

SYSTEM = """
You are a vehicle trajectory prediction model for autonomous driving. Your task is to predict the ego vehicle's 4-second trajectory based on the following inputs: multi-view images from 8 cameras, ego vehicle states (position), and discrete navigation commands. The input provides a 2-second history, and your output should ensure a safe trajectory for the next 4 seconds. Your predictions must adhere to the following metrics:
1. **No at-fault Collisions (NC)**: Avoid collisions with other objects/vehicles.
2. **Drivable Area Compliance (DAC)**: Stay within the drivable area.
3. **Time to Collision (TTC)**: Maintain a safe distance from other vehicles.
4. **Ego Progress (EP)**: Ensure the ego vehicle moves forward without being stuck.
5. **Comfort (C)**: Avoid sharp turns and sudden decelerations.
6. **Driving Direction Compliance (DDC)**: Align with the intended driving direction.
For evaluation, use the **PDM Score**, which combines these metrics: **PDM Score** = NC * DAC * (5*TTC + 5*EP + 2*C + 0*DDC) / 12.
Your predictions will be evaluated through a non-reactive 4-second simulation with an LQR controller and background actors following their recorded trajectories. The better your predictions, the higher your score.
"""
OUTPUT_REQ = ("\nOutput requirements:\n- Predict 8 future trajectory points\n- Each point format: (x:float, y:float, heading:float)"
              "\n- Use [PT, ...] to encapsulate the trajectory\n- Maintain numerical precision to 2 decimal places"
              "\n- Include the planning-related grounding positions that support the trajectory decision. Write those positions as coordinate boxes in the form <x, y, x, y> and append <GEO_COT> indicator after the grounding content. The final trajectory anwser should consider the grounding result and corresponding geometric feature.")


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_weights(folder: Path) -> Path:
    folder = Path(folder)
    cands = [folder, folder / "checkpoint-1606"]
    for d in cands:
        if all((d / f).is_file() for f in FILES):
            return d
    raise FileNotFoundError(f"GeoCoTDrive weights missing under {folder}. "
                            "Run ROVER=geocotdrive bash gpu_jobs/mars-three/download_weights.sh first.")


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


def _use_paths(deps_dir, repo: Path) -> None:
    for p in (str(Path(repo) / "Depth-Anything-3-main" / "src"), str(deps_dir)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    for n in ("moviepy.editor", "pycolmap", "trimesh"):
        if n in sys.modules:
            continue
        try:
            found = importlib.util.find_spec(n) is not None
        except ModuleNotFoundError:
            found = False
        if not found:
            sys.modules[n] = types.ModuleType(n)


def format_number(n, decimal_places=2):
    if abs(round(n, decimal_places)) <= 1e-2:
        return 0.0
    return f"{n:+.{decimal_places}f}"


def build_model_class():
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import Qwen2_5_VLForConditionalGeneration
    from depth_anything_3.cfg import create_object, load_config
    from depth_anything_3.registry import MODEL_REGISTRY

    class GeometricProjector(nn.Module):
        def __init__(self, input_dim, output_dim):
            super().__init__()
            self.input_norm = nn.LayerNorm(input_dim)
            self.fc1 = nn.Linear(input_dim, output_dim)
            self.act = nn.GELU()
            self.fc2 = nn.Linear(output_dim, output_dim)
            self.output_norm = nn.LayerNorm(output_dim)

        def forward(self, x):
            x = self.input_norm(x)
            x = self.fc1(x)
            x = self.act(x)
            x = self.fc2(x)
            return self.output_norm(x)

    def roi_grid_sample(feature_map, boxes, output_size=8):
        grids = []
        for box in boxes:
            x1, y1, x2, y2 = box
            xs = torch.linspace(x1, x2, output_size, device=feature_map.device, dtype=feature_map.dtype)
            ys = torch.linspace(y1, y2, output_size, device=feature_map.device, dtype=feature_map.dtype)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            grids.append(torch.stack([xx * 2 - 1, yy * 2 - 1], dim=-1))
        grids = torch.stack(grids, dim=0)
        fm = feature_map.expand(boxes.shape[0], -1, -1, -1)
        return F.grid_sample(fm, grids, mode="bilinear", padding_mode="zeros", align_corners=True)

    class GeoCoT(Qwen2_5_VLForConditionalGeneration):
        def __init__(self, config):
            super().__init__(config)
            gc = config.geometric_config
            da3 = nn.Module()
            da3.model = create_object(load_config(MODEL_REGISTRY["da3metric-large"]))
            self.geometric_model = da3
            self.geometric_proj = GeometricProjector(da3.model.backbone.pretrained.embed_dim, config.hidden_size)
            self.roi_size = int(gc.get("roi_size", 8))
            self.interleaved = gc.get("interleaved", "local")

        def prepare_inputs_for_generation(self, *args, geometric_pixel_values=None, geo_boxes=None, **kwargs):
            mi = super().prepare_inputs_for_generation(*args, **kwargs)
            if geometric_pixel_values is not None:
                mi["geometric_pixel_values"] = geometric_pixel_values
            if geo_boxes is not None:
                mi["geo_boxes"] = geo_boxes
            return mi

        def _geo_embeds(self, gpv, geo_boxes):
            mean = torch.tensor([123.675, 116.28, 103.53], device=gpv.device, dtype=gpv.dtype).view(1, 3, 1, 1)
            std = torch.tensor([58.395, 57.12, 57.375], device=gpv.device, dtype=gpv.dtype).view(1, 3, 1, 1)
            x = ((gpv - mean) / std).to(self.dtype).unsqueeze(1)
            feats, _ = self.geometric_model.model.backbone(x, cam_token=None, export_feat_layers=[4, 11, 17, 23],
                                                          ref_view_strategy="saddle_balanced")
            emb = self.geometric_proj(feats[-1][0].squeeze(1))
            if geo_boxes is None or self.interleaved != "local":
                return emb
            b, n, c = emb.shape
            side = int(n ** 0.5)
            fmap = emb.view(b, side, side, c).permute(0, 3, 1, 2).contiguous()
            out = []
            for i in range(b):
                roi = roi_grid_sample(fmap[i:i + 1], geo_boxes[i], output_size=self.roi_size)
                out.append(roi.permute(0, 2, 3, 1).reshape(-1, c))
            return torch.stack(out)

        def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                    inputs_embeds=None, labels=None, use_cache=None, output_attentions=None,
                    output_hidden_states=None, return_dict=None, pixel_values=None, pixel_values_videos=None,
                    image_grid_thw=None, video_grid_thw=None, rope_deltas=None, cache_position=None,
                    second_per_grid_ts=None, geometric_pixel_values=None, geo_boxes=None, logits_to_keep=0, **kw):
            if inputs_embeds is None and geometric_pixel_values is not None and input_ids.shape[1] != 1:
                inputs_embeds = self.get_input_embeddings()(input_ids)
                if pixel_values is not None:
                    vis = self.visual if hasattr(self, "visual") else self.model.visual
                    img = vis(pixel_values.type(vis.dtype), grid_thw=image_grid_thw)
                    mask = (input_ids == self.config.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
                    inputs_embeds = inputs_embeds.masked_scatter(mask, img.to(inputs_embeds.dtype))
                sel = input_ids == self.config.geo_token_id
                if sel.any():
                    geo = self._geo_embeds(geometric_pixel_values, geo_boxes)
                    for b in range(input_ids.shape[0]):
                        idx = sel[b].nonzero(as_tuple=False).flatten()
                        if idx.numel() == 0:
                            continue
                        if idx.numel() != geo[b].shape[0]:
                            raise ValueError(f"GEO_TOKEN count {idx.numel()} != geometric features {geo[b].shape[0]}")
                        inputs_embeds[b, idx] = geo[b].to(inputs_embeds.dtype)
            return super().forward(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                                   past_key_values=past_key_values, inputs_embeds=inputs_embeds, labels=labels,
                                   use_cache=use_cache, output_attentions=output_attentions,
                                   output_hidden_states=output_hidden_states, return_dict=return_dict,
                                   pixel_values=pixel_values, pixel_values_videos=pixel_values_videos,
                                   image_grid_thw=image_grid_thw, video_grid_thw=video_grid_thw,
                                   rope_deltas=rope_deltas, cache_position=cache_position,
                                   second_per_grid_ts=second_per_grid_ts, logits_to_keep=logits_to_keep, **kw)

    return GeoCoT


def verify_checkpoint(weights: Path) -> dict:
    """Read the released shards without instantiating the model: tensor count and key groups."""
    from safetensors import safe_open
    keys = []
    for f in sorted(Path(weights).glob("*.safetensors")):
        with safe_open(str(f), framework="pt", device="cpu") as h:
            keys.extend(h.keys())
    groups = {}
    for k in keys:
        g = k.split(".")[0]
        groups[g] = groups.get(g, 0) + 1
    return {"checkpoint_tensors": len(keys), "checkpoint_groups": groups}


def enable_kv_cache(model) -> None:
    # The checkpoint config has use_cache false (training). The model is constructed directly, so its
    # generation_config copies that value; changing only model.config.use_cache leaves generation uncached.
    model.config.use_cache = True
    tc = getattr(model.config, "text_config", None)
    if tc is not None:
        tc.use_cache = True
    model.generation_config.use_cache = True


def load_model(weights: Path):
    import os
    tiny = not torch.cuda.is_available() and os.environ.get("GEOCOTDRIVE_FULL_CPU") != "1"
    if tiny:
        return load_tiny(weights)
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoProcessor
    from accelerate import init_empty_weights
    from safetensors import safe_open
    cfg = AutoConfig.from_pretrained(str(weights))
    cls = build_model_class()
    # Build on meta and assign checkpoint tensors directly: a normal FP32 construction plus the BF16 shards
    # peaks above the 15 GiB CPU RAM.
    with init_empty_weights():
        model = cls(cfg)
    sd = {}
    for f in sorted(Path(weights).glob("*.safetensors")):
        with safe_open(str(f), framework="pt", device="cpu") as h:
            for k in h.keys():
                src = k
                if k.startswith("visual."):
                    k = "model." + k  # transformers >= 4.52 nests the vision tower under model.
                elif k.startswith("model."):
                    k = "model.language_model." + k[len("model."):]
                sd[k] = h.get_tensor(src).half()
    if "lm_head.weight" not in sd and "model.language_model.embed_tokens.weight" in sd:
        sd["lm_head.weight"] = sd["model.language_model.embed_tokens.weight"]
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    del sd
    missing = [k for k in missing if k != "lm_head.weight"]
    meta = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.is_meta]
    if meta:
        raise RuntimeError(f"GeoCoTDrive tensors left on meta: {meta[:5]}")
    model = model.half().eval()
    model.tie_weights()
    enable_kv_cache(model)
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    proc = AutoProcessor.from_pretrained(str(weights), max_pixels=MAX_PIXELS)
    info = {"params": int(sum(p.numel() for p in model.parameters())), "missing": len(missing),
            "unexpected": len(unexpected), "missing_keys": missing[:5], "unexpected_keys": list(unexpected)[:5]}
    return model, proc, info


def parse_boxes(text: str):
    prefix = (text or "").split("[PT", 1)[0]
    boxes = []
    for m in BOX_PATTERN.findall(prefix):
        x1, y1, x2, y2 = [float(v) for v in m]
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2, y2])
    return boxes


def coerce_boxes(boxes):
    if not boxes:
        return None
    b = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
    if b.shape[0] > 3:
        b = b[:3]
    if b.shape[0] < 3:
        b = torch.cat([b, torch.zeros((3 - b.shape[0], 4))], dim=0)
    return b


def parse_traj(text: str):
    m = PT_PATTERN.search(text or "")
    if not m:
        return None
    coords = re.findall(r"\(([-+]?\d*\.\d+), ([-+]?\d*\.\d+), ([-+]?\d*\.\d+)\)", m.group(1))[:8]
    return np.array(coords, dtype=np.float32)


def load_tiny(weights: Path):
    # Real-weight CPU generation of the 3B model did not finish stage 1 within 20 min (and a plain FP32 load
    # exceeded 15 GiB RAM). On CPU, check the checkpoint tensors and run a tiny random-init model of the same
    # architecture, including the full DA3 metric-large encoder. CUDA runs load the real weights.
    from transformers import AutoConfig, AutoProcessor
    info = verify_checkpoint(weights)
    cfg = AutoConfig.from_pretrained(str(weights))
    cfg.num_hidden_layers = 2
    cfg.hidden_size = 512
    cfg.intermediate_size = 512
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2
    tc = getattr(cfg, "text_config", None)
    if tc is not None:
        tc.num_hidden_layers, tc.hidden_size, tc.intermediate_size = 2, 512, 1024
        tc.num_attention_heads, tc.num_key_value_heads = 4, 2
    v = cfg.vision_config
    v.depth = 24  # DA3-independent; vision fullatt indexes stay valid below depth
    v.hidden_size = 128
    v.intermediate_size = 256
    v.num_heads = 4
    v.out_hidden_size = 512
    cls = build_model_class()
    torch.manual_seed(0)
    model = cls(cfg).half().eval()
    enable_kv_cache(model)
    proc = AutoProcessor.from_pretrained(str(weights), max_pixels=MAX_PIXELS)
    info.update({"model": "tiny random-init (CPU test only)",
                 "params": int(sum(p.numel() for p in model.parameters()))})
    return model, proc, info


class GeoCoTDriveAdapter(Adapter):
    rover_key = "geocotdrive"

    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "GeoCoTDrive")
        self.deps_dir = self.cache / "pydeps" / "geocotdrive"
        self.deps = ensure_deps(self.deps_dir)
        _use_paths(self.deps_dir, self.repo)
        self.weights = ensure_weights(self.cache / "weights" / "geocotdrive")

    def load(self) -> None:
        _use_paths(self.deps_dir, self.repo)
        self.model, self.proc, info = load_model(self.weights)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.tok = self.proc.tokenizer if self.proc is not None else None
        self.info = {**info, "device": f"{self.device} fp16"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        from PIL import Image
        img = Image.fromarray(np.asarray(frames[-1]["cam_f0"])[..., :3].astype(np.uint8))
        hist = [[float(v) for v in p] for p in (ego.get("history") or [[0.0, 0.0, 0.0]] * 4)]
        hist = [hist[0]] * (4 - len(hist)) + hist if len(hist) < 4 else hist[-4:]
        htxt = " ".join(f"   - t-{3 - i}: ({format_number(p[0])}, {format_number(p[1])}, {format_number(p[2])})"
                        for i, p in enumerate(hist))
        cmd = [float(x) for x in (ego.get("command") or [0.0, 1.0, 0.0, 0.0])][:3]
        label = ["turn left", "go straight", "turn right"][max(range(3), key=lambda k: cmd[k])] if any(cmd) else "unknown"
        vel = [float(v) for v in ego.get("velocity", (0.0, 0.0))]
        acc = [float(v) for v in ego.get("acceleration", (0.0, 0.0))]
        common = ("As an autonomous driving system, predict the vehicle's trajectory based on:\n"
                  "1. Visual perception from front camera view\n"
                  f"2. Historical motion context (last 4 timesteps):{htxt}\n"
                  f"3. Active navigation command: [{label.upper()}]")
        vel_acc = (f"\n4. Current velocity: ({format_number(vel[0])}, {format_number(vel[1])})"
                   f"\n5. Current acceleration: ({format_number(acc[0])}, {format_number(acc[1])})")
        question = f"\n{common}{vel_acc}{OUTPUT_REQ}"
        return {"image": img, "question": question, "command_label": label}

    def _encode(self, image, text):
        content = [{"type": "image", "image": image}, {"type": "text", "text": text}]
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]
        prompt = self.proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return prompt

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        from PIL import Image
        img = inputs["image"]
        prompt = self._encode(img, inputs["question"])
        enc = self.proc(text=[prompt], images=[img], return_tensors="pt").to(self.device)
        geo_id = self.tok.convert_tokens_to_ids(GEO_COT)
        tiny = bool(self.info.get("model", "").startswith("tiny"))
        lim1, lim2 = (48, 96) if tiny else (256, 512)
        with torch.no_grad():
            out1 = self.model.generate(**enc, max_new_tokens=lim1, do_sample=False, use_cache=True, stop_strings=[GEO_COT],
                                       tokenizer=self.tok, pad_token_id=self.tok.pad_token_id or 151643)
        ids1 = out1[0][enc["input_ids"].shape[1]:].tolist()
        stage1 = self.tok.decode(ids1, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        stage1 = stage1.replace("<|im_end|>", "").replace("<|endoftext|>", "")
        if GEO_COT not in stage1:
            stage1 = f"{stage1.rstrip()} {GEO_COT}".strip()
        boxes = parse_boxes(stage1)
        # stage 2: continue the assistant turn after stage-1 text, then 192 geometric tokens
        s1_ids = self.tok(stage1, add_special_tokens=False)["input_ids"]
        ids = enc["input_ids"][0].tolist() + s1_ids
        last = max(i for i, t in enumerate(ids) if t == geo_id)
        geo_tok = self.tok.convert_tokens_to_ids(GEO_TOKEN)
        ids = ids[:last + 1] + [geo_tok] * NUM_GEO_TOKENS + ids[last + 1:]
        input_ids = torch.tensor([ids], device=self.device)
        attn = torch.ones_like(input_ids)
        g = img.convert("RGB").resize((504, 504), Image.Resampling.BICUBIC)
        gpv = torch.from_numpy(np.array(g)).permute(2, 0, 1).contiguous().float().unsqueeze(0).to(self.device)
        gb = coerce_boxes(boxes)
        if gb is None:
            # No valid grounding box: the official template passes no geo_boxes and the full 36x36 DA3 map
            # (1296 tokens) cannot fill the 192 <GEO_TOKEN> slots. Use 3 zero boxes (the padding the template
            # applies to short box lists) so the geometric path still runs; recorded in the output.
            gb = torch.zeros((3, 4), dtype=torch.float32)
            self.no_box_fallback = True
        else:
            self.no_box_fallback = False
        kw = {"pixel_values": enc["pixel_values"], "image_grid_thw": enc["image_grid_thw"],
              "geometric_pixel_values": gpv}
        if gb is not None:
            kw["geo_boxes"] = gb.unsqueeze(0).to(self.device)
        with torch.no_grad():
            out2 = self.model.generate(input_ids=input_ids, attention_mask=attn, max_new_tokens=lim2, do_sample=False, use_cache=True,
                                       pad_token_id=self.tok.pad_token_id or 151643, **kw)
        text = self.tok.decode(out2[0][input_ids.shape[1]:], skip_special_tokens=True,
                               clean_up_tokenization_spaces=False)
        traj = parse_traj(text)
        parsed = traj is not None
        if traj is None:
            traj = np.zeros((8, 3), dtype=np.float32)
        return torch.tensor(traj[None], dtype=torch.float32), {"stage1": stage1[:400], "stage2": text[:400],
                                                               "boxes": boxes, "parsed": parsed}

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=raw, dt=0.5, heading_source="model")

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, 1600)[None, :, None].repeat(900, 0).repeat(3, 2).astype(np.uint8)
        frame = {"cam_f0": g}
        ego = {"velocity": (0.0, 0.0), "acceleration": (0.0, 0.0), "command": [0.0, 1.0, 0.0, 0.0],
               "history": [[0.0, 0.0, 0.0]] * 4}
        traj, extra = self.forward(self.preprocess([frame], ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 1600x900 front camera, straight command, zero speed",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(x), 4) for x in traj[0, 0]],
                "last_pose": [round(float(x), 4) for x in traj[0, -1]],
                "stage1": extra["stage1"], "stage2": extra["stage2"], "boxes": extra["boxes"],
                "parsed": extra["parsed"], "no_box_fallback": getattr(self, "no_box_fallback", None), "command": legacy_single_command(traj)}
