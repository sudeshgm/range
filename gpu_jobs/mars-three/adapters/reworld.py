"""ReWorld (xiaomi-research/ReWorld @7dfacf35, HF tz2026/ReWorld), DriveLaW-lineage LTX-Video world-action planner.

Released NAVSIM evaluation (DriveLaW-Act/scripts/evaluation/run_videodrive_agent_pdm_score_evaluation.sh ->
configs/ltx_model/video_model_infer_navsim_eval.yaml, view_mode "front", agent videodrive_agent.forward_test):
  images   cam_f0 of the last 4 NAVSIM frames (2 s), each resized to 768x1344, fed as LTXVideoCondition at frame 0.
  context  cmd_onehot = NAVSIM driving command, vel, acc, and ego_status = last row of
           [pose(3), vel(2), acc(2), driving_command(4)] (ego_status_utils).
  text     fixed dashboard-camera caption (+ fixed negative prompt).
  model    LTXVideoTransformer3DModelWithIG (28 layers, action expert) loaded from ReWorld-Act
           (diffusion_pytorch_model.safetensors; ReWorld-Video is the Stage-1 video generator and is not used by the
           planner eval, whose config names a single diffusion_model.model_path). T5-XXL text encoder, tokenizer and
           AutoencoderKLLTXVideo from Lightricks/LTX-Video-0.9.5.
  sample   10 flow-matching steps, guidance 1.0, num_frames 18, return_action, action_chunk 8, action_dim 3,
           noise_seed 42. Actions clamped to [-1, 1] and denormalised by denorm_odo -> 8 poses (x, y, heading) at 0.5 s.

Inputs: front camera history + ego velocity / acceleration / past poses + turn command. No LiDAR, goal, route or map.
Precision: FP16 only (the release hardcodes torch.bfloat16 and stores BF16). BF16 safetensors are converted tensor by
tensor to FP16 copies under cache/weights/reworld_fp16. The real model (Act 4.1 GB + T5 ~19 GB + VAE 2.5 GB) does not
fit this 15 GiB RAM box, so on CPU the check uses a tiny random-init FP32 model of the same architecture (2 layers,
32 heads) with a tiny VAE and zero text embeddings.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import pinned_fetch
import plan as plan_mod
from adapters.base import Adapter, legacy_single_command

REPO = "https://github.com/xiaomi-research/ReWorld.git"
REPO_SHA = "7dfacf354ac13c41ab5f3f3059beb1b02b1b1d59"
ACT = "ReWorld-Act/diffusion_pytorch_model.safetensors"
LTX_FILES = ("model_index.json", "scheduler/scheduler_config.json", "text_encoder/config.json",
             "text_encoder/model.safetensors.index.json", "text_encoder/model-00001-of-00004.safetensors",
             "text_encoder/model-00002-of-00004.safetensors", "text_encoder/model-00003-of-00004.safetensors",
             "text_encoder/model-00004-of-00004.safetensors", "tokenizer/added_tokens.json",
             "tokenizer/special_tokens_map.json", "tokenizer/spiece.model", "tokenizer/tokenizer_config.json",
             "vae/config.json", "vae/diffusion_pytorch_model.safetensors")
DEPS = ("diffusers==0.44.0", "transformers==5.27.1", "tokenizers==0.23.3", "huggingface_hub==2.9.0", "safetensors",
        "sentencepiece", "pydantic", "timm", "einops", "pyyaml", "pillow", "regex", "filelock", "fsspec", "packaging",
        "tqdm", "requests", "numpy", "httpx2", "httpcore2", "h11", "idna",
        "certifi", "truststore", "typing_extensions", "anyio", "hf-xet", "pydantic_core",
        "annotated_types", "typing_inspection", "opencv-python-headless", "urllib3", "charset_normalizer")
H, W = 768, 1344
PROMPT = ("A high-quality, photorealistic dashboard camera view of autonomous driving. "
          "Based on the past 2 seconds videos, "
          "predict and generate the next 4 seconds of realistic driving continuation, "
          "Maintain temporal consistency, stable camera perspective, natural motion flow without jitter or artifacts, "
          "clear details, and realistic physics. ")
NEGATIVE = ("worst quality, low quality, blurry, jittery, distorted, motion blur, ghosting, "
            "flickering, stuttering, camera shake, unstable footage, warping, trailing artifacts, "
            "temporal inconsistency, jerky motion, choppy framerate")
DIT_CFG = dict(activation_fn="gelu-approximate", attention_bias=True, attention_head_dim=64, attention_out_bias=True,
               caption_channels=4096, cross_attention_dim=2048, in_channels=128, norm_elementwise_affine=False,
               norm_eps=1e-6, num_attention_heads=32, num_layers=28, out_channels=128, patch_size=1, patch_size_t=1,
               qk_norm="rms_norm_across_heads", action_expert=True, action_in_channels=3,
               action_num_attention_heads=16, action_attention_head_dim=32)


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_weights(folder: Path) -> tuple[Path, Path]:
    folder = Path(folder)
    act = None
    for d in (folder, folder / "reworld"):
        if (d / ACT).is_file():
            act = d / ACT
    ltx = None
    need = LTX_FILES if torch.cuda.is_available() else ("scheduler/scheduler_config.json", "vae/config.json")
    for d in (folder / "ltx095", folder / "reworld" / "ltx095", folder.parent / "ltx095"):
        if all((d / f).is_file() for f in need):
            ltx = d
    if ltx is None or (act is None and torch.cuda.is_available()):
        raise FileNotFoundError(f"ReWorld weights missing under {folder}. "
                                "Run ROVER=reworld bash gpu_jobs/mars-three/download_weights.sh first.")
    return act, ltx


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
        tv = "torchvision==0.29.2+cpu" if torch.version.cuda is None else "torchvision==0.29.2"
        if importlib.util.find_spec("pip") is not None:
            cmd = [sys.executable, "-m", "pip", "install"]
        else:
            cmd = ["uv", "pip", "install", "--python", sys.executable]
        idx = ["--index-url", "https://download.pytorch.org/whl/cpu"] if torch.version.cuda is None else []
        subprocess.run([*cmd, "--quiet", "--no-deps", "--target", str(deps_dir), *idx, tv], check=True)
        for d in deps_dir.iterdir():
            if d.name == "torch" or d.name.startswith(("torch-", "nvidia", "cuda")):
                shutil.rmtree(d) if d.is_dir() else d.unlink()
        marker.write_text("ok\n")
    return {}


def _use_paths(deps_dir) -> None:
    p = str(deps_dir)
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)


def _repo_path(repo: Path) -> None:
    r = str(Path(repo) / "DriveLaW-Act")
    if r not in sys.path:
        sys.path.insert(1, r)


def fp16_copy(src: Path, dst: Path) -> Path:
    """Convert a BF16 safetensors file tensor by tensor to an FP16 copy (never materialise BF16 in the model)."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    src, dst = Path(src), Path(dst)
    with safe_open(str(src), "pt") as f:
        dtypes = {f.get_slice(k).get_dtype() for k in f.keys()}
    if "BF16" not in dtypes:
        return src
    if dst.is_file():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    out = {}
    with safe_open(str(src), "pt") as f:
        meta = f.metadata()
        for k in f.keys():
            t = f.get_tensor(k)
            out[k] = t.to(torch.float16) if t.dtype == torch.bfloat16 else t
    save_file(out, str(tmp), metadata=meta or {"format": "pt"})
    del out
    tmp.replace(dst)
    return dst


def _random_init(model: torch.nn.Module) -> None:
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, prm in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                prm.fill_(1.0)
            elif name.endswith("bias"):
                prm.zero_()
            else:
                prm.normal_(0.0, 0.02, generator=gen)
        for _, buf in model.named_buffers():
            if not torch.isfinite(buf.float()).all():
                buf.zero_()


def denorm_odo(a: torch.Tensor) -> torch.Tensor:
    x = (a[..., 0:1] + 1) / 2 * 66.74 - 1.57
    y = (a[..., 1:2] + 1) / 2 * 42 - 19.68
    h = (a[..., 2:3] + 1) / 2 * 3.53 - 1.67
    return torch.cat([x, y, h], dim=-1)


def load_model(repo: Path, weights, device: str, cache: Path):
    _repo_path(repo)
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.models.autoencoders.autoencoder_kl_ltx import AutoencoderKLLTXVideo
    from navsim.agents.videodrive.video_models.ltx_models.transformer_ltx_ig_anchor import (
        LTXVideoTransformer3DModelWithIG)
    from navsim.agents.videodrive.video_models.pipeline.pipeline_ltx_condition import LTXConditionPipeline
    tiny = device == "cpu"
    if tiny:
        cfg = dict(DIT_CFG, num_layers=2)
        with torch.device("meta"):
            tr = LTXVideoTransformer3DModelWithIG(**cfg)
        tr = tr.to_empty(device="cpu")
        _random_init(tr)
        tr = tr.float().eval()
        act, ltx = weights if isinstance(weights, tuple) else (None, None)
        vcfg = json.loads((Path(ltx) / "vae" / "config.json").read_text()) if ltx is not None else None
        if vcfg is None:
            raise FileNotFoundError("LTX VAE config missing")
        for k in ("_class_name", "_diffusers_version"):
            vcfg.pop(k, None)
        for k in ("block_out_channels", "decoder_block_out_channels"):
            vcfg[k] = [32] * len(vcfg[k])
        for k in ("layers_per_block", "decoder_layers_per_block"):
            vcfg[k] = [1] * len(vcfg[k])
        with torch.device("meta"):
            vae = AutoencoderKLLTXVideo(**vcfg)
        vae = vae.to_empty(device="cpu")
        _random_init(vae)
        # meta buffers come back as zeros; a zero latents_std makes the latent normalisation divide by zero
        if getattr(vae, "latents_mean", None) is not None:
            vae.latents_mean = torch.zeros_like(vae.latents_mean.float())
        if getattr(vae, "latents_std", None) is not None:
            vae.latents_std = torch.ones_like(vae.latents_std.float())
        vae = vae.float().eval()
        sch = FlowMatchEulerDiscreteScheduler.from_pretrained(str(ltx), subfolder="scheduler")
        pipe = LTXConditionPipeline(sch, vae, None, None, tr)
        tok = tenc = None
    else:
        from safetensors.torch import load_file
        from transformers import T5EncoderModel, T5Tokenizer
        act, ltx = weights
        fp = Path(cache) / "weights" / "reworld_fp16"
        dtype = torch.float16
        tr = LTXVideoTransformer3DModelWithIG(**DIT_CFG)
        from navsim.agents.videodrive.ig_setup import ensure_planning_aux_modules_before_load
        ensure_planning_aux_modules_before_load(tr, args=None, checkpoint_path=str(act))
        sd = load_file(str(fp16_copy(act, fp / "ReWorld-Act" / "diffusion_pytorch_model.safetensors")))
        missing, unexpected = tr.load_state_dict(sd, strict=False)
        del sd
        if missing:
            raise RuntimeError(f"ReWorld-Act missing keys: {list(missing)[:5]}")
        tr = tr.to(dtype).to(device).eval()
        vae_w = fp16_copy(Path(ltx) / "vae" / "diffusion_pytorch_model.safetensors",
                          fp / "ltx095" / "vae" / "diffusion_pytorch_model.safetensors")
        vae = AutoencoderKLLTXVideo.from_config(str(ltx), subfolder="vae")
        vae.load_state_dict(load_file(str(vae_w)))
        vae = vae.to(dtype).to(device).eval()
        vae.enable_tiling()
        vae.enable_slicing()
        te_dir = Path(ltx) / "text_encoder"
        conv = te_dir
        if any(_is_bf16(te_dir / f"model-0000{i}-of-00004.safetensors") for i in range(1, 5)):
            conv = fp / "ltx095" / "text_encoder"
            conv.mkdir(parents=True, exist_ok=True)
            for f in te_dir.iterdir():
                if f.suffix == ".safetensors":
                    fp16_copy(f, conv / f.name)
                elif not (conv / f.name).exists():
                    shutil.copy2(f, conv / f.name)
        tenc = T5EncoderModel.from_pretrained(str(conv), dtype=dtype).to(device).eval()
        tok = T5Tokenizer.from_pretrained(str(ltx), subfolder="tokenizer")
        sch = FlowMatchEulerDiscreteScheduler.from_pretrained(str(ltx), subfolder="scheduler")
        pipe = LTXConditionPipeline(sch, vae, tenc, tok, tr)
        pipe.to(device)
    bad = [n for m in (pipe.transformer, pipe.vae, pipe.text_encoder) if isinstance(m, torch.nn.Module)
           for n, p in m.named_parameters() if p.dtype == torch.bfloat16]
    if bad:
        raise RuntimeError(f"BF16 parameters present: {bad[:5]}")
    return (pipe, tiny), {"params": int(sum(p.numel() for p in pipe.transformer.parameters())),
                          "weights": "tiny random-init FP32 (CPU)" if tiny else "real tz2026/ReWorld ReWorld-Act FP16"}


def _is_bf16(path: Path) -> bool:
    from safetensors import safe_open
    with safe_open(str(path), "pt") as f:
        return any(f.get_slice(k).get_dtype() == "BF16" for k in f.keys())


class ReWorldAdapter(Adapter):
    rover_key = "reworld"

    def setup(self) -> None:
        self.deps_dir = self.cache / "pydeps" / "reworld"
        self.deps = ensure_deps(self.deps_dir)
        _use_paths(self.deps_dir)
        self.repo = ensure_repo(self.cache / "repos" / "reworld")
        self.weights = ensure_weights(self.cache / "weights" / "reworld")

    def load(self) -> None:
        _use_paths(self.deps_dir)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        (self.pipe, self.tiny), info = load_model(self.repo, self.weights, self.device, self.cache)
        self.info = {**info, "device": f"{self.device} {'fp32' if self.tiny else 'fp16'}"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        from PIL import Image
        from navsim.agents.videodrive.video_models.pipeline.pipeline_ltx_condition import LTXVideoCondition
        fs = list(frames)[-4:]
        fs = [fs[0]] * (4 - len(fs)) + fs
        pils = []
        for f in fs:
            im = Image.fromarray(np.asarray(f["cam_f0"])[..., :3].astype(np.uint8))
            pils.append(im.resize((W, H), Image.BILINEAR))
        vel = [float(v) for v in ego.get("velocity", (0.0, 0.0))][:2]
        acc = [float(v) for v in ego.get("acceleration", (0.0, 0.0))][:2]
        cmd = [float(x) for x in (ego.get("command") or [0.0, 1.0, 0.0, 0.0])]
        cmd = (cmd + [0.0] * 4)[:4]
        hist = [[float(v) for v in p[:3]] for p in (ego.get("history") or [[0.0, 0.0, 0.0]])]
        pose = hist[-1]
        ego_status = pose + vel + acc + cmd
        dt = torch.float32 if self.tiny else torch.float16
        ctx = {"cmd_onehot": torch.tensor([cmd], dtype=dt, device=self.device),
               "vel": torch.tensor([vel], dtype=dt, device=self.device),
               "acc": torch.tensor([acc], dtype=dt, device=self.device),
               "ego_status": torch.tensor([ego_status], dtype=dt, device=self.device)}
        return {"cond": LTXVideoCondition(video=pils, frame_index=0), "ctx": ctx}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        kw = {}
        if self.tiny:
            kw = dict(prompt_embeds=torch.zeros(1, 16, 4096), prompt_attention_mask=torch.ones(1, 16),
                      negative_prompt_embeds=torch.zeros(1, 16, 4096), negative_prompt_attention_mask=torch.ones(1, 16))
        else:
            kw = dict(prompt=PROMPT, negative_prompt=NEGATIVE)
        gen_dev = self.device
        with torch.no_grad():
            out = self.pipe.infer(conditions=[inputs["cond"]], num_inference_steps=10, guidance_scale=1.0,
                                  height=H, width=W, generator=torch.Generator(device=gen_dev).manual_seed(42),
                                  num_frames=18, output_type="latent", return_action=True, return_video=False,
                                  action_chunk=8, action_dim=3, context_dict=inputs["ctx"], noise_seed=42,
                                  pixel_wise_timestep=True, image_cond_noise_scale=0.0,
                                  fast_wam_inference=False, fast_wam_strict=False, **kw)
        preds = out.frames if hasattr(out, "frames") else out
        actions = preds["actions"] if isinstance(preds, dict) else preds[0]["action"]
        actions = actions.float().clamp_(-1.0, 1.0)
        traj = denorm_odo(actions)[:1].cpu()
        return traj, {"finite": bool(torch.isfinite(traj).all())}

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=raw, dt=0.5, heading_source="model")

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, 960)[None, :, None].repeat(540, 0).repeat(3, 2).astype(np.uint8)
        frame = {"cam_f0": g}
        ego = {"velocity": (0.0, 0.0), "acceleration": (0.0, 0.0), "command": [0.0, 1.0, 0.0, 0.0],
               "history": [[0.0, 0.0, 0.0]] * 4}
        traj, extra = self.forward(self.preprocess([frame] * 4, ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 960x540 front camera x4 frames, straight command, zero speed",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(v), 4) for v in traj[0, 0]],
                "last_pose": [round(float(v), 4) for v in traj[0, -1]],
                "plan_abs_sum": round(float(traj.abs().sum()), 4),
                "finite": extra["finite"],
                "command": legacy_single_command(traj)}
