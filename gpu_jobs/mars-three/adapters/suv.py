"""SUV (ASH-2046/SUV @53c4cc4d, HF ASH-2046/SUV suv_navsim.pt), Wan2.2-TI2V-5B video expert + action expert planner.

Released NAVSIM v1 evaluation (experiments/navsimv1/scripts/evaluation/run_pdm_score.sh, pdm_agent.py
SUVNavsimV1Agent, data/features.py, data/prompts.py):
  video    4 front-camera history frames (history_4), each cropped 28 px top and bottom and bilinearly resized to
           384x640, scaled to [0, 1]; condition video = [first frame] + the 4 frames (repeat_first padding), mapped to
           [-1, 1], as [1, 3, 5, 384, 640]. num_video_frames = 5 + 8.
  proprio  current ego status [pose(3), velocity(2), acceleration(2), driving command one-hot(4)] (11).
  text     one prompt per slot (rgb, depth, seg, instance) built by build_navsim_prompts from the current velocity,
           acceleration and the navigation hint of the turn command. The release reads umT5 embeddings from a cache
           produced by precompute_text_embeds.py; the adapter encodes the prompts online with the Wan2.2 umT5 encoder
           and tokenizer the same way (seq_len 512, whitespace clean), zeroes padded positions and sets the mask to all
           ones, as _get_cached_text_context does.
  model    SUVJoint.infer_action_slot, 10 joint denoising steps, seed 42. Output action [8, 3] poses at 0.5 s.
  weights  suv_navsim.pt 12.04 GB (video + action experts, proprio encoder); Wan-AI/Wan2.2-TI2V-5B VAE 2.82 GB and
           umT5-xxl encoder 11.36 GB plus tokenizer.

Inputs: front camera history + ego status history + turn command. No LiDAR, goal, route, map or GT future.
Precision: FP16 only (evaluation default mixed_precision bf16). BF16 tensors are converted to FP16 when loading.
The real model does not fit this 15 GiB RAM box, so on CPU the check uses a tiny random-init FP16 model of the same
architecture (2 layers in both experts, 1 umT5 block) and 2 denoising steps to stay within the CPU time limit.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import pinned_fetch
import plan as plan_mod
from adapters.base import Adapter, legacy_single_command

REPO = "https://github.com/ASH-2046/SUV.git"
REPO_SHA = "53c4cc4d892892eaccc63b7f1a52354409882bdc"
CKPT = "suv_navsim.pt"
WAN_FILES = ("Wan2.2_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth", "google/umt5-xxl/spiece.model",
             "google/umt5-xxl/tokenizer.json", "google/umt5-xxl/tokenizer_config.json",
             "google/umt5-xxl/special_tokens_map.json")
DEPS = ("omegaconf", "antlr4-python3-runtime", "rich", "einops", "safetensors", "transformers==4.49.0",
        "tokenizers>=0.21,<0.22", "huggingface_hub<1.0", "sentencepiece", "protobuf", "ftfy", "regex", "pillow", "numpy",
        "pyyaml", "tqdm", "filelock", "packaging", "requests", "urllib3", "charset_normalizer", "idna",
        "certifi", "typing_extensions", "wcwidth", "httpx2", "httpcore2", "h11", "anyio", "truststore", "httpx", "httpcore", "markdown-it-py", "mdurl", "pygments")
SLOTS = ("rgb", "depth", "seg", "instance")
VH, VW, CROP = 384, 640, 28


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_weights(folder: Path) -> tuple[Path | None, Path | None]:
    folder = Path(folder)
    ck = None
    for d in (folder, folder / "suv"):
        if (d / CKPT).is_file():
            ck = d / CKPT
    wan = None
    for d in (folder / "wan22", folder / "suv" / "wan22", folder / "Wan2.2-TI2V-5B"):
        if (d / "google" / "umt5-xxl" / "tokenizer.json").is_file() and (
                not torch.cuda.is_available() or all((d / f).is_file() for f in WAN_FILES)):
            wan = d
    if wan is None or (ck is None and torch.cuda.is_available()):
        raise FileNotFoundError(f"SUV weights missing under {folder}. "
                                "Run ROVER=suv bash gpu_jobs/mars-three/download_weights.sh first.")
    return ck, wan


def _install(deps_dir: Path, pkgs, idx=()) -> None:
    if importlib.util.find_spec("pip") is not None:
        cmd = [sys.executable, "-m", "pip", "install"]
    elif shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--python", sys.executable]
    else:
        raise RuntimeError("neither pip nor uv available")
    subprocess.run([*cmd, "--quiet", "--no-deps", "--target", str(deps_dir), *idx, *pkgs], check=True)


def ensure_deps(deps_dir: Path) -> dict:
    deps_dir = Path(deps_dir)
    marker = deps_dir / ".ok"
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
    return {}


def _use_paths(deps_dir) -> None:
    p = str(deps_dir)
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)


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


def load_model(repo: Path, weights, device: str, cache: Path):
    ck, wan = weights
    repo, wan = Path(repo), Path(wan)
    tiny = device == "cpu"
    dtype = torch.float16  # tiny CPU check also runs FP16: FP32 tiny (2.4B params) exceeds this box's RAM
    for p in (str(repo / "src"), str(repo)):
        if p not in sys.path:
            sys.path.insert(1, p)
    os.environ["CKPT_LOCAL_DIR"] = str(wan.parent)
    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"
    from omegaconf import OmegaConf
    from suv.runtime import create_suv_joint
    import suv.models.wan22.helpers.loader as L
    from suv.models.wan22.wan_video_vae import WanVideoVAE38
    from suv.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer, WanTextEncoder
    from suv.models.wan22.helpers.io import ModelConfig
    cfg = OmegaConf.to_container(OmegaConf.load(str(repo / "experiments/navsimv1/config/model/suv_navsim.yaml")),
                                 resolve=False)
    cfg.pop("_target_", None)
    cfg["model_id"] = wan.name
    cfg["tokenizer_model_id"] = wan.name
    torch.manual_seed(0)
    if tiny:
        cfg["video_dit_config"]["num_layers"] = 2
        cfg["action_dit_config"]["num_layers"] = 2
        ModelConfig.download_if_necessary = lambda self: None
        L._load_registered_model = lambda path, name, torch_dtype, device: WanVideoVAE38().to(device=device,
                                                                                            dtype=torch_dtype)
        model = create_suv_joint(**cfg, model_dtype=torch.float16, device="cpu")
        te = WanTextEncoder(num_layers=1)
        te.blocks = te.blocks[:1]
        _random_init(model)
        _random_init(te)
    else:
        from suv.models.wan22.helpers.loader import _load_registered_model
        model = create_suv_joint(**cfg, model_dtype=torch.float16, device=device)
        payload = torch.load(str(ck), map_location="cpu", weights_only=False)
        if "mot" not in payload:
            raise RuntimeError(f"SUV checkpoint has no 'mot' key: {sorted(payload)[:5]}")
        conv = lambda sd: {k: (v.to(torch.float16) if torch.is_tensor(v) and v.dtype == torch.bfloat16 else v)
                           for k, v in sd.items()}
        res = model.mot.load_state_dict(conv(payload["mot"]), strict=False)
        if res.missing_keys:
            raise RuntimeError(f"SUV missing keys: {res.missing_keys[:5]} ({len(res.missing_keys)})")
        if getattr(model, "proprio_encoder", None) is not None and "proprio_encoder" in payload:
            model.proprio_encoder.load_state_dict(conv(payload["proprio_encoder"]), strict=True)
        del payload
        te = _load_registered_model(str(wan / "models_t5_umt5-xxl-enc-bf16.pth"), "wan_video_text_encoder",
                                    torch_dtype=torch.float16, device=device).eval()
    tok = HuggingfaceTokenizer(name=str(wan / "google" / "umt5-xxl"), seq_len=512, clean="whitespace")
    model.to(device=device, dtype=dtype).eval()
    te.to(device=device, dtype=dtype).eval()
    bad = [n for mm in (model, te) for n, p in mm.named_parameters() if p.dtype == torch.bfloat16]
    if bad:
        raise RuntimeError(f"BF16 parameters present: {bad[:5]}")
    params = sum(p.numel() for mm in (model, te) for p in mm.parameters())
    return (model, te, tok, tiny), {"params": int(params),
                                    "weights": "tiny random-init FP16 (CPU)" if tiny else "real ASH-2046/SUV FP16"}


def _resize(img: np.ndarray) -> torch.Tensor:
    from PIL import Image
    img = np.asarray(img)[..., :3].astype(np.uint8)
    if CROP > 0 and img.shape[0] > 2 * CROP:
        img = img[CROP:-CROP]
    resized = Image.fromarray(img).resize((VW, VH), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


class SUVAdapter(Adapter):
    rover_key = "suv"

    def setup(self) -> None:
        self.deps_dir = self.cache / "pydeps" / "suv"
        self.deps = ensure_deps(self.deps_dir)
        _use_paths(self.deps_dir)
        self.repo = ensure_repo(self.cache / "repos" / "suv")
        self.weights = ensure_weights(self.cache / "weights" / "suv")

    def load(self) -> None:
        _use_paths(self.deps_dir)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        (self.model, self.te, self.tok, self.tiny), info = load_model(self.repo, self.weights, self.device, self.cache)
        self.info = {**info, "device": f"{self.device} fp16"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        fr = [f["cam_f0"] for f in frames[-4:]]
        fr = [fr[0]] * (4 - len(fr)) + fr
        hist = torch.stack([_resize(x) for x in fr], dim=0)
        cond = torch.cat([hist[:1], hist], dim=0)
        input_image = cond.mul(2.0).sub(1.0).permute(1, 0, 2, 3).unsqueeze(0).contiguous()
        vel = [float(v) for v in ego.get("velocity", (0.0, 0.0))][:2]
        acc = [float(v) for v in ego.get("acceleration", (0.0, 0.0))][:2]
        cmd = [float(x) for x in (ego.get("command") or [0.0, 1.0, 0.0, 0.0])][:4]
        poses = [[float(v) for v in p[:3]] for p in (ego.get("history") or [[0.0, 0.0, 0.0]])]
        poses = [poses[0]] * (4 - len(poses)) + poses[-4:]
        # past ego statuses: pose known; velocity / acceleration / command only for the current step
        rows = [poses[i] + [0.0, 0.0, 0.0, 0.0] + cmd for i in range(3)] + [poses[3] + vel + acc + cmd]
        ego_status = torch.tensor(rows, dtype=torch.float32)
        return {"input_image": input_image, "ego_status": ego_status}

    def _contexts(self, ego_status: torch.Tensor):
        from experiments.navsimv1.data.prompts import build_navsim_prompts, stagea_prompt_overrides
        ctxs, masks = [], []
        for modality in SLOTS:
            prefix, fut, qual = stagea_prompt_overrides(modality)
            prompt = build_navsim_prompts(prompt_prefix=prefix, ego_status=ego_status.unsqueeze(0), batch_size=1,
                                          history_seconds=2.5, future_seconds=8 / 2.0, mode="dynamic",
                                          future_instruction=fut, quality_instruction=qual,
                                          velocity_quantization=0.5, acceleration_quantization=0.5)[0]
            ids, mask = self.tok([prompt], return_mask=True, add_special_tokens=True)
            mask = mask.to(dtype=torch.bool)
            dev = next(self.te.parameters()).device
            with torch.no_grad():
                ctx = self.te(ids.to(dev), mask.to(dev))[0].float().cpu()
            mask = mask[0].cpu()
            ctx = ctx.clone()
            ctx[~mask] = 0.0
            ctxs.append(ctx)
            masks.append(torch.ones_like(mask))
        return torch.stack(ctxs, 0), torch.stack(masks, 0).bool()

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        dtype = torch.float16
        ctx, mask = self._contexts(inputs["ego_status"])
        img = inputs["input_image"].to(self.device, dtype)
        with torch.no_grad():
            pred = self.model.infer_action_slot(
                input_image=img, action_horizon=8, num_video_frames=int(img.shape[2]) + 8,
                proprio=inputs["ego_status"][-1].to(self.device), slot_contexts=ctx.to(self.device, dtype),
                slot_context_masks=mask.to(self.device), slot_names=SLOTS, num_inference_steps=2 if self.tiny else 10,
                seed=42, rand_device="cpu", tiled=False)
        traj = pred["action"].detach().float().cpu()[:, :3][None]
        return traj, {"finite": bool(torch.isfinite(traj).all())}

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=raw, dt=0.5, heading_source="model")

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, 1920)[None, :, None].repeat(1080, 0).repeat(3, 2).astype(np.uint8)
        ego = {"velocity": (6.0, 0.0), "acceleration": (0.0, 0.0), "command": [0.0, 1.0, 0.0, 0.0],
               "history": [[-3.0 * i, 0.0, 0.0] for i in (3, 2, 1, 0)]}
        traj, extra = self.forward(self.preprocess([{"cam_f0": g}] * 4, ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 1920x1080 front camera x4, straight command, 6 m/s",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(v), 4) for v in traj[0, 0]],
                "last_pose": [round(float(v), 4) for v in traj[0, -1]],
                "plan_abs_sum": round(float(traj.abs().sum()), 4),
                "finite": extra["finite"],
                "command": legacy_single_command(traj)}
