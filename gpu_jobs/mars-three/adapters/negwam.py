"""NegWAM (Zizizi-hao/NegWAM @7ef835ed, HF Zizizi-hao/NegWAM), DriveWAM-lineage LingBot-VA / Wan2.2 video-action planner.

Released NAVSIM v2 evaluation (navsim/agents/negwam/evaluator/evaluator.py NavSimEvaluator.predict,
navsim/agents/negwam/negwam_dataset.py, negwam_config.py):
  image    current front camera, halved with cv2 INTER_AREA, bilinear resize to 256x448, scaled to [-1, 1], encoded by
           the Wan2.2 VAE. predict() reads only images[:, :1]; dummy frames fill the unused future slots.
  ego      ego_velocity_acc = [velocity(2), acceleration(2)], history_poses = last 4 ego poses, command_id = argmax of
           the NAVSIM driving command.
  prompt   command_prompts[command_id] (left / straight / right / unknown). The release reads umT5 embeddings from a
           precomputed dataset/cache/text_embed.pt that is not published; the adapter computes the same embeddings with
           the LingBot-VA umT5 encoder using DriveWAM's _encode_prompt (prompt_clean, max_length 512, pad to 512).
  model    WanTransformer3DNavSimModel (30 layers, hidden 3072) from diffusion_pytorch_model.safetensors, VAE + umT5
           from robbyant/lingbot-va-base. 3 video steps + 10 action steps; actions_to_trajectory de-normalises
           dx, dy, dheading with the config quantiles and cumsums to 8 poses at 0.5 s. attn_mode "torch".
           Negative trajectories / rider tokens are training-only (negative_traj_path defaults to None).
  weights  diffusion_pytorch_model.safetensors 12.49 GB; lingbot-va-base VAE 2.82 GB, umT5 text encoder 11.36 GB.

Inputs: front camera + ego velocity / acceleration / past poses + turn command. No LiDAR, goal, route, map or GT future.
Precision: FP16 only (config param_dtype bfloat16). BF16 tensors are converted to FP16 when loading.
The real model does not fit this 15 GiB RAM box, so on CPU the check uses a tiny random-init FP32 model of the same
architecture (2 transformer layers, small VAE, 1 umT5 layer).
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import inspect
import json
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

REPO = "https://github.com/Zizizi-hao/NegWAM.git"
REPO_SHA = "7ef835ed078588a95326530b438a62522b695fb6"
CKPT = "diffusion_pytorch_model.safetensors"
BASE_FILES = ("vae/config.json", "vae/diffusion_pytorch_model.safetensors", "text_encoder/config.json",
              "text_encoder/model.safetensors.index.json", "text_encoder/model-00001-of-00003.safetensors",
              "text_encoder/model-00002-of-00003.safetensors", "text_encoder/model-00003-of-00003.safetensors",
              "tokenizer/special_tokens_map.json", "tokenizer/spiece.model", "tokenizer/tokenizer.json",
              "tokenizer/tokenizer_config.json")
DEPS = ("diffusers==0.36.0", "transformers==5.27.1", "tokenizers==0.23.3", "huggingface_hub==2.9.0", "safetensors",
        "easydict", "einops", "sentencepiece", "protobuf", "opencv-python-headless", "pillow", "regex", "filelock",
        "fsspec", "packaging", "tqdm", "requests", "urllib3", "charset_normalizer", "idna", "certifi", "numpy",
        "pyyaml", "typing_extensions", "hf-xet", "ftfy", "httpx2", "httpcore2", "h11", "anyio", "truststore", "httpx", "httpcore", "wcwidth")
H, W = 256, 448


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_weights(folder: Path) -> tuple[Path | None, Path]:
    folder = Path(folder)
    ck = None
    for d in (folder, folder / "negwam"):
        if (d / CKPT).is_file():
            ck = d / CKPT
        elif (d / "diffusion_pytorch_model.safetensors").is_file() and (d / "config.json").is_file():
            ck = d / "diffusion_pytorch_model.safetensors"
    base = None
    need = BASE_FILES if torch.cuda.is_available() else tuple(f for f in BASE_FILES if not f.endswith(".safetensors"))
    for d in (folder / "lingbot", folder / "negwam" / "lingbot", folder.parent / "lingbot"):
        if all((d / f).is_file() for f in need):
            base = d
    cfg_ok = ck is not None and (ck.parent / "config.json").is_file()
    if base is None or (torch.cuda.is_available() and not cfg_ok):
        raise FileNotFoundError(f"NegWAM weights missing under {folder}. "
                                "Run ROVER=negwam bash gpu_jobs/mars-three/download_weights.sh first.")
    return ck, base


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


def _stub_flash_attn() -> None:
    if "flash_attn" not in sys.modules:
        fa = types.ModuleType("flash_attn")
        fa.__spec__ = importlib.machinery.ModuleSpec("flash_attn", None)

        def _no_flash(*a, **k):
            raise RuntimeError("flash_attn is not used; NegWAM runs with attn_mode='torch'")
        fa.flash_attn_func = _no_flash
        sys.modules["flash_attn"] = fa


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


def _restore_rope(model: torch.nn.Module) -> None:
    for m in model.modules():
        if hasattr(m, "_precompute_freqs_base") and hasattr(m, "f_freqs_base"):
            m.f_freqs_base, m.h_freqs_base, m.w_freqs_base = m._precompute_freqs_base()


def _fp16(t):
    return t.to(torch.float16) if torch.is_tensor(t) and t.dtype == torch.bfloat16 else t


def _stub_eval_only_imports() -> None:
    """The evaluator imports nuplan / NAVSIM PDM scoring at module level; only used for scoring, not prediction."""
    import importlib.machinery

    def stub(name, **attrs):
        if name in sys.modules:
            return
        m = types.ModuleType(name)
        m.__spec__ = importlib.machinery.ModuleSpec(name, None)
        m.__path__ = []
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m
    for n in ("nuplan", "nuplan.planning", "nuplan.planning.simulation", "nuplan.planning.simulation.trajectory",
              "nuplan.planning.simulation.trajectory.trajectory_sampling"):
        try:
            importlib.import_module(n)
        except ImportError:
            stub(n, TrajectorySampling=object)
    import navsim  # noqa: F401  (the NegWAM repo's own package)
    for n in ("navsim.evaluate", "navsim.evaluate.pdm_score", "navsim.planning", "navsim.planning.simulation",
              "navsim.planning.simulation.planner", "navsim.planning.simulation.planner.pdm_planner",
              "navsim.planning.simulation.planner.pdm_planner.simulation",
              "navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator",
              "navsim.planning.simulation.planner.pdm_planner.scoring",
              "navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer",
              "navsim.common", "navsim.common.dataclasses", "navsim.common.dataloader"):
        try:
            importlib.import_module(n)
        except ImportError:
            stub(n, pdm_score=None, PDMSimulator=object, PDMScorer=object, PDMScorerConfig=object,
                 Trajectory=object, PDMResults=object, MetricCacheLoader=object)


def _encode_prompt_umt5(e, prompts):
    """Same as DriveWAM NavSimEvaluator._encode_prompt (NegWAM reads these from the unpublished text_embed.pt)."""
    embeds = []
    for prompt in prompts:
        if prompt not in e._prompt_cache:
            cleaned = e._prompt_clean(prompt)
            inputs = e.tokenizer([cleaned], padding="max_length", max_length=e.config.text_max_length,
                                 truncation=True, add_special_tokens=True, return_attention_mask=True,
                                 return_tensors="pt")
            dev = next(e.text_encoder.parameters()).device
            pe = e.text_encoder(inputs.input_ids.to(dev), attention_mask=inputs.attention_mask.to(dev)).last_hidden_state
            pe = pe.to(dtype=e.dtype, device=e.device)
            seq_len = int(inputs.attention_mask.gt(0).sum().item())
            valid = pe[0, :seq_len]
            pad = valid.new_zeros(e.config.text_max_length - seq_len, valid.shape[-1])
            e._prompt_cache[prompt] = torch.cat([valid, pad], dim=0)
        embeds.append(e._prompt_cache[prompt])
    return torch.stack(embeds, dim=0)


def load_model(repo: Path, weights, device: str, cache: Path):
    ck, base = weights
    repo, base = Path(repo), Path(base)
    tiny = device == "cpu"
    dtype = torch.float32 if tiny else torch.float16
    _stub_flash_attn()
    import importlib
    if str(repo) not in sys.path:
        sys.path.insert(1, str(repo))
    _stub_eval_only_imports()
    from navsim.agents.negwam.negwam_config import NegwamConfig
    from navsim.agents.negwam.modules.navsim_model import WanTransformer3DNavSimModel
    from diffusers import AutoencoderKLWan
    from transformers import UMT5EncoderModel, UMT5Config, AutoTokenizer
    ev = importlib.import_module("navsim.agents.negwam.evaluator.evaluator")
    cfg = NegwamConfig()
    cfg.param_dtype = dtype
    torch.manual_seed(0)
    if tiny:
        mcfg = {"patch_size": [1, 2, 2], "num_attention_heads": 24, "attention_head_dim": 128, "in_channels": 48,
                "out_channels": 48, "action_dim": 30, "text_dim": 4096, "freq_dim": 256, "ffn_dim": 14336,
                "num_layers": 2, "cross_attn_norm": True, "eps": 1e-06, "rope_max_seq_len": 1024,
                "pos_embed_seq_len": None, "ego_command_classes": 4, "ego_velocity_acc_dim": 4,
                "ego_history_pose_dim": 12}
        with torch.device("meta"):
            tr = WanTransformer3DNavSimModel(**mcfg, attn_mode="torch")
        tr = tr.to_empty(device="cpu")
        _restore_rope(tr)
        vcfg = json.loads((base / "vae" / "config.json").read_text())
        vcfg = {k: v for k, v in vcfg.items() if k in inspect.signature(AutoencoderKLWan.__init__).parameters}
        vcfg.update(base_dim=8, decoder_base_dim=8, num_res_blocks=1)
        with torch.device("meta"):
            vae = AutoencoderKLWan(**vcfg)
        vae = vae.to_empty(device="cpu")
        tc = UMT5Config.from_pretrained(str(base / "text_encoder"))
        tc.num_layers = 1
        tc.num_decoder_layers = 1
        te = UMT5EncoderModel(tc)
        for m in (tr, vae, te):
            _random_init(m)
    else:
        from safetensors.torch import load_file
        tdir = Path(cache) / "negwam_transformer"
        tdir.mkdir(parents=True, exist_ok=True)
        shutil.copy(ck.parent / "config.json", tdir / "config.json")
        link = tdir / "diffusion_pytorch_model.safetensors"
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(Path(ck).resolve())
        tr = WanTransformer3DNavSimModel.from_pretrained(str(tdir), torch_dtype=torch.float16, attn_mode="torch")
        vae = AutoencoderKLWan.from_pretrained(str(base / "vae"), torch_dtype=torch.float16)
        te = UMT5EncoderModel.from_pretrained(str(base / "text_encoder"), torch_dtype=torch.float16)
        for m in (tr, vae, te):
            m.to(dtype=torch.float16)
    tok = AutoTokenizer.from_pretrained(str(base / "tokenizer"))
    e = ev.NavSimEvaluator.__new__(ev.NavSimEvaluator)
    e.config = cfg
    e.device = torch.device(device)
    e.dtype = dtype
    e.patch_size = cfg.patch_size
    e.cache_name = "navsim_eval_rollout"
    e.transformer = tr.to(device).eval()
    e.vae = vae.to(device).eval()
    e.text_encoder = te.to(device).eval()
    e.tokenizer = tok
    e.video_scheduler = ev.FlowMatchScheduler(shift=cfg.snr_shift, sigma_min=0.0, extra_one_step=True)
    e.action_scheduler = ev.FlowMatchScheduler(shift=cfg.action_snr_shift, sigma_min=0.0, extra_one_step=True)
    e._prompt_cache = {}
    e.text_encoder = te.to(device).eval()
    e.tokenizer = tok
    from diffusers.pipelines.wan.pipeline_wan import prompt_clean
    e._prompt_clean = staticmethod(prompt_clean)
    e._encode_prompt = lambda prompts: _encode_prompt_umt5(e, prompts)
    bad = [n for m in (tr, vae, te) for n, p in m.named_parameters() if p.dtype == torch.bfloat16]
    if bad:
        raise RuntimeError(f"BF16 parameters present: {bad[:5]}")
    params = sum(p.numel() for m in (tr, vae, te) for p in m.parameters())
    return (e, tiny), {"params": int(params),
                       "weights": "tiny random-init FP32 (CPU)" if tiny else "real Zizizi-hao/NegWAM FP16"}


class NegWAMAdapter(Adapter):
    rover_key = "negwam"

    def setup(self) -> None:
        self.deps_dir = self.cache / "pydeps" / "negwam"
        self.deps = ensure_deps(self.deps_dir)
        _use_paths(self.deps_dir)
        self.repo = ensure_repo(self.cache / "repos" / "negwam")
        self.weights = ensure_weights(self.cache / "weights" / "negwam")

    def load(self) -> None:
        _use_paths(self.deps_dir)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        (self.ev, self.tiny), info = load_model(self.repo, self.weights, self.device, self.cache)
        self.info = {**info, "device": f"{self.device} {'fp32' if self.tiny else 'fp16'}"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        import cv2
        img = np.asarray(frames[-1]["cam_f0"])[..., :3].astype(np.uint8)
        h, w = img.shape[:2]
        img = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)
        images = t[None, None].repeat(1, 5, 1, 1, 1)  # current + 4 unused future slots (only [:, :1] is read)
        cmd = [float(x) for x in (ego.get("command") or [0.0, 1.0, 0.0, 0.0])]
        cid = min(int(np.argmax(cmd[:4])), 3)
        vel = [float(v) for v in ego.get("velocity", (0.0, 0.0))][:2]
        acc = [float(v) for v in ego.get("acceleration", (0.0, 0.0))][:2]
        hist = [[float(v) for v in p[:3]] for p in (ego.get("history") or [[0.0, 0.0, 0.0]])]
        hist = [hist[0]] * (4 - len(hist)) + hist[-4:]
        mask = torch.zeros(1, 30, 2, 8, 1, dtype=torch.bool)
        mask[:, :3, 1] = True
        return {"images": images, "prompt": [self.ev.config.command_prompts[cid]],
                "command_id": torch.tensor([cid]), "ego_velocity_acc": torch.tensor([vel + acc], dtype=torch.float32),
                "history_poses": torch.tensor([hist], dtype=torch.float32),
                "actions": torch.zeros(1, 30, 2, 8, 1), "actions_mask": mask}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        dtype = torch.float32 if self.tiny else torch.float16
        batch = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
        batch["actions"] = batch["actions"].to(dtype)
        with torch.no_grad():
            pred_actions, _ = self.ev.predict(batch, num_video_steps=3, num_action_steps=10, seed=0)
            traj = self.ev.actions_to_trajectory(pred_actions)
        out = torch.tensor(np.asarray(traj[0]).T[None], dtype=torch.float32)
        return out, {"finite": bool(torch.isfinite(out).all())}

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=raw, dt=0.5, heading_source="model")

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, 960)[None, :, None].repeat(540, 0).repeat(3, 2).astype(np.uint8)
        ego = {"velocity": (6.0, 0.0), "acceleration": (0.0, 0.0), "command": [0.0, 1.0, 0.0, 0.0],
               "history": [[-3.0 * i, 0.0, 0.0] for i in (3, 2, 1, 0)]}
        traj, extra = self.forward(self.preprocess([{"cam_f0": g}], ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 960x540 front camera, straight command, 6 m/s",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(v), 4) for v in traj[0, 0]],
                "last_pose": [round(float(v), 4) for v in traj[0, -1]],
                "plan_abs_sum": round(float(traj.abs().sum()), 4),
                "finite": extra["finite"],
                "command": legacy_single_command(traj)}
