"""DreamerAD (pengxuanyang/DreamerAD @9109b5ed), command-free.

Checkpoints: HF pengxuanyang/DreamerAD best_rl (STT + trajectory flow head, bf16 on disk, run in FP16) and the
DCAE tokenizer dcae_td_20000.pkl from HF Kevin-thu/Epona (README: hf download Kevin-thu/Epona dcae_td_20000.pkl).

Released inference (scripts/infer.py, configs/inference.py, configs/training/base.py):
  images  4 front-camera NAVSIM frames at 2 Hz (condition_frames=4), resized to 1024x512 (W x H), (x/255-0.5)*2,
          encoded by the DCAE tokenizer.
  poses   consecutive relative ego motions (xy, yaw degrees) from the pose matrices; get_rel_pose prepends the first
          pose and infer slices transforms[:, :(condition_frames+1)*block_size]. stt.evaluate drops the last entry
          ([:, :-1]) from its inputs, so only motions into the 4 observed frames are read.
  output  trajectory flow head, 20 sampling steps, 8 poses at 0.5 s (x, y, yaw degrees) in the current ego frame.

Fairness: front camera + past ego poses only. No turn command, goal, route, LiDAR or map. command_free: true.

Deviations: FP16 weights and FP16 autocast instead of bf16 autocast. The Triton RMSNorm2d kernel is replaced by the
same math in PyTorch. Hard-coded CUDA calls are redirected to the run device. Only the STT and traj_dit tensors of
best_rl are loaded (the world-model DiT, reward model and reference head are not used by trajectory inference).
"""

from __future__ import annotations

import importlib.util
import math
import runpy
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

REPO = "https://github.com/pengxuanyang/DreamerAD.git"
REPO_SHA = "9109b5ed2aa2b86cf73f3fb29826525f0674c59f"
FILES = ("best_rl", "dcae_td_20000.pkl")
DEPS = ("einops", "omegaconf", "addict", "scipy", "safetensors", "pyyaml", "antlr4-python3-runtime", "imageio", "pillow")
COND = 4


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_weights(folder: Path) -> Path:
    folder = Path(folder)
    for d in (folder, folder / "dreamerad"):
        if all((d / f).is_file() for f in FILES):
            return d
    raise FileNotFoundError(f"DreamerAD weights missing under {folder}. "
                            "Run ROVER=dreamerad bash gpu_jobs/mars-three/download_weights.sh first.")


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


_DEVICE = {"dev": "cpu"}


def _patch_cuda() -> None:
    if getattr(torch, "_dreamerad_cuda_patched", False):
        return
    torch._dreamerad_cuda_patched = True
    torch.nn.Module.cuda = lambda self, *a, **k: self.to(_DEVICE["dev"])
    torch.Tensor.cuda = lambda self, *a, **k: self.to(_DEVICE["dev"])
    torch.cuda.set_device = lambda *a, **k: None
    _to = torch.Tensor.to

    def to2(self, *a, **k):
        a = tuple(_DEVICE["dev"] if isinstance(x, str) and x.startswith("cuda") else x for x in a)
        if isinstance(k.get("device"), str) and k["device"].startswith("cuda"):
            k["device"] = _DEVICE["dev"]
        return _to(self, *a, **k)

    torch.Tensor.to = to2


def _stub_triton() -> None:
    name = "models.modules.dcae_layers.triton_rms_norm"
    m = types.ModuleType(name)

    class TritonRMSNorm2dFunc:
        @staticmethod
        def apply(x, weight, bias, eps):
            y = x / torch.sqrt(x.float().pow(2).mean(dim=1, keepdim=True) + eps).to(x.dtype)
            if weight is not None:
                y = y * weight.view(1, -1, 1, 1)
            if bias is not None:
                y = y + bias.view(1, -1, 1, 1)
            return y

    m.TritonRMSNorm2dFunc = TritonRMSNorm2dFunc
    sys.modules[name] = m


def load_model(repo: Path, weights: Path, device: str):
    _DEVICE["dev"] = device
    _patch_cuda()
    repo = str(repo)
    for other in [p for p in sys.path if p.endswith("/Epona")]:
        sys.path.remove(other)
    if repo in sys.path:
        sys.path.remove(repo)
    sys.path.insert(0, repo)
    for name in [n for n in sys.modules if n == "models" or n.startswith("models.") or n == "utils"
                 or n.startswith("utils.")]:
        del sys.modules[name]
    _stub_triton()
    from models.policy import DreamerADPolicy
    from models.modules.tokenizer import VAETokenizer

    base = runpy.run_path(str(Path(repo) / "configs/training/base.py"))
    cfgd = {k: v for k, v in base.items() if not k.startswith("__")}

    class Cfg(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    cfg = Cfg(cfgd)
    cfg.batch_size = 1
    cfg.num_sampling_steps = 20
    cfg.vae_ckpt = str(Path(weights) / "dcae_td_20000.pkl")
    tok = VAETokenizer(cfg, 0)
    policy = DreamerADPolicy(cfg, local_rank=0, condition_frames=cfg.condition_frames // cfg.block_size)
    tok.float()
    policy.half()
    sd = torch.load(str(Path(weights) / "best_rl"), map_location="cpu", weights_only=False,
                    mmap=True)["model_state_dict"]
    sd = {k.removeprefix("module."): v for k, v in sd.items()}
    ms = {k.removeprefix("model."): v.half() for k, v in sd.items() if k.startswith("model.")}
    ts = {k.removeprefix("traj_dit."): v.half() for k, v in sd.items() if k.startswith("traj_dit.")}
    policy.model.load_state_dict(ms, strict=True)
    policy.traj_dit.load_state_dict(ts, strict=True)
    n_ckpt = len(ms) + len(ts)
    del sd, ms, ts
    policy.to(device).eval()
    tok.to(device).eval()
    params = sum(p.numel() for p in policy.parameters()) + sum(p.numel() for p in tok.parameters())
    return (policy, tok, cfg), {"params": int(params), "checkpoint_tensors": n_ckpt, "missing": 0}


def _pose_mats(p: np.ndarray) -> torch.Tensor:
    m = torch.eye(4).repeat(len(p), 1, 1)
    c, s = np.cos(p[:, 2]), np.sin(p[:, 2])
    m[:, 0, 0] = torch.tensor(c); m[:, 0, 1] = torch.tensor(-s)
    m[:, 1, 0] = torch.tensor(s); m[:, 1, 1] = torch.tensor(c)
    m[:, 0, 3] = torch.tensor(p[:, 0]); m[:, 1, 3] = torch.tensor(p[:, 1])
    return m[None].float()


class DreamerADAdapter(Adapter):
    rover_key = "dreamerad"

    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "DreamerAD")
        self.deps_dir = self.cache / "pydeps" / "dreamerad"
        self.deps = ensure_deps(self.deps_dir)
        _use_paths(self.deps_dir)
        self.weights = ensure_weights(self.cache / "weights" / "dreamerad")

    def load(self) -> None:
        _use_paths(self.deps_dir)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        (self.model, self.tok, self.cfg), info = load_model(self.repo, self.weights, self.device)
        self.info = {**info, "device": f"{self.device} fp16", "command_free": True}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        from PIL import Image
        fr = list(frames)
        fr = [fr[0]] * (COND - len(fr)) + fr if len(fr) < COND else fr[-COND:]
        imgs = []
        for f in fr:
            im = np.asarray(f["cam_f0"])[..., :3].astype(np.uint8)
            im = np.asarray(Image.fromarray(im).resize((1024, 512), Image.BICUBIC)).astype(np.float32)
            imgs.append((im / 255.0 - 0.5) * 2.0)
        x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2)[None]
        hist = np.array([[float(v) for v in p[:3]] for p in (ego.get("history") or [[0.0, 0.0, 0.0]] * COND)],
                        dtype=np.float64)
        hist = np.concatenate([np.repeat(hist[:1], COND - len(hist), 0), hist]) if len(hist) < COND else hist[-COND:]
        return {"images": x, "poses": hist}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        from utils.preprocess import get_rel_pose
        from models.modules.tokenizer import poses_to_indices, yaws_to_indices
        from models.modules.sampling import prepare_ids, get_schedule
        dev = self.device
        cfg = self.cfg
        policy = self.model
        x = inputs["images"].to(dev).float()
        mats = _pose_mats(inputs["poses"]).to(dev)
        with torch.no_grad():
            z = self.tok.encode_to_z(x)
            mats = torch.cat([mats, mats[:, -1:]], dim=1)  # 5th pose is dropped by evaluate[:, :-1]
            rel_pose, rel_yaw = get_rel_pose(mats)
            pose_idx = poses_to_indices(rel_pose, cfg.pose_x_vocab_size, cfg.pose_y_vocab_size)
            yaw_idx = yaws_to_indices(rel_yaw, cfg.yaw_vocab_size)
            torch.manual_seed(0)
            with torch.autocast(dev, dtype=torch.float16):
                feats, _ = policy.model.evaluate(z.half(), pose_idx, yaw_idx, sample_last=True)
                b = feats.shape[0]
                _, cond_ids, traj_ids = prepare_ids(b, policy.h, policy.w, policy.total_token_size, cfg.traj_len,
                                                   device=dev)
                noise = torch.randn(1, cfg.traj_len, policy.traj_token_size, device=feats.device,
                                    dtype=feats.dtype).repeat(b, 1, 1)
                steps = get_schedule(int(cfg.num_sampling_steps), cfg.traj_len)
                traj = policy.denormalize_traj(policy.traj_dit.sample(noise, traj_ids, feats, cond_ids, steps))
        t = traj[0].float().cpu()
        out = torch.stack([t[:, 0], t[:, 1], t[:, 2] * math.pi / 180.0], dim=1)[None]
        return out, {"command_free": True}

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=raw, dt=0.5, heading_source="model")

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, 1600)[None, :, None].repeat(900, 0).repeat(3, 2).astype(np.uint8)
        frame = {"cam_f0": g}
        ego = {"velocity": (0.0, 0.0), "acceleration": (0.0, 0.0), "history": [[0.0, 0.0, 0.0]] * 4}
        traj, extra = self.forward(self.preprocess([frame] * 4, ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 1600x900 front camera x4 frames, zero speed, no command (command-free)",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(v), 4) for v in traj[0, 0]],
                "last_pose": [round(float(v), 4) for v in traj[0, -1]],
                "plan_abs_sum": round(float(traj.abs().sum()), 4),
                "command": legacy_single_command(traj)}
