"""Epona (Kevin-thu/Epona @69b24c55), command-free.

Checkpoints HF Kevin-thu/Epona: epona_nuplan.pkl (world model + trajectory DiT, bf16 on disk, run in FP16) and
dcae_td_20000.pkl (DCAE f32c32 tokenizer).

Released trajectory eval (scripts/test/test_traj.py, configs/dit_config_dcae_nuplan.py):
  images  10 front-camera frames at 5 Hz (condition_frames=10), resized to 1024x512 (W x H), /255 then (x-0.5)*2,
          encoded by the DCAE tokenizer.
  poses   relative motion between consecutive frames (xy in the previous frame, yaw in degrees), from the pose
          matrices; get_rel_pose prepends the first pose, and step_eval gets pose/yaw[:, :condition_frames+1].
          stt.evaluate drops the last of those ([:, :-1]) from its inputs, so the inputs are the motions into the
          10 condition frames only; the extra entry (motion into the next frame) is never read.
  output  traj_dit samples 15 poses at 0.2 s (x, y, yaw degrees) in the current ego frame, 100 flow steps.

Fairness: front camera + past ego poses only. No turn command, goal, route, LiDAR or map. command_free: true.

Deviations: FP16 weights and CPU/GPU FP16 autocast instead of bf16 autocast. The rover renders 4 NAVSIM frames
0.5 s apart; they are resampled (nearest frame) onto the 10 x 0.2 s grid, and the 4 ego history poses are linearly
interpolated onto the same grid (the oldest pose is held before t-1.5 s). The Triton RMSNorm2d kernel is replaced by
the same math in PyTorch. Hard-coded .cuda() calls are redirected to the run device.
"""

from __future__ import annotations

import importlib.util
import math
import os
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

REPO = "https://github.com/Kevin-thu/Epona.git"
REPO_SHA = "69b24c55f5ab8b3ffde8fa55e9f833bfe64d2c68"
FILES = ("epona_nuplan.pkl", "dcae_td_20000.pkl")
DEPS = ("einops", "omegaconf", "addict", "scipy", "safetensors", "pyyaml", "antlr4-python3-runtime", "imageio", "pillow")
COND = 10
DT = 0.2


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_weights(folder: Path) -> Path:
    folder = Path(folder)
    for d in (folder, folder / "epona"):
        if all((d / f).is_file() for f in FILES):
            return d
    raise FileNotFoundError(f"Epona weights missing under {folder}. "
                            "Run ROVER=epona bash gpu_jobs/mars-three/download_weights.sh first.")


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
    """Epona calls .cuda() / .to("cuda") in constructors; send those to the run device."""
    if getattr(torch, "_epona_cuda_patched", False):
        return
    torch._epona_cuda_patched = True

    def mod_cuda(self, *a, **k):
        return self.to(_DEVICE["dev"])

    def ten_cuda(self, *a, **k):
        return self.to(_DEVICE["dev"])

    torch.nn.Module.cuda = mod_cuda
    torch.Tensor.cuda = ten_cuda
    _to = torch.Tensor.to

    def to2(self, *a, **k):
        a = tuple(_DEVICE["dev"] if isinstance(x, str) and x.startswith("cuda") else x for x in a)
        if isinstance(k.get("device"), str) and k["device"].startswith("cuda"):
            k["device"] = _DEVICE["dev"]
        return _to(self, *a, **k)

    torch.Tensor.to = to2


def _stub_triton() -> None:
    name = "models.modules.dcae_layers.triton_rms_norm"
    if name in sys.modules:
        return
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
    if repo in sys.path:
        sys.path.remove(repo)
    sys.path.insert(0, repo)
    _stub_triton()
    from models.model import TrainTransformersDiT
    from models.modules.tokenizer import VAETokenizer

    cfgd = {k: v for k, v in runpy.run_path(os.path.join(repo, "configs/dit_config_dcae_nuplan.py")).items()
            if not k.startswith("__")}

    class Cfg(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    cfg = Cfg(cfgd)
    cfg.batch_size = 1
    cfg.vae_ckpt = str(Path(weights) / "dcae_td_20000.pkl")
    tok = VAETokenizer(cfg, 0)
    model = TrainTransformersDiT(cfg, load_path=None, local_rank=0, condition_frames=cfg.condition_frames)
    tok.half()
    model.half()
    sd = torch.load(str(Path(weights) / "epona_nuplan.pkl"), map_location="cpu", weights_only=False,
                    mmap=True)["model_state_dict"]
    sd = {k[len("module."):] if k.startswith("module.") else k: v.half() for k, v in sd.items()}
    res = model.load_state_dict(sd, strict=False)
    missing = list(res.missing_keys)
    unexpected = [k for k in res.unexpected_keys if k != "mask_emb"]
    if missing or unexpected:
        raise RuntimeError(f"Epona checkpoint mismatch: missing {missing[:5]} unexpected {unexpected[:5]}")
    n_ckpt = len(sd) - (1 if "mask_emb" in sd else 0)
    del sd
    model.to(device).eval()
    tok.to(device).eval()
    params = sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in tok.parameters())
    return (model, tok, cfg), {"params": int(params), "checkpoint_tensors": n_ckpt, "missing": 0}


def _resample_indices(n_hist: int) -> list[int]:
    """Nearest rendered frame (0.5 s apart, current last) for each of the 10 condition frames at 0.2 s."""
    out = []
    for j in range(COND):
        t = -DT * (COND - 1 - j)            # -1.8 .. 0
        k = int(round(t / 0.5)) + n_hist - 1  # index into history
        out.append(min(max(k, 0), n_hist - 1))
    return out


def _interp_history(hist: np.ndarray) -> np.ndarray:
    """4 ego poses 0.5 s apart (current last) -> 10 poses 0.2 s apart, oldest held before t-1.5 s."""
    n = len(hist)
    ts = -0.5 * np.arange(n - 1, -1, -1)
    grid = -DT * np.arange(COND - 1, -1, -1)
    yaw = np.unwrap(hist[:, 2])
    cols = [np.interp(grid, ts, hist[:, 0]), np.interp(grid, ts, hist[:, 1]), np.interp(grid, ts, yaw)]
    return np.stack(cols, axis=1)


def _pose_mats(p: np.ndarray) -> torch.Tensor:
    m = torch.eye(4).repeat(len(p), 1, 1)
    c, s = np.cos(p[:, 2]), np.sin(p[:, 2])
    m[:, 0, 0] = torch.tensor(c); m[:, 0, 1] = torch.tensor(-s)
    m[:, 1, 0] = torch.tensor(s); m[:, 1, 1] = torch.tensor(c)
    m[:, 0, 3] = torch.tensor(p[:, 0]); m[:, 1, 3] = torch.tensor(p[:, 1])
    return m[None].float()


class EponaAdapter(Adapter):
    rover_key = "epona"

    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "Epona")
        self.deps_dir = self.cache / "pydeps" / "epona"
        self.deps = ensure_deps(self.deps_dir)
        _use_paths(self.deps_dir)
        self.weights = ensure_weights(self.cache / "weights" / "epona")

    def load(self) -> None:
        _use_paths(self.deps_dir)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        (self.model, self.tok, self.cfg), info = load_model(self.repo, self.weights, self.device)
        self.info = {**info, "device": f"{self.device} fp16", "command_free": True}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        from PIL import Image
        fr = list(frames) or [{}]
        idx = _resample_indices(len(fr))
        imgs = []
        for k in idx:
            im = np.asarray(fr[k]["cam_f0"])[..., :3].astype(np.uint8)
            im = np.asarray(Image.fromarray(im).resize((1024, 512), Image.BICUBIC)).astype(np.float32)
            imgs.append(im / 255.0 * 2.0 - 1.0)
        x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2)[None]
        hist = np.array([[float(v) for v in p[:3]] for p in (ego.get("history") or [[0.0, 0.0, 0.0]] * 4)],
                        dtype=np.float64)
        if len(hist) < 2:
            hist = np.concatenate([hist, hist])
        poses = _interp_history(hist)
        return {"images": x, "poses": poses}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        from utils.preprocess import get_rel_pose
        dev = self.device
        x = inputs["images"].to(dev).half()
        mats = _pose_mats(inputs["poses"]).to(dev)
        with torch.no_grad():
            z = self.tok.encode_to_z(x)
            pose, yaw = get_rel_pose(mats)
            pose = torch.cat([pose, pose[:, -1:]], dim=1)[:, :COND + 1]
            yaw = torch.cat([yaw, yaw[:, -1:]], dim=1)[:, :COND + 1]
            torch.manual_seed(0)
            with torch.autocast(dev, dtype=torch.float16):
                traj, _ = self.model.step_eval(z.half(), pose.float(), yaw.float(), self_pred_traj=False,
                                               traj_only=True)
        t = traj[0].float().cpu()
        out = torch.stack([t[:, 0], t[:, 1], t[:, 2] * math.pi / 180.0], dim=1)[None]
        return out, {"command_free": True}

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=raw, dt=DT, heading_source="model")

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, 1600)[None, :, None].repeat(900, 0).repeat(3, 2).astype(np.uint8)
        frame = {"cam_f0": g}
        ego = {"velocity": (0.0, 0.0), "acceleration": (0.0, 0.0),
               "history": [[0.0, 0.0, 0.0]] * 4}
        traj, extra = self.forward(self.preprocess([frame] * 4, ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 1600x900 front camera x4 frames, zero speed, no command (command-free)",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(v), 4) for v in traj[0, 0]],
                "last_pose": [round(float(v), 4) for v in traj[0, -1]],
                "plan_abs_sum": round(float(traj.abs().sum()), 4),
                "command": legacy_single_command(traj)}
