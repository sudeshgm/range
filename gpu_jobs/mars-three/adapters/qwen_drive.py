"""Qwen-Drive 1.0-4B (QwenLM/Qwen-Drive-1.0, HF Qwen/Qwen-Drive-1.0-4B: VLM root + planner-sft Planning Expert).

Released inference (README quickstart, src/qwen_drive):
  views    <FRONT VIEW>, <FRONT LEFT VIEW>, <FRONT RIGHT VIEW>, each 4 frames at 0.5 s (t-1.5..t-0), grouped by view
  text     history poses at t-1.5..t-0 and "2. Active navigation command: [GO STRAIGHT | TURN LEFT | TURN RIGHT]"
  expert   flow-matching Planning Expert conditioned on 16 history poses at 10 Hz, history velocity/acceleration,
           ego status (velocity, acceleration, one-hot driving command) and the nav command
  output   (num_samples, 50, 3) (x, y, heading) at 10 Hz over 5 s
Mode: DIRECT_PLANNING with planner-sft (the README says planner-sft covers direct planning), 1 sample, seed 0.

Fairness: three front cameras over 4 frames + ego velocity / acceleration + past poses + turn command.
No LiDAR, goal, route or map.

Precision: FP16 VLM, FP32 Planning Expert (the expert gives all-NaN trajectories in FP16 on CPU). No BF16:
the released BF16 files are converted tensor by tensor to FP16 copies in cache/weights/qwen_drive_fp16 before loading.
Deviations: sdpa attention instead of flash-attn.
The 16 x 10 Hz history poses are linearly interpolated from the rover's 4 poses 0.5 s apart (constant velocity
before the oldest pose); history velocity / acceleration are the current ego values repeated.
The 4 history frames come from the rover history (oldest repeated when fewer are rendered).
Plan: the 0.5 s samples of the 10 Hz trajectory, 8 poses (0.5..4.0 s), with the model's heading.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import pinned_fetch
import plan as plan_mod
from adapters.base import Adapter, legacy_single_command

REPO = "https://github.com/QwenLM/Qwen-Drive-1.0.git"
REPO_SHA = "28091c1532e869bc7aee91fc0aef6b3e6fd0b2e0"
FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json",
         "planner-sft/config.json", "planner-sft/model.safetensors")
# transformers 5.14.1 (Qwen3.5) and its extras, the same set rnbencore installs, all with --no-deps.
DEPS = ("transformers==5.14.1", "tokenizers==0.22.2", "huggingface_hub==1.5.0", "regex", "pyyaml", "tqdm",
        "typer", "rich", "safetensors", "pillow", "httpx", "httpcore", "h11", "anyio", "idna", "certifi",
        "httpx2", "httpcore2", "truststore", "typing_extensions", "hf-xet", "click", "shellingham",
        "markdown-it-py", "pygments", "annotated-doc")
TORCHVISION = "torchvision==0.29.2"
CAMS = (("cam_f0", "<FRONT VIEW>"), ("cam_l0", "<FRONT LEFT VIEW>"), ("cam_r0", "<FRONT RIGHT VIEW>"))


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_weights(folder: Path) -> Path:
    folder = Path(folder)
    for d in (folder, folder / "qwen_drive"):
        if all((d / f).is_file() for f in FILES):
            return d
    raise FileNotFoundError(f"Qwen-Drive weights missing under {folder}. "
                            "Run ROVER=qwen_drive bash gpu_jobs/mars-three/download_weights.sh first.")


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
        if torch.version.cuda is None:  # CPU-only torch: the matching CPU torchvision wheel
            _install(deps_dir, [TORCHVISION + "+cpu", "--index-url", "https://download.pytorch.org/whl/cpu"])
        else:
            _install(deps_dir, [TORCHVISION])
        for p in deps_dir.iterdir():
            if p.name == "torch" or p.name.startswith(("nvidia", "cuda")):
                shutil.rmtree(p, ignore_errors=True)
        marker.write_text("ok\n")
    return {}


def _use_paths(deps_dir) -> None:
    p = str(deps_dir)
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)


def _stored_dtypes(path: Path) -> set:
    import json
    import struct
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    return {v["dtype"] for k, v in header.items() if k != "__metadata__"}


def fp16_weights(weights: Path, cache: Path) -> Path:
    """The released files store BF16 tensors. Convert them tensor by tensor to FP16 files under
    cache/weights/qwen_drive_fp16 so the model is never materialised in BF16 (project rule: FP16/FP32 only)."""
    weights = Path(weights)
    rels = ("model.safetensors", "planner-sft/model.safetensors")
    if not any("BF16" in _stored_dtypes(weights / r) for r in rels):
        return weights
    from safetensors import safe_open
    from safetensors.torch import save_file
    dst = Path(cache) / "weights" / "qwen_drive_fp16"
    if all((dst / r).is_file() for r in rels):
        return dst
    for r in rels:
        (dst / r).parent.mkdir(parents=True, exist_ok=True)
        out = {}
        with safe_open(str(weights / r), "pt") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                out[k] = t.to(torch.float16) if t.dtype == torch.bfloat16 else t
        save_file(out, str(dst / r), metadata={"format": "pt"})
        del out
    for f in weights.iterdir():
        if f.is_file() and f.name != "model.safetensors" and not (dst / f.name).exists():
            shutil.copy2(f, dst / f.name)
    shutil.copy2(weights / "planner-sft" / "config.json", dst / "planner-sft" / "config.json")
    return dst


def load_model(repo: Path, weights: Path, device: str, cache: Path | None = None):
    src = str(Path(repo) / "src")
    if src not in sys.path:
        sys.path.insert(1, src)
    from qwen_drive import QwenDriveForPlanning
    weights = fp16_weights(Path(weights), Path(cache) if cache is not None else Path(weights).parent.parent)
    # FP16 VLM. The Planning Expert overflows in FP16 on CPU (all-NaN trajectories), so the head runs in FP32.
    model = QwenDriveForPlanning.from_pretrained(str(weights), planner=str(Path(weights) / "planner-sft"),
                                                 dtype=torch.float16, attn_implementation="sdpa")
    model.to(device).eval()
    model.planning_expert.float()
    bad = [n for n, p in model.named_parameters() if p.dtype == torch.bfloat16]
    if bad:
        raise RuntimeError(f"BF16 parameters present: {bad[:5]}")
    return model, {"params": int(sum(p.numel() for p in model.parameters())),
                   "precision": "vlm fp16, planning expert fp32"}


def history_10hz(hist: np.ndarray) -> np.ndarray:
    """4 poses 0.5 s apart (oldest first, current last) -> 16 poses at 10 Hz, oldest first, last = current."""
    n = len(hist)
    out = []
    for k in range(15, -1, -1):  # steps of 0.1 s before now
        t = -0.1 * k  # seconds relative to now
        # pose index: hist[n-1] at 0, hist[n-2] at -0.5, ...
        pos = (n - 1) + t / 0.5
        if pos <= 0:
            if n >= 2:  # constant velocity extrapolation from the oldest segment
                d = hist[1] - hist[0]
                p = hist[0] + d * pos
            else:
                p = hist[0].copy()
        else:
            i = int(np.floor(pos))
            a = pos - i
            if i >= n - 1:
                p = hist[-1].copy()
            else:
                p = hist[i] * (1 - a) + hist[i + 1] * a
                dh = np.remainder(hist[i + 1, 2] - hist[i, 2] + np.pi, 2 * np.pi) - np.pi
                p[2] = hist[i, 2] + dh * a
        out.append(p)
    return np.asarray(out, dtype=np.float64)


class QwenDriveAdapter(Adapter):
    rover_key = "qwen_drive"

    def setup(self) -> None:
        self.deps_dir = self.cache / "pydeps" / "qwen_drive"
        self.deps = ensure_deps(self.deps_dir)
        _use_paths(self.deps_dir)
        self.repo = ensure_repo(self.cache / "repos" / "qwen_drive")
        self.weights = ensure_weights(self.cache / "weights" / "qwen_drive")

    def load(self) -> None:
        _use_paths(self.deps_dir)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, info = load_model(self.repo, self.weights, self.device, self.cache)
        self.info = {**info, "device": f"{self.device} fp16 (head fp32)"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        from PIL import Image
        src = str(Path(self.repo) / "src")
        if src not in sys.path:
            sys.path.insert(1, src)
        from qwen_drive.scene import CameraFrame, DrivingScene
        fr = list(frames)
        fr = [fr[0]] * (4 - len(fr)) + fr if len(fr) < 4 else fr[-4:]
        views = {view: [CameraFrame(Image.fromarray(np.asarray(f[cam])[..., :3].astype(np.uint8))) for f in fr]
                 for cam, view in CAMS}
        vel = [float(v) for v in ego.get("velocity", (0.0, 0.0))][:2]
        acc = [float(v) for v in ego.get("acceleration", (0.0, 0.0))][:2]
        cmd = [float(x) for x in (ego.get("command") or [0.0, 1.0, 0.0, 0.0])]
        cmd = (cmd + [0.0] * 4)[:4]
        nav = [1, 0, 2][max(range(3), key=lambda k: cmd[k])]  # NAVSIM [left, straight, right] -> GO 0, LEFT 1, RIGHT 2
        hist = np.array([[float(v) for v in p[:3]] for p in (ego.get("history") or [[0.0, 0.0, 0.0]] * 4)])
        hist = np.concatenate([np.repeat(hist[:1], 4 - len(hist), 0), hist]) if len(hist) < 4 else hist[-4:]
        h16 = history_10hz(hist)
        scene = DrivingScene(
            views=views, history=h16,
            history_velocity=np.tile(np.asarray(vel, np.float32), (16, 1)),
            history_acceleration=np.tile(np.asarray(acc, np.float32), (16, 1)),
            ego_velocity=vel, ego_acceleration=acc, driving_command=cmd, nav_command=nav)
        return {"scene": scene, "nav": nav}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        src = str(Path(self.repo) / "src")
        if src not in sys.path:
            sys.path.insert(1, src)
        from qwen_drive import InferenceMode
        res = self.model.run(InferenceMode.DIRECT_PLANNING, scene=inputs["scene"], num_samples=1, seed=0)
        traj = np.asarray(res.trajectories[0], dtype=np.float32)  # 50 x 3 at 10 Hz
        idx = [5 * (i + 1) - 1 for i in range(8)]  # 0.5 .. 4.0 s
        return torch.tensor(traj[idx][None], dtype=torch.float32), {"nav_command": inputs["nav"]}

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=raw, dt=0.5, heading_source="model")

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, 960)[None, :, None].repeat(540, 0).repeat(3, 2).astype(np.uint8)
        frames = [{c: g for c, _ in CAMS} for _ in range(4)]
        ego = {"velocity": (0.0, 0.0), "acceleration": (0.0, 0.0), "command": [0.0, 1.0, 0.0, 0.0],
               "history": [[0.0, 0.0, 0.0]] * 4}
        traj, extra = self.forward(self.preprocess(frames, ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 960x540 x3 front cameras x4 frames, straight command, zero speed",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(v), 4) for v in traj[0, 0]],
                "last_pose": [round(float(v), 4) for v in traj[0, -1]],
                "plan_abs_sum": round(float(traj.abs().sum()), 4),
                "trajectory": [[round(float(v), 3) for v in p] for p in traj[0]],
                "command": legacy_single_command(traj)}
