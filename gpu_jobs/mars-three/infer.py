#!/usr/bin/env python3
"""One real rover forward. Does not invent commands."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
JOB = Path(__file__).resolve().parent

# Drive-JEPA constants
DJEPA_REPO = "https://github.com/linhanwang/Drive-JEPA.git"
DJEPA_SHA = "548bb8215e3aae18e162a0f12f1ba83b4d3eb57e"
DJEPA_HF = "LinhanWang/Drive-JEPA"
DJEPA_CKPT = "drive_jepa_perception_free_agent_vitl.ckpt"
DJEPA_VITL = "vitl_merge_3dataset_e50.pt"

# iPad constants
IPAD_REPO = "https://github.com/Kguo-cs/iPad.git"
IPAD_CKPT = "navsim.ckpt"

def gpu_text() -> str:
    try:
        return subprocess.check_output(["nvidia-smi"], text=True, stderr=subprocess.STDOUT, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"nvidia-smi failed: {exc}"

def run(cmd: list[str], cwd: Path | None = None) -> None:
    subprocess.check_call(cmd, cwd=cwd)

def ensure_djepa_repo(dest: Path) -> Path:
    nav = dest / "navsim_v1"
    if not (nav / "vjepa2").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", DJEPA_REPO, str(dest)])
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if not sha.startswith(DJEPA_SHA[:12]):
        raise SystemExit(f"Drive-JEPA HEAD {sha} is not {DJEPA_SHA}")
    return nav

def ensure_djepa_weights(folder: Path) -> tuple[Path, Path]:
    from huggingface_hub import hf_hub_download
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in (DJEPA_CKPT, DJEPA_VITL):
        path = hf_hub_download(repo_id=DJEPA_HF, repo_type="dataset", filename=name, local_dir=folder)
        paths.append(Path(path))
    return paths[0], paths[1]

def stub_nuplan() -> None:
    name = "nuplan.planning.simulation.trajectory.trajectory_sampling"
    if name in sys.modules and hasattr(sys.modules[name], "TrajectorySampling"):
        return
    parts = name.split(".")
    for i in range(len(parts)):
        mod = ".".join(parts[: i + 1])
        sys.modules.setdefault(mod, types.ModuleType(mod))
    class TrajectorySampling:
        def __init__(self, time_horizon: float = 4.0, interval_length: float = 0.5, **_: object) -> None:
            self.time_horizon = time_horizon
            self.interval_length = interval_length
            self.num_poses = int(round(time_horizon / interval_length))
    sys.modules[name].TrajectorySampling = TrajectorySampling

def stub_enums() -> None:
    for mod in ("navsim", "navsim.common", "navsim.common.enums"):
        sys.modules.setdefault(mod, types.ModuleType(mod))
    class StateSE2Index:
        X = Y = HEADING = 0
        POINT = slice(0, 2)
        STATE_SE2 = slice(0, 3)
        @staticmethod
        def size() -> int:
            return 3
    sys.modules["navsim.common.enums"].StateSE2Index = StateSE2Index

def load_djepa(nav: Path, vit_path: Path, ckpt_path: Path) -> torch.nn.Module:
    sys.path.insert(0, str(nav))
    stub_nuplan()
    stub_enums()
    os.chdir(nav)
    from navsim.agents.drive_jepa_perception_free.drive_jepa_model import DriveJEPAModel
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    model = DriveJEPAModel(
        TrajectorySampling(time_horizon=4.0, interval_length=0.5),
        str(vit_path),
        image_architecture="vit_large",
        num_keyval=129,
        front_only=True,
        freeze_encoder=True,
        double_image=True,
        tf_dropout=0.0,
    )
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    own = model.state_dict()
    cleaned = {}
    for key, value in raw.items():
        name = key[6:] if key.startswith("agent.") else key
        if name.startswith("_model."):
            name = name[len("_model.") :]
        if name in own and tuple(own[name].shape) == tuple(value.shape):
            cleaned[name] = value
    if len(cleaned) < int(0.9 * len(own)):
        raise RuntimeError(f"checkpoint matched {len(cleaned)}/{len(own)} tensors")
    model.load_state_dict(cleaned, strict=False)
    return model

def forward_djepa(model: torch.nn.Module) -> torch.Tensor:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    image = torch.linspace(0.2, 0.8, 256 * 512, device=device).reshape(1, 1, 1, 256, 512)
    image = image.repeat(1, 3, 2, 1, 1)
    status = torch.tensor([[1, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.float32, device=device)
    with torch.no_grad():
        out = model(image, status)
    trajectory = out["trajectory"].detach().float().cpu()
    if not torch.isfinite(trajectory).all():
        raise RuntimeError("trajectory has non-finite values")
    return trajectory

def command(trajectory: torch.Tensor) -> list[float]:
    pose = trajectory[0, 0]
    steer = float(max(-1.0, min(1.0, pose[2].item() / 0.4)))
    speed = float(torch.linalg.norm(pose[:2]).item() / 0.5)
    if speed < 0.4:
        return [round(steer, 3), 0.0, 1.0]
    throttle = float(max(0.0, min(1.0, speed / 6.0)))
    return [round(steer, 3), round(throttle, 3), 0.0]

def ensure_ipad_repo(dest: Path) -> Path:
    if not (dest / "navsim" / "agents" / "pad" / "pad_model.py").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", IPAD_REPO, str(dest)])
    return dest

def load_ipad(repo: Path, ckpt_path: Path) -> torch.nn.Module:
    sys.path.insert(0, str(repo))
    stub_nuplan()
    from navsim.agents.pad.pad_model import PadModel
    from navsim.agents.pad.navsim_config import PadConfig
    config = PadConfig()
    model = PadModel(config)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = blob.get("state_dict", blob)
    # Strip common prefixes
    cleaned = {}
    for k, v in state.items():
        name = k.replace("agent._pad_model.", "").replace("_pad_model.", "")
        cleaned[name] = v
    model.load_state_dict(cleaned, strict=False)
    return model

def forward_ipad(model: torch.nn.Module) -> torch.Tensor:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    # Dummy inputs: camera_feature [B, C, H, W] = [1, 3, 256, 1024], ego_status [B, 11]
    camera = torch.linspace(0.2, 0.8, 3 * 256 * 1024, device=device).reshape(1, 3, 256, 1024)
    ego = torch.zeros(1, 11, device=device)
    features = {"camera_feature": camera, "ego_status": ego}
    with torch.no_grad():
        out = model(features)
    trajectory = out["trajectory"].detach().float().cpu()
    if not torch.isfinite(trajectory).all():
        raise RuntimeError("trajectory has non-finite values")
    return trajectory

def main() -> None:
    out = JOB / "out"
    out.mkdir(parents=True, exist_ok=True)
    cache = JOB / "cache"
    rover = os.environ.get("ROVER", "djepa")
    manifest: dict = {
        "paid": 0,
        "smoke": False,
        "rover": rover,
        "input": "gradient image, straight, zero speed",
        "rovers": {
            "djepa": {"state": "blocked", "why": "not started"},
            "ipad": {"state": "blocked", "why": "not started"},
            "sgdrive": {"state": "blocked", "why": "SII-Whaleice/SGDrive uses custom class InternVLChatModel_WM. No command invented."},
        },
    }
    try:
        if rover == "djepa":
            nav = ensure_djepa_repo(cache / "Drive-JEPA")
            ckpt, vit = ensure_djepa_weights(cache / "weights")
            model = load_djepa(nav, vit, ckpt)
            trajectory = forward_djepa(model)
            cmd = command(trajectory)
            manifest["rovers"]["djepa"] = {
                "state": "loaded",
                "checkpoint": DJEPA_CKPT,
                "encoder": DJEPA_VITL,
                "poses": 8,
                "first_pose": [round(float(x), 4) for x in trajectory[0, 0].tolist()],
                "command": cmd,
            }
            trace = {"world": "hellas", "dt": 0.5, "cars": {"djepa": [cmd]}}
            (out / "trace.json").write_text(json.dumps(trace, indent=2) + "\n")
        elif rover == "ipad":
            repo = ensure_ipad_repo(cache / "iPad")
            ckpt_path = cache / "weights" / "ipad" / IPAD_CKPT
            if not ckpt_path.exists():
                raise FileNotFoundError(f"{ckpt_path} missing")
            model = load_ipad(repo, ckpt_path)
            trajectory = forward_ipad(model)
            cmd = command(trajectory)
            manifest["rovers"]["ipad"] = {
                "state": "loaded",
                "checkpoint": IPAD_CKPT,
                "poses": 8,
                "first_pose": [round(float(x), 4) for x in trajectory[0, 0].tolist()],
                "command": cmd,
            }
            trace = {"world": "hellas", "dt": 0.5, "cars": {"ipad": [cmd]}}
            (out / "trace.json").write_text(json.dumps(trace, indent=2) + "\n")
        else:
            raise ValueError(f"unknown rover {rover}")
    except Exception as exc:
        manifest["rovers"][rover] = {"state": "blocked", "why": str(exc)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "run_meta.txt").write_text(f"paid=0\nrover={rover}\n\n{gpu_text()}\n")
    print(json.dumps(manifest["rovers"], indent=2))
    if manifest["rovers"][rover]["state"] != "loaded":
        raise SystemExit(1)

if __name__ == "__main__":
    main()
