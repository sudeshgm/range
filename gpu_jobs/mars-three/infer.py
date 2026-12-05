#!/usr/bin/env python3
"""One real Drive-JEPA forward. Downloads only that checkpoint. Does not invent commands."""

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
REPO = "https://github.com/linhanwang/Drive-JEPA.git"
REPO_SHA = "548bb8215e3aae18e162a0f12f1ba83b4d3eb57e"
HF_REPO = "LinhanWang/Drive-JEPA"
CKPT_NAME = "drive_jepa_perception_free_agent_vitl.ckpt"
VITL_NAME = "vitl_merge_3dataset_e50.pt"


def gpu_text() -> str:
    try:
        return subprocess.check_output(["nvidia-smi"], text=True, stderr=subprocess.STDOUT, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"nvidia-smi failed: {exc}"


def run(cmd: list[str], cwd: Path | None = None) -> None:
    subprocess.check_call(cmd, cwd=cwd)


def ensure_repo(dest: Path) -> Path:
    nav = dest / "navsim_v1"
    if not (nav / "vjepa2").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", REPO, str(dest)])
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if not sha.startswith(REPO_SHA[:12]):
        raise SystemExit(f"Drive-JEPA HEAD {sha} is not {REPO_SHA}")
    return nav


def ensure_weights(folder: Path) -> tuple[Path, Path]:
    from huggingface_hub import hf_hub_download

    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in (CKPT_NAME, VITL_NAME):
        path = hf_hub_download(repo_id=HF_REPO, repo_type="dataset", filename=name, local_dir=folder)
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
    """Python 3.13 rejects @classmethod stacked on @property, which is how Drive-JEPA exposes HEADING."""
    for mod in ("navsim", "navsim.common", "navsim.common.enums"):
        sys.modules.setdefault(mod, types.ModuleType(mod))

    class StateSE2Index:
        _X = 0
        _Y = 1
        _HEADING = 2
        X = 0
        Y = 1
        HEADING = 2
        POINT = slice(0, 2)
        STATE_SE2 = slice(0, 3)

        @staticmethod
        def size() -> int:
            return 3

    sys.modules["navsim.common.enums"].StateSE2Index = StateSE2Index


def load_model(nav: Path, vit_path: Path, ckpt_path: Path) -> torch.nn.Module:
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
    missing = [key for key in own if key not in cleaned]
    if len(cleaned) < int(0.9 * len(own)):
        raise RuntimeError(f"checkpoint matched {len(cleaned)}/{len(own)} tensors, missing {len(missing)}")
    model.load_state_dict(cleaned, strict=False)
    return model


def forward(model: torch.nn.Module) -> torch.Tensor:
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


def main() -> None:
    out = JOB / "out"
    out.mkdir(parents=True, exist_ok=True)
    cache = JOB / "cache"
    rover = os.environ.get("ROVER", "djepa")
    manifest: dict = {
        "paid": 0,
        "smoke": False,
        "rover": rover,
        "input": "gradient 512x256, two identical frames, straight command, zero speed",
        "rovers": {
            "djepa": {"state": "blocked", "why": "not started"},
            "ipad": {
                "state": "blocked",
                "why": "weights are on Google Drive, but PadModel is not wired. No command invented.",
            },
            "sgdrive": {
                "state": "blocked",
                "why": "SII-Whaleice/SGDrive uses custom class InternVLChatModel_WM. No command invented.",
            },
        },
    }
    if rover != "djepa":
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(manifest["rovers"][rover], indent=2))
        raise SystemExit(1)
    try:
        nav = ensure_repo(cache / "Drive-JEPA")
        ckpt, vit = ensure_weights(cache / "weights")
        model = load_model(nav, vit, ckpt)
        trajectory = forward(model)
        cmd = command(trajectory)
        manifest["rovers"]["djepa"] = {
            "state": "loaded",
            "checkpoint": CKPT_NAME,
            "encoder": VITL_NAME,
            "poses": 8,
            "first_pose": [round(float(x), 4) for x in trajectory[0, 0].tolist()],
            "command": cmd,
        }
        trace = {"world": "hellas", "dt": 0.5, "cars": {"djepa": [cmd]}}
        (out / "trace.json").write_text(json.dumps(trace, indent=2) + "\n")
    except Exception as exc:
        manifest["rovers"]["djepa"] = {"state": "blocked", "why": str(exc)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "run_meta.txt").write_text(f"paid=0\nsha={REPO_SHA}\n\n{gpu_text()}\n")
    print(json.dumps(manifest["rovers"], indent=2))
    if manifest["rovers"]["djepa"]["state"] != "loaded":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
