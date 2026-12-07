"""Drive-JEPA (linhanwang/Drive-JEPA) perception-free agent, ViT-L, front camera 512x256, two frames.

The functions below are moved unchanged from infer.py (2026-12-07); DjepaAdapter wires them to the Adapter contract.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import torch

import navsim_path
import registry
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("djepa")
REPO = SPEC.repo
REPO_SHA = SPEC.repo_sha
HF_REPO = SPEC.weights[0].repo
CKPT_NAME, VITL_NAME = SPEC.weights[0].files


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
    """cache/weights/djepa/, where `ROVER=djepa bash download_weights.sh` puts them; fetched here only if absent."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in (CKPT_NAME, VITL_NAME):
        path = folder / name
        if not (path.is_file() and path.stat().st_size > 0):
            from huggingface_hub import hf_hub_download

            path = Path(hf_hub_download(repo_id=HF_REPO, repo_type="dataset", filename=name, local_dir=folder,
                                        token=os.environ.get("HF_TOKEN") or None))
        paths.append(path)
    return paths[0], paths[1]


# navsim / nuplan imports are set up per rover in navsim_path (never stub the navsim package itself).


def load_model(nav: Path, vit_path: Path, ckpt_path: Path) -> tuple[torch.nn.Module, dict]:
    navsim_path.use_navsim(nav)
    navsim_path.stub_nuplan()
    # DriveJEPAModel opens ./vjepa2/configs/... relative to navsim_v1; restore cwd after construction.
    prev = os.getcwd()
    os.chdir(nav)
    try:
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
        # Every model tensor must come from the checkpoint with the right shape, and nothing may be left over.
        # (Checked against the Kaggle file: 396 model tensors, 396 checkpoint tensors, no shape mismatch.)
        mapped = {}
        for key in raw:
            name = key[6:] if key.startswith("agent.") else key
            mapped[name[len("_model.") :] if name.startswith("_model.") else name] = key
        missing = [key for key in own if key not in cleaned]
        unexpected = [name for name in mapped if name not in own]
        mismatched = [name for name in mapped if name in own and name not in cleaned]
        if missing or unexpected or mismatched:
            raise RuntimeError(
                f"Drive-JEPA checkpoint matched {len(cleaned)}/{len(own)} tensors: missing {len(missing)} "
                f"{missing[:6]}, unexpected {len(unexpected)} {unexpected[:6]}, wrong shape {len(mismatched)} "
                f"{mismatched[:6]}"
            )
        model.load_state_dict(cleaned, strict=True)
        return model, {"weights_matched": f"{len(cleaned)}/{len(own)}", "checkpoint_tensors": len(raw)}
    finally:
        os.chdir(prev)


def forward(model: torch.nn.Module, image: torch.Tensor | None = None, status: torch.Tensor | None = None) -> torch.Tensor:
    """image (1, 3, 2, 256, 512) in [0, 1], S=0 previous frame, S=1 current (DriveJEPAAgent.forward order);
    status (1, 8) = driving_command(4), ego_velocity(2), ego_acceleration(2) (DriveJEPAFeatureDIBuilder)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    if image is None:
        image = torch.linspace(0.2, 0.8, 256 * 512, device=device).reshape(1, 1, 1, 256, 512)
        image = image.repeat(1, 3, 2, 1, 1)
    if status is None:
        status = torch.tensor([[1, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)
    image, status = image.to(device), status.to(device)
    with torch.no_grad():
        out = model(image, status)
    trajectory = out["trajectory"].detach().float().cpu()
    if not torch.isfinite(trajectory).all():
        raise RuntimeError("trajectory has non-finite values")
    return trajectory



class DjepaAdapter(Adapter):
    def setup(self) -> None:
        self.nav = ensure_repo(self.cache / "Drive-JEPA")
        self.ckpt, self.vit = ensure_weights(self.cache / "weights" / "djepa")

    def load(self) -> None:
        self.model, match = load_model(self.nav, self.vit, self.ckpt)
        self.info = {**match, "checkpoint": CKPT_NAME, "encoder": VITL_NAME, "repo_sha": REPO_SHA}
        self.device = "cuda" if torch.cuda.is_available() else "cpu"  # forward() picks the same device

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        cmd = torch.tensor(ego["command"], dtype=torch.float32)
        vel = torch.tensor(ego["velocity"], dtype=torch.float32)
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        prev = torch.from_numpy(frames[-2]["cam_f0"].copy()).float().permute(2, 0, 1) / 255.0  # ToTensor
        cur = torch.from_numpy(frames[-1]["cam_f0"].copy()).float().permute(2, 0, 1) / 255.0
        image = torch.stack([prev, cur], dim=1)[None]  # B C S H W, S=0 cameras[-2], S=1 cameras[-1]
        status = torch.cat([cmd, vel, acc])[None]
        return {"image": image, "status": status}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.model, inputs["image"], inputs["status"]), {}

    def single(self) -> dict:
        """MODE=single: one forward on the gradient image (the original run_djepa)."""
        self.open()
        trajectory = forward(self.model)
        cmd = legacy_single_command(trajectory)
        return {
            "state": "loaded",
            **{k: v for k, v in self.info.items() if k not in ("checkpoint", "encoder", "repo_sha")},
            "checkpoint": CKPT_NAME,
            "encoder": VITL_NAME,
            "poses": 8,
            "first_pose": [round(float(x), 4) for x in trajectory[0, 0].tolist()],
            "command": cmd,
        }
