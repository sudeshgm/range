"""E2EDriver (Adeel Mufti), NAVSIM 2 Hz checkpoint from the NAVSIM frequency study.

Weights: Hugging Face MxN0620/NAVSIM-Frequency-Checkpoints E2EDriver/2hz-10epochs-step16140/model.pt
  (48,890,104 B, sha256 c9c25dbd2575777d24274a4f25a082d36c718b7951f381a98e0ee525cb8135b0), MIT.
Code: AdeelMufti/e2edriver @31811ee (original Waymo E2E model: SqueezeNet 1.1 + ViT tokens, state MLP, fusion transformer).
  The checkpoint state dict matches src/model.py EndToEndDriver strictly (missing 0, unexpected 0).

Inputs rebuilt from the original pipeline (src/config.py, src/model.py, src/transforms.py, src/data_loader.py):
  images   8 cameras in Waymo order front, front-left, front-right, side-left, side-right, rear-left, rear, rear-right
           = NAVSIM cam_f0, cam_l0, cam_r0, cam_l1, cam_r1, cam_l2, cam_b0, cam_r2. Downsized by 4 (bicubic),
           /255 and ImageNet normalisation. Adaptive pooling makes the feature map 16x16.
  intent   Waymo EgoIntent one-hot over 4: UNKNOWN 0, GO_STRAIGHT 1, GO_LEFT 2, GO_RIGHT 3, mapped from the NAVSIM
           driving command [left, straight, right, unknown].
  past     (3, 16, 2): position, velocity, acceleration xy at 4 Hz over t in (-4 s, 0], oldest first, ego frame
           x forward / y left. The loop gives 4 poses 0.5 s apart; they are interpolated to 4 Hz and older times
           continue straight back at the oldest interval velocity. Velocity and acceleration are finite differences.
  early fusion: intent and flattened past states are written into an extra image row (EARLY_STATE_FUSION).
  output   FUTURE_STATES head (the README's NAVTEST head): 20 xy points at 4 Hz (5 s). Heading from the path tangent.
The NAVSIM adaptation code is not published; the input layout follows the original Waymo pipeline and the tensor
shapes fixed by the checkpoint.
Precision: FP32 (small model, 12.2 M params).
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import torch

import pinned_fetch
import plan as plan_mod
from adapters.base import Adapter, legacy_single_command

REPO = "https://github.com/AdeelMufti/e2edriver.git"
REPO_SHA = "31811eeedbe342c20cdf218d87c206dfa8df272d"
CKPT_REL = "E2EDriver/2hz-10epochs-step16140/model.pt"
CKPT_BYTES = 48890104
CAMS = ("cam_f0", "cam_l0", "cam_r0", "cam_l1", "cam_r1", "cam_l2", "cam_b0", "cam_r2")
PAST_STEPS = 16
PAST_DT = 0.25
POSES = 20
DT = 0.25
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_deps(deps_dir: Path) -> Path:
    deps_dir = Path(deps_dir)
    src = deps_dir.parent / "amc_drive"
    if not (deps_dir / "timm").is_dir() and src.is_dir():
        import shutil
        deps_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("timm", "torchvision", "torchvision.libs"):
            if (src / sub).is_dir():
                shutil.copytree(src / sub, deps_dir / sub, dirs_exist_ok=True)
    if not (deps_dir / "timm").is_dir() or not (deps_dir / "torchvision").is_dir():
        import shutil
        import subprocess
        deps_dir.mkdir(parents=True, exist_ok=True)
        if importlib.util.find_spec("pip") is not None:
            cmd = [sys.executable, "-m", "pip", "install"]
        elif shutil.which("uv"):
            cmd = ["uv", "pip", "install", "--python", sys.executable]
        else:
            raise RuntimeError("neither pip nor uv available")
        if not (deps_dir / "timm").is_dir():
            subprocess.run([*cmd, "--quiet", "--no-deps", "--target", str(deps_dir), "timm==1.0.15"], check=True)
        if not (deps_dir / "torchvision").is_dir():
            tv = "torchvision==0.29.2+cpu" if torch.version.cuda is None else "torchvision==0.29.2"
            idx = ["--index-url", "https://download.pytorch.org/whl/cpu"] if torch.version.cuda is None else []
            subprocess.run([*cmd, "--quiet", "--no-deps", "--target", str(deps_dir), *idx, tv], check=True)
        for d in list(deps_dir.iterdir()):
            if d.name in ("torch", "triton", "functorch", "torchgen") or d.name.startswith(("torch-", "nvidia", "cuda_", "triton-")):
                shutil.rmtree(d) if d.is_dir() else d.unlink()
    s = str(deps_dir)
    if s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)
    return deps_dir


def find_ckpt(folder: Path) -> Path | None:
    folder = Path(folder)
    for p in (folder / CKPT_REL, folder / "model.pt"):
        if p.is_file() and p.stat().st_size == CKPT_BYTES:
            return p
    if folder.exists():
        for p in folder.rglob("model.pt"):
            if p.stat().st_size == CKPT_BYTES:
                return p
    return None


def _import_model(repo: Path):
    if "torch.utils.tensorboard" not in sys.modules:
        try:
            import torch.utils.tensorboard  # noqa: F401
        except Exception:
            tb = types.ModuleType("torch.utils.tensorboard")
            tb.SummaryWriter = object
            sys.modules["torch.utils.tensorboard"] = tb
    src = str(Path(repo) / "src")
    if src not in sys.path:
        sys.path.insert(1, src)
    import config  # noqa: F401  (model.py imports config)
    import model as e2e_model
    return e2e_model


def load_model(repo: Path, weights: Path, device: str):
    e2e_model = _import_model(repo)
    model = e2e_model.EndToEndDriver()
    ckpt = find_ckpt(weights)
    if ckpt is None:
        raise FileNotFoundError(f"E2EDriver checkpoint missing under {weights}. "
                                "Run ROVER=e2edriver bash gpu_jobs/mars-three/download_weights.sh first.")
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict(sd, strict=True)
    model.to(device).float().eval()
    info = {"model": "E2EDriver NAVSIM 2 Hz (SqueezeNet 1.1 + ViT tokens, state MLP, fusion transformer)",
            "params": int(sum(p.numel() for p in model.parameters())),
            "weights": f"real MxN0620/NAVSIM-Frequency-Checkpoints {CKPT_REL}", "dtype": "torch.float32"}
    return model, info


def intent_onehot(command) -> torch.Tensor:
    # NAVSIM [left, straight, right, unknown] -> Waymo UNKNOWN 0, GO_STRAIGHT 1, GO_LEFT 2, GO_RIGHT 3
    out = torch.zeros(1, 4)
    if command is None:
        out[0, 0] = 1
        return out
    c = [float(v) for v in list(command)[:4]]
    idx = int(np.argmax(c)) if any(c) else 3
    out[0, {0: 2, 1: 1, 2: 3, 3: 0}[idx]] = 1
    return out


def past_states(ego: dict) -> torch.Tensor:
    hist = [[float(v) for v in h[:3]] for h in (ego.get("history") or [])][-4:]
    if not hist:
        hist = [[0.0, 0.0, 0.0]]
    n = len(hist)
    ts = np.array([-0.5 * (n - 1 - i) for i in range(n)])
    xy = np.array([[h[0], h[1]] for h in hist])
    grid = np.array([-PAST_DT * (PAST_STEPS - 1 - k) for k in range(PAST_STEPS)])
    pos = np.zeros((PAST_STEPS, 2))
    for j in range(2):
        pos[:, j] = np.interp(grid, ts, xy[:, j])
    early = grid < ts[0]
    if early.any() and n >= 2:
        v = (xy[1] - xy[0]) / (ts[1] - ts[0])
        pos[early] = xy[0] + (grid[early, None] - ts[0]) * v
    # velocity / acceleration by finite differences on the 4 Hz grid; first step repeats the second
    vel = np.zeros_like(pos)
    vel[1:] = (pos[1:] - pos[:-1]) / PAST_DT
    vel[0] = vel[1] if PAST_STEPS > 1 else 0
    if ego.get("velocity") is not None:
        vel[-1] = [float(ego["velocity"][0]), float(ego["velocity"][1])]
    acc = np.zeros_like(pos)
    acc[1:] = (vel[1:] - vel[:-1]) / PAST_DT
    acc[0] = acc[1] if PAST_STEPS > 1 else 0
    if ego.get("acceleration") is not None:
        acc[-1] = [float(ego["acceleration"][0]), float(ego["acceleration"][1])]
    return torch.tensor(np.stack([pos, vel, acc]), dtype=torch.float32).unsqueeze(0)


def image_tensor(img: np.ndarray) -> torch.Tensor:
    from PIL import Image
    im = Image.fromarray(np.asarray(img, dtype=np.uint8)).convert("RGB")
    w, h = im.size
    im = im.resize((max(1, w // 4), max(1, h // 4)), Image.BICUBIC)
    t = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return (t - MEAN) / STD


def build_inputs(frames: list[dict], ego: dict) -> dict:
    last = frames[-1]
    images = torch.stack([image_tensor(last[c]) for c in CAMS]).unsqueeze(0)
    return {"images": images, "intent": intent_onehot(ego.get("command")), "past": past_states(ego)}


def forward(model, inputs: dict) -> tuple[torch.Tensor, dict]:
    import config
    dev = next(model.parameters()).device
    cols = [c for c in config.DataColumn if c.name.startswith("IMAGE")]
    images = inputs["images"].to(dev)
    batch = {
        config.ProcessedDataColumn.INTENT: inputs["intent"].to(dev),
        config.ProcessedDataColumn.PAST_STATES: inputs["past"].to(dev),
        config.ProcessedDataColumn.IMAGES: {c: images[:, i] for i, c in enumerate(cols)},
    }
    with torch.no_grad():
        out = model(batch)
    traj = out[config.PredictedDataColumn.FUTURE_STATES].detach().float().cpu()
    return traj.reshape(1, POSES, 2), {"finite": bool(torch.isfinite(traj).all())}


class E2EDriverAdapter(Adapter):
    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "e2edriver")
        ensure_deps(self.cache / "pydeps" / "e2edriver")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        s = str(self.cache / "pydeps" / "e2edriver")
        if (self.cache / "pydeps" / "e2edriver" / "timm").is_dir():
            if s in sys.path:
                sys.path.remove(s)
            sys.path.insert(0, s)
        self.model, info = load_model(self.repo, self.cache / "weights" / "e2edriver", self.device)
        self.info = {**info, "device": f"{self.device} fp32"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        s = str(self.cache / "pydeps" / "e2edriver")
        if (Path(s) / "timm").is_dir() and s not in sys.path:
            sys.path.insert(0, s)
        return build_inputs(frames, ego)

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.model, inputs)

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        xy = raw.reshape(POSES, 2).tolist()
        return plan_mod.Plan(trajectory=torch.tensor([plan_mod.derive_heading(xy)], dtype=torch.float32),
                             dt=DT, frame="navsim_ego", heading_source="derived_tangent")

    def single(self) -> dict:
        g = np.linspace(40, 210, 1920)[None, :, None].repeat(1080, 0).repeat(3, 2).astype(np.uint8)
        frame = {c: g for c in CAMS}
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [6.0, 0.0], "acceleration": [0.0, 0.0],
               "history": [[-9.0, 0.0, 0.0], [-6.0, 0.0, 0.0], [-3.0, 0.0, 0.0], [0.0, 0.0, 0.0]]}
        self.open()
        raw, extra = self.forward(self.preprocess([frame] * 4, ego))
        plan = self.to_plan(raw)
        return {"state": "loaded", **self.info,
                "input": "gradient 1920x1080 x 8 cameras, straight 6 m/s history, go straight",
                "trajectory_xy": raw[0].tolist(), **extra,
                "command": legacy_single_command(plan.trajectory)}
