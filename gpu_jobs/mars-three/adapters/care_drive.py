"""CARE-Drive (maxiao123/CARE-Drive, marshal12138/CARE-Drive): Qwen3-VL-2B predictive backbone + waypoint residual
expert + heading expert, NAVSIM v1 navtest PDMS 88.837.

Official code: marshal12138/CARE-Drive @94b8c68f60eb366f4af1c96385545ab6b94ca23c.
Official weights: Hugging Face maxiao123/CARE-Drive
  A0-DYNAMIC-L1/epoch_005.pt (8,975,884,717 B, sha256 2564b896...) backbone, plus A0-DYNAMIC-L1/assets/ (architecture,
  trained query-token vocabulary, chat template, processors). Original Qwen and V-JEPA weights are not needed.
  C3-XY-EP1/epoch_005.pt (313,753,152 B, sha256 f759e9d2...) position residual expert
  D1-H-ADAPT/epoch_005.pt (313,747,072 B, sha256 ae0e2f96...) heading expert

Official inference (care_drive/infer.py, configs/inference.yaml) -> this adapter:
  cameras   front CAM_F0, left CAM_L1, right CAM_R1; four history frames each (0.5 s apart, current last), each frame
            PIL RGB BILINEAR resize to 1024x512; three videos through the Qwen3-VL video processor.
  ego       history trajectory [4, 3] (x, y, heading in the current ego frame), velocity [2], acceleration [2],
            navigation command = argmax of the driving_command one-hot (TURN LEFT, GO STRAIGHT, TURN RIGHT, UNKNOWN).
  model     backbone -> base trajectory [1, 8, 3] and scene features [1, 8, 2048]; CAREDriveRefiner (greedy position
            residual expert, then greedy heading expert) -> trajectory [1, 8, 3].
  precision official run is bf16 backbone / fp32 experts. BF16 is not allowed here: FP16 on CUDA, FP32 on CPU.
CPU check: tiny random-init copy of the same architecture (4 language layers, 4 vision blocks) unless
CARE_DRIVE_FULL_CPU=1.
Deps: transformers==4.57.6, tokenizers 0.22.2, huggingface_hub 0.36, accelerate, omegaconf, torchvision, isolated in
cache/pydeps/care_drive.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

import pinned_fetch
from adapters.base import Adapter, legacy_single_command

REPO = "https://github.com/marshal12138/CARE-Drive.git"
REPO_SHA = "94b8c68f60eb366f4af1c96385545ab6b94ca23c"
HF_REPO = "maxiao123/CARE-Drive"
BACKBONE = "A0-DYNAMIC-L1/epoch_005.pt"
POSITION = "C3-XY-EP1/epoch_005.pt"
HEADING = "D1-H-ADAPT/epoch_005.pt"
SIZES = {BACKBONE: 8975884717, POSITION: 313753152, HEADING: 313747072}
ASSET_FILES = ("added_tokens.json", "chat_template.jinja", "config.json", "generation_config.json", "manifest.json",
               "merges.txt", "preprocessor_config.json", "special_tokens_map.json", "tokenizer.json",
               "tokenizer_config.json", "video_preprocessor_config.json", "vocab.json")
VIEWS = (("front", "cam_f0", "CAM_F0"), ("left", "cam_l1", "CAM_L1"), ("right", "cam_r1", "CAM_R1"))
HIST = 4
POSES = 8
WIDTH, HEIGHT = 1024, 512
DEPS_MARKER = ".care_drive_deps_v1"


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def _install(deps_dir: Path, pkgs, idx=()) -> None:
    if importlib.util.find_spec("pip") is not None:
        cmd = [sys.executable, "-m", "pip", "install"]
    elif shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--python", sys.executable]
    else:
        raise RuntimeError("neither pip nor uv available")
    subprocess.run([*cmd, "--quiet", "--target", str(deps_dir), *idx, *pkgs], check=True)


def ensure_deps(deps_dir: Path) -> str:
    deps_dir = Path(deps_dir)
    marker = deps_dir / DEPS_MARKER
    if not marker.is_file():
        deps_dir.mkdir(parents=True, exist_ok=True)
        _install(deps_dir, ["--no-deps", "transformers==4.57.6", "tokenizers==0.22.2", "huggingface_hub==0.36.0",
                            "accelerate", "omegaconf", "safetensors", "regex", "pyyaml", "filelock", "tqdm",
                            "packaging", "requests", "httpx", "fsspec"])
        tv = "torchvision==0.29.2+cpu" if torch.version.cuda is None else "torchvision==0.29.2"
        idx = ["--index-url", "https://download.pytorch.org/whl/cpu"] if torch.version.cuda is None else []
        _install(deps_dir, ["--no-deps", tv], idx)
        for d in deps_dir.iterdir():
            if d.name in ("torch", "triton", "functorch", "torchgen") or d.name.startswith(
                    ("torch-", "nvidia", "cuda_", "triton-")):
                shutil.rmtree(d) if d.is_dir() else d.unlink()
        marker.write_text("ok\n")
    p = str(deps_dir)
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)
    import transformers
    if transformers.__version__ != "4.57.6":
        raise RuntimeError(f"CARE-Drive needs transformers 4.57.6, found {transformers.__version__}")
    return p


def _locate(folder: Path, rel: str) -> Path | None:
    folder = Path(folder)
    for path in (folder / rel, folder / "care_drive" / rel, folder / Path(rel).name):
        if path.is_file():
            return path
    return None


def ensure_weights(folder: Path) -> dict[str, Path]:
    out = {}
    for rel, size in SIZES.items():
        p = _locate(folder, rel)
        if p is None or p.stat().st_size != size:
            raise FileNotFoundError(
                f"CARE-Drive weight {rel} missing or not {size} bytes under {folder}. "
                "Run ROVER=care_drive bash gpu_jobs/mars-three/download_weights.sh first.")
        out[rel] = p
    assets = out[BACKBONE].parent / "assets"
    missing = [n for n in ASSET_FILES if not (assets / n).is_file()]
    if missing:
        raise FileNotFoundError(f"CARE-Drive backbone assets missing under {assets}: {missing}")
    out["assets"] = assets
    return out


def _import_official(repo: Path):
    repo = str(repo)
    if repo not in sys.path:
        sys.path.insert(1, repo)
    from care_drive.config import load, recipes
    from care_drive.training.losses import L1Model
    from care_drive.models.refinement import ExpertPolicy, CAREDriveRefiner
    return load, recipes, L1Model, ExpertPolicy, CAREDriveRefiner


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


def _tiny_assets(assets: Path, out: Path) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ASSET_FILES:
        shutil.copy2(Path(assets) / name, out / name)
    cfg = json.loads((out / "config.json").read_text())
    cfg["text_config"]["num_hidden_layers"] = 4
    cfg["vision_config"]["depth"] = 4
    cfg["vision_config"]["deepstack_visual_indexes"] = [1, 2]
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    return out


def _cast_load(model: torch.nn.Module, state: dict, dtype: torch.dtype, label: str) -> str:
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    extra = [k for k in state if k not in own]
    bad = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if missing or extra or bad:
        raise RuntimeError(f"CARE-Drive {label} key mismatch: missing {missing[:3]} extra {extra[:3]} shape {bad[:3]}")
    model.load_state_dict({k: (v.to(dtype) if v.is_floating_point() else v) for k, v in state.items()}, strict=True)
    return f"{len(state)}/{len(own)}"


class Bundle(torch.nn.Module):
    def __init__(self, backbone, refiner):
        super().__init__()
        self.backbone = backbone
        self.refiner = refiner


def load_model(repo: Path, weights: dict | None, assets: Path, device: str, tiny_dir: Path):
    load, recipes, L1Model, ExpertPolicy, CAREDriveRefiner = _import_official(repo)
    tiny = device == "cpu" and os.environ.get("CARE_DRIVE_FULL_CPU") != "1"
    dtype = torch.float16 if device == "cuda" else torch.float32
    cfg = load(Path(repo) / "configs" / "inference.yaml")
    cfg["device"] = device
    src_assets = _tiny_assets(assets, tiny_dir) if tiny else Path(assets)
    cfg["model"]["vlm_path"] = str(src_assets)
    cfg["model"]["local_files_only"] = True
    backbone = L1Model(cfg, load_pretrained=False)
    stages = recipes(Path(repo) / "configs" / "expert_stages.json")
    position = ExpertPolicy(stages["C3-XY-EP1"])
    heading = ExpertPolicy(stages["D1-H-ADAPT"])

    if tiny:
        for m in (backbone, position, heading):
            _random_init(m)
        matched, loaded = "n/a", "tiny random-init (CPU)"
    else:
        if weights is None:
            raise FileNotFoundError("CARE-Drive checkpoints required")
        value = torch.load(weights[BACKBONE], map_location="cpu", weights_only=True, mmap=True)
        mb = _cast_load(backbone, value["model"], dtype, "backbone")
        del value
        counts = [mb]
        for expert, rel in ((position, POSITION), (heading, HEADING)):
            st = torch.load(weights[rel], map_location="cpu", weights_only=True, mmap=True)
            saved = st.get("config", st.get("contract", {})) if isinstance(st, dict) else {}
            if saved.get("component", expert.component) != expert.component:
                raise RuntimeError(f"CARE-Drive {rel}: checkpoint component mismatch")
            if "architecture" in saved and saved["architecture"] != expert.config["architecture"]:
                raise RuntimeError(f"CARE-Drive {rel}: checkpoint architecture mismatch")
            counts.append(_cast_load(expert, st.get("model", st), torch.float32, rel))
            del st
        matched = " + ".join(counts)
        loaded = "real maxiao123/CARE-Drive A0-DYNAMIC-L1 + C3-XY-EP1 + D1-H-ADAPT"
        if hasattr(backbone, "vlm") and hasattr(backbone.vlm, "model"):
            try:
                backbone.vlm.model.tie_weights()
            except Exception:
                pass

    bundle = Bundle(backbone, CAREDriveRefiner(position, heading))
    bundle.backbone.to(device=device, dtype=dtype)
    bundle.refiner.to(device=device, dtype=torch.float32)
    bundle.eval().requires_grad_(False)
    bad = [n for n, p in bundle.named_parameters() if p.dtype == torch.bfloat16]
    if bad:
        raise RuntimeError(f"BF16 parameters remain: {bad[:3]}")
    info = {
        "model": "CARE-Drive (Qwen3-VL-2B predictive backbone + position residual expert + heading expert)",
        "params": int(sum(p.numel() for p in bundle.parameters())),
        "weights": loaded,
        "checkpoint_tensors": matched,
        "dtype": f"backbone {dtype}, experts fp32",
        "tiny": tiny,
    }
    return bundle, info


def write_observations(frames: list[dict], ego: dict, root: Path) -> dict:
    """Write the four history frames of the three views as PNG (lossless) and build the official observation dict."""
    from PIL import Image
    fr = list(frames)[-HIST:]
    while len(fr) < HIST:
        fr.insert(0, fr[0])
    views = {}
    for view, cam, sensor in VIEWS:
        (root / sensor).mkdir(parents=True, exist_ok=True)
        paths = []
        for i, f in enumerate(fr):
            rel = f"{sensor}/{i}.png"
            Image.fromarray(np.ascontiguousarray(np.asarray(f[cam], dtype=np.uint8))).save(root / rel)
            paths.append(rel)
        views[view] = paths
    poses = [[float(v) for v in h[:3]] for h in (ego.get("history") or [])][-HIST:]
    while len(poses) < HIST:
        poses.insert(0, poses[0] if poses else [0.0, 0.0, 0.0])
    cmd = [float(x) for x in (ego.get("command") or [0.0, 1.0, 0.0, 0.0])][:4]
    nav = int(np.argmax(cmd)) if any(cmd) else 3
    return {
        "history_image_paths": views,
        "current_image_path": views["front"][-1],
        "history_trajectory": poses,
        "history_time_offsets_seconds": [-1.5, -1.0, -0.5, 0.0],
        "velocity": [float(x) for x in np.asarray(ego.get("velocity", (0.0, 0.0))).reshape(-1)[:2]],
        "acceleration": [float(x) for x in np.asarray(ego.get("acceleration", (0.0, 0.0))).reshape(-1)[:2]],
        "navigation_command": nav,
    }


def forward(bundle, frames: list[dict], ego: dict):
    root = Path(tempfile.mkdtemp(prefix="care_drive_obs_"))
    try:
        obs = write_observations(frames, ego, root)
        bb = bundle.backbone
        enc = bb.encode_observations([obs], [str(root)])
        dev = next(bb.parameters()).device
        dt = next(bb.parameters()).dtype
        inputs = {k: (v.to(dev, dt) if torch.is_tensor(v) and v.is_floating_point() else
                      v.to(dev) if torch.is_tensor(v) else v) for k, v in enc.items()}
        with torch.inference_mode():
            res = bb(inputs)
            out = bundle.refiner(res["scene_features"].float(), res["trajectory"].float())
        traj = torch.as_tensor(np.asarray(out["trajectory"])).detach().float().cpu()
    finally:
        shutil.rmtree(root, ignore_errors=True)
    if traj.ndim == 2:
        traj = traj[None]
    traj = traj[:, :POSES, :3]
    return traj, {"finite": bool(torch.isfinite(traj).all()), "command_index": obs["navigation_command"],
                  "base_last_pose": [round(float(x), 4) for x in res["trajectory"].float().cpu()[0, -1]]}


class CareDriveAdapter(Adapter):
    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "care-drive")
        ensure_deps(self.cache / "pydeps" / "care_drive")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.weights = None
        self.assets = None
        if not (self.device == "cpu" and os.environ.get("CARE_DRIVE_FULL_CPU") != "1"):
            self.weights = ensure_weights(self.cache / "weights" / "care_drive")
            self.assets = self.weights["assets"]
        else:
            found = _locate(self.cache / "weights" / "care_drive", BACKBONE)
            self.assets = (found.parent / "assets") if found is not None else None
            if self.assets is None or not (self.assets / "config.json").is_file():
                self.assets = _fetch_assets(self.cache / "weights" / "care_drive" / "A0-DYNAMIC-L1" / "assets")

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, info = load_model(self.repo, self.weights, self.assets, self.device,
                                      self.cache / "weights" / "care_drive" / "tiny_assets")
        self.info = {**info, "device": f"{self.device} {'fp16' if self.device == 'cuda' else 'fp32'}"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        return {"frames": [{c: np.asarray(f[c], dtype=np.uint8) for _, c, _ in VIEWS} for f in frames],
                "ego": {k: ego.get(k) for k in ("history", "velocity", "acceleration", "command")}}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.model, inputs["frames"], inputs["ego"])

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, 1920)[None, :, None].repeat(1080, 0).repeat(3, 2).astype(np.uint8)
        frame = {c: g for _, c, _ in VIEWS}
        ego = {"history": [[0.0, 0.0, 0.0]] * 4, "velocity": (6.0, 0.0), "acceleration": (0.0, 0.0),
               "command": [0.0, 1.0, 0.0, 0.0]}
        traj, extra = self.forward(self.preprocess([frame] * HIST, ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 1920x1080 front/left/right (F0, L1, R1) x4 history frames, GO STRAIGHT, 6 m/s",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(x), 4) for x in traj[0, 0]],
                "last_pose": [round(float(x), 4) for x in traj[0, -1]],
                **extra,
                "command": legacy_single_command(traj)}


def _fetch_assets(folder: Path) -> Path:
    import urllib.request
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ASSET_FILES:
        dst = folder / name
        if dst.is_file() and dst.stat().st_size > 0:
            continue
        tmp = dst.with_suffix(dst.suffix + ".part")
        urllib.request.urlretrieve(f"https://huggingface.co/{HF_REPO}/resolve/main/A0-DYNAMIC-L1/assets/{name}", tmp)
        tmp.replace(dst)
    return folder
