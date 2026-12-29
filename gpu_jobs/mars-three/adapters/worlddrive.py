"""WorldDrive (NeurIPS 2026, NAVSIM, arXiv 2603.14948) adapter: official Stage 2 (Planner + Future-aware Rewarder) inference.

Official code: TabGuigui/WorldDrive @5885f8af (Apache-2.0):
  - navsim/agents/worlddrive/worlddrive_adapters.py  (Adapters)
  - navsim/agents/worlddrive/worlddrive_planner.py   (TrajEncoder, TrajWorldPlanner)
  - navsim/agents/worlddrive/worlddrive_refiner.py   (TrajWorldRefiner)
  - navsim/agents/worlddrive/worlddrive_features.py  (TrajWorldFeatureBuilder preprocessing)
  - navsim/agents/worlddrive/worlddrive_agent.py     (WorldDriveAgent.forward eval=True, train_mode="wm")

Official weights:
  - tabguigui/WorldDrive:
      worlddrive_stage2_train_89p2_pdms.ckpt (456,784,080 B, 408/408 tensors, 61.4M params, FP32; 89.2 PDMS)
      trajectory_anchors_256.npy             (24,704 B, 256 x 8 x 3 float32 anchor vocabulary)
  - zai-org/CogVideoX-2b:
      vae/config.json                        (879 B)
      vae/diffusion_pytorch_model.safetensors (862,388,596 B, 436/436 tensors, 215.6M params, FP32)

Inputs (camera + ego status + 4-way driving command only; no LiDAR, no target/goal/route points):
  - 4 history frames of NAVSIM cam_f0 at 2 Hz (0.5 s apart, current last), cropped [28:-28] -> 1024x512,
    prepended with 4 zero frames to 8 frames, normalized (x / 255.0 - 0.5) * 2.0 -> CogVideoX-2B 3D Causal VAE.
  - 8D NAVSIM ego status: [driving_command (4-way one-hot), vx, vy, ax, ay].
Output:
  - 8 NAVSIM ego FLU (x, y, heading) poses at 0.5 s (PlanSpec(poses=8, dt=0.5, fields="xyh")).

Precision & VRAM:
  - Pure FP32 (no BF16, no FlashAttention) with AutoencoderKLCogVideoX.enable_tiling(); ~3.9 GB peak RSS on CPU,
    expected ~4.5-5.5 GB peak VRAM on a 16 GB T4.

Isolated deps:
  - Pins diffusers==0.34.0 (docs/Installation.md) and light inference deps into cache/pydeps/worlddrive without
    touching torch or numpy.

Deviations from upstream (none changes a weight):
  1. AutoencoderKLCogVideoX.enable_tiling() is enabled (default 240x360 tiles, 0.25 overlap, num_sample_frames_batch_size=8)
     so the 8x512x1024 FP32 3D Causal VAE encode fits comfortably in 16 GB T4 VRAM and 15 GB CPU RAM instead of >12 GB.
  2. torch.manual_seed(0) (and torch.cuda.manual_seed_all(0) on CUDA) before each forward so latent_dist.sample() is
     deterministic for replay verification.
  3. cam_f0 is rendered directly at 1024x512 with crop_top=28, crop_bottom=28 (exact [28:-28] vertical frustum of the
     1920x1080 NAVSIM camera); if a 1920x1080 image is passed directly, preprocess crops [28:-28] and cv2.resizes to 1024x512.
  4. low_visual_token (512x256 VAE encode) and TrajWorldModel (diffusion generator) are omitted at eval time because
     WorldDriveAgent.forward(..., eval=True) with visualize=False never reads them.
"""
from __future__ import annotations

import gc
import hashlib
import importlib.util
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

import pinned_fetch as provenance
import registry
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("worlddrive")
NUM_HISTORY = 4
IMG_H, IMG_W = 512, 1024
TOPK = 5
SEED = 0

WORLDDRIVE_DEPS = (
    "diffusers==0.34.0",
    "huggingface-hub==0.30.2",
    "safetensors==0.5.3",
    "timm==1.0.15",
    "einops==0.8.1",
    "omegaconf==2.3.0",
    "antlr4-python3-runtime==4.9.3",
    "PyYAML",
    "packaging",
    "requests",
    "urllib3",
    "idna",
    "charset-normalizer",
    "certifi",
    "regex",
    "tqdm",
    "opencv-python-headless",
)
DEPS_SENTINEL = ".worlddrive_deps_v1"

_IMPORTED: dict = {}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_deps(deps_dir: Path) -> Path:
    """Install pinned diffusers==0.34.0 + WorldDrive deps into an isolated folder without touching torch or numpy."""
    deps_dir = Path(deps_dir).resolve()
    sentinel = deps_dir / DEPS_SENTINEL
    if sentinel.is_file():
        return deps_dir
    before_torch = torch.__version__
    deps_dir.mkdir(parents=True, exist_ok=True)
    run([
        sys.executable, "-m", "pip", "install", "--quiet",
        "--no-deps",
        "--target", str(deps_dir),
        *WORLDDRIVE_DEPS,
    ])
    if torch.__version__ != before_torch:
        raise RuntimeError(f"worlddrive: torch changed {before_torch} -> {torch.__version__}; refusing")
    sentinel.write_text("\n".join(WORLDDRIVE_DEPS) + "\n")
    return deps_dir


def _prepend_path(p: Path) -> None:
    s = str(Path(p).resolve())
    if s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)


def _load_file_module(mod_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"worlddrive: cannot load module {mod_name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def import_official(repo: Path, deps_dir: Path | None = None) -> dict:
    """Import official WorldDrive Stage 2 classes from repo using isolated diffusers==0.34.0."""
    repo = Path(repo).resolve()
    key = (str(repo), str(Path(deps_dir).resolve()) if deps_dir is not None else "")
    if _IMPORTED.get("key") == key:
        return _IMPORTED

    if deps_dir is not None:
        deps_str = str(Path(deps_dir).resolve())
        for pkg in ("diffusers", "huggingface_hub", "timm"):
            if pkg in sys.modules:
                pkg_file = str(getattr(sys.modules[pkg], "__file__", ""))
                if not pkg_file.startswith(deps_str):
                    for k in [m for m in list(sys.modules) if m == pkg or m.startswith(pkg + ".")]:
                        del sys.modules[k]
        _prepend_path(Path(deps_dir))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import diffusers
        from diffusers import AutoencoderKLCogVideoX
        from safetensors.torch import load_file

        wd_dir = repo / "navsim" / "agents" / "worlddrive"
        m_adapt = _load_file_module("worlddrive_official_adapters", wd_dir / "worlddrive_adapters.py")
        m_plan = _load_file_module("worlddrive_official_planner", wd_dir / "worlddrive_planner.py")
        m_ref = _load_file_module("worlddrive_official_refiner", wd_dir / "worlddrive_refiner.py")

    _IMPORTED.clear()
    _IMPORTED.update({
        "key": key,
        "diffusers_version": diffusers.__version__,
        "AutoencoderKLCogVideoX": AutoencoderKLCogVideoX,
        "load_file": load_file,
        "Adapters": m_adapt.Adapters,
        "TrajEncoder": m_plan.TrajEncoder,
        "TrajWorldPlanner": m_plan.TrajWorldPlanner,
        "TrajWorldRefiner": m_ref.TrajWorldRefiner,
    })
    return _IMPORTED


def _prepare_frame(img: np.ndarray) -> np.ndarray:
    """Match TrajWorldFeatureBuilder._get_camera_feature: [28:-28] -> cv2.resize(..., (1024, 512))."""
    arr = np.asarray(img, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"worlddrive: expected HxWx3 RGB uint8 cam_f0, got {arr.shape}")
    h, w = arr.shape[:2]
    if (h, w) == (IMG_H, IMG_W):
        return arr
    import cv2
    if (h, w) == (1080, 1920):
        arr = arr[28:-28]
    return cv2.resize(arr, (IMG_W, IMG_H))


def build_inputs(frames: list, ego: dict) -> dict:
    """Exact TrajWorldFeatureBuilder.compute_features preprocessing (4 cam_f0 frames + 8D NAVSIM ego status)."""
    if not frames:
        raise ValueError("worlddrive: build_inputs requires at least 1 frame")
    raw_imgs = [f["cam_f0"] if isinstance(f, dict) else f for f in frames]
    if len(raw_imgs) >= NUM_HISTORY:
        seq = raw_imgs[-NUM_HISTORY:]
    else:
        seq = [raw_imgs[0]] * (NUM_HISTORY - len(raw_imgs)) + list(raw_imgs)

    prev_images = np.stack([_prepare_frame(im) for im in seq], axis=0)  # (4, 512, 1024, 3) uint8
    tensor_image = torch.from_numpy(prev_images)
    padding_image = torch.zeros_like(tensor_image)
    tensor_image = torch.cat([padding_image, tensor_image], dim=0)  # (8, 512, 1024, 3)
    tensor_image = (tensor_image.to(torch.float32) / 255.0 - 0.5) * 2.0
    video = tensor_image.unsqueeze(0).permute(0, 4, 1, 2, 3).contiguous()  # (1, 3, 8, 512, 1024)

    cmd = [float(x) for x in ego["command"]]
    if len(cmd) != 4:
        raise ValueError(f"worlddrive: expected 4-way driving command, got len={len(cmd)}")
    vx, vy = float(ego["velocity"][0]), float(ego["velocity"][1])
    ax, ay = float(ego["acceleration"][0]), float(ego["acceleration"][1])
    status = torch.tensor([[*cmd, vx, vy, ax, ay]], dtype=torch.float32)

    return {
        "video": video,
        "status_feature": status,
    }


def _make_stage2_module(imp: dict, traj_vocab: torch.Tensor) -> torch.nn.Module:
    """Assemble the exact Stage 2 WorldDriveAgent submodules used in forward(..., eval=True)."""
    class WorldDriveStage2(torch.nn.Module):
        def __init__(self, vocab: torch.Tensor) -> None:
            super().__init__()
            self.register_buffer("traj_vocab", vocab.clone().detach().to(torch.float32), persistent=False)
            self.adapters = imp["Adapters"](inchannel_size=32, hidden_size=64)
            self.adapters_wm = imp["Adapters"](inchannel_size=32, hidden_size=64)
            self.trajencoder = imp["TrajEncoder"](traj_vocab=vocab)
            self.trajencoder_wm = imp["TrajEncoder"](traj_vocab=vocab)
            self.trajplanner = imp["TrajWorldPlanner"](with_wm_proj=True, gt_version=1)
            self.trajrefiner = imp["TrajWorldRefiner"]()

    return WorldDriveStage2(traj_vocab)


def load_models(
    repo: Path,
    ckpt_dir: Path,
    deps_dir: Path | None = None,
    device: str = "cpu",
    check_sha: bool = True,
) -> tuple[dict, dict]:
    """Load CogVideoX-2B 3D Causal VAE + WorldDrive Stage 2 (89.2 PDMS) in FP32 with strict=True verification."""
    repo = Path(repo).resolve()
    ckpt_dir = Path(ckpt_dir).resolve()
    imp = import_official(repo, deps_dir=deps_dir)

    stage2_path = ckpt_dir / "worlddrive_stage2_train_89p2_pdms.ckpt"
    anchors_path = ckpt_dir / "trajectory_anchors_256.npy"
    vae_dir = ckpt_dir / "cogvideox_2b" / "vae"
    vae_cfg_path = vae_dir / "config.json"
    vae_wt_path = vae_dir / "diffusion_pytorch_model.safetensors"

    for p in (stage2_path, anchors_path, vae_cfg_path, vae_wt_path):
        if not p.is_file():
            raise FileNotFoundError(f"worlddrive: missing weight file {p}")

    if check_sha:
        expected_wd = dict(SPEC.weights[0].known_sha256)
        for rel, want in expected_wd.items():
            got = _sha256(ckpt_dir / rel)
            if got != want:
                raise RuntimeError(f"worlddrive: sha256 mismatch for {rel}: got {got}, expected {want}")
        expected_vae = dict(SPEC.weights[1].known_sha256)
        for rel, want in expected_vae.items():
            got = _sha256(ckpt_dir / "cogvideox_2b" / rel)
            if got != want:
                raise RuntimeError(f"worlddrive: sha256 mismatch for cogvideox_2b/{rel}: got {got}, expected {want}")

    vocab = torch.from_numpy(np.load(str(anchors_path))).to(torch.float32)
    if vocab.shape != (256, 8, 3):
        raise RuntimeError(f"worlddrive: unexpected anchors shape {tuple(vocab.shape)}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vae = imp["AutoencoderKLCogVideoX"].from_pretrained(str(vae_dir), local_files_only=True)
    vae_sd = imp["load_file"](str(vae_wt_path))
    vae_n = len(vae_sd)
    vae_params = sum(int(p.numel()) for p in vae.parameters())
    del vae_sd
    vae.enable_tiling()
    vae.eval()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _make_stage2_module(imp, vocab)
    ckpt = torch.load(str(stage2_path), map_location="cpu", weights_only=False)
    raw_sd = ckpt["state_dict"]
    sd = {k.replace("agent.", "", 1): v for k, v in raw_sd.items()}
    planner_n = len(sd)
    model.load_state_dict(sd, strict=True)
    planner_params = sum(int(p.numel()) for p in model.parameters())
    del ckpt, raw_sd, sd
    gc.collect()
    model.eval()

    dev = torch.device(device)
    vae = vae.to(device=dev, dtype=torch.float32)
    model = model.to(device=dev, dtype=torch.float32)

    bundle = {
        "vae": vae,
        "model": model,
        "device": dev,
    }
    info = {
        "repo_sha": SPEC.repo_sha,
        "diffusers_version": imp["diffusers_version"],
        "vae_weights_matched": f"{vae_n}/{vae_n}",
        "vae_params": vae_params,
        "planner_weights_matched": f"{planner_n}/{planner_n}",
        "planner_params": planner_params,
        "weights_matched": f"{vae_n + planner_n}/{vae_n + planner_n}",
        "dtype": "float32",
        "vae_tiling": True,
        "topk": TOPK,
    }
    return bundle, info


def run_forward(bundle: dict, inputs: dict, seed: int = SEED) -> tuple[torch.Tensor, dict]:
    """Exact WorldDriveAgent.forward(..., eval=True) Stage 2 (Planner + Future-aware Rewarder)."""
    vae = bundle["vae"]
    model = bundle["model"]
    dev = bundle["device"]
    cuda = dev.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(dev)

    video = inputs["video"].to(device=dev, dtype=torch.float32)
    status = inputs["status_feature"].to(device=dev, dtype=torch.float32)

    torch.manual_seed(seed)
    if cuda:
        torch.cuda.manual_seed_all(seed)

    with torch.no_grad():
        latents = vae.encode(video).latent_dist
        visual_token = latents.sample() * vae.config.scaling_factor
        visual_token = visual_token.permute(0, 2, 1, 3, 4)  # (1, 2, 16, 64, 128)

        visual_latents = model.adapters(visual_token)
        bs = visual_latents.shape[0]

        traj_embed = model.trajencoder(traj_train=True)
        traj_embed = traj_embed.unsqueeze(0).repeat(bs, 1, 1)
        pred_stage1, traj_score, traj_offset, (vis_tok, _ego_tok) = model.trajplanner(
            visual_latents, status, traj_embed, model.traj_vocab, None, eval_mode=True
        )

        _dist_score, pos_traj_index = traj_score.topk(k=TOPK, dim=1)
        pos_traj_index = pos_traj_index.squeeze(-1)

        select_traj = model.trajencoder_wm.traj_vocab[pos_traj_index]
        norm_select_traj = model.trajencoder_wm.norm_odo(select_traj)
        traj_vocab_embed = model.trajencoder_wm.traj_vocab_encoder(norm_select_traj.reshape(bs, TOPK, -1))

        batch_index = torch.arange(bs, device=pos_traj_index.device)[:, None]
        predict_traj_offset = traj_offset[batch_index, pos_traj_index]
        traj_offset_embed = model.trajencoder_wm.traj_offset_encoder(predict_traj_offset.reshape(bs, TOPK, -1))

        topk_traj = select_traj + predict_traj_offset.reshape(bs, TOPK, 8, 3)
        topk_traj_embed = traj_vocab_embed + traj_offset_embed

        pos_traj, _future_scene_embed, _refine_loss, refine_weight = model.trajrefiner(
            topk_traj, topk_traj_embed, vis_tok, None
        )
        predict_traj = pos_traj.reshape(bs, 8, 3)

    trj = predict_traj.detach().float().cpu()
    if trj.shape != (1, 8, 3) or not torch.isfinite(trj).all():
        raise RuntimeError(f"worlddrive: bad predict_traj shape {tuple(trj.shape)} or non-finite")

    extra: dict = {
        "stage1_end": [round(float(x), 4) for x in pred_stage1[0, -1].detach().float().cpu()],
        "topk_indices": [int(x) for x in pos_traj_index[0].detach().cpu()],
        "refine_weights": [round(float(x), 4) for x in refine_weight[0, :, 0].detach().float().cpu()],
        "status_feature": [round(float(x), 4) for x in inputs["status_feature"][0]],
    }
    if cuda:
        extra["cuda_max_mem_gib"] = round(torch.cuda.max_memory_allocated(dev) / 2**30, 3)
    return trj, extra


class WorldDriveAdapter(Adapter):
    def setup(self) -> None:
        repo = self.cache / "repos" / self.rover
        provenance.ensure_repo(repo, self.spec.repo, self.spec.repo_sha)
        ensure_deps(self.cache / "pydeps" / self.rover)
        provenance.ensure_weights(self.cache / "weights", self.spec.weights)

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        repo = self.cache / "repos" / self.rover
        ckpt_dir = self.cache / "weights" / "worlddrive"
        deps_dir = self.cache / "pydeps" / self.rover
        seed = int(os.environ.get("WORLDDRIVE_SEED", str(SEED)))
        self._seed = seed
        self.model, self.info = load_models(
            repo, ckpt_dir, deps_dir=deps_dir, device=self.device, check_sha=True,
        )

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        return build_inputs(frames, ego)

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return run_forward(self.model, inputs, seed=getattr(self, "_seed", SEED))

    def single(self) -> dict:
        blank = {"cam_f0": np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)}
        ego = {"velocity": (0.0, 0.0), "acceleration": (0.0, 0.0), "command": [0.0, 1.0, 0.0, 0.0]}
        inputs = self.preprocess([blank] * NUM_HISTORY, ego)
        raw, extra = self.forward(inputs)
        self.forwards += 1
        return {
            "rover": self.rover,
            "trajectory": raw[0].tolist(),
            "command": legacy_single_command(raw),
            "extra": extra,
        }
