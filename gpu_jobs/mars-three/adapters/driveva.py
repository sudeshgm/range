"""DriveVA (xiaomi-mlab/DriveVA @a6e6b225, HF mengmengliu1998/DriveVA), Wan2.2-TI2V-5B video-action planner.

Released NAVSIM v1 evaluation (examples/wanvideo/driveva_infer/scripts/eval_navsim_v1.sh ->
configs/navsim_v1.yaml, eval_navsim_pdm.py run_eval):
  images   cam_f0 of the 5 history NAVSIM frames (navtest scene filter num_history_frames 5), resized to 480x832,
           passed as longcat_video. num_frames = 5 + model_future_frames 8 = 13.
  prompt   _build_prompt_fixed(driving_command, speed): fixed caption with the turn command text and a speed phrase,
           plus "[Technical: speed X m/s]". Negative prompt is the fixed quality caption.
  state    ego_vel (velocity mode, trajectory_condition_mode "velocity"); history positions are not used in that mode.
  sample   3 inference steps, cfg 1.0, seed 0, trajectory_len 8, trajectory_norm_mode "driveva_odo".
           Output traj_pred (1, 8, 3) = 8 poses (x, y, heading) at 0.5 s (target_fps 2).
  weights  DriveVA.safetensors holds dit.* + trajectory_encoder.* + trajectory_head.* (the Wan2.2 DiT is fully
           replaced), so only the umT5-XXL encoder and the Wan2.2 VAE come from Wan-AI/Wan2.2-TI2V-5B.
The VAE decode of the generated video is skipped, as the eval does with INFER_TRAJECTORY_ONLY=1; the trajectory
is produced before decode.

Inputs: front camera history + ego velocity + turn command. No LiDAR, goal, route or map.
Precision: FP16 only (the release loads torch.bfloat16). BF16 tensors are converted tensor by tensor to FP16 copies
under cache/weights/driveva_fp16. The real model does not fit this 15 GiB RAM box, so on CPU the check uses a tiny
random-init FP32 model of the same architecture (2 DiT layers, 1 umT5 layer, narrow VAE).
"""

from __future__ import annotations

import importlib.util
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

REPO = "https://github.com/xiaomi-mlab/DriveVA.git"
REPO_SHA = "a6e6b225cca5288d8eaa9d2b23c3e0a588fb2e17"
CKPT = "DriveVA.safetensors"
WAN_T5 = "models_t5_umt5-xxl-enc-bf16.pth"
WAN_VAE = "Wan2.2_VAE.pth"
TOK_FILES = ("google/umt5-xxl/spiece.model", "google/umt5-xxl/tokenizer.json",
             "google/umt5-xxl/tokenizer_config.json", "google/umt5-xxl/special_tokens_map.json")
DEPS = ("transformers==5.27.1", "tokenizers==0.23.3", "huggingface_hub==2.9.0", "safetensors", "sentencepiece",
        "ftfy", "wcwidth", "einops", "pillow", "regex", "filelock", "fsspec", "packaging", "tqdm", "requests",
        "numpy", "httpx2", "httpcore2", "h11", "idna", "certifi", "truststore", "typing_extensions", "anyio",
        "hf-xet", "urllib3", "charset_normalizer", "protobuf", "pyyaml")
H, W = 480, 832
N_HIST = 5
NEG = ("worst quality, low quality, blurry, jittery, distorted, motion blur, ghosting, "
       "flickering, stuttering, camera shake, unstable footage, warping, trailing artifacts, "
       "temporal inconsistency, jerky motion, choppy framerate")
CMD = {0: "turn left", 1: "go straight", 2: "turn right"}


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_weights(folder: Path) -> tuple[Path, Path]:
    folder = Path(folder)
    ck = wan = None
    for d in (folder, folder / "driveva"):
        if (d / CKPT).is_file():
            ck = d / CKPT
    for d in (folder / "wan22", folder / "driveva" / "wan22", folder.parent / "wan22"):
        if all((d / f).is_file() for f in TOK_FILES) and (
                not torch.cuda.is_available() or ((d / WAN_T5).is_file() and (d / WAN_VAE).is_file())):
            wan = d
    if wan is None or (ck is None and torch.cuda.is_available()):
        raise FileNotFoundError(f"DriveVA weights missing under {folder}. "
                                "Run ROVER=driveva bash gpu_jobs/mars-three/download_weights.sh first.")
    return ck, wan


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


def _repo_path(repo: Path) -> None:
    if "modelscope" not in sys.modules:
        try:
            import modelscope  # noqa: F401
        except ImportError:
            ms = types.ModuleType("modelscope")
            ms.snapshot_download = lambda *a, **k: None
            sys.modules["modelscope"] = ms
    r = str(repo)
    if r not in sys.path:
        sys.path.insert(1, r)


def _random_init(model: torch.nn.Module) -> None:
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, prm in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                prm.fill_(1.0)
            elif name.endswith("bias"):
                prm.zero_()
            else:
                prm.normal_(0.0, 0.02, generator=gen)


def build_prompt(cmd_onehot, speed_mps: float) -> str:
    vals = [float(v) for v in np.asarray(cmd_onehot, dtype=np.float32).reshape(-1)]
    cmd = CMD.get(int(np.argmax(vals[:3])), "go straight") if vals else "go straight"
    if "left" in cmd:
        trend, turning = "turning left", "with controlled steering"
    elif "right" in cmd:
        trend, turning = "turning right", "with controlled steering"
    else:
        trend, turning = "driving straight ahead", "with stable lane keeping"
    desc = "at low speed" if speed_mps < 5.0 else ("at moderate speed" if speed_mps < 15.0 else "at highway speed")
    return ("A high-quality, photorealistic dashboard camera view of autonomous driving. "
            f"Based on the past 2 seconds video showing {trend} {turning}, "
            "predict and generate the next 4 seconds of realistic driving continuation, "
            f"following command: {cmd}. "
            f"Keep temporal consistency, realistic physics, and smooth motion, moving {desc}. "
            f"[Technical: speed {speed_mps:.2f}m/s]")


def _fp16_state(sd: dict) -> dict:
    return {k: (v.to(torch.float16) if torch.is_tensor(v) and v.dtype == torch.bfloat16 else v) for k, v in sd.items()}


def _skip_decode(pipe) -> None:
    pipe.vae.decode = lambda *a, **k: torch.empty((1, 3, 0, 1, 1))


def load_model(repo: Path, weights, device: str, cache: Path):
    _repo_path(repo)
    from diffsynth.pipelines.wan_video_new import WanVideoPipeline
    from diffsynth.models.wan_video_dit import WanModel
    from diffsynth.models.wan_video_vae import WanVideoVAE38
    from diffsynth.models.wan_video_text_encoder import WanTextEncoder
    from diffsynth.prompters import WanPrompter
    from examples.wanvideo.driveva_infer.trajectory_modules import TrajectoryEncoder, TrajectoryHead
    ck, wan = weights
    tiny = device == "cpu"
    dtype = torch.float32 if tiny else torch.float16
    pipe = WanVideoPipeline(device=device, torch_dtype=dtype)
    if tiny:
        dim = 384
        with torch.device("meta"):
            dit = WanModel(dim=dim, in_dim=48, ffn_dim=768, out_dim=48, text_dim=4096, freq_dim=256, eps=1e-6,
                           patch_size=(1, 2, 2), num_heads=3, num_layers=2, has_image_input=False,
                           seperated_timestep=True, require_vae_embedding=False, require_clip_embedding=False,
                           fuse_vae_embedding_in_latents=True)
            vae = WanVideoVAE38(dim=32)
            te = WanTextEncoder(num_layers=1)
        pipe.dit = dit.to_empty(device="cpu")
        _random_init(pipe.dit)
        # rotary tables are plain attributes, not parameters; recompute them on CPU
        pipe.dit.freqs = WanModel(dim=dim, in_dim=48, ffn_dim=768, out_dim=48, text_dim=4096, freq_dim=256,
                                  eps=1e-6, patch_size=(1, 2, 2), num_heads=3, num_layers=1,
                                  has_image_input=False).freqs
        pipe.vae = vae.to_empty(device="cpu")
        _random_init(pipe.vae)
        ref = WanVideoVAE38(dim=32)
        pipe.vae.mean, pipe.vae.std = ref.mean.clone(), ref.std.clone()
        pipe.vae.scale = [pipe.vae.mean, 1.0 / pipe.vae.std]
        del ref
        pipe.text_encoder = te.to_empty(device="cpu")
        _random_init(pipe.text_encoder)
    else:
        from safetensors.torch import load_file
        dim = 3072
        dit = WanModel(dim=3072, in_dim=48, ffn_dim=14336, out_dim=48, text_dim=4096, freq_dim=256, eps=1e-6,
                       patch_size=(1, 2, 2), num_heads=24, num_layers=30, has_image_input=False,
                       seperated_timestep=True, require_vae_embedding=False, require_clip_embedding=False,
                       fuse_vae_embedding_in_latents=True)
        sd = load_file(str(ck))
        dit_sd = {k[len("dit."):]: v for k, v in sd.items() if k.startswith("dit.")}
        missing, unexpected = dit.load_state_dict(_fp16_state(dit_sd), strict=False)
        if missing:
            raise RuntimeError(f"DriveVA DiT missing keys: {list(missing)[:5]}")
        pipe.dit = dit
        pipe.trajectory_encoder = TrajectoryEncoder(point_dim=3, output_dim=dim)
        pipe.trajectory_head = TrajectoryHead(dim, out_dim=3)
        for name, mod in (("trajectory_encoder.", pipe.trajectory_encoder), ("trajectory_head.", pipe.trajectory_head)):
            sub = {k[len(name):]: v for k, v in sd.items() if k.startswith(name)}
            miss, _ = mod.load_state_dict(_fp16_state(sub), strict=False)
            if miss:
                raise RuntimeError(f"DriveVA {name} missing keys: {list(miss)[:5]}")
        del sd
        te_sd = torch.load(str(Path(wan) / WAN_T5), map_location="cpu", weights_only=True)
        te_sd = te_sd.get("state_dict", te_sd) if isinstance(te_sd, dict) else te_sd
        pipe.text_encoder = WanTextEncoder()
        pipe.text_encoder.load_state_dict(_fp16_state(te_sd))
        del te_sd
        vae_sd = torch.load(str(Path(wan) / WAN_VAE), map_location="cpu", weights_only=True)
        vae_sd = vae_sd.get("state_dict", vae_sd) if isinstance(vae_sd, dict) else vae_sd
        pipe.vae = WanVideoVAE38()
        pipe.vae.model.load_state_dict(_fp16_state(vae_sd), strict=False)
        del vae_sd
    if tiny:
        pipe.trajectory_encoder = TrajectoryEncoder(point_dim=3, output_dim=dim)
        pipe.trajectory_head = TrajectoryHead(dim, out_dim=3)
    for m in (pipe.dit, pipe.vae, pipe.text_encoder, pipe.trajectory_encoder, pipe.trajectory_head):
        m.to(device=device, dtype=dtype).eval()
    pipe.prompter = WanPrompter(tokenizer_path=str(Path(wan) / "google" / "umt5-xxl"))
    pipe.prompter.fetch_models(pipe.text_encoder)
    pipe.target_fps = 2
    pipe.num_history_frames = N_HIST
    pipe.trajectory_norm_mode = "driveva_odo"
    pipe.trajectory_use_relative = False
    pipe.trajectory_condition_mode = "velocity"
    _skip_decode(pipe)
    bad = [n for m in (pipe.dit, pipe.vae, pipe.text_encoder, pipe.trajectory_encoder, pipe.trajectory_head)
           for n, p in m.named_parameters() if p.dtype == torch.bfloat16]
    if bad:
        raise RuntimeError(f"BF16 parameters present: {bad[:5]}")
    return (pipe, tiny), {"params": int(sum(p.numel() for p in pipe.dit.parameters())),
                          "weights": "tiny random-init FP32 (CPU)" if tiny else "real mengmengliu1998/DriveVA FP16"}


class DriveVAAdapter(Adapter):
    rover_key = "driveva"

    def setup(self) -> None:
        self.deps_dir = self.cache / "pydeps" / "driveva"
        self.deps = ensure_deps(self.deps_dir)
        _use_paths(self.deps_dir)
        self.repo = ensure_repo(self.cache / "repos" / "driveva")
        self.weights = ensure_weights(self.cache / "weights" / "driveva")

    def load(self) -> None:
        _use_paths(self.deps_dir)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        (self.pipe, self.tiny), info = load_model(self.repo, self.weights, self.device, self.cache)
        self.info = {**info, "device": f"{self.device} {'fp32' if self.tiny else 'fp16'}"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        from PIL import Image
        fs = list(frames)[-N_HIST:]
        fs = [fs[0]] * (N_HIST - len(fs)) + fs
        pils = [Image.fromarray(np.asarray(f["cam_f0"])[..., :3].astype(np.uint8)).resize((W, H), Image.BILINEAR)
                for f in fs]
        vel = [float(v) for v in ego.get("velocity", (0.0, 0.0))][:2]
        speed = float(np.hypot(vel[0], vel[1]))
        cmd = [float(x) for x in (ego.get("command") or [0.0, 1.0, 0.0, 0.0])]
        return {"video": pils, "prompt": build_prompt(cmd, speed),
                "vel": torch.tensor([vel], dtype=torch.float32)}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        with torch.no_grad():
            out = self.pipe(prompt=inputs["prompt"], negative_prompt=NEG, input_video=None,
                            longcat_video=inputs["video"], height=H, width=W, num_frames=N_HIST + 8,
                            cfg_scale=1.0, num_inference_steps=3, trajectory_len=8, ego_vel=inputs["vel"],
                            history_positions=None, seed=0, rand_device=str(self.device), tiled=True)
        if not (isinstance(out, (list, tuple)) and len(out) >= 2):
            raise ValueError("DriveVA pipeline did not return a trajectory")
        traj = out[1][:1, :8, :3].detach().float().cpu()
        return traj, {"finite": bool(torch.isfinite(traj).all()), "prompt": inputs["prompt"]}

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=raw, dt=0.5, heading_source="model")

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, 960)[None, :, None].repeat(540, 0).repeat(3, 2).astype(np.uint8)
        ego = {"velocity": (6.0, 0.0), "acceleration": (0.0, 0.0), "command": [0.0, 1.0, 0.0, 0.0],
               "history": [[0.0, 0.0, 0.0]] * 4}
        traj, extra = self.forward(self.preprocess([{"cam_f0": g}] * N_HIST, ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 960x540 front camera x5 frames, straight command, 6 m/s",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(v), 4) for v in traj[0, 0]],
                "last_pose": [round(float(v), 4) for v in traj[0, -1]],
                "plan_abs_sum": round(float(traj.abs().sum()), 4),
                "finite": extra["finite"], "prompt": extra["prompt"],
                "command": legacy_single_command(traj)}
