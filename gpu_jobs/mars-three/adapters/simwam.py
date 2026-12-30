"""SimWAM, Waymo Open Dataset E2E checkpoints (H-EmbodVis/SimWAM @1433ee7e, MIT code; weights "other"/upstream terms; base Wan2.2-TI2V-5B),
ROVERs simwam_waymo_rl (weights/SimWAM-Waymo-RL.pt, FlowGRPO on the official RFS) and simwam_waymo_il (weights/SimWAM-Waymo-IL.pt, the
supervised control). A100 job; both checkpoints are 12.04 GB.

What the official Waymo action-only evaluation does (experiments/waymo/eval_waymo_action_only.py, simwam/datasets/waymo/evaluation.py),
rebuilt here from the rover's own camera and ego state:
  image   ONE front camera frame, PIL-resized (bilinear, a plain squash of the 1920 x 1280 Waymo image) to 480 wide x 512 high, RGB
          mean/std 0.5 -> [3, 512, 480]. The rover renders a 3:2 pinhole of about 50 deg horizontal field of view (RoverSpec cam_front).
  state   [vx, vy, ax, ay, command(4)]: ego velocity and acceleration, and the turn-level command in the NAVSIM order (left, straight, right,
          unknown), which is also SimWAM's Waymo order (GO_LEFT = 1000, GO_STRAIGHT = 0100, GO_RIGHT = 0010, UNKNOWN = 0001).
  text    no prompt: the fixed-prompt T5 context (context [256, 4096] bf16, mask all ones) that every SimWAM Waymo/PhysicalAI sample uses.
          The file is content-addressed (sha256(FIXED_PROMPT).t5_len256.wan22ti2v5b.pt) and is not published; if cache/weights/<rover>/
          text_embeds_cache is without it, setup() makes it ONCE with SimWAM's own text encoder (umt5-xxl, 11 GB, downloaded to
          cache/weights/simwam_base by SimWAM's own loader from ModelScope, deletable afterwards) and checks the file name hash.
  infer   model.infer_action(prompt=None, input_image, action_horizon=20, proprio, context, context_mask, num_inference_steps=10, seed=42 + call index)
          under bf16 autocast; the result is normalised XY (20 x 2), de-normalised with data/waymo_dataset_stats.json (q1 / q99).
Output: 20 XY points, 0.25 s apart (5 s), ego frame x forward / y left. SimWAM Waymo has no heading: plan.derive_heading adds the path
tangent (heading_source "derived_tangent"). It sees ONE frame and no motion history, no route, no goal, no LiDAR.

Environment: SimWAM pins transformers 4.49.0 and a 300-package freeze (python 3.10); adapters/pins.py installs the few packages the inference path
imports (hydra, omegaconf, einops, imageio, safetensors, pyyaml, tqdm, transformers 4.49.0). torch is never changed. Prefer a dedicated env.
FIRST RUN ON THE A100 is the first time this path executes with weights (CPU checks cover the preprocessing, the normalisation, the plan
and the prompt hash only).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import plan as plan_mod
import registry
from adapters import pins
from adapters.base import Adapter, run

def dtype_name() -> str:
    """SIMWAM_DTYPE=float16 runs the same checkpoint without BF16; the default keeps the official BF16."""
    name = os.environ.get("SIMWAM_DTYPE", "bfloat16")
    if name not in ("bfloat16", "float16"):
        raise ValueError("SIMWAM_DTYPE must be bfloat16 or float16")
    return name


H, W = 512, 480                      # height, width of the model image (video_size [512, 480])
N_ACT, DT = 20, 0.25
STEPS = 10                           # eval_num_inference_steps of the Waymo task
SEED = 42
FIXED_PROMPT = (
    "A high-quality, photorealistic dashboard camera view of autonomous driving. "
    "Based on the past 2 seconds videos, "
    "predict and generate the next 4 seconds of realistic driving continuation, "
    "Maintain temporal consistency, stable camera perspective, natural motion flow without jitter or artifacts, "
    "clear details, and realistic physics. "
)  # byte-identical to simwam.datasets.waymo.waymo_dataset.FIXED_PROMPT (trailing space included)
PROMPT_SHA256 = "2b876e249d9af4dff512d9878eefbd1ec46967807fae945c746c66a89b0ddbda"
CONTEXT_FILE = f"{PROMPT_SHA256}.t5_len256.wan22ti2v5b.pt"
VAE_FILE = ("DiffSynth-Studio/Wan-Series-Converted-Safetensors", "Wan2.2_VAE.safetensors")
PINS = (("transformers", "transformers==4.49.0", "4.49.0"), ("hydra-core", "hydra-core==1.3.2", "1.3.2"),
        ("omegaconf", "omegaconf==2.3.0", "2.3.0"), ("einops", "einops", None), ("imageio", "imageio", None), ("safetensors", "safetensors", None),
        ("PyYAML", "pyyaml", None), ("tqdm", "tqdm", None), ("accelerate", "accelerate", None), ("pillow", "pillow", None),
        ("modelscope", "modelscope", None))  # SimWAM's own loader fetches the Wan2.2 pieces from ModelScope (only when the T5 context is missing)


def fixed_prompt_hash() -> str:
    return hashlib.sha256(FIXED_PROMPT.encode("utf-8")).hexdigest()


def state_vector(ego: dict) -> torch.Tensor:
    """[vx, vy, ax, ay, command(4)] (8,), float32. command is the 4-way NAVSIM one-hot of the turn-level command."""
    cmd = [float(v) for v in ego["command"]]
    if len(cmd) != 4:
        raise ValueError(f"command must be the 4-way one-hot, got {cmd}")
    return torch.tensor([*map(float, ego["velocity"][:2]), *map(float, ego["acceleration"][:2]), *cmd], dtype=torch.float32)


def image_tensor(rgb: np.ndarray) -> torch.Tensor:
    """HxWx3 uint8 -> (3, 512, 480): PIL bilinear resize to (width 480, height 512), to_tensor, normalise mean = std = 0.5 (the dataset's recipe)."""
    from PIL import Image

    img = Image.fromarray(np.ascontiguousarray(rgb)).convert("RGB").resize((W, H), Image.Resampling.BILINEAR)
    t = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return ((t - 0.5) / 0.5).contiguous()


def denormalize(action: torch.Tensor, stats: dict) -> torch.Tensor:
    """(.., 20, 2) normalised -> metres: (a + 1) * (q99 - q1) / 2 + q1 per axis (waymo_dataset.denorm_traj)."""
    s = stats["future_traj_4hz"]
    low = torch.tensor([float(s["x"]["q1"]), float(s["y"]["q1"])], dtype=torch.float32)
    span = torch.tensor([float(s["x"]["q99"]), float(s["y"]["q99"])], dtype=torch.float32) - low
    return (action.float() + 1) * span / 2 + low


def xy_to_plan_raw(xy: torch.Tensor) -> torch.Tensor:
    """(20, 2) -> (1, 20, 3) with the path-tangent heading (plan.derive_heading)."""
    return torch.tensor([plan_mod.derive_heading(xy.tolist())], dtype=torch.float32)


def ensure_repo(dest: Path, spec: registry.RoverSpec) -> Path:
    if not (dest / "src" / "simwam" / "models" / "wan22" / "simwam.py").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", spec.repo, str(dest)])
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != spec.repo_sha:
        run(["git", "fetch", "--depth", "1", "origin", spec.repo_sha], cwd=dest)
        run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", spec.repo_sha], cwd=dest)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != spec.repo_sha:
        raise SystemExit(f"SimWAM HEAD {sha} is not {spec.repo_sha}")
    return dest


class SimWamWaymoAdapter(Adapter):
    def weight_dir(self) -> Path:
        return self.cache / "weights" / self.spec.weights[0].subdir

    def base_dir(self) -> Path:
        return self.cache / "weights" / "simwam_base"

    def setup(self) -> None:
        import provenance as H_

        d = self.weight_dir()
        sha = dict(self.spec.weights[0].known_sha256)
        for f in self.spec.weights[0].files:
            if not (d / f).is_file():
                raise FileNotFoundError(f"{d / f} missing. Run ROVER={self.rover} bash gpu_jobs/mars-three/download_weights.sh first.")
            if f in sha and H_.sha256_file(d / f) != sha[f]:
                raise RuntimeError(f"{d / f} sha256 does not match registry.py")
        vae = self.base_dir() / VAE_FILE[0] / VAE_FILE[1]
        if not vae.is_file():
            raise FileNotFoundError(f"{vae} missing (Wan2.2 VAE converted to safetensors, 1.41 GB, the registry's second weight source). Run the download script.")
        if fixed_prompt_hash() != PROMPT_SHA256:
            raise RuntimeError("FIXED_PROMPT does not hash to the cache name SimWAM uses")
        self.versions = pins.ensure(self.cache, PINS, "simwam", imported=("transformers",))
        self.repo = ensure_repo(self.cache / "SimWAM", self.spec)
        os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(self.base_dir())
        sys.path.insert(0, str(self.repo / "src"))

    def context_path(self) -> Path:
        base = self.cache / "weights" / "simwam_base" / "text_embeds_cache"
        if dtype_name() == "float16":
            base = base / "float16"
        return base / CONTEXT_FILE

    def ensure_context(self, device: str) -> None:
        """The fixed-prompt T5 context, made once with SimWAM's own text encoder and tokenizer (scripts/precompute_navsim_text_embeds.py)."""
        path = self.context_path()
        if path.is_file():
            return
        from simwam.models.wan22.helpers.loader import load_wan22_ti2v_5b_components

        comps = load_wan22_ti2v_5b_components(device=device, torch_dtype=getattr(torch, dtype_name()), tokenizer_max_len=256, dit_config=self.dit_config,
                                              skip_dit_load_from_pretrain=True, load_text_encoder=True)
        with torch.no_grad():
            ids, mask = comps.tokenizer([FIXED_PROMPT], return_mask=True, add_special_tokens=True)
            ids, mask = ids.to(device), mask.to(device=device, dtype=torch.bool)
            ctx = comps.text_encoder(ids, mask)
        payload = {"context": ctx[0].detach().to("cpu", getattr(torch, dtype_name())).contiguous(), "mask": mask[0].detach().to("cpu", torch.bool).contiguous()}
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, str(path) + ".tmp")
        os.replace(str(path) + ".tmp", path)
        del comps

    def load(self) -> None:
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra
        from hydra.utils import instantiate

        from simwam.datasets.waymo.checkpoint import load_waymo_checkpoint
        from simwam.utils.config_resolvers import register_default_resolvers

        register_default_resolvers()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=str(self.repo / "configs"), version_base="1.3"):
            cfg = compose(config_name="sim_waymo", overrides=["model.skip_dit_load_from_pretrain=true"])
        if int(cfg.model.action_dit_config.action_dim) != 2 or str(cfg.model.mot_attention_mask_mode) != "isolated":
            raise ValueError("Waymo action-only inference requires 2D actions and isolated MoT attention")
        from omegaconf import OmegaConf

        self.dit_config = OmegaConf.to_container(cfg.model.video_dit_config, resolve=True)
        self.ensure_context(self.device)
        payload = torch.load(self.context_path(), map_location="cpu", weights_only=True)
        ctx, mask = payload["context"], payload["mask"].bool()
        if ctx.shape != (256, 4096) or not torch.isfinite(ctx.float()).all():
            raise ValueError("fixed-prompt context cache has the wrong shape or non-finite values")
        ctx = ctx.to(getattr(torch, dtype_name())).clone()
        ctx[~mask] = 0
        self.context, self.context_mask = ctx.contiguous(), torch.ones_like(mask)
        self.stats = json.loads((self.weight_dir() / "data" / "waymo_dataset_stats.json").read_text())
        self.model = instantiate(cfg.model, model_dtype=getattr(torch, dtype_name()), device=self.device)
        ck = load_waymo_checkpoint(self.model, self.weight_dir() / self.spec.weights[0].files[0])  # strict
        self.model.eval()
        self.info = {"checkpoint": f"H-EmbodVis/SimWAM {ck['path'].split('/')[-1]} (sha256 checked)", "step": ck.get("step"), "repo_sha": self.spec.repo_sha,
                     "device": f"{self.device} {dtype_name()}", "deps": self.versions, "parameters": sum(p.numel() for p in self.model.parameters()),
                     "weights_matched": "load_waymo_checkpoint: mot and proprio_encoder, strict=True", "steps": STEPS, "context_sha": PROMPT_SHA256,
                     "input": "one front frame 480x512, [vx, vy, ax, ay, command(4)], fixed-prompt T5 context"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        return {"image": image_tensor(frames[-1]["cam_front"]), "state": state_vector(ego)}

    @torch.no_grad()
    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        seed = SEED + self.forwards
        with torch.autocast(self.device, dtype=getattr(torch, dtype_name()), enabled=self.device == "cuda"):
            out = self.model.infer_action(prompt=None, input_image=inputs["image"].to(self.device), action_horizon=N_ACT,
                                          proprio=inputs["state"].to(self.device), context=self.context.to(self.device),
                                          context_mask=self.context_mask.to(self.device), num_inference_steps=STEPS, seed=seed, tiled=False)["action"]
        act = torch.as_tensor(out).detach().cpu().float()
        if act.ndim == 3 and act.shape[0] == 1:
            act = act[0]
        if tuple(act.shape) != (N_ACT, 2) or not torch.isfinite(act).all():
            raise RuntimeError(f"unexpected SimWAM action {tuple(act.shape)}")
        return denormalize(act, self.stats)[None], {"seed": seed, "steps": STEPS, "command_index": int(torch.argmax(inputs["state"][4:]))}

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        """raw (1, 20, 2) metres, ego x forward / y left -> (1, 20, 3) with the path-tangent heading (SimWAM Waymo has no heading)."""
        return plan_mod.Plan(trajectory=xy_to_plan_raw(raw[0]), dt=DT, frame="navsim_ego", heading_source="derived_tangent")

    def single(self) -> dict:
        self.open()
        frames = [{"cam_front": np.full((640, 960, 3), 128, dtype=np.uint8)}]
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [0.0, 0.0], "acceleration": [0.0, 0.0]}
        plan, extra, _rec = self.step(frames, ego)
        return {"state": "loaded", **self.info, "poses": int(plan.trajectory.shape[1]),
                "first_pose": [round(float(x), 4) for x in plan.trajectory[0, 0].tolist()], **extra}
