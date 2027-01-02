"""PACE DINOv2-S (YEENING111/PACE @0faabef) as a Range rover: ROVER=pace_dino. Plain zero-shot inference of the
released NAVSIM v1 DINOv2 checkpoint, no adaptation.

Model (src/vjepa_navsim/dino_model.py, dino_infer.py, dino_policy.py; NAVSIM v1 navtest 95.0 PDMS, 68.4 M params):
DINOv2 ViT-S/14 with 4 registers (LoRA-style Q/V adapters on the first 8 blocks) over 4 cameras (f0 l0 r0 b0) x 4
history frames, each image cv2.resize to 672x384 + JPEG q90 round trip, padded 4 px top/bottom -> temporal fusion ->
one-step latent proposal decoder draws 1536 candidates from noise keyed by the scene token (seed 42) -> displacement
VAE decoder -> 8 (x, y) waypoints -> ray-augmented factorized scorer (camera rays from the rig calibration) ->
linear ranking with weights (1, 5, 0.1, 5, 1) on NC, DAC, EP, TTC, comfort; the best candidate is the plan.
Ego state [20] = current driving command (4) + velocity (2) + acceleration (2) + the 4 history ego poses in the
current rear-axle frame (oldest first). NO goal, NO route polyline, NO map, NO LiDAR.

Weights: https://huggingface.co/YEENING/PACE weights/pace_dino.safetensors (270 480 948 B, sha256 3aa3c7f7...a0e4)
and weights/vae_decoder.safetensors (3 197 008 B, sha256 bf766205...e126), checked against src/vjepa_navsim/
manifest.json. 783 + 80 tensors.
Calibration: PACE reads each scene's own NAVSIM calibration (K, sensor2lidar R/t, distortion). Range renders the
NAVSIM rig as ideal pinholes, so the adapter uses one real OpenScene private_test_e2e frame's calibration for the
four cameras (frame 100; K and distortion equal the dataset medians). The recorded lens distortion is kept, as the
NAVSIM images PACE saw carry it, although Range's renders are undistorted pinholes (open point).
Scene token: the closed loop has no NAVSIM token; a fixed token "0000000000000000" keys the noise draw, so the
candidate set is the same deterministic draw at every call.
Precision: the official Planner requires CUDA BF16 autocast. On CUDA this adapter uses the same BF16 autocast; on
CPU it uses BF16 autocast as well so the dtypes match (CPU check only).
Output: xy only; heading from the path tangent (plan.derive_heading).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import plan as plan_mod
from adapters.base import legacy_single_command
import registry
from adapters.base import Adapter, run

SPEC = registry.get("pace_dino")
REPO = SPEC.repo
REPO_SHA = SPEC.repo_sha
CAMS = ("cam_f0", "cam_l0", "cam_r0", "cam_b0")
HISTORY = 4
IMG_H, IMG_W = 384, 672
POLICY_TENSORS = 783
VAE_TENSORS = 80
FIXED_TOKEN = "0000000000000000"
PIP_PACKAGES = ("timm", "opencv-python-headless", "safetensors", "einops", "scipy", "triton")
PIP_MODULES = ("timm", "cv2", "safetensors", "einops", "scipy", "triton")

# One real OpenScene v1.1 private_test_e2e frame (index 100): per camera K (9), sensor2lidar rotation (9),
# translation (3), distortion (5), in PACE's dino_prepare.calibration order, cameras f0 l0 r0 b0.
CALIBRATION = np.array([
    [1545.0, 0.0, 960.0, 0.0, 1545.0, 560.0, 0.0, 0.0, 1.0, -0.003956691641335189, -0.039694429471429434,
     0.9992040316472875, -0.9997149629613722, -0.02336898277951116, -0.004887072231260841, 0.023544371352789105,
     -0.9989385581269696, -0.03959065122997264, 1.6643303530442424, -0.0013237961817527174, 1.5719019964545937,
     -0.356123, 0.172545, -0.00213, 0.000464, -0.05231],
    [1545.0, 0.0, 960.0, 0.0, 1545.0, 560.0, 0.0, 0.0, 1.0, 0.818201279381714, -0.008586828042568963,
     0.5748677524459819, -0.5748187322255959, -0.03205399732460145, 0.8176527174406467, 0.0114057661157011,
     -0.9994492521582488, -0.031162491229555615, 1.671347816863085, 0.14817593532432552, 1.5659265123602493,
     -0.356123, 0.172545, -0.00213, 0.000464, -0.05231],
    [1545.0, 0.0, 960.0, 0.0, 1545.0, 560.0, 0.0, 0.0, 1.0, -0.823884768195253, 0.0012449948528927089,
     0.5667559781102183, -0.5665246702445769, 0.026842322888344178, -0.823607484003291, -0.016238434041721834,
     -0.999638904649961, -0.02140966067219436, 1.6501422728171913, -0.15405895761294897, 1.5644483273542655,
     -0.356123, 0.172545, -0.00213, 0.000464, -0.05231],
    [1545.0, 0.0, 960.0, 0.0, 1545.0, 560.0, 0.0, 0.0, 1.0, 0.002077944492965498, -0.00959744989667462,
     -0.9999517843887101, 0.9999756311354971, -0.006644544066396825, 0.0021417678012249993, -0.006664779204805463,
     -0.9999318671737745, 0.009583409023967425, -0.48012094226587476, 0.02077810247587163, 1.5352862668224845,
     -0.356123, 0.172545, -0.00213, 0.000464, -0.05231],
], dtype=np.float64)


def ensure_repo(dest: Path) -> Path:
    if not (dest / "src" / "vjepa_navsim" / "dino_model.py").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--quiet", REPO, str(dest)])
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        run(["git", "fetch", "--quiet", "--depth", "1", "origin", REPO_SHA], cwd=dest)
        run(["git", "checkout", "--quiet", REPO_SHA], cwd=dest)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        raise SystemExit(f"PACE HEAD {sha} is not {REPO_SHA}")
    return dest


def ensure_deps(cache: Path) -> dict:
    import importlib.util

    torch_before = torch.__version__
    pins = cache / "pip_constraints_pace_dino.txt"
    pins.parent.mkdir(parents=True, exist_ok=True)
    pins.write_text(f"torch=={torch_before}\nnumpy=={np.__version__}\n")
    need = [pkg for mod, pkg in zip(PIP_MODULES, PIP_PACKAGES) if importlib.util.find_spec(mod) is None]
    if need:
        run([sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), *need])
    if torch.__version__ != torch_before:
        raise RuntimeError(f"torch changed {torch_before} -> {torch.__version__}; refusing")
    return {"torch": torch.__version__}


def load_model(repo: Path, weights: Path, device: str):
    src = str(repo / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from safetensors.torch import load_file
    from vjepa_navsim.dino_model import build_model
    from vjepa_navsim.vae import TrajectoryVAE
    from vjepa_navsim.weights import verify_file

    policy = build_model()
    sd = load_file(str(verify_file(weights, "pace_dino.safetensors")))
    own = policy.state_dict()
    if set(own) != set(sd) or any(own[k].shape != sd[k].shape for k in own):
        raise RuntimeError(f"PACE pace_dino.safetensors does not match the model: {len(set(own) & set(sd))}/{len(own)}")
    policy.load_state_dict(sd, strict=True)
    vae = TrajectoryVAE()
    sd2 = load_file(str(verify_file(weights, "vae_decoder.safetensors")))
    own2 = vae.state_dict()
    if set(own2) != set(sd2) or any(own2[k].shape != sd2[k].shape for k in own2):
        raise RuntimeError(f"PACE vae_decoder.safetensors does not match the model: {len(set(own2) & set(sd2))}/{len(own2)}")
    vae.load_state_dict(sd2, strict=True)
    policy.to(device).eval()
    vae.to(device).eval()
    n = len(own) + len(own2)
    return policy, vae, {"weights_matched": f"{n}/{n}", "tensors": n,
                         "params_m": round((sum(p.numel() for p in policy.parameters())
                                            + sum(p.numel() for p in vae.parameters())) / 1e6, 1)}


def image_rgb(img: np.ndarray) -> np.ndarray:
    """infer.load_rgb: BGR read -> cv2.resize (672, 384) INTER_LINEAR -> JPEG q90 round trip -> RGB."""
    import cv2

    bgr = cv2.cvtColor(np.asarray(img, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    small = cv2.resize(bgr, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)
    ok, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("PACE JPEG round trip failed")
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)


def _pad_oldest(items: list, n: int) -> list:
    items = list(items)[-n:]
    return [items[0]] * (n - len(items)) + items


class PaceDinoAdapter(Adapter):
    def weights_dir(self) -> Path:
        w = self.spec.weights[0]
        path = self.cache / "weights" / w.subdir / "weights"
        for f in w.files:
            if not (self.cache / "weights" / w.subdir / f).exists():
                raise FileNotFoundError(f"PACE weight missing: expected {self.cache / 'weights' / w.subdir / f}. Run "
                                        f"bash gpu_jobs/mars-three/download_weights.sh with ROVER={self.rover} first. "
                                        "No command invented.")
        return path

    def setup(self) -> None:
        self.weights = self.weights_dir()
        self.versions = ensure_deps(self.cache)
        self.repo = ensure_repo(self.cache / "PACE")

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.policy, self.vae, cfg = load_model(self.repo, self.weights, self.device)
        self.model = self.policy
        self.info = {"checkpoint": "pace_dino.safetensors + vae_decoder.safetensors", "repo_sha": REPO_SHA,
                     "device": f"{self.device} bf16 autocast", "deps": self.versions, **cfg}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        hist = _pad_oldest(list(frames), HISTORY)
        # dino_prepare.frame_paths: camera-major, each camera's 4 frames oldest first
        rgb = np.stack([image_rgb(fr[c]) for c in CAMS for fr in hist])[None]
        cmd = np.asarray(ego["command"], dtype=np.float32).ravel()
        poses = _pad_oldest([list(map(float, h)) for h in (ego.get("history") or [[0.0, 0.0, 0.0]])], HISTORY)
        state = np.concatenate([cmd, np.asarray(ego["velocity"], dtype=np.float32).ravel()[:2],
                                np.asarray(ego["acceleration"], dtype=np.float32).ravel()[:2],
                                np.asarray(poses, dtype=np.float32).ravel()]).astype(np.float32)
        if state.shape != (20,):
            raise ValueError(f"PACE ego state has {state.shape}, expected (20,)")
        return {"rgb": torch.from_numpy(np.ascontiguousarray(rgb)), "ego": torch.from_numpy(state)[None]}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        from vjepa_navsim.dino_policy import ALPHA, CANDIDATES, WIDTH, make_noise, select
        from vjepa_navsim.dino_rays import ray_tables

        dev = self.device
        rgb = inputs["rgb"].to(dev)
        ego = inputs["ego"].to(dev)
        draws = make_noise([FIXED_TOKEN])
        rays = tuple(t.to(device=dev, dtype=torch.bfloat16) for t in ray_tables(CALIBRATION[None]))
        with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16):
            scene = self.policy["front"].encode(rgb)
            latent = self.policy["decoder"](draws.to(dev).reshape(-1, WIDTH), torch.full((1,), ALPHA, device=dev),
                                            input_state=ego, **scene, expand=CANDIDATES)
            xy = self.vae.decode(latent.float()).reshape(1, CANDIDATES, 8, 2)
            logits = self.policy["front"].scorer(xy.float(), ego, scene, rays)
        if not (torch.isfinite(xy).all() and torch.isfinite(logits).all()):
            raise RuntimeError("PACE produced non-finite trajectories or scores")
        idx = int(select(logits)[0])
        return xy[:, idx].detach().float().cpu(), {"candidate": idx, "candidates": CANDIDATES}

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        xy = [[float(x), float(y)] for x, y in raw[0].double().tolist()]
        return plan_mod.Plan(trajectory=torch.tensor([plan_mod.derive_heading(xy)], dtype=torch.float32),
                             dt=self.spec.plan.dt, frame="navsim_ego", heading_source="derived_tangent")

    def single(self) -> dict:
        self.open()
        gray = np.full((1080, 1920, 3), 128, dtype=np.uint8)
        frames = [{c: gray for c in CAMS}] * HISTORY
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [0.0, 0.0], "acceleration": [0.0, 0.0],
               "history": [[0.0, 0.0, 0.0]] * HISTORY}
        plan, extra, _rec = self.step(frames, ego)
        return {"state": "loaded", "command": legacy_single_command(plan.trajectory), **self.info,
                "input": "uniform grey 1920x1080 x4 cams x4 frames, straight command, zero speed",
                "poses": int(plan.trajectory.shape[1]),
                "first_pose": [round(float(x), 4) for x in plan.trajectory[0, 0].tolist()],
                "last_pose": [round(float(x), 4) for x in plan.trajectory[0, -1].tolist()], **extra}
