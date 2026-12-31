"""AutoE2E (Autoware Foundation), nuPlan Epoch 5 checkpoint, camera-only track with the route left empty.

Official code: autowarefoundation/auto_e2e @75e48cbe0302f60938a88083a0467e656c204b0f (Apache-2.0).
Official weights: Hugging Face AutowareFoundation/auto_e2e models/nuplan-epoch-5/checkpoint.pt
  (334,907,944 B, sha256 ca8b43d7a777d6fd...). The checkpoint holds the complete backbone.

Official inference (Model/plugins/alpasim_driver/alpasim_autoe2e/plugin.py + parser.py, Model/sim_observation) -> adapter:
  cameras   nuPlan rig profile nuplan.json, slots front, front_left, front_right, rear_left, rear, rear_right =
            CAM_F0, CAM_L0, CAM_R0, CAM_L2, CAM_B0, CAM_R2. 8 frames per camera, 0.5 s apart, oldest first.
            Each frame squashed to 512x512 (PIL bilinear) and ImageNet-normalised; the current front frame is also
            squashed to 1024x1024 (native front tile) and resized to 512 for its slot.
  geometry  camera projections from the profile calibration scaled to the tile; history projections map current-ego
            points into the past camera frames using the ego pose of each history frame.
  ego       egomotion history (64, 4) = speed, acceleration, yaw rate, curvature at 10 Hz over [t-6.4 s, t), from the
            ego pose history. visual_history is zeros (1, 896), as the assembler builds it.
  navigation camera-only track: map_context and route_mask all zeros, map_valid = route_valid = False
            (sim_observation.NavigationInputs default). No turn command is used (command-free).
  model     AutoE2E(..., mode="infer") -> controls [1, 128] = 64 x (acceleration, curvature) at 0.1 s.
  output    integrate_controls_torch(controls, initial speed) -> 64 positions and headings at 0.1 s.
Pose history: the loop gives 4 ego poses 0.5 s apart (1.5 s), read from the ego CAN-bus world poses of this call
  (ego_can_bus) or ego["history"]. The 8 camera frames span 3.5 s and the egomotion grid 6.5 s, and calls are up to
  4 s apart, so poses older than 1.5 s continue straight back at the speed and heading of the oldest known interval
  (constant-velocity pre-roll).
Precision: FP32 on CPU; FP16 weights on CUDA with the forward in FP32 (the official eval autocast is bf16, not allowed).
CPU check: tiny random-init config of the same BEVFormer V2 T8 architecture (64/128 px tiles, 30x20 BEV, 1 encoder layer; the T8 contract keeps 7 history frames) unless
AUTO_E2E_FULL_CPU=1.
"""

from __future__ import annotations

import importlib.util
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import pinned_fetch
from adapters.base import Adapter, legacy_single_command

REPO = "https://github.com/autowarefoundation/auto_e2e.git"
REPO_SHA = "75e48cbe0302f60938a88083a0467e656c204b0f"
HF_REPO = "AutowareFoundation/auto_e2e"
CKPT = "models/nuplan-epoch-5/checkpoint.pt"
CKPT_BYTES = 334907944
CAMS = ("cam_f0", "cam_l0", "cam_r0", "cam_l2", "cam_b0", "cam_r2")
SLOTS = ["front", "front_left", "front_right", "rear_left", "rear", "rear_right"]
FRAMES = 8
POSES = 64
DT = 0.1
TILE = 512
FRONT_TILE = 1024
TINY_TILE = 64
TINY_FRONT_TILE = 128
DEPS_MARKER = ".auto_e2e_deps_v1"


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def _install(deps_dir: Path, pkgs, idx=()) -> None:
    if importlib.util.find_spec("pip") is not None:
        cmd = [sys.executable, "-m", "pip", "install"]
    elif shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--python", sys.executable]
    else:
        raise RuntimeError("neither pip nor uv available")
    subprocess.run([*cmd, "--quiet", "--no-deps", "--target", str(deps_dir), *idx, *pkgs], check=True)


def ensure_deps(deps_dir: Path) -> str:
    deps_dir = Path(deps_dir)
    marker = deps_dir / DEPS_MARKER
    if not marker.is_file():
        deps_dir.mkdir(parents=True, exist_ok=True)
        _install(deps_dir, ["timm", "safetensors", "huggingface_hub", "pyyaml", "pillow"])
        tv = "torchvision==0.29.2+cpu" if torch.version.cuda is None else "torchvision==0.29.2"
        idx = ["--index-url", "https://download.pytorch.org/whl/cpu"] if torch.version.cuda is None else []
        _install(deps_dir, [tv], idx)
        for d in deps_dir.iterdir():
            if d.name in ("torch", "triton", "functorch", "torchgen") or d.name.startswith(
                    ("torch-", "nvidia", "cuda_", "triton-")):
                shutil.rmtree(d) if d.is_dir() else d.unlink()
        marker.write_text("ok\n")
    p = str(deps_dir)
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)
    return p


def ensure_weights(folder: Path) -> Path:
    folder = Path(folder)
    for path in (folder / CKPT, folder / "auto_e2e" / CKPT, folder / Path(CKPT).name):
        if path.is_file() and path.stat().st_size == CKPT_BYTES:
            return path
    raise FileNotFoundError(
        f"AutoE2E checkpoint {CKPT} missing or not {CKPT_BYTES} bytes under {folder}. "
        "Run ROVER=auto_e2e bash gpu_jobs/mars-three/download_weights.sh first.")


def _model_root(repo: Path) -> str:
    root = str(Path(repo) / "Model")
    if root not in sys.path:
        sys.path.insert(1, root)
    return root


def load_model(repo: Path, ckpt: Path | None, device: str):
    _model_root(repo)
    from model_components.auto_e2e import AutoE2E
    tiny = device == "cpu" and os.environ.get("AUTO_E2E_FULL_CPU") != "1"
    if tiny:
        from training.reactive_multitask import ReactiveTrainingStage, reactive_model_kwargs
        cfg = reactive_model_kwargs(ReactiveTrainingStage.NUPLAN_FULL, num_views=6)
        cfg["backbone"] = "res_net_50"
        cfg["is_pretrained"] = False
        # Tiny CPU check: same BEVFormer V2 T8 architecture, smaller tiles, BEV grid and encoder.
        cfg["view_fusion_kwargs"].update(image_size=TINY_TILE, front_image_size=TINY_FRONT_TILE,
                                       bev_h=30, bev_w=20, num_encoder_layers=1,
                                       feedforward_channels=64, num_points=4)
        model = AutoE2E(**cfg)
        gen = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for name, prm in model.named_parameters():
                if "norm" in name.lower() and name.endswith("weight"):
                    prm.fill_(1.0)
                elif name.endswith("bias"):
                    prm.zero_()
                elif prm.is_floating_point():
                    prm.normal_(0.0, 0.02, generator=gen)
        matched, loaded = "n/a", "tiny random-init BEVFormer V2 T8 (CPU check: 64/128 px tiles, 30x20 BEV, 1 encoder layer)"
    else:
        if ckpt is None:
            raise FileNotFoundError("AutoE2E checkpoint required")
        import inspect
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        config = dict(payload["config"])
        accepted = set(inspect.signature(AutoE2E.__init__).parameters) - {"self"}
        kwargs = {k: v for k, v in config.items() if k in accepted}
        kwargs["is_pretrained"] = False
        model = AutoE2E(**kwargs)
        state = payload["model_state_dict"]
        model.load_state_dict(state, strict=True)
        matched = f"{len(state)}/{len(model.state_dict())}"
        loaded = "real AutowareFoundation/auto_e2e nuplan-epoch-5"
        del payload, state
    dtype = torch.float16 if device == "cuda" else torch.float32
    model.to(device=device, dtype=dtype).eval().requires_grad_(False)
    info = {
        "model": "AutoE2E nuPlan epoch 5 (BEVFormer V2 R50 T8, camera-only track, route empty)",
        "params": int(sum(p.numel() for p in model.parameters())),
        "weights": loaded,
        "checkpoint_tensors": matched,
        "dtype": str(dtype),
        "tiny": tiny,
    }
    return model, info


def _se2(x: float, y: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]], dtype=np.float64)


class PoseTrack:
    """Ego poses of this call in the current ego frame (x forward, y left, yaw left+), keyed by time <= 0."""

    def __init__(self, samples: list[tuple[float, float, float, float]]) -> None:
        samples = sorted(samples)
        self.t = [s[0] for s in samples]
        self.p = [(s[1], s[2], s[3]) for s in samples]

    def at(self, t: float) -> tuple[float, float, float]:
        ts = self.t
        if len(ts) == 1 or t >= ts[-1]:
            return self.p[-1] if t >= ts[-1] else self.p[0]
        if t <= ts[0]:
            (x0, y0, a0), (x1, y1, _a1) = self.p[0], self.p[1]
            span = ts[1] - ts[0]
            n = math.hypot(x1 - x0, y1 - y0)
            if n < 1e-9 or span <= 0:
                return (x0, y0, a0)
            dist = n / span * (t - ts[0])
            return (x0 + (x1 - x0) / n * dist, y0 + (y1 - y0) / n * dist, a0)
        i = int(np.searchsorted(ts, t, side="right")) - 1
        f = (t - ts[i]) / (ts[i + 1] - ts[i])
        x0, y0, a0 = self.p[i]
        x1, y1, a1 = self.p[i + 1]
        da = math.remainder(a1 - a0, 2 * math.pi)
        return (x0 + f * (x1 - x0), y0 + f * (y1 - y0), a0 + f * da)


def pose_track(ego: dict) -> PoseTrack:
    can = ego.get("can_bus_frames")
    if can:
        rows = list(can)[-4:]
        cx, cy, cyaw = world_from_can(rows[-1])
        c, s = math.cos(cyaw), math.sin(cyaw)
        out = []
        for i, fr in enumerate(rows):
            x, y, yaw = world_from_can(fr)
            dx, dy = x - cx, y - cy
            out.append((-0.5 * (len(rows) - 1 - i), c * dx + s * dy, -s * dx + c * dy,
                        math.remainder(yaw - cyaw, 2 * math.pi)))
        return PoseTrack(out)
    hist = [[float(v) for v in h[:3]] for h in (ego.get("history") or [])][-4:]
    if not hist:
        hist = [[0.0, 0.0, 0.0]]
    return PoseTrack([(-0.5 * (len(hist) - 1 - i), x, y, yaw) for i, (x, y, yaw) in enumerate(hist)])


def world_from_can(frame: dict) -> tuple[float, float, float]:
    return float(frame["pos"][0]), float(frame["pos"][1]), float(frame["yaw"])


def forward(model, frames: list[dict], ego: dict):
    repo_inputs = build_inputs(frames, ego)
    inputs, speed, projection_cls = repo_inputs
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    inputs = {k: (v.to(dev, dt) if torch.is_tensor(v) and v.is_floating_point() else
                  v.to(dev) if torch.is_tensor(v) else v) for k, v in inputs.items()}
    hm = inputs["camera_history_projection_matrix"]
    hp = tuple(projection_cls(hm[:, j], geometry_type="pinhole") for j in range(hm.shape[1]))
    reset = getattr(model, "reset_visual_history", None)
    if callable(reset):
        reset()
    with torch.inference_mode():
        out = model(
            inputs["camera_tiles"], inputs["map_context"], inputs["visual_history"], inputs["egomotion_history"],
            route_mask=inputs["route_mask"], map_valid=inputs["map_valid"], route_valid=inputs["route_valid"],
            projection=projection_cls(inputs["camera_projection_matrix"], geometry_type="pinhole"),
            geometry_type="pinhole",
            camera_history_tiles=inputs["camera_history_tiles"], history_projections=hp,
            front_camera_tile=inputs.get("front_camera_tile"),
            front_projection=(projection_cls(inputs["front_camera_projection_matrix"], geometry_type="pinhole")
                              if "front_camera_projection_matrix" in inputs else None),
            mode="infer",
        )
        if isinstance(out, tuple):
            out = out[0]
        from training.losses.control_rollout import integrate_controls_torch
        pos, hd, _ = integrate_controls_torch(out.reshape(1, -1, 2).float(),
                                             torch.tensor([speed], dtype=torch.float32, device=out.device))
    pos = pos.detach().float().cpu()
    hd = hd.detach().float().cpu()
    if pos.ndim == 2:
        pos = pos[None]
    if hd.ndim == 1:
        hd = hd[None]
    traj = torch.cat([pos[..., :2], hd[..., None]], dim=-1)[:, :POSES]
    return traj, {"finite": bool(torch.isfinite(traj).all()), "initial_speed_mps": round(float(speed), 4),
                  "map_valid": bool(inputs["map_valid"].reshape(-1)[0]),
                  "route_valid": bool(inputs["route_valid"].reshape(-1)[0])}


def build_inputs(frames, ego):
    from plugins.alpasim_driver.alpasim_autoe2e.config import load_rig_profile
    from sim_observation.observation import (NavigationInputs, ObservationAssembler, egomotion_history,
                                             tile_from_image)
    from model_components.view_fusion.projection import PinholeProjection

    repo = Path(sys.modules["plugins.alpasim_driver.alpasim_autoe2e.config"].__file__).resolve().parent
    profile = load_rig_profile(repo / "configs" / "calibration" / "nuplan.json")
    tiny = bool(getattr(build_inputs, "tiny", False))
    asm = ObservationAssembler(profile, SLOTS, TINY_TILE if tiny else TILE, TINY_FRONT_TILE if tiny else FRONT_TILE)

    fr = list(frames)[-FRAMES:]
    while len(fr) < FRAMES:
        fr.insert(0, fr[0])

    track = pose_track(ego)

    def rig_to_current(t: float) -> np.ndarray:
        x, y, yaw = track.at(t)
        m = np.eye(4)
        m[:3, :3] = _se2(x, y, yaw)
        return m

    t_now = 0.0
    times = [t_now - 0.5 * (FRAMES - 1 - i) for i in range(FRAMES)]
    pose_t0 = rig_to_current(t_now)
    hist_poses = [rig_to_current(t) for t in times[:-1]]

    def pose_xy_yaw_at(time_us: int) -> tuple[float, float, float]:
        return track.at(time_us / 1e6)

    ego_motion = egomotion_history(pose_xy_yaw_at, int(round(t_now * 1e6)), profile.egomotion)

    def tile(view, row, size):
        img = np.ascontiguousarray(np.asarray(fr[row][CAMS[view]], dtype=np.uint8))
        return tile_from_image(img, size)

    assembled = asm.assemble(tile, pose_t0, hist_poses, ego_motion, NavigationInputs())
    return assembled.model_inputs, assembled.initial_speed_mps, PinholeProjection


class AutoE2EAdapter(Adapter):
    def __init__(self, spec, cache) -> None:
        super().__init__(spec, cache)

    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "auto_e2e")
        ensure_deps(self.cache / "pydeps" / "auto_e2e")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.ckpt = None
        if not (self.device == "cpu" and os.environ.get("AUTO_E2E_FULL_CPU") != "1"):
            self.ckpt = ensure_weights(self.cache / "weights" / "auto_e2e")

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        _model_root(self.repo)
        self.model, info = load_model(self.repo, self.ckpt, self.device)
        build_inputs.tiny = bool(info.get("tiny"))
        self.info = {**info, "device": f"{self.device} {'fp16 weights' if self.device == 'cuda' else 'fp32'}"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        return {"frames": [{c: np.asarray(f[c], dtype=np.uint8) for c in CAMS} for f in frames],
                "ego": {"can_bus_frames": ego.get("can_bus_frames"), "history": ego.get("history")}}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.model, inputs["frames"], inputs["ego"])

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, 1920)[None, :, None].repeat(1080, 0).repeat(3, 2).astype(np.uint8)
        frame = {c: g for c in CAMS}
        ego = {"history": [[-9.0, 0.0, 0.0], [-6.0, 0.0, 0.0], [-3.0, 0.0, 0.0], [0.0, 0.0, 0.0]]}
        traj, extra = self.forward(self.preprocess([frame] * FRAMES, ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 1920x1080 x 6 cameras (F0, L0, R0, L2, B0, R2) x 8 frames, straight 6 m/s history, "
                         "camera-only track (map and route empty)",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(x), 4) for x in traj[0, 0]],
                "last_pose": [round(float(x), 4) for x in traj[0, -1]],
                **extra,
                "command": legacy_single_command(traj)}
