"""TCP (Trajectory-guided Control Prediction; Wu, Jia, Chen et al., NeurIPS 2022), the Bench2Drive release by the TCP
authors' lab: Thinklab-SJTU/Bench2DriveZoo branch tcp/admlp @8a08b078 (TCP/model.py, TCP/config.py,
team_code/tcp_b2d_agent.py), checkpoint tcp_b2d.ckpt from HF rethinklab/Bench2DriveZoo @140aea58 (sha256 e6573ff1...,
card apache-2.0; the GitHub repo's LICENSE file is CC BY-NC-ND 4.0, OpenDriveLab/TCP itself is Apache-2.0). The
original OpenDriveLab/TCP never released weights (issue #11); the only mirror of that architecture is an unofficial
reproduction (HF maxim-igenbergs/tcp-carla-repro, trained by a third party). CPU/GPU FP32, 26.6M parameters.

Official inference path (TCPAgent.tick + run_step, PLANNER_TYPE=only_traj is the "TCP-only-traj" result the zoo
reports) -> this adapter:
  image   CAM_FRONT_LEFT, CAM_FRONT, CAM_FRONT_RIGHT (1600x900 RGB, fov 70; the registry renders them at the agent's
          mounts) -> cv2.imencode('.jpg', quality 20) + cv2.imdecode each (the agent does this to match the JPEG
          training data; applied to the RGB array exactly as the agent does) -> left[:, :1400] | front[:, 200:1400] |
          right[:, 200:] (4000x900) -> torch bilinear interpolate to 256x900 (align_corners=False) -> .byte() ->
          ToTensor + ImageNet Normalize -> (1, 3, 256, 900)
  state   cat(speed / 12, target_point (2), command one-hot (6)) -> (1, 9)
  target  target_point (1, 2), also fed to the waypoint GRU at every step
  TCP.forward -> pred_wp (1, 4, 2): 4 waypoints 0.5 s apart (2 s), CARLA vehicle frame (x forward, y right, metres).

Mapping of our inputs (each choice written down here and in registry.py / route.py):
  - speed: ego["velocity"][0], the forward body speed in m/s (CARLA's speedometer is the forward speed), / 12.
  - target point: ego["target_point"], route.carla_target_point: Bench2Drive's downsample_route(50) + RoutePlanner
    (4 m, 50 m) on the Hellas centreline, at the GNSS mount 1.4 m behind the origin; y flipped to CARLA's right.
  - command: our NAVSIM one-hot (left, straight, right, unknown) -> CARLA RoadOption - 1 (LEFT 0, RIGHT 1, STRAIGHT
    2, LANEFOLLOW 3, CHANGELANELEFT 4, CHANGELANERIGHT 5): left -> LEFT, right -> RIGHT, straight -> LANEFOLLOW,
    unknown -> LANEFOLLOW (the agent's own VOID -> LANEFOLLOW). STRAIGHT is CARLA's "go straight through a junction";
    Hellas has no junction, and a CARLA route on a junction-free road is LANEFOLLOW throughout, so "no turn" is
    LANEFOLLOW (generic-pipeline-plan.md 3.9). ROUTE_CMD=turn's RIGHT segments become RIGHT.
  - cameras: rendered at the agent's CARLA mounts (registry: x 0.80 / 0.27, y 0 / -+0.55, z 1.60, yaw 0 / -+55 deg,
    fov 70) on the rover pose; the rover has no visible bonnet, nor does the CARLA rig see one at pitch 0.
Output: only the waypoint branch is used. pred_wp -> to_plan: NAVSIM ego (x, -y) and a heading from the path tangent
(plan.derive_heading, heading_source "derived_tangent": TCP outputs no heading). The control head (39 discrete
actions) and TCP's PID / blend are not used: the extras log the control head's argmax action as
"model_control_unused" for the record only, nothing reads it.
Deviations (none changes the weights or what the model sees):
  - TCP.__init__ calls resnet34(pretrained=True) (an ImageNet download); it is built with pretrained=False here and
    every tensor is then overwritten by the checkpoint (strict 288/288).
  - The agent skips the model on its first tick (step < seq_len) and outputs zero control; every call here runs it.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

import plan as plan_mod
import registry
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("tcp")
REPO = SPEC.repo
REPO_SHA = SPEC.repo_sha
REPO_BRANCH = "tcp/admlp"
CKPT_FILE = SPEC.weights[0].files[0]  # tcp_b2d.ckpt
CKPT_SHA256 = dict(SPEC.weights[0].known_sha256)[CKPT_FILE]
CAMS = tuple(c.name for c in SPEC.cams)  # ("cam_l0", "cam_f0", "cam_r0") = CAM_FRONT_LEFT, CAM_FRONT, CAM_FRONT_RIGHT
SRC_W, SRC_H = 1600, 900
CROPS = {"cam_l0": (0, 1400), "cam_f0": (200, 1400), "cam_r0": (200, 1600)}  # tcp_b2d_agent.tick column slices
IMG_H, IMG_W = 256, 900
JPEG_QUALITY = 20
SPEED_SCALE = 12.0
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
NUM_POSES, DT = SPEC.plan.poses, SPEC.plan.dt  # 4, 0.5
WEIGHTS_EXPECTED = 288
CKPT_PREFIX = "model."
MODEL_FILE = Path("TCP") / "model.py"
DEPS_PIP = ("opencv-python-headless==4.10.0.84",)  # cv2 for the agent's JPEG round trip; --no-deps, only if missing
# NAVSIM (left, straight, right, unknown) -> index of the 6-way CARLA one-hot (RoadOption value - 1)
CARLA_LEFT, CARLA_RIGHT, CARLA_STRAIGHT, CARLA_LANEFOLLOW = 0, 1, 2, 3
NAVSIM_TO_CARLA = {"left": CARLA_LEFT, "right": CARLA_RIGHT, "straight": CARLA_LANEFOLLOW, "unknown": CARLA_LANEFOLLOW}
CARLA_NAMES = ("LEFT", "RIGHT", "STRAIGHT", "LANEFOLLOW", "CHANGELANELEFT", "CHANGELANERIGHT")


def ensure_repo(dest: Path) -> Path:
    """Thinklab-SJTU/Bench2DriveZoo branch tcp/admlp at the pinned commit (shallow clone of the branch)."""
    if not (dest / MODEL_FILE).exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", "--branch", REPO_BRANCH, REPO, str(dest)])
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        run(["git", "fetch", "--depth", "1", "origin", REPO_SHA], cwd=dest)
        run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", REPO_SHA], cwd=dest)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        raise SystemExit(f"Bench2DriveZoo HEAD {sha} is not {REPO_SHA}")
    return dest


def ensure_weights(folder: Path) -> Path:
    """cache/weights/tcp/tcp_b2d.ckpt from `ROVER=tcp bash download_weights.sh`. Never fetched here."""
    path = folder / CKPT_FILE
    if not (path.is_file() and path.stat().st_size > 1_000_000):
        raise FileNotFoundError(f"TCP weight missing: {path}. Run ROVER=tcp bash gpu_jobs/mars-three/download_weights.sh "
                                "first. No command invented.")
    return path


JOB_CACHE = Path(__file__).resolve().parent.parent / "cache"


def ensure_deps(cache: Path) -> dict:
    """cv2 (the agent's JPEG round trip). If it is not importable, cache/tcpdeps (this cache, then the job's default
    cache) is put on sys.path; only if neither has it, opencv-python-headless is installed there with --no-deps.
    torch is never touched."""
    torch_before = torch.__version__
    try:
        import cv2  # noqa: F401
    except ImportError:
        dirs = [Path(cache) / "tcpdeps", JOB_CACHE / "tcpdeps"]
        target = next((d for d in dirs if (d / "cv2").is_dir()), None)
        if target is None:
            target = dirs[0]
            target.mkdir(parents=True, exist_ok=True)
            run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--target", str(target), *DEPS_PIP])
        sys.path.insert(0, str(target))
    import cv2

    if torch.__version__ != torch_before:
        raise RuntimeError(f"torch changed {torch_before} -> {torch.__version__}; refusing")
    return {"torch": torch.__version__, "cv2": cv2.__version__}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def import_official(repo: Path):
    """TCP.model / TCP.config from the pinned checkout (the package is literally named TCP)."""
    repo = Path(repo).resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    for name in [m for m in sys.modules if m == "TCP" or m.startswith("TCP.")]:
        if not str(getattr(sys.modules[name], "__file__", "") or "").startswith(str(repo)):
            del sys.modules[name]
    model_mod = importlib.import_module("TCP.model")
    config_mod = importlib.import_module("TCP.config")
    if not str(model_mod.__file__).startswith(str(repo)):
        raise RuntimeError(f"TCP.model imported from {model_mod.__file__}, not {repo}")
    return model_mod, config_mod


@contextlib.contextmanager
def no_imagenet_download(model_mod):
    """TCP.__init__ builds resnet34(pretrained=True); build it with pretrained=False (strict 288/288 load below)."""
    real = model_mod.resnet34
    model_mod.resnet34 = lambda pretrained=False, progress=True, **kw: real(pretrained=False, progress=progress, **kw)
    try:
        yield
    finally:
        model_mod.resnet34 = real


def load_model(repo: Path, ckpt_path: Path, check_sha: bool = True) -> tuple[torch.nn.Module, dict, object]:
    if check_sha and sha256_file(ckpt_path) != CKPT_SHA256:
        raise RuntimeError(f"{ckpt_path} sha256 is not {CKPT_SHA256}")
    model_mod, config_mod = import_official(repo)
    config = config_mod.GlobalConfig()
    with no_imagenet_download(model_mod):
        model = model_mod.TCP(config)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    raw = blob["state_dict"]
    state = {k[len(CKPT_PREFIX):]: v for k, v in raw.items() if k.startswith(CKPT_PREFIX)}
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in raw if not k.startswith(CKPT_PREFIX)] + [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if missing or unexpected or wrong or len(state) != WEIGHTS_EXPECTED:
        raise RuntimeError(f"TCP checkpoint matched badly: {len(state)} tensors, missing {len(missing)} {missing[:6]}, "
                           f"unexpected {len(unexpected)} {unexpected[:6]}, wrong shape {len(wrong)} {wrong[:6]}")
    model.load_state_dict(state, strict=True)
    model.float().eval()
    if int(config.pred_len) != NUM_POSES or int(config.seq_len) != 1:
        raise RuntimeError(f"unexpected TCP config pred_len={config.pred_len} seq_len={config.seq_len}")
    info = {"weights_matched": f"{len(state)}/{len(own)}", "checkpoint_tensors": len(raw),
            "params": int(sum(p.numel() for p in model.parameters())), "backbone": "resnet34",
            "pred_len": int(config.pred_len), "ckpt_epoch": blob.get("epoch"), "ckpt_global_step": blob.get("global_step"),
            "pytorch_lightning_version": blob.get("pytorch-lightning_version"),
            "discrete_actions": len(model_mod.Discrete_Actions_DICT)}
    return model, info, model_mod


def jpeg_roundtrip(img: np.ndarray) -> np.ndarray:
    """tcp_b2d_agent.tick: cv2.imencode('.jpg', img, [IMWRITE_JPEG_QUALITY, 20]) then cv2.imdecode(IMREAD_COLOR), on
    the RGB array exactly as the agent passes it."""
    import cv2

    ok, enc = cv2.imencode(".jpg", np.ascontiguousarray(img), [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def stitch(images: dict, jpeg: bool = True) -> np.ndarray:
    """l0, f0, r0 RGB uint8 1600x900 -> the agent's (256, 900, 3) uint8 'rgb' (JPEG q20, crops, concat, bilinear)."""
    parts = []
    for name in CAMS:
        img = images[name]
        if img.shape != (SRC_H, SRC_W, 3) or img.dtype != np.uint8:
            raise ValueError(f"TCP {name} is {img.shape} {img.dtype}, expected ({SRC_H}, {SRC_W}, 3) uint8")
        if jpeg:
            img = jpeg_roundtrip(img)
        a, b = CROPS[name]
        parts.append(img[:, a:b, :])
    rgb = np.concatenate(parts, axis=1)  # (900, 4000, 3)
    t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float()
    t = torch.nn.functional.interpolate(t, size=(IMG_H, IMG_W), mode="bilinear", align_corners=False)
    return t.squeeze(0).permute(1, 2, 0).byte().numpy()


def image_tensor(rgb: np.ndarray) -> torch.Tensor:
    """transforms.Compose([ToTensor(), Normalize(ImageNet)]) on the (256, 900, 3) uint8 image -> (1, 3, 256, 900)."""
    t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).contiguous().float().div(255)
    mean = torch.tensor(MEAN, dtype=t.dtype).view(-1, 1, 1)
    std = torch.tensor(STD, dtype=t.dtype).view(-1, 1, 1)
    return t.sub(mean).div(std)[None]


def carla_command(navsim_cmd: list[float]) -> int:
    name = ("left", "straight", "right", "unknown")[max(range(4), key=lambda k: navsim_cmd[k])]
    return NAVSIM_TO_CARLA[name]


def state_tensor(speed_mps: float, target_fwd_right: list[float], cmd_index: int) -> torch.Tensor:
    one_hot = [0.0] * 6
    one_hot[cmd_index] = 1.0
    return torch.tensor([[speed_mps / SPEED_SCALE, target_fwd_right[0], target_fwd_right[1], *one_hot]],
                        dtype=torch.float32)


def waypoints_to_plan(raw: torch.Tensor) -> torch.Tensor:
    """pred_wp (1, 4, 2) CARLA vehicle frame (x forward, y right) -> (1, 4, 3) NAVSIM ego (x forward, y left, heading
    from the path tangent, plan.derive_heading)."""
    if raw.shape != (1, NUM_POSES, 2):
        raise RuntimeError(f"TCP pred_wp {tuple(raw.shape)}, expected (1, {NUM_POSES}, 2)")
    xy = [[float(x), -float(y)] for x, y in raw[0].double().tolist()]
    return torch.tensor([plan_mod.derive_heading(xy)], dtype=torch.float32)


def forward(model: torch.nn.Module, model_mod, image: torch.Tensor, state: torch.Tensor,
            target: torch.Tensor) -> tuple[torch.Tensor, dict]:
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad(), warnings.catch_warnings():
        # TCP's heads use nn.Dropout2d on (N, C) features (a no-op in eval); torch warns about the 2-D input each call
        warnings.filterwarnings("ignore", message="dropout2d: Received a 2-D input")
        pred = model(image.to(device), state.to(device), target.to(device))
    wp = pred["pred_wp"].detach().float().cpu()
    if wp.shape != (1, NUM_POSES, 2) or not torch.isfinite(wp).all():
        raise RuntimeError(f"TCP pred_wp {tuple(wp.shape)} or non-finite")
    idx = int(pred["action_index"].argmax().item())
    throttle, steer, brake, reverse = model_mod.Discrete_Actions_DICT[idx]
    extra = {"pred_speed": round(float(pred["pred_speed"][0, 0]), 4),
             "model_control_unused": {"action_index": idx, "throttle": throttle, "steer_right_positive": steer,
                                      "brake": brake, "note": "TCP control head argmax, logged only, never applied"}}
    if cuda:
        extra["cuda_max_mem_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
    return wp, extra


class TcpAdapter(Adapter):
    def prepare_preprocess(self) -> None:
        """preprocess() needs cv2 (JPEG round trip); CPU replays call this alone."""
        self.deps = ensure_deps(self.cache)

    def setup(self) -> None:
        self.prepare_preprocess()
        self.repo = ensure_repo(self.cache / "bench2drivezoo-tcp")
        self.ckpt = ensure_weights(self.cache / "weights" / SPEC.weights[0].subdir)

    def load(self) -> None:
        self.model, info, self.model_mod = load_model(self.repo, self.ckpt)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, **self.deps, "checkpoint": CKPT_FILE, "repo_sha": REPO_SHA, "device": f"{self.device} fp32",
                     "plan": "pred_wp (waypoint branch) only; heading derived_tangent",
                     "command_map": "navsim left->LEFT, right->RIGHT, straight/unknown->LANEFOLLOW"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        tp = ego["target_point"]  # ego frame x forward, y left (route.carla_target_point)
        target = [float(tp[0]), -float(tp[1])]  # CARLA vehicle frame: x forward, y right
        cmd = carla_command(ego["command"])
        speed = float(ego["velocity"][0])
        return {"image": image_tensor(stitch({n: frames[-1][n] for n in CAMS})),
                "state": state_tensor(speed, target, cmd),
                "target_point": torch.tensor([target], dtype=torch.float32),
                "carla_command": CARLA_NAMES[cmd]}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        wp, extra = forward(self.model, self.model_mod, inputs["image"], inputs["state"], inputs["target_point"])
        extra["carla_command"] = inputs["carla_command"]
        extra["target_point_fwd_right"] = [round(float(v), 3) for v in inputs["target_point"][0]]
        return wp, extra

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=waypoints_to_plan(raw), dt=DT, frame="navsim_ego",
                             heading_source="derived_tangent")

    def single(self) -> dict:
        """MODE=single: one forward on a gradient 900x256 image, LANEFOLLOW, zero speed, target 10 m straight ahead."""
        self.open()
        grad = np.linspace(50, 200, IMG_W, dtype=np.float64)[None, :, None].repeat(IMG_H, 0).repeat(3, 2)
        image = image_tensor(grad.astype(np.uint8))
        target = [10.0, 0.0]
        wp, extra = forward(self.model, self.model_mod, image, state_tensor(0.0, target, CARLA_LANEFOLLOW),
                            torch.tensor([target], dtype=torch.float32))
        trajectory = waypoints_to_plan(wp)
        return {"state": "loaded", **self.info,
                "input": "gradient 900x256 image, LANEFOLLOW, zero speed, target point 10 m ahead",
                "poses": int(trajectory.shape[1]), "first_pose": [round(float(x), 4) for x in trajectory[0, 0]],
                "last_pose": [round(float(x), 4) for x in trajectory[0, -1]], **extra,
                "command": legacy_single_command(trajectory)}
