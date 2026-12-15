"""CLAP-AD on LTFv6 (clap-ad/clap-ad @207cc22a, lead/ = the LEAD TransFuser v6 code; HF clap-ad/clap-ad-ltfv6-navsim
model_0060.pth + config.json). TFv6 in LTF mode (LiDAR-free TransFuser: the LiDAR branch reads a fixed x/y positional
grid built in the backbone, never a sensor) with a RegNetY-032 image and BEV encoder and the CLAP-AD planning head
(an arc-length path, 1 m spacing, plus speed-bin safety logits). Camera only; no target point (config use_tp,
use_previous_tp, use_next_tp all false).

Official NAVSIM inference path (3rd_party/navsim_workspace/navsimv2.2/navsim/agents/carla_transfuser_agent.py and
transfuser/transfuser_features.py at the pinned sha):
  camera_feature: l0 | f0 | r0 | b0 (uncropped 1920x1080 each), np.concatenate(axis=1), cv2.resize to 1/4
                  (1920x270), cv2.imencode JPEG quality 30, then cv2.imdecode(IMREAD_COLOR) -> CHW float 0..255
                  (normalize_imagenet inside the backbone). Here each camera is rendered at 480x270 (the 1/4 size), so
                  the resize is the identity; the JPEG q30 round trip is kept exactly as in the agent.
  status_feature: driving_command(4) -> data["command"]; ||ego_velocity|| -> data["speed"];
                  ||ego_acceleration|| -> data["acceleration"].
  OpenLoopInference.forward -> TFv6.forward -> pred_clapad {sdc_traj, speed_logits} (one model: the ensemble mean is
  the identity) -> traj_from_clapad(pred_clapad, current_speed=||velocity||, speed_bins=config.speed_bins): the path's
  y is flipped (CARLA y-right -> NAVSIM y-left), a soft speed pick from the collision-safety bins, a 0.7 / 1.4 m/s^2
  ramp, then 8 points 0.5 s apart along the path. traj_from_clapad is executed from the agent file's own source (ast).
Plan: those 8 x, y points in the NAVSIM ego frame (x forward, y left). Heading: the agent multiplies its own tangent
headings by hand-tuned factors [3, 2, 0.8, 1, 0.8, 1, 1, 1] for NAVSIM's LQR, which are not a model output, so the
plan is fields "xy" and the heading is the path tangent (plan.derive_heading, heading_source "derived_tangent").
Deviations (none changes a weight): timm's ImageNet init is skipped (pretrained=False; every tensor then comes from the
checkpoint, strict 1349/1349). Training-only / CARLA-only imports of lead (carla, agents.navigation, numba's ransac,
torchmetrics, jaxtyping / beartype annotations) are stubbed only when the package is missing. On CUDA the agent's
bf16 autocast is used only when the GPU has native bf16 (the agent turns mixed precision off on GPUs without
bf16; on a T4, where torch reports emulated bf16, this adapter runs fp32); CPU runs fp32.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import subprocess
import sys
import types
import typing
from pathlib import Path

import numpy as np
import torch

import plan as plan_mod

# The CLAP-AD (lead) training config reads os.environ['USER'] at load time;
# Kaggle kernels don't set USER, so give it a harmless default.
os.environ.setdefault("USER", "range")
import registry
from adapters import hydra_mdp as H
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("clapad")
CKPT_FILE, CONFIG_FILE = SPEC.weights[0].files  # model_0060.pth, config.json
CKPT_BYTES = 475_697_248
DIGESTS = dict(SPEC.weights[0].known_sha256)
AGENT_FILE = Path("3rd_party/navsim_workspace/navsimv2.2/navsim/agents/carla_transfuser_agent.py")
FEATURES_FILE = AGENT_FILE.parent / "transfuser" / "transfuser_features.py"  # the camera_feature builder
CAMS = ("cam_l0", "cam_f0", "cam_r0", "cam_b0")  # transfuser_features._get_camera_feature stitch order
CAM_W, CAM_H = 480, 270  # 1920x1080 / 4
JPEG_QUALITY = 30
WEIGHTS_EXPECTED = 1349
NUM_POSES, DT = 8, 0.5


def ensure_repo(dest: Path) -> Path:
    """Sparse, blob-filtered clone: lead/, the agent file and its feature builder only (the repo's 3rd_party tree is ~1.1 GB)."""
    if not (dest / "lead" / "tfv6" / "tfv6.py").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--filter=blob:none", "--no-checkout", SPEC.repo, str(dest)])
        run(["git", "sparse-checkout", "set", "--no-cone", "/lead/", "/" + str(AGENT_FILE), "/" + str(FEATURES_FILE)],
            cwd=dest)
        run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", SPEC.repo_sha], cwd=dest)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != SPEC.repo_sha:
        raise SystemExit(f"clap-ad HEAD {sha} is not {SPEC.repo_sha}")
    return dest


def _stub(name: str, **kw) -> types.ModuleType:
    m = types.ModuleType(name)
    m.__dict__.update(kw)
    sys.modules[name] = m
    return m


def _missing(name: str) -> bool:
    return name not in sys.modules and importlib.util.find_spec(name) is None


def install_stubs() -> list[str]:
    """Stand-ins for imports lead needs only for CARLA, training losses or type annotations."""
    done = []
    if _missing("jaxtyping"):
        class _Ann:
            def __getitem__(self, k):
                return typing.Any
        jt = _stub("jaxtyping", jaxtyped=lambda typechecker=None: (lambda f: f))
        jt.__getattr__ = lambda n: (_ for _ in ()).throw(AttributeError(n)) if n.startswith("__") else _Ann()
        done.append("jaxtyping")
    if _missing("beartype"):
        _stub("beartype", beartype=lambda f=None, **k: (f if f is not None else (lambda g: g)))
        done.append("beartype")
    if _missing("carla"):
        carla = _stub("carla")
        carla.__getattr__ = (lambda n: (_ for _ in ()).throw(AttributeError(n)) if n.startswith("__")
                             else type(n, (), {"__init__": lambda self, *a, **k: None}))
        done.append("carla")
    if _missing("agents"):
        _stub("agents")
        _stub("agents.navigation")
        _stub("agents.navigation.local_planner", RoadOption=type("RoadOption", (), {}))
        done.append("agents.navigation")
    if _missing("numba"):
        _stub("numba", njit=lambda *a, **k: (a[0] if a and callable(a[0]) else (lambda f: f)), prange=range)
        done.append("numba")
    if _missing("torchmetrics"):
        class _Metric:
            def __init__(self, *a, **k):
                pass
        tm = _stub("torchmetrics", Metric=_Metric)
        tm.__getattr__ = lambda n: (_ for _ in ()).throw(AttributeError(n)) if n.startswith("__") else _Metric
        done.append("torchmetrics")
    return done


def load_traj_from_clapad(repo: Path):
    """The agent's own traj_from_clapad, compiled from its source (the agent module imports navsim / nuplan / lightning)."""
    tree = ast.parse((repo / AGENT_FILE).read_text())
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "traj_from_clapad"]
    if len(fn) != 1:
        raise RuntimeError("traj_from_clapad not found in the agent file")
    ns = {"torch": torch, "List": typing.List, "np": np}
    exec(compile(ast.Module(body=fn, type_ignores=[]), str(repo / AGENT_FILE), "exec"), ns)
    return ns["traj_from_clapad"]


def native_bf16() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def load_model(repo: Path, wdir: Path) -> tuple[torch.nn.Module, object, dict]:
    stubs = install_stubs()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from lead.training.config_training import TrainingConfig
    from lead.tfv6.tfv6 import TFv6
    import adapters.ltf as ltf

    cfg = TrainingConfig(json.loads((wdir / CONFIG_FILE).read_text()))
    if not cfg.LTF or cfg.use_tp or cfg.use_previous_tp or cfg.use_next_tp or not cfg.use_clapad_head:
        raise RuntimeError("expected the LiDAR-free CLAP-AD config without target points")
    if (cfg.final_image_width, cfg.final_image_height) != (CAM_W * len(CAMS), CAM_H):
        raise RuntimeError(f"config image {cfg.final_image_width}x{cfg.final_image_height}")
    # The agent turns mixed precision off on a GPU without bf16; config.torch_float_type then casts inputs to fp32.
    # On CPU (where the agent's net.cuda() could not run at all) and on GPUs without native bf16 (T4): fp32.
    cfg.use_mixed_precision_training = bool(cfg.use_mixed_precision_training) and native_bf16()
    with ltf.no_pretrained_download():
        net = TFv6(torch.device("cpu"), cfg)
    state = torch.load(wdir / CKPT_FILE, map_location="cpu", weights_only=True)
    own = net.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if missing or unexpected or wrong or len(state) != WEIGHTS_EXPECTED or len(own) != WEIGHTS_EXPECTED:
        raise RuntimeError(f"CLAP-AD checkpoint matched badly: {len(state)} tensors (model {len(own)}), missing "
                           f"{missing[:6]}, unexpected {unexpected[:6]}, wrong shape {wrong[:6]}")
    net.load_state_dict(state, strict=True)
    net.float().eval()
    info = {"weights_matched": f"{len(state)}/{len(own)}", "params": int(sum(p.numel() for p in net.parameters())),
            "lidar_input": "none (LTF positional grid)", "stubbed_imports": stubs,
            "speed_bins": [float(v) for v in cfg.speed_bins], "bf16": bool(cfg.use_mixed_precision_training)}
    return net, cfg, info


def move_net(net: torch.nn.Module, device) -> torch.nn.Module:
    """net.to(device) AND re-point every device the lead code stored at construction.

    TFv6 / TransfuserBackbone / the planning heads keep the constructor's torch.device in self.device and call
    data["rgb"].to(self.device) inside forward (transfuser_backbone.py:184), so after a bare net.to("cuda") the image
    went back to the CPU and hit CUDA weights ("Input type (torch.FloatTensor) and weight type (torch.cuda.FloatTensor)").
    Parameters and buffers follow net.to(); this also resets each module's stored 'device' attribute and moves any
    plain (non-buffer) tensor attribute. On CPU it changes nothing."""
    device = torch.device(device)
    net.to(device)
    for m in net.modules():
        for k, v in list(vars(m).items()):
            if k == "device" and isinstance(v, (torch.device, str)):
                m.device = device
            elif isinstance(v, torch.Tensor) and v.device != device:
                setattr(m, k, v.to(device))
    return net


def stored_devices(net: torch.nn.Module) -> dict[str, str]:
    """Every stored device attribute / plain tensor attribute of net's modules, plus all parameters and buffers (for tests)."""
    out = {}
    for name, m in net.named_modules():
        for k, v in vars(m).items():
            if k == "device" and isinstance(v, (torch.device, str)):
                out[f"{name}.{k}"] = str(torch.device(v))
            elif isinstance(v, torch.Tensor):
                out[f"{name}.{k}"] = str(v.device)
    for n, t in list(net.named_parameters()) + list(net.named_buffers()):
        out[n] = str(t.device)
    return out


def camera_feature(images: list[np.ndarray]) -> tuple[torch.Tensor, int]:
    """l0, f0, r0, b0 RGB uint8 480x270 -> stitch, cv2.resize to (1920, 270) (identity here), JPEG q30 encode +
    decode as the agent does -> (1, 3, 270, 1920) float 0..255. Returns the tensor and the JPEG byte count."""
    import cv2

    stitched = np.concatenate(images, axis=1)
    if stitched.shape != (CAM_H, CAM_W * len(CAMS), 3) or stitched.dtype != np.uint8:
        raise ValueError(f"CLAP-AD stitch is {stitched.shape} {stitched.dtype}")
    resized = cv2.resize(stitched, (stitched.shape[1], stitched.shape[0]))
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    rgb = cv2.imdecode(np.frombuffer(buf.tobytes(), np.uint8), cv2.IMREAD_COLOR)
    return torch.tensor(np.transpose(rgb, (2, 0, 1))).unsqueeze(0).float(), int(buf.size)


def forward(net, cfg, traj_fn, inputs: dict) -> tuple[torch.Tensor, dict]:
    device = next(net.parameters()).device
    data = {"rgb": inputs["rgb"].to(device), "command": inputs["command"].to(device),
            "speed": inputs["speed"].to(device), "acceleration": inputs["acceleration"].to(device)}
    bf16 = device.type == "cuda" and bool(cfg.use_mixed_precision_training)
    with torch.inference_mode(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16):
        pred = net(data)
    clap = pred.pred_clapad
    clap = {"sdc_traj": clap["sdc_traj"][0][None].float(), "speed_logits": clap["speed_logits"][0][None].float()}
    traj = traj_fn(clap, current_speed=float(inputs["speed"].item()), speed_bins=cfg.speed_bins)
    traj = traj.detach().float().cpu()[None]
    if traj.shape != (1, NUM_POSES, 2) or not torch.isfinite(traj).all():
        raise RuntimeError(f"CLAP-AD trajectory {tuple(traj.shape)} or non-finite")
    scores = torch.sigmoid(clap["speed_logits"][0, 0][0]).cpu()
    return traj, {"path_points": int(clap["sdc_traj"].shape[1]),
                  "safe_bin_scores": [round(float(s), 3) for s in scores], "autocast_bf16": bf16}


def to_plan_tensor(raw: torch.Tensor) -> torch.Tensor:
    xy = [[float(x), float(y)] for x, y in raw[0].double().tolist()]
    return torch.tensor([plan_mod.derive_heading(xy)], dtype=torch.float32)


class ClapadAdapter(Adapter):
    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "clapad-repo")
        self.wdir = self.cache / "weights" / SPEC.weights[0].subdir
        path = self.wdir / CKPT_FILE
        if not (path.is_file() and path.stat().st_size == CKPT_BYTES):
            got = path.stat().st_size if path.is_file() else "missing"
            raise FileNotFoundError(f"CLAP-AD weight {path}: size {got}, expected {CKPT_BYTES}. Run "
                                    "ROVER=clapad bash gpu_jobs/mars-three/download_weights.sh first. No command invented.")
        self.sha = {}
        for f in (CKPT_FILE, CONFIG_FILE):
            got = H.sha256_file(self.wdir / f)
            if got != DIGESTS[f]:
                raise RuntimeError(f"{self.wdir / f} sha256 {got} != {DIGESTS[f]}")
            self.sha[f] = got

    def load(self) -> None:
        self.net, self.cfg, info = load_model(self.repo, self.wdir)
        self.traj_fn = load_traj_from_clapad(self.repo)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        move_net(self.net, self.device)
        self.info = {**info, "checkpoint": CKPT_FILE, "checkpoint_bytes": CKPT_BYTES,
                     "checkpoint_sha256": self.sha[CKPT_FILE], "repo_sha": SPEC.repo_sha, "device": self.device}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        rgb, jpeg_bytes = camera_feature([frames[-1][n] for n in CAMS])
        vel = torch.tensor(ego["velocity"], dtype=torch.float32)
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        return {"rgb": rgb, "command": torch.tensor(ego["command"], dtype=torch.float32).reshape(1, 4),
                "speed": torch.linalg.norm(vel).reshape(1, 1), "acceleration": torch.linalg.norm(acc).reshape(1, 1),
                "jpeg_bytes": jpeg_bytes}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        traj, extra = forward(self.net, self.cfg, self.traj_fn, inputs)
        extra["jpeg_bytes"] = inputs["jpeg_bytes"]
        return traj, extra

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=to_plan_tensor(raw), dt=DT, frame="navsim_ego", heading_source="derived_tangent")

    def single(self) -> dict:
        """MODE=single: one forward on a gradient 1920x270 stitch, straight command, zero speed."""
        self.open()
        grad = np.linspace(50, 200, CAM_W * len(CAMS))[None, :, None].repeat(CAM_H, 0).repeat(3, 2).astype(np.uint8)
        images = [np.ascontiguousarray(grad[:, i * CAM_W:(i + 1) * CAM_W]) for i in range(len(CAMS))]
        rgb, jpeg_bytes = camera_feature(images)
        inputs = {"rgb": rgb, "command": torch.tensor([[0.0, 1.0, 0.0, 0.0]]), "speed": torch.zeros(1, 1),
                  "acceleration": torch.zeros(1, 1), "jpeg_bytes": jpeg_bytes}
        traj, extra = self.forward(inputs)
        poses = to_plan_tensor(traj)
        return {"state": "loaded", **self.info, "input": "gradient 1920x270 stitch, straight command, zero speed",
                "poses": int(poses.shape[1]), "first_pose": [round(float(x), 4) for x in poses[0, 0]],
                "last_pose": [round(float(x), 4) for x in poses[0, -1]], **extra,
                "command": legacy_single_command(poses)}
