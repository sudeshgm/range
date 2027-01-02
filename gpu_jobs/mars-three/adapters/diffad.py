"""DiffAD (wantsu/DiffAD @816c4f13, arXiv 2503.12170), Bench2Drive latent-diffusion planner (DPM, 10 steps).

Official weights: Hugging Face want95/DiffAD b2d-dpm-29k.pt (8,617,601,326 B, sha256 58b24dcf...; the file also holds
EMA and optimizer state, only "model" is loaded).

Official closed-loop agent Bench2Drive/leaderboard/team_code_zoo/diffad_b2d_agent.py -> this adapter:
  images    6 cameras CAM_FRONT, CAM_FRONT_LEFT, CAM_FRONT_RIGHT, CAM_BACK, CAM_BACK_LEFT, CAM_BACK_RIGHT (1600x900,
            fov 70, back 110), JPEG quality 20 round trip as in tick(), NormalizeMultiviewImage
            mean [103.530, 116.280, 123.675], pad to a multiple of 32.
  geometry  the agent's own lidar2img matrices; lidar2global = ego2world @ lidar2ego from the rover pose (previous and
            current), used by the temporal BEV module.
  ego       ego_lcf_feat (1, 9): [can_bus x, can_bus y, acc x, acc y, -yaw_rate, 4.892, 1.837, speed, previous steer].
            can_bus x/y are the Bench2Drive GPS position; the rover's own world position is used the same way.
            previous steer is the agent's own last control; the plan-follow controller does not expose steer, so it
            stays 0 (the agent's value for its first 10 frames).
  command   command one-hot (6) = CARLA RoadOption - 1: LANEFOLLOW, unless ego["junction_command"] signals a junction.
  task_label ones(1, 4), as the agent.
  NOT fed   local_command_xy (route node): in the agent it only goes to its PID controller.
  output    pred_plan_traj in the LiDAR frame (x right, y forward) -> NAVSIM ego (x = y_lidar, y = -x_lidar), heading
            from the path tangent. DiffAD returns 7 points: the current position (t = 0, dropped here because Range
            adds it) and planning_steps 6 future positions at sample_interval 5 x 0.1 s = 0.5 s (0.5 .. 3.0 s).

Deviations (none changes a weight):
  1. The compiled MultiScaleDeformableAttention op is not built; MSDeformAttnFunction.forward uses the repo's own
     ms_deform_attn_core_pytorch.
  2. The SD VAE is only used by the agent for visualisation every 10 steps, so it is not loaded.
  3. FP32. Deps in cache/pydeps/diffad, never touching torch. torch.manual_seed(0) before each sample.
"""

from __future__ import annotations

import gc
import importlib.util
import math
import shutil
import subprocess
import sys
import types
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import pinned_fetch
import plan as plan_mod
from adapters.carla_commands import carla_command_index
from adapters.base import Adapter, legacy_single_command
from adapters.system_torch import use_system_torch

REPO = "https://github.com/wantsu/DiffAD.git"
REPO_SHA = "816c4f13e37659802d16602a24edeecb84096130"
CKPT = "b2d-dpm-29k.pt"
CKPT_BYTES = 8617601326
CONFIG = "configs/config_b2d_carla.yaml"
CAMS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
KEY = {"CAM_FRONT": "cam_f0", "CAM_FRONT_LEFT": "cam_l0", "CAM_FRONT_RIGHT": "cam_r0", "CAM_BACK": "cam_b0",
       "CAM_BACK_LEFT": "cam_l2", "CAM_BACK_RIGHT": "cam_r2"}
LIDAR2EGO = np.array([[0., 1., 0., -0.39], [-1., 0., 0., 0.], [0., 0., 1., 1.84], [0., 0., 0., 1.]])
DEPS = ("pycls", "yacs", "opencv-python-headless", "shapely", "torchdiffeq", "scipy", "pycocotools", "numba",
        "llvmlite", "diffusers", "einops", "timm", "addict", "pyquaternion", "pillow", "matplotlib", "pandas",
        "terminaltables", "yapf", "packaging")


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_weights(folder: Path) -> Path:
    p = Path(folder) / CKPT
    if not (p.is_file() and p.stat().st_size == CKPT_BYTES):
        raise FileNotFoundError(f"DiffAD weight missing or not {CKPT_BYTES} bytes: {p}. "
                                "Run ROVER=diffad bash gpu_jobs/mars-three/download_weights.sh first.")
    return p


def _install(deps_dir: Path, pkgs, with_deps: bool) -> None:
    if importlib.util.find_spec("pip") is not None:
        cmd = [sys.executable, "-m", "pip", "install"]
    elif shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--python", sys.executable]
    else:
        raise RuntimeError("neither pip nor uv available")
    if not with_deps:
        cmd.append("--no-deps")
    subprocess.run([*cmd, "--quiet", "--target", str(deps_dir), *pkgs], check=True)


@use_system_torch
def ensure_deps(deps_dir: Path) -> str:
    deps_dir = Path(deps_dir)
    marker = deps_dir / ".ok"
    if not marker.is_file():
        deps_dir.mkdir(parents=True, exist_ok=True)
        _install(deps_dir, list(DEPS), with_deps=False)
        _install(deps_dir, ["diffusers", "matplotlib", "pycocotools"], with_deps=True)
        marker.write_text("ok\n")
    return str(deps_dir)


def _use_paths(deps_dir, repo) -> None:
    repo = Path(repo)
    for p in (str(repo / "Bench2Drive" / "leaderboard"), str(repo), str(deps_dir)):
        if deps_dir is None and p == "None":
            continue
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    sys.modules.setdefault("carla", types.ModuleType("carla"))
    sys.modules.setdefault("MultiScaleDeformableAttention", types.ModuleType("MultiScaleDeformableAttention"))


def _agent_matrices(repo: Path) -> dict:
    src = (Path(repo) / "Bench2Drive/leaderboard/team_code_zoo/diffad_b2d_agent.py").read_text()
    blk = src[src.index("        self.lidar2img = {"):src.index("        self.lidar2ego = np.array")]
    ns: dict = {}
    exec("import numpy as np\n" + "\n".join(l[8:] for l in blk.splitlines()).replace("self.", ""), ns)
    return ns["lidar2img"]


def load_model(repo: Path, ckpt: Path):
    _tl = torch.load
    torch.load = lambda *a, **k: _tl(*a, **{**k, "weights_only": False})
    try:
        from model.ddpm_diffad import DDPMDiffad
        import ops.bevformer.functions.ms_deform_attn_func as mf
        from util.load_and_save_callback import LoadAndSaveCallback
        from util.config_util import load_yaml, update_config

        def _fwd(ctx, value, shapes, lsi, locs, weights, im2col_step):
            return mf.ms_deform_attn_core_pytorch(value, shapes, locs, weights)
        mf.MSDeformAttnFunction.forward = staticmethod(_fwd)

        cfg = load_yaml(str(Path(repo) / CONFIG))
        update_config(cfg)
        d = DDPMDiffad(cfg, num_inference_steps=10)
        d.build_diffad()
        cb = LoadAndSaveCallback(str(ckpt), ignore_keys=[])
        cb.load_diffad(d)
        cb.checkpoint = None
        del cb
        gc.collect()
    finally:
        torch.load = _tl
    d.eval().float()
    return d, cfg, {"params": int(sum(p.numel() for p in d.parameters()))}


def carla_command(navsim_cmd=None, junction_command: str | None = None) -> int:
    """CARLA index; only an explicit junction command differs from LANEFOLLOW."""
    return carla_command_index(junction_command)


class DiffADAdapter(Adapter):
    rover_key = "diffad"

    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "DiffAD")
        self.deps = ensure_deps(self.cache / "pydeps" / "diffad")
        if isinstance(self.deps, (str, Path)):
            _use_paths(self.deps, self.repo)
        self.ckpt = ensure_weights(self.cache / "weights" / "diffad")

    def load(self) -> None:
        if isinstance(self.deps, (str, Path)):
            _use_paths(self.deps, self.repo)
        self.model, cfg, info = load_model(self.repo, self.ckpt)
        self.l2i = _agent_matrices(self.repo)
        self.latent = (cfg["VAE"]["latent_channels"] * 3, cfg["VAE"]["latent_size"])
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, "device": self.device}
        self.reset()

    def reset(self) -> None:
        self.prev_l2g = None
        self.prev_h = self.prev_c = self.prev_x = None

    def _images(self, frame: dict):
        """= tick() JPEG q20 round trip + NormalizeMultiviewImage(mean, std 1, to_rgb False) + PadMultiViewImage(32)."""
        import io
        from PIL import Image
        try:
            import cv2
        except ImportError:  # stub lifecycle only; real runs install opencv
            cv2 = None
        mean = np.array([103.530, 116.280, 123.675], dtype=np.float32)
        cur_image, cur_l2i = {}, defaultdict(dict)
        for cam in CAMS:
            rgb = np.asarray(frame[KEY[cam]])[..., :3].astype(np.uint8)
            if cv2 is not None:
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                rgb2 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                _, enc = cv2.imencode(".jpg", rgb2, [int(cv2.IMWRITE_JPEG_QUALITY), 20])
                im = cv2.imdecode(enc, cv2.IMREAD_COLOR).astype(np.float32)  # BGR
            else:
                buf = io.BytesIO()
                Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=20)
                im = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32)[..., ::-1].copy()
            im = im - mean  # mmcv imnormalize, to_rgb=False, std 1
            h, w = im.shape[:2]
            ph, pw = int(np.ceil(h / 32.0) * 32), int(np.ceil(w / 32.0) * 32)
            im = np.pad(im, ((0, ph - h), (0, pw - w), (0, 0)))
            cur_image[cam.lower()] = torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1)))[None].float().to(
                self.device)
            cur_l2i[cam.lower()] = torch.from_numpy(np.asarray(self.l2i[cam])).unsqueeze(0).float().to(self.device)
        return cur_image, cur_l2i

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        vel = list(ego.get("velocity", (0.0, 0.0)))
        acc = list(ego.get("acceleration", (0.0, 0.0)))
        cb = [0.0, 0.0]
        yaw_rate = 0.0
        l2g = None
        cbf = ego.get("can_bus_frames")
        if cbf:
            f = cbf[-1]
            cb = [float(f["pos"][0]), float(f["pos"][1])]
            yaw_rate = float(f.get("yaw_rate", 0.0))
            vel = list(f.get("vel", vel))
            acc = list(f.get("acc", acc))
            ego_theta = float(f["yaw"])
            ego2world = np.eye(4)
            c, s = math.cos(ego_theta), math.sin(ego_theta)
            ego2world[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            ego2world[0:2, 3] = cb
            l2g = ego2world @ LIDAR2EGO
        feat = np.zeros(9)
        feat[0:2] = cb
        feat[2:4] = [acc[0], -acc[1]]  # agent: can_bus[10:13] = acceleration, can_bus[11] *= -1
        feat[4] = yaw_rate  # agent: -angular_velocity[-1]; CARLA yaw rate is right-positive, ours left-positive
        feat[5] = 4.89238167
        feat[6] = 1.83671331
        feat[7] = math.hypot(vel[0], vel[1])
        cmd = np.zeros(6)
        cmd[carla_command(ego.get("command"), ego.get("junction_command"))] = 1
        return {"frame": frames[-1], "ego": feat, "command": cmd, "l2g": l2g}

    @torch.no_grad()
    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        cur_image, cur_l2i = self._images(inputs["frame"])
        dev = self.device
        l2g = inputs["l2g"]
        cur = None
        if l2g is not None:
            cur = torch.from_numpy(l2g).unsqueeze(0).unsqueeze(0).float()
            if self.prev_l2g is not None:
                cur = torch.cat([torch.from_numpy(self.prev_l2g).unsqueeze(0).unsqueeze(0).float(), cur], dim=1)
            else:
                # First frame of a sequence: DiffAD's official agent and recurrent sampler skip motion alignment.
                cur = None
            if cur is not None:
                cur = cur.to(dev)
        mk = {"task_label": torch.ones(1, 4, device=dev),
              "ego_status": torch.tensor(inputs["ego"]).unsqueeze(0).float().to(dev),
              "command": torch.tensor(inputs["command"]).unsqueeze(0).float().to(dev)}
        lc, ls = self.latent
        torch.manual_seed(0)
        z = torch.randn((1, lc, *ls[1:]), device=dev)
        prev_x = self.prev_x if self.prev_x is not None else torch.zeros_like(z)
        s, traj, h, c = self.model.sample_single_step(cur_image, cur_l2i, cur, self.prev_h, self.prev_c, prev_x, z, mk)
        if l2g is not None:
            self.prev_l2g = l2g
        self.prev_x, self.prev_h, self.prev_c = s, h, c
        t = traj.reshape(-1, 2).float().cpu().numpy()
        if len(t) != 7:
            raise RuntimeError(f"DiffAD returned {len(t)} points; expected the current position plus 6 future positions")
        # DiffAD's first point is the current position (t = 0), which Range already prepends to every plan.
        xy = [[float(p[1]), float(-p[0])] for p in t[1:]]
        poses = plan_mod.derive_heading(xy)
        return torch.tensor([poses], dtype=torch.float32), {}

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=raw, dt=0.5, heading_source="derived_tangent")

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, 1600)[None, :, None].repeat(900, 0).repeat(3, 2).astype(np.uint8)
        frame = {k: g for k in KEY.values()}
        ego = {"velocity": (0.0, 0.0), "acceleration": (0.0, 0.0), "command": [0.0, 1.0, 0.0, 0.0]}
        traj, extra = self.forward(self.preprocess([frame], ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 1600x900 x6 Bench2Drive cameras, LANEFOLLOW command, zero speed",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(x), 4) for x in traj[0, 0]],
                "last_pose": [round(float(x), 4) for x in traj[0, -1]],
                "command": legacy_single_command(traj)}
