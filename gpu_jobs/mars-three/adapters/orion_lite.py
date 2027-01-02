"""Orion-Lite (tue-mps/Orion-Lite @3c579413, arXiv 2604.08266), Bench2Drive closed-loop, distilled from ORION.

Checkpoint fused_ckpts/orion_lite.pth (HF JG-GJ/Orion-Lite, 3,478,498,177 B, sha256 9c90711c...): the 6-layer student
decoder with mimic loss, fused with the ORION perception weights. Loaded with the official non-strict load_checkpoint
semantics (strict=False): 6 attention bias tensors of the motion / memory decoders are absent from the file and keep
their zero initialisation, exactly as in the official evaluation.

Official closed-loop agent team_code/orion_b2d_agent.py with configs/orion_lite_closedloop.py:
  images    6 cameras CAM_FRONT, CAM_FRONT_LEFT, CAM_FRONT_RIGHT, CAM_BACK, CAM_BACK_LEFT, CAM_BACK_RIGHT (1600x900,
            fov 70, back 110), JPEG quality 20 round trip in tick(), then inference_only_pipeline:
            ResizeCropFlipRotImage (test), ResizeMultiview3D (640, 640), NormalizeMultiviewImage
            mean [123.675, 116.28, 103.53] std [58.395, 57.12, 57.375] to_rgb, PadMultiViewImage 32.
  geometry  the agent's lidar2img / lidar2cam; ego_pose = lidar2global from the rover pose; can_bus (18).
  command   ego_fut_cmd one-hot (6) and command index = CARLA RoadOption - 1: 3 (LANEFOLLOW), unless
            ego["junction_command"] signals a junction (adapters/carla_commands.py).
  NOT fed   command_near_xy / local_command_xy (route node): only goes to the agent's PID controller.
  output    pts_bbox ego_fut_preds (6, 2), LiDAR frame (x right, y forward; the PID aims with atan2(y, x) from +y)
            -> NAVSIM ego (x = y_lidar, y = -x_lidar), heading from the path tangent, 0.5 s.
  memory    the head keeps temporal memory across calls; reset() clears it.

Deviations (none changes a weight):
  1. flash_attn is imported by the bundled mmcv attention module at import time; a stub module satisfies the import.
     Every flash_attn flag in the config is set to False, which selects the plain-torch attention branches.
  2. The compiled mmcv._ext, iou3d_cuda and roiaware_pool3d_ext are not built; stub modules satisfy the imports.
     They serve detection NMS / pooling only; the planning output does not use them.
  3. FP32 on CPU and CUDA (official custom fp16 wrap on CUDA).
  4. Extra deps in cache/pydeps/orion_lite; torch is never touched.
"""

from __future__ import annotations

import gc
import importlib.util
import math
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import torch

import pinned_fetch
import plan as plan_mod
from adapters.carla_commands import carla_command_index
from adapters.base import Adapter, legacy_single_command
from adapters.distutils_compat import prepare_distutils_for_mmcv

REPO = "https://github.com/tue-mps/Orion-Lite.git"
REPO_SHA = "3c5794133ec55346fdd1249f121f80bb7d603013"
CKPT = "fused_ckpts/orion_lite.pth"
CKPT_BYTES = 3478498177
CONFIG = "configs/orion_lite_closedloop.py"
AGENT = "team_code/orion_b2d_agent.py"
CAMS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
KEY = {"CAM_FRONT": "cam_f0", "CAM_FRONT_LEFT": "cam_l0", "CAM_FRONT_RIGHT": "cam_r0", "CAM_BACK": "cam_b0",
       "CAM_BACK_LEFT": "cam_l2", "CAM_BACK_RIGHT": "cam_r2"}
LIDAR2EGO = np.array([[0., 1., 0., -0.39], [-1., 0., 0., 0.], [0., 0., 1., 1.84], [0., 0., 0., 1.]])
# transformers, peft and diffusers as in the upstream requirements.txt; the other pins satisfy transformers 4.31.0.
# All support Python 3.10.
DEPS = ("transformers==4.31.0", "tokenizers==0.13.3", "safetensors==0.5.3", "huggingface_hub==0.25.2", "regex", "tqdm",
        "peft==0.12.0", "accelerate==0.34.2", "addict", "yapf", "platformdirs", "pyyaml", "matplotlib", "einops", "terminaltables",
        "trimesh", "nuscenes-devkit", "scikit-learn", "scikit-image", "pyquaternion", "diffusers==0.32.2", "requests",
        "opencv-python-headless", "scipy", "shapely", "pillow",
        # Imported at model load; neither the VM environment nor the --no-deps install above provides them.
        "numba", "llvmlite", "pycocotools", "ipython", "asttokens", "decorator", "executing", "jedi",
        "matplotlib-inline", "parso", "pexpect", "prompt_toolkit", "ptyprocess", "pure_eval", "pygments",
        "stack_data", "traitlets", "wcwidth", "joblib", "cloudpickle", "threadpoolctl", "cachetools", "descartes",
        "similaritymeasures", "lazy_loader")


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_weights(folder: Path) -> Path:
    p = Path(folder) / CKPT
    if not (p.is_file() and p.stat().st_size == CKPT_BYTES):
        raise FileNotFoundError(f"Orion-Lite weight missing or not {CKPT_BYTES} bytes: {p}. "
                                "Run ROVER=orion_lite bash gpu_jobs/mars-three/download_weights.sh first.")
    return p


def _install(deps_dir: Path, pkgs) -> None:
    if importlib.util.find_spec("pip") is not None:
        cmd = [sys.executable, "-m", "pip", "install"]
    elif shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--python", sys.executable]
    else:
        raise RuntimeError("neither pip nor uv available")
    subprocess.run([*cmd, "--quiet", "--no-deps", "--target", str(deps_dir), *pkgs], check=True)


def ensure_deps(deps_dir: Path) -> dict:
    deps_dir = Path(deps_dir)
    marker = deps_dir / ".ok"
    if not marker.is_file():
        deps_dir.mkdir(parents=True, exist_ok=True)
        _install(deps_dir, list(DEPS))
        marker.write_text("ok\n")
    return {}


def _stub(name: str, raising: bool = False):
    if name in sys.modules:
        return
    m = types.ModuleType(name)
    m.__file__ = f"<{name} stub>"
    if raising:
        def __getattr__(attr, _n=name):
            def f(*a, **k):
                raise RuntimeError(f"{_n}.{attr} is not built (pure-torch path only)")
            return f
        m.__getattr__ = __getattr__
    sys.modules[name] = m


def install_stubs() -> None:
    """flash_attn import stub and compiled-op import stubs (see module docstring)."""
    import importlib.machinery
    fa = types.ModuleType("flash_attn")
    fa.__file__ = "<flash_attn stub>"
    fa.__spec__ = importlib.machinery.ModuleSpec("flash_attn", None)
    fa.__path__ = []
    iface = types.ModuleType("flash_attn.flash_attn_interface")
    pad = types.ModuleType("flash_attn.bert_padding")

    def _no(*a, **k):
        raise RuntimeError("flash_attn stub: real FlashAttention is disabled; flash_attn=False uses plain torch")
    iface.flash_attn_varlen_kvpacked_func = _no
    pad.unpad_input = pad.pad_input = pad.index_first_axis = _no
    for m in (iface, pad):
        m.__file__ = "<flash_attn stub>"
    if "flash_attn" not in sys.modules:
        sys.modules["flash_attn"] = fa
        sys.modules["flash_attn.flash_attn_interface"] = iface
        sys.modules["flash_attn.bert_padding"] = pad
    _stub("carla")
    _stub("mmcv._ext", raising=True)
    _stub("mmcv.ops.iou3d_det.iou3d_cuda", raising=True)
    _stub("mmcv.ops.roiaware_pool3d.roiaware_pool3d_ext", raising=True)


def _use_paths(deps_dir, repo) -> None:
    install_stubs()
    for p in (str(repo), str(deps_dir)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)


def _set_flash_false(d) -> None:
    if isinstance(d, dict):
        for k, v in list(d.items()):
            if k == "flash_attn":
                d[k] = False
            else:
                _set_flash_false(v)
    elif isinstance(d, (list, tuple)):
        for v in d:
            _set_flash_false(v)


def _agent_matrices(repo: Path) -> dict:
    src = (Path(repo) / AGENT).read_text()
    ns: dict = {}
    for name in ("lidar2img", "lidar2cam"):
        a = src.index(f"        self.{name} = {{")
        b = src.index("\n        }\n", a) + len("\n        }\n")
        exec("import numpy as np\n" + "\n".join(l[8:] for l in src[a:b].splitlines()).replace("self.", ""), ns)
    return ns


def load_model(repo: Path, ckpt: Path):
    prepare_distutils_for_mmcv()
    from mmcv.utils import Config
    from mmcv.models import build_model
    from mmcv.datasets.pipelines import Compose

    cfg = Config.fromfile(str(Path(repo) / CONFIG))
    _set_flash_false(cfg.model)
    model = build_model(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
    blob = torch.load(str(ckpt), map_location="cpu", weights_only=False, mmap=True)
    sd = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    res = model.load_state_dict(sd, strict=False)
    if res.unexpected_keys:
        raise RuntimeError(f"Orion-Lite checkpoint has unexpected keys {res.unexpected_keys[:6]}")
    info = {"params": int(sum(p.numel() for p in model.parameters())),
            "missing_keys_zero_init": list(res.missing_keys)}
    del blob, sd
    gc.collect()
    model.float().eval()
    pipe = Compose([p for p in cfg.inference_only_pipeline if p["type"] != "LoadMultiViewImageFromFilesInCeph"])
    return model, pipe, info


def carla_command(navsim_cmd=None, junction_command: str | None = None) -> int:
    """CARLA index; only an explicit junction command differs from LANEFOLLOW."""
    return carla_command_index(junction_command)


class OrionLiteAdapter(Adapter):
    rover_key = "orion_lite"

    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "Orion-Lite")
        self.deps = ensure_deps(self.cache / "pydeps" / "orion_lite")
        if Path(self.repo).exists():
            _use_paths(self.cache / "pydeps" / "orion_lite", self.repo)
        self.ckpt = ensure_weights(self.cache / "weights" / "orion_lite")

    def load(self) -> None:
        if Path(self.repo).exists():
            _use_paths(self.cache / "pydeps" / "orion_lite", self.repo)
        self.model, self.pipe, info = load_model(self.repo, self.ckpt)
        self.mats = _agent_matrices(self.repo)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, "device": self.device}
        self.reset()

    def reset(self) -> None:
        head = getattr(self.model, "pts_bbox_head", None)
        if head is not None and hasattr(head, "reset_memory"):
            head.reset_memory()

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        import io
        try:
            import cv2
        except ImportError:  # stub lifecycle only; real runs install opencv
            cv2 = None
        from PIL import Image
        frame = frames[-1]
        res: dict = {"lidar2img": [], "lidar2cam": [], "cam_intrinsic": [], "img": [], "folder": " ",
                     "scene_token": " ", "frame_idx": 0, "timestamp": 0.0}
        prepare_distutils_for_mmcv()
        from mmcv.core.bbox import get_box_type
        res["box_type_3d"], _ = get_box_type("LiDAR")
        for cam in CAMS:
            rgb = np.asarray(frame[KEY[cam]])[..., :3].astype(np.uint8)
            bgr = rgb[..., ::-1]  # CARLA delivers BGR; the rover renders RGB
            if cv2 is not None:
                _, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 20])
                res["img"].append(cv2.imdecode(enc, cv2.IMREAD_COLOR))
            else:
                buf = io.BytesIO()
                Image.fromarray(np.ascontiguousarray(bgr[..., ::-1]), mode="RGB").save(buf, format="JPEG", quality=20)
                res["img"].append(np.asarray(Image.open(buf).convert("RGB"))[..., ::-1].copy())
            l2i = np.asarray(self.mats["lidar2img"][cam], dtype=np.float64)
            l2c = np.asarray(self.mats["lidar2cam"][cam], dtype=np.float64)
            res["lidar2img"].append(l2i)
            res["lidar2cam"].append(l2c)
            res["cam_intrinsic"].append(l2i @ np.linalg.inv(l2c))
        res["lidar2img"] = np.stack(res["lidar2img"])
        res["lidar2cam"] = np.stack(res["lidar2cam"])

        cb = [0.0, 0.0]
        yaw = math.pi / 2  # Bench2Drive compass convention: ego_theta = -compass + pi/2; yaw 0 -> pi/2
        vel = list(ego.get("velocity", (0.0, 0.0)))
        acc = list(ego.get("acceleration", (0.0, 0.0)))
        yaw_rate = 0.0
        cbf = ego.get("can_bus_frames")
        if cbf:
            f = cbf[-1]
            cb = [float(f["pos"][0]), float(f["pos"][1])]
            yaw = float(f["yaw"])
            vel = list(f.get("vel", vel))
            acc = list(f.get("acc", acc))
            yaw_rate = float(f.get("yaw_rate", 0.0))
        can = np.zeros(18)
        can[0], can[1] = cb
        can[3:7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]  # Quaternion(axis=[0, 0, 1], radians=yaw)
        can[7] = math.hypot(vel[0], vel[1])
        can[10:13] = [acc[0], -acc[1], 0.0]
        can[13:16] = [0.0, 0.0, yaw_rate]
        can[16] = yaw
        can[17] = yaw / math.pi * 180
        res["can_bus"] = can
        idx = carla_command(ego.get("command"), ego.get("junction_command"))
        cmd = np.zeros(6)
        cmd[idx] = 1
        res["command"] = idx
        res["ego_fut_cmd"] = cmd
        e2w = np.eye(4)
        c, sn = math.cos(yaw), math.sin(yaw)
        e2w[:3, :3] = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
        e2w[0:2, 3] = cb
        l2g = e2w @ LIDAR2EGO
        res["ego_pose"] = l2g
        res["ego_pose_inv"] = np.linalg.inv(l2g)
        res["lidar2ego"] = LIDAR2EGO
        res["l2g_r_mat"] = l2g[:3, :3]
        res["l2g_t"] = l2g[:3, 3]
        st = np.stack(res["img"], axis=-1)
        res["img_shape"] = res["ori_shape"] = res["pad_shape"] = st.shape
        return {"results": res}

    @torch.no_grad()
    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        prepare_distutils_for_mmcv()
        from mmcv.parallel.collate import collate
        out = self.pipe(inputs["results"])
        batch = collate([out], samples_per_gpu=1)
        for key, data in batch.items():
            if key != "img_metas" and torch.is_tensor(data[0]):
                data[0] = data[0].to(self.device)
        torch.manual_seed(0)
        o = self.model(batch, return_loss=False)
        t = o[0]["pts_bbox"]["ego_fut_preds"].float().cpu().numpy().reshape(-1, 2)
        xy = [[float(p[1]), float(-p[0])] for p in t]
        poses = plan_mod.derive_heading(xy)
        return torch.tensor([poses], dtype=torch.float32), {}

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=raw, dt=0.5, heading_source="derived_tangent")

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, 1600)[None, :, None].repeat(900, 0).repeat(3, 2).astype(np.uint8)
        frame = {k: g for k in KEY.values()}
        ego = {"velocity": (0.0, 0.0), "acceleration": (0.0, 0.0), "command": [0.0, 1.0, 0.0, 0.0]}
        traj, _ = self.forward(self.preprocess([frame], ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 1600x900 x6 Bench2Drive cameras, LANEFOLLOW command, zero speed",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(x), 4) for x in traj[0, 0]],
                "last_pose": [round(float(x), 4) for x in traj[0, -1]],
                "command": legacy_single_command(traj)}
