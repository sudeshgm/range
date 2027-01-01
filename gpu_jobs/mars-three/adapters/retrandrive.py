"""ReTranDrive stage 3 (AFARI-Research/ReTranDrive @5e8aa3cc), camera only, NAVSIM.

Checkpoints: retrandrive_stage3.ckpt (HF AFARI-Research/ReTranDrive, 471,213,215 B, sha256 5e303fa5...; Lightning file,
843 tensors under agent._chainflow_vla_model.*, remapped to _retrandrive_model.* and loaded strictly, 843/843) and the
VLM owl10/ReCogDrive-VLM-2B (same files as the recogdrive / chainflow_vla rovers).

Official inference:
  image       cameras[-1] cam_f0, cam_b0, cam_l0, cam_r0 (others not loaded), PIL resize to [1148, 672], /255,
              ImageNet mean/std -> (1, 4, 3, 672, 1148).
  ego_status  (1, 4, 11) pose(3), velocity(2), acceleration(2), driving_command(4); full_history_status false, only the
              last frame is read, whose pose is (0, 0, 0).
  VLM         official evaluation reads a cached InternVL last_hidden_state per NAVSIM token. Closed loop has no cache,
              so the same computation runs online, as in adapters/chainflow_vla.py: cam_f0 PNG -> load_image (448,
              max 12 patches, thumbnail), prompt with the 4 history ego poses and [TURN LEFT | GO STRAIGHT | TURN RIGHT],
              internvl2_5 template + the internvl_agent system message, left padded to 2800, hidden_states[-1].
  output      trajectory (8, 3) x, y, heading, 0.5 s.
Fairness: cameras + own velocity / acceleration + 4 own history poses + turn command. No LiDAR (lidar_pc: []), no goal,
route or target point. The stage-3 GRPO reference (previous frame) is training only.

Deviations (none changes a weight):
  - VLM FP32 (FP16 gave non-finite hidden states); lm_head dropped (only hidden_states[-1] is read).
  - scenario_token fixed to "range" (closed loop has no NAVSIM token).
  - timm pretrained download skipped (checkpoint holds the ViT). Extra deps in cache/pydeps/retrandrive.
"""

from __future__ import annotations

import ast
import gc
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import pinned_fetch
import plan as plan_mod
from adapters.base import Adapter, legacy_single_command

REPO = "https://github.com/AFARI-Research/ReTranDrive.git"
REPO_SHA = "5e8aa3cc35b9cff91c90bc4f5b9ef9a7e93a9e21"
CKPT = "retrandrive_stage3.ckpt"
CKPT_BYTES = 471213215
CONFIG = "navsim/planning/script/config/common/agent/retrandrive_stage3_grpo.yaml"
CAMS = ("cam_f0", "cam_b0", "cam_l0", "cam_r0")
IMG_W, IMG_H = 1148, 672
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
VLM_MAX_LENGTH = 2800
NAV_COMMANDS = ("turn left", "go straight", "turn right")
DEPS = ("transformers==4.47.1", "tokenizers==0.21.4", "huggingface_hub==0.30.2", "timm==1.0.15", "einops==0.6.1",
        "diffusers==0.30.3", "safetensors", "accelerate==1.5.2", "hydra-core==1.3.8", "omegaconf==2.4.0",
        "antlr4-python3-runtime==4.9.3", "pytorch-lightning", "lightning-utilities", "torchmetrics", "pyquaternion",
        "opencv-python-headless", "aiofiles", "pillow", "pyyaml", "tqdm", "scipy", "sentencepiece",
        "geopandas", "pandas", "python-dateutil", "pytz", "shapely", "pyogrio", "rasterio", "matplotlib", "retry",
        "requests", "regex")


# The --no-deps install does not pull these in; same set as drivesta (rasterio and nuPlan).
TRANSITIVE_DEPS = ("aioboto3", "boto3", "sqlalchemy", "attrs", "affine", "click", "cligj", "click-plugins", "charset-normalizer", "six", "tzdata",
                   "pyproj", "contourpy", "cycler", "fonttools", "kiwisolver", "pyparsing", "decorator", "py",
                   "greenlet", "importlib-metadata", "zipp", "exceptiongroup", "tomli", "hf-xet",
                   "aiobotocore==2.25.1", "aiofiles", "aiohttp", "aiohappyeyeballs", "aiosignal", "aioitertools",
                   "async-timeout", "frozenlist", "multidict<7", "propcache", "wrapt<2", "yarl", "botocore",
                   "jmespath", "s3transfer", "pytest", "iniconfig", "pluggy", "pygments")


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_weights(folder: Path) -> tuple[Path, Path]:
    folder = Path(folder)
    ckpt = folder / CKPT
    vlm = folder / "vlm"
    if not (ckpt.is_file() and ckpt.stat().st_size == CKPT_BYTES):
        raise FileNotFoundError(f"ReTranDrive weight missing or not {CKPT_BYTES} bytes: {ckpt}. "
                                "Run ROVER=retrandrive bash gpu_jobs/mars-three/download_weights.sh first.")
    if not (vlm / "model.safetensors").is_file():
        raise FileNotFoundError(f"ReCogDrive-VLM-2B missing under {vlm}. "
                                "Run ROVER=retrandrive bash gpu_jobs/mars-three/download_weights.sh first.")
    return ckpt, vlm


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
        _install(deps_dir, list(dict.fromkeys((*DEPS, *TRANSITIVE_DEPS))))
        marker.write_text("ok\n")
    return {}


def _use_paths(deps_dir, repo) -> None:
    repo = Path(repo)
    for p in (str(repo / "nuplan-devkit"), str(repo), str(deps_dir)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)


def _no_timm_download():
    import timm
    real = timm.create_model

    def create_model(name, *a, **k):
        k["pretrained"] = False
        k.pop("pretrained_cfg_overlay", None)
        return real(name[5:] if name.startswith("timm/") else name, *a, **k)
    timm.create_model = create_model
    return real


def load_model(repo: Path, ckpt: Path):
    import timm
    from omegaconf import OmegaConf
    from hydra.utils import instantiate

    cfg = OmegaConf.load(str(Path(repo) / CONFIG))
    cfg = OmegaConf.create({"agent": cfg})
    OmegaConf.set_struct(cfg, False)
    cfg.dataloader = {"params": {"batch_size": 1}}
    cfg.agent.batch_size = 1
    cfg.agent.checkpoint_path = ""
    real = _no_timm_download()
    try:
        agent = instantiate(cfg.agent)
    finally:
        timm.create_model = real
    blob = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    sd = {k.replace("agent._chainflow_vla_model.", "_retrandrive_model.", 1): v for k, v in blob["state_dict"].items()}
    agent.load_state_dict(sd, strict=True)
    matched = len(sd)
    del blob, sd
    gc.collect()
    agent.float().eval()
    if list(cfg.agent.config.lidar_pc) != []:
        raise RuntimeError("ReTranDrive config is not camera-only")
    return agent._retrandrive_model, {"params": int(sum(p.numel() for p in agent.parameters())),
                                      "weights_matched": f"{matched}/{len(agent.state_dict())}"}


def load_vlm(vlm_dir: Path):
    from transformers import AutoModel, AutoTokenizer

    model, info = AutoModel.from_pretrained(str(vlm_dir), torch_dtype=torch.float32, low_cpu_mem_usage=True,
                                            trust_remote_code=True, use_flash_attn=False, output_loading_info=True)
    bad = {k: (info.get(k) or [])[:8] for k in ("missing_keys", "unexpected_keys", "mismatched_keys")}
    if any(bad.values()):
        raise RuntimeError(f"ReCogDrive-VLM-2B does not match InternVLChatModel: {bad}")
    model.float().eval()

    class NoLogits(torch.nn.Module):
        def forward(self, hidden):
            return hidden[..., :0]
    model.language_model.lm_head = NoLogits()
    gc.collect()
    tok = AutoTokenizer.from_pretrained(str(vlm_dir), trust_remote_code=True, use_fast=False)
    model.img_context_token_id = tok.convert_tokens_to_ids("<IMG_CONTEXT>")
    return model, tok, {"vlm_tensors": len(model.state_dict())}


def _system_message(repo: Path) -> str:
    tree = ast.parse((Path(repo) / "navsim" / "agents" / "internvl_agent.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "system_message":
            return ast.literal_eval(node.value)
    raise RuntimeError("internvl_agent.py has no system_message")


def _fmt(n: float) -> str:
    return f"{n:+.2f}" if abs(round(float(n), 2)) > 1e-2 else "0.0"


def question_text(history, command) -> str:
    command_str = next((NAV_COMMANDS[i] for i, v in enumerate(command[:3]) if v == 1), "unknown")
    history_str = " ".join(f"   - t-{3 - i}: ({_fmt(history[i][0])}, {_fmt(history[i][1])}, {_fmt(history[i][2])})"
                           for i in range(4))
    prompt = ("<image>\nAs an autonomous driving system, predict the vehicle's trajectory based on:\n"
              "1. Visual perception from front camera view\n"
              f"2. Historical motion context (last 4 timesteps):{history_str}\n"
              f"3. Active navigation command: [{command_str.upper()}]")
    req = ("\nOutput requirements:\n- Predict 8 future trajectory points\n"
           "- Each point format: (x:float, y:float, heading:float)\n"
           "- Use [PT, ...] to encapsulate the trajectory\n"
           "- Maintain numerical precision to 2 decimal places")
    return prompt + req


class ReTranDriveAdapter(Adapter):
    rover_key = "retrandrive"

    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "ReTranDrive")
        self.deps = ensure_deps(self.cache / "pydeps" / "retrandrive")
        if Path(self.repo).exists():
            _use_paths(self.cache / "pydeps" / "retrandrive", self.repo)
        self.ckpt, self.vlm_dir = ensure_weights(self.cache / "weights" / "retrandrive")
        self.frame_dir = self.cache / "mars" / "retrandrive_frames"

    def load(self) -> None:
        if Path(self.repo).exists():
            _use_paths(self.cache / "pydeps" / "retrandrive", self.repo)
        self.model, info = load_model(self.repo, self.ckpt)
        self.vlm, self.tokenizer, vinfo = load_vlm(self.vlm_dir)
        self.sysmsg = _system_message(self.repo)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.vlm.to(self.device)
        self.info = {**info, **vinfo, "device": f"{self.device} fp32"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        from PIL import Image
        frame = frames[-1]
        imgs = []
        for n in CAMS:
            im = Image.fromarray(np.asarray(frame[n])[..., :3].astype(np.uint8)).resize((IMG_W, IMG_H))
            a = (np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
            imgs.append(a.transpose(2, 0, 1))
        vel = [float(v) for v in ego.get("velocity", (0.0, 0.0))]
        acc = [float(v) for v in ego.get("acceleration", (0.0, 0.0))]
        cmd = [float(c) for c in (ego.get("command") or [0.0, 1.0, 0.0, 0.0])]
        hist = [[float(v) for v in p] for p in (ego.get("history") or [[0.0, 0.0, 0.0]] * 4)]
        self.frame_dir.mkdir(parents=True, exist_ok=True)
        png = self.frame_dir / "cam_f0.png"
        Image.fromarray(np.asarray(frame["cam_f0"])[..., :3].astype(np.uint8)).save(png)
        status = torch.tensor([0.0, 0.0, 0.0, *vel, *acc, *cmd], dtype=torch.float32)[None, None]
        return {"image": torch.from_numpy(np.stack(imgs).astype(np.float32))[None], "ego_status": status,
                "front_png": png, "history": hist, "command": cmd}

    @torch.no_grad()
    def _hidden(self, png: Path, history, command) -> torch.Tensor:
        from navsim.agents.retrandrive.encoders.vlm.utils.conversation import get_conv_template
        from navsim.agents.retrandrive.encoders.vlm.utils.internvl_preprocess import load_image
        pv = load_image(str(png), input_size=448, max_num=12, use_thumbnail=True).float().to(self.device)
        n = int(pv.shape[0])
        tpl = get_conv_template("internvl2_5")
        tpl.system_message = self.sysmsg
        tpl.append_message(tpl.roles[0], question_text(history, command))
        tpl.append_message(tpl.roles[1], None)
        query = tpl.get_prompt().replace("<image>", "<img>" + "<IMG_CONTEXT>" * 256 * n + "</img>", 1)
        self.tokenizer.padding_side = "left"
        inp = self.tokenizer([query], return_tensors="pt", padding="max_length", max_length=VLM_MAX_LENGTH)
        ids, mask = inp["input_ids"].to(self.device), inp["attention_mask"].to(self.device)
        pos = mask.long().cumsum(-1) - 1
        pos.masked_fill_(mask == 0, 1)
        out = self.vlm(pixel_values=pv, input_ids=ids, attention_mask=mask, position_ids=pos,
                       image_flags=torch.ones(n, dtype=torch.long, device=self.device),
                       output_hidden_states=True, return_dict=True)
        hidden = out.hidden_states[-1].float()
        if not torch.isfinite(hidden).all():
            raise RuntimeError("ReTranDrive VLM hidden state is non-finite")
        return hidden

    @torch.no_grad()
    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        hidden = self._hidden(inputs["front_png"], inputs["history"], inputs["command"])
        feats = {"image": inputs["image"].to(self.device), "ego_status": inputs["ego_status"].to(self.device),
                 "vlm_hidden_state": hidden, "scenario_token": ["range"]}
        torch.manual_seed(0)
        out = self.model(feats)
        return out["trajectory"].float().cpu(), {}

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=raw, dt=0.5, heading_source="model")

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, 1920)[None, :, None].repeat(1080, 0).repeat(3, 2).astype(np.uint8)
        ego = {"velocity": (0.0, 0.0), "acceleration": (0.0, 0.0), "command": [0.0, 1.0, 0.0, 0.0],
               "history": [[0.0, 0.0, 0.0]] * 4}
        traj, _ = self.forward(self.preprocess([{k: g for k in CAMS}], ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 1920x1080 x4 NAVSIM cameras, straight command, zero speed",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(x), 4) for x in traj[0, 0]],
                "last_pose": [round(float(x), 4) for x in traj[0, -1]],
                "command": legacy_single_command(traj)}
