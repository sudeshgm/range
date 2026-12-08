"""ReCogDrive-2B-RL (xiaomi-research/recogdrive, ICLR 2026): ReCogDrive-VLM-2B (InternVL3-2B, driving-pretrained)
+ the DiffGRPO-trained diffusion planner (DiT "small", DDIM 5 steps). NAVSIM v1 PDMS 90.8 (README).

Official inference path reproduced (scripts/evaluation/run_recogdrive_agent_pdm_score_evaluation_2b.sh):
  agent=recogdrive_agent cam_type=single cache_hidden_state=False vlm_type=internvl dit_type=small vlm_size=small
  sampling_method=ddim grpo=False
  ReCogDriveFeatureBuilder.compute_features (cache_hidden_state=False branch) -> preprocess() here:
    history_trajectory (4, 3)  ego_statuses[:4].ego_pose (current ego frame, oldest first)
    high_command_one_hot (4,)  driving_command [left, straight, right, unknown]
    status_feature (8,)        command(4), ego_velocity(2), ego_acceleration(2)
    image_path_tensor (L,)     ordinals of cameras[-1].cam_f0.image (the 1920x1080 front camera file)
  ReCogDriveAgent.forward (eval branch) -> forward() here runs the official method itself (its source, read from the
    pinned clone): load_image(path) (448 tiles, max 12 + thumbnail), the prompt with the 4 history poses and
    "[TURN LEFT | GO STRAIGHT | TURN RIGHT]", RecogDriveBackbone.forward (internvl2_5 template, PDM system message,
    left-padded to 2800 tokens), hidden_states[-1] -> ReCogDriveDiffusionPlanner.get_action -> pred_traj (1, 8, 3)
    x, y, heading in the NAVSIM ego frame, 0.5 s apart.
Deviations (all T4 constraints, none changes what the model sees):
  - VLM in FP32 (official: bf16), flash attention off (official: use_flash_attn=True). InternVLChatModel then uses
    its own non-flash path: eager LLM attention, plain ViT attention.
  - lm_head replaced by an empty projection unless RECOGDRIVE_KEEP_LM_HEAD=1: the agent reads only hidden_states[-1];
    the 2800 x 151682 FP32 logits (1.7 GB) are never used. Hidden states are unchanged.
  - torch.manual_seed(0) before each planner call (the DDIM start noise; the official eval does not seed). Same as
    the SGDrive adapter, so the sanity determinism test can pass.
  - @torch.compile on two DiT helpers becomes eager without a C compiler or with RECOGDRIVE_EAGER=1.
"""

from __future__ import annotations

import ast
import importlib.machinery
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import torch

import navsim_path
import registry
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("recogdrive")
REPO = SPEC.repo
REPO_SHA = SPEC.repo_sha
VLM_SOURCE, PLANNER_SOURCE = SPEC.weights
VLM_SUBDIR, PLANNER_SUBDIR = VLM_SOURCE.subdir, PLANNER_SOURCE.subdir  # under cache/weights
VLM_FILES = VLM_SOURCE.files
PLANNER_CKPT = PLANNER_SOURCE.files[0]  # ReCogDrive_Diffusion_Planner_2B_RL.ckpt
CAM_W, CAM_H = 1920, 1080  # NAVSIM cam_f0 file size; the registry renders it natively
AGENT_DIR = Path("navsim") / "agents" / "recogdrive"
# ReCogDrive internvl_chat/internvl_chat.txt pins transformers 4.37.2 / timm 0.9.12 / accelerate<1; diffusers unpinned
# (0.30.3, as SGDrive). tokenizers 0.15.2 (pin 0.15.1): the slow Qwen2Tokenizer (use_fast=False) never uses it.
# Installed with --no-deps into a private dir, so Kaggle's torch is never touched.
RC_PIP = ("transformers==4.37.2", "tokenizers==0.15.2", "huggingface_hub==0.24.7", "accelerate==0.34.2",
          "timm==0.9.12", "diffusers==0.30.3", "omegaconf==2.3.0", "antlr4-python3-runtime==4.9.3", "einops==0.6.1")
NAV_COMMANDS = ("turn left", "go straight", "turn right")  # ReCogDriveAgent.forward: navigation_commands
MAX_LENGTH = 2800  # RecogDriveBackbone.forward: padding="max_length", max_length=2800
SEED = 0
FEATURE_KEYS = ("history_trajectory", "high_command_one_hot", "status_feature", "image_path_tensor")


# ---------------------------------------------------------------- official source (read, never copied)

def ensure_repo(dest: Path) -> Path:
    if not (dest / AGENT_DIR / "recogdrive_agent.py").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", REPO, str(dest)])
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        run(["git", "fetch", "--depth", "1", "origin", REPO_SHA], cwd=dest)
        run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", REPO_SHA], cwd=dest)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        raise SystemExit(f"ReCogDrive HEAD {sha} is not {REPO_SHA}")
    return dest


def _defs(path: Path, names: tuple[str, ...], cls: str | None = None) -> list[ast.stmt]:
    """The named top-level functions (or methods of class `cls`) of an official file, decorators dropped."""
    tree = ast.parse(path.read_text(), filename=str(path))
    body = tree.body
    if cls is not None:
        body = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls).body
    keep = [n for n in body if isinstance(n, ast.FunctionDef) and n.name in names]
    if sorted(n.name for n in keep) != sorted(names):
        raise RuntimeError(f"{path}: expected {names}, found {[n.name for n in keep]}")
    for n in keep:
        n.decorator_list = []
    return keep


def official_functions(repo: Path) -> dict:
    """Official functions by their source in the pinned clone, exec'd in a small namespace (no nuplan / decord /
    omegaconf imports): the image loader, format_number, ReCogDriveAgent.forward and _decode_paths_from_tensor,
    and make_recogdrive_config. Needs torch, torchvision, PIL; transformers only for BatchFeature."""
    import math
    from typing import Any, Dict, List, Optional, Union

    import numpy as np
    import torchvision.transforms as T
    from PIL import Image
    from torchvision.transforms.functional import InterpolationMode

    agent_dir = repo / AGENT_DIR
    ns: dict = {"torch": torch, "np": np, "math": math, "T": T, "Image": Image, "InterpolationMode": InterpolationMode,
                "Any": Any, "Dict": Dict, "List": List, "Optional": Optional, "Union": Union,
                "IMAGENET_MEAN": (0.485, 0.456, 0.406), "IMAGENET_STD": (0.229, 0.224, 0.225)}
    try:
        from transformers.feature_extraction_utils import BatchFeature
    except ImportError:  # CPU tests without transformers: the agent forward only builds a mapping for the planner
        class BatchFeature(dict):
            def __getattr__(self, key):
                try:
                    return self[key]
                except KeyError as exc:
                    raise AttributeError(key) from exc
    ns["BatchFeature"] = BatchFeature
    parts = (
        _defs(agent_dir / "utils" / "internvl_preprocess.py",
              ("build_transform", "find_closest_aspect_ratio", "dynamic_preprocess", "load_image")),
        _defs(agent_dir / "utils" / "utils.py", ("format_number",)),
        _defs(agent_dir / "recogdrive_agent.py", ("forward", "_decode_paths_from_tensor"), cls="ReCogDriveAgent"),
    )
    mean_std = ast.parse("IMAGENET_MEAN = (0.485, 0.456, 0.406)\nIMAGENET_STD = (0.229, 0.224, 0.225)").body
    src = (agent_dir / "utils" / "internvl_preprocess.py").read_text()
    if "IMAGENET_MEAN = (0.485, 0.456, 0.406)" not in src or "IMAGENET_STD = (0.229, 0.224, 0.225)" not in src:
        raise RuntimeError("internvl_preprocess.py normalisation constants changed")
    for body in (mean_std, *parts):
        exec(compile(ast.fix_missing_locations(ast.Module(body=list(body), type_ignores=[])),  # noqa: S102
                     str(agent_dir), "exec"), ns)
    # make_recogdrive_config needs the planner config class (imported later, on the GPU path only)
    ns["_make_config_src"] = ast.Module(body=_defs(agent_dir / "recogdrive_agent.py", ("make_recogdrive_config",)),
                                        type_ignores=[])
    return ns


def make_config(ns: dict, config_cls):
    """Official make_recogdrive_config('small', action_dim=3, action_horizon=8, input_embedding_dim=384,
    sampling_method='ddim', grpo=False), as ReCogDriveAgent.__init__ calls it, then cfg.vlm_size = 'small'."""
    local = dict(ns, ReCogDriveDiffusionPlannerConfig=config_cls)
    exec(compile(ast.fix_missing_locations(ns["_make_config_src"]), "make_recogdrive_config", "exec"), local)  # noqa: S102
    cfg = local["make_recogdrive_config"]("small", action_dim=3, action_horizon=8, grpo=False, input_embedding_dim=384,
                                          sampling_method="ddim")
    cfg.vlm_size = "small"
    return cfg


def official_agent_class(ns: dict) -> type:
    """A torch Module whose forward / _decode_paths_from_tensor are the official ReCogDriveAgent methods, with the
    attributes the eval branch reads (no-cache mode, no GRPO, eval())."""

    class OfficialReCogDriveAgent(torch.nn.Module):
        def __init__(self, backbone, action_head):
            super().__init__()
            self.backbone = backbone
            self.action_head = action_head
            self.cache_hidden_state = False
            self.grpo = False
            self.grpo_bc_coeff = 0.1
            self.eval()

    OfficialReCogDriveAgent.forward = ns["forward"]
    OfficialReCogDriveAgent._decode_paths_from_tensor = staticmethod(ns["_decode_paths_from_tensor"])
    return OfficialReCogDriveAgent


# ---------------------------------------------------------------- preprocess (ReCogDriveFeatureBuilder, no-cache)

def features_from_ego(image_path: Path, ego: dict) -> dict:
    """ReCogDriveFeatureBuilder.compute_features with cache_hidden_state=False, plus the batch dim
    (compute_trajectory: v.unsqueeze(0)). ego["history"]: 4 ego poses in the current ego frame, current last."""
    command = [float(c) for c in ego["command"]]
    if len(command) != 4 or sorted(command) != [0.0, 0.0, 0.0, 1.0] or command[3] == 1.0:
        # The official eval forward indexes ['turn left', 'go straight', 'turn right'] with argmax: UNKNOWN would
        # crash it. route.py never emits UNKNOWN; refuse rather than invent a command.
        raise ValueError(f"ReCogDrive needs a LEFT/STRAIGHT/RIGHT one-hot, got {command}")
    history = torch.tensor([[float(v) for v in pose] for pose in ego["history"]], dtype=torch.float32)
    if history.shape != (4, 3):
        raise ValueError(f"ReCogDrive needs 4 history poses (x, y, heading), got {tuple(history.shape)}")
    one_hot = torch.tensor(command, dtype=torch.float32)
    status = torch.cat([one_hot.clone(), torch.tensor(ego["velocity"], dtype=torch.float32),
                        torch.tensor(ego["acceleration"], dtype=torch.float32)], dim=-1)
    path = torch.tensor([ord(ch) for ch in str(image_path)], dtype=torch.long)
    return {"history_trajectory": history[None], "high_command_one_hot": one_hot[None],
            "status_feature": status[None], "image_path_tensor": path[None]}


def question_text(history: torch.Tensor, command_one_hot: torch.Tensor, format_number) -> str:
    """The prompt ReCogDriveAgent.forward builds for one sample (history (4, 3), command (4,)). Used for the log and
    the tests; the GPU path runs the official forward itself, which builds the same string."""
    command = NAV_COMMANDS[int(torch.argmax(command_one_hot).item())]
    history_str = " ".join(
        f"   - t-{3 - j}: ({format_number(history[j, 0].item())}, {format_number(history[j, 1].item())}, "
        f"{format_number(history[j, 2].item())})" for j in range(history.shape[0]))
    prompt = ("<image>\nAs an autonomous driving system, predict the vehicle's trajectory based on:\n"
              "1. Visual perception from front camera view\n"
              f"2. Historical motion context (last 4 timesteps):{history_str}\n"
              f"3. Active navigation command: [{command.upper()}]")
    output_requirements = ("\nOutput requirements:\n- Predict 8 future trajectory points\n"
                           "- Each point format: (x:float, y:float, heading:float)\n"
                           "- Use [PT, ...] to encapsulate the trajectory\n"
                           "- Maintain numerical precision to 2 decimal places")
    return f"{prompt}{output_requirements}"


def format_number(n, decimal_places=2):
    """utils/utils.py format_number (test_recogdrive.py checks it equals the official one)."""
    return f"{n:+.{decimal_places}f}" if abs(round(n, decimal_places)) > 1e-2 else "0.0"


# ---------------------------------------------------------------- GPU setup / load

def rc_weights(cache: Path) -> tuple[Path, Path]:
    """Files from `ROVER=recogdrive bash download_weights.sh`. Never downloaded here."""
    root = cache / "weights"
    vlm = root / VLM_SUBDIR
    ckpt = root / PLANNER_SUBDIR / PLANNER_CKPT
    need = [vlm / f for f in VLM_FILES] + [ckpt]
    missing = [str(p) for p in need if not p.is_file() or p.stat().st_size == 0]
    if missing:
        raise FileNotFoundError(f"ReCogDrive weight missing: {missing}. Run ROVER=recogdrive bash "
                                "gpu_jobs/mars-three/download_weights.sh first. No command invented.")
    return vlm, ckpt


def ensure_deps(cache: Path) -> dict:
    torch_before = torch.__version__
    target = cache / "rcdeps"
    stamp = target / ".range_rcdeps"
    if not stamp.exists() or stamp.read_text() != "\n".join(RC_PIP):
        if target.exists():
            subprocess.check_call(["rm", "-rf", str(target)])
        target.mkdir(parents=True)
        run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--target", str(target), *RC_PIP])
        stamp.write_text("\n".join(RC_PIP))
    for name in [m for m in sys.modules if m.split(".")[0] in
                 {"transformers", "tokenizers", "huggingface_hub", "accelerate", "timm", "diffusers", "omegaconf"}]:
        del sys.modules[name]
    sys.path.insert(0, str(target))
    if "decord" not in sys.modules:
        try:
            import decord  # noqa: F401
        except Exception:  # noqa: BLE001 - internvl_preprocess imports decord for video only
            mod = types.ModuleType("decord")

            def _no_video(*_a, **_k):
                raise RuntimeError("decord is not installed; the ReCogDrive image path does not need it")

            mod.VideoReader, mod.cpu = _no_video, _no_video
            mod.__spec__ = importlib.machinery.ModuleSpec("decord", None)
            sys.modules["decord"] = mod
    import diffusers
    import timm
    import transformers

    if transformers.__version__ != "4.37.2":
        raise RuntimeError(f"transformers {transformers.__version__} loaded from {transformers.__file__}, need 4.37.2")
    if torch.__version__ != torch_before:
        raise RuntimeError(f"torch changed {torch_before} -> {torch.__version__}; refusing")
    return {"torch": torch.__version__, "transformers": transformers.__version__, "timm": timm.__version__,
            "diffusers": diffusers.__version__}


def rc_dtype() -> torch.dtype:
    choice = os.environ.get("RECOGDRIVE_DTYPE", "fp32").lower()
    if choice not in {"fp32", "fp16"}:
        raise SystemExit("RECOGDRIVE_DTYPE must be fp32 or fp16 (no bf16 on a T4)")
    return torch.float32 if choice == "fp32" else torch.float16


def compile_mode() -> str:
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc and os.environ.get("RECOGDRIVE_EAGER", "0") != "1":
        import torch._dynamo

        torch._dynamo.config.suppress_errors = True
        return f"torch.compile ({Path(cc).name}), eager on compile error"
    return "eager (no C compiler)" if not cc else "eager (RECOGDRIVE_EAGER=1)"


def load_planner(ckpt_path: Path, ns: dict, device: str):
    """ReCogDriveAgent(dit_type='small', vlm_size='small', sampling_method='ddim', grpo=False).action_head with every
    tensor from the checkpoint (official initialize() filters by name; this one is strict)."""
    mode = compile_mode()
    compile_fn = torch.compile
    if mode.startswith("eager"):
        torch.compile = lambda model=None, **_kw: model if model is not None else (lambda fn: fn)
    try:
        from navsim.agents.recogdrive.recogdrive_diffusion_planner import (
            ReCogDriveDiffusionPlanner,
            ReCogDriveDiffusionPlannerConfig,
        )
    finally:
        torch.compile = compile_fn
    planner = ReCogDriveDiffusionPlanner(make_config(ns, ReCogDriveDiffusionPlannerConfig))
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = blob["state_dict"]
    prefix = "agent.action_head."
    state = {k[len(prefix):]: v for k, v in raw.items() if k.startswith(prefix)}
    own = planner.state_dict()
    missing = [k for k in own if k not in state]
    mismatched = [k for k in own if k in state and tuple(state[k].shape) != tuple(own[k].shape)]
    # The RL checkpoint also stores the frozen GRPO reference policy (old_policy.*, 347 tensors), which the eval
    # planner (grpo=False) does not build.
    extra = [k for k in state if k not in own]
    unexpected = [k for k in extra if not k.startswith("old_policy.")]
    other = [k for k in raw if not k.startswith(prefix)]
    if missing or mismatched or unexpected or other:
        raise RuntimeError(f"{ckpt_path.name} does not match ReCogDriveDiffusionPlanner: missing {missing[:8]}, "
                           f"mismatched {mismatched[:8]}, unexpected {unexpected[:8]}, non-planner {other[:8]}")
    planner.load_state_dict({k: state[k] for k in own}, strict=True)
    planner.to(device).eval()  # FP32, like the official eval (ReCogDriveDiffusionPlanner(cfg).cuda(), no autocast)
    return planner, {"weights_matched": f"{len(own)}/{len(own)}", "skipped": len(extra),
                     "skipped_old_policy": sum(k.startswith("old_policy.") for k in extra), "compile": mode,
                     "ckpt_epoch": blob.get("epoch"), "ckpt_global_step": blob.get("global_step"),
                     "pytorch_lightning_version": blob.get("pytorch-lightning_version")}


class _CountingTokenizer:
    """Forwards everything to the official tokenizer; remembers the real (unpadded) prompt length of the last call."""

    def __init__(self, tok):
        self.__dict__["_tok"] = tok
        self.__dict__["last_tokens"] = None

    def __call__(self, *args, **kwargs):
        out = self._tok(*args, **kwargs)
        self.__dict__["last_tokens"] = int(out["attention_mask"].sum().item())
        return out

    def __getattr__(self, name):
        return getattr(self._tok, name)

    def __setattr__(self, name, value):
        setattr(self._tok, name, value)


def load_vlm(vlm_dir: Path, dtype: torch.dtype, device: str):
    """RecogDriveBackbone(model_type='internvl', checkpoint_path=vlm_dir) with bf16 -> fp32 and flash off, plus a
    strict key check. Returns the official backbone object (its forward is used unchanged)."""
    from navsim.agents.recogdrive.recogdrive_backbone import RecogDriveBackbone
    from transformers import AutoModel, AutoTokenizer

    model, info = AutoModel.from_pretrained(str(vlm_dir), torch_dtype=dtype, low_cpu_mem_usage=True,
                                            trust_remote_code=True, use_flash_attn=False, device_map=device,
                                            output_loading_info=True)
    bad = {k: (info.get(k) or [])[:8] for k in ("missing_keys", "unexpected_keys", "mismatched_keys")}
    if any(bad.values()):
        raise RuntimeError(f"ReCogDrive-VLM-2B model.safetensors does not match InternVLChatModel: {bad}")
    total = len(model.state_dict())
    model.eval()
    attn = model.language_model.config._attn_implementation
    vit_flash = any(getattr(m, "use_flash_attn", False) for m in model.vision_model.modules())
    if attn == "flash_attention_2" or vit_flash:
        raise RuntimeError(f"flash attention still on (llm {attn}, vit {vit_flash}); a T4 cannot run it")
    lm_head = "kept"
    if os.environ.get("RECOGDRIVE_KEEP_LM_HEAD", "0") != "1":
        class NoLogits(torch.nn.Module):
            def forward(self, hidden):
                return hidden[..., :0]

        model.language_model.lm_head = NoLogits()
        lm_head = "dropped (agent reads hidden_states[-1] only)"
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    tokenizer = AutoTokenizer.from_pretrained(str(vlm_dir), trust_remote_code=True, use_fast=False)
    backbone = RecogDriveBackbone.__new__(RecogDriveBackbone)
    torch.nn.Module.__init__(backbone)
    backbone.model = model
    backbone.tokenizer = _CountingTokenizer(tokenizer)
    backbone.model_type = "internvl"
    backbone.device = device
    backbone._configure_internvl()  # official: system message + IMG_CONTEXT id
    backbone.num_image_token = 256
    if model.num_image_token != backbone.num_image_token:
        raise RuntimeError(f"num_image_token {model.num_image_token} != 256")
    if backbone.img_context_token_id in (None, tokenizer.unk_token_id):
        raise RuntimeError("tokenizer has no <IMG_CONTEXT> id")
    return backbone, {"weights_matched": f"{total}/{total}", "llm_attn": attn, "vit_flash": vit_flash,
                      "lm_head": lm_head, "dtype": str(dtype).replace("torch.", "")}


class RecogdriveAdapter(Adapter):
    def prepare_preprocess(self) -> None:
        self.frame_dir = self.cache / "mars" / "recogdrive_frames"

    def setup(self) -> None:
        self.vlm_dir, self.ckpt = rc_weights(self.cache)
        if not torch.cuda.is_available():
            raise RuntimeError("ReCogDrive needs the T4 (about 11 GB in fp32); the official forward calls .cuda()")
        torch.backends.cuda.enable_flash_sdp(False)
        os.environ.setdefault("MPLBACKEND", "Agg")
        self.versions = ensure_deps(self.cache)
        self.repo = ensure_repo(self.cache / "ReCogDrive")
        navsim_path.use_navsim(self.repo)
        navsim_path.stub_navsim_for_sg()  # same five training-only scoring imports as the SGDrive planner

    def load(self) -> None:
        self.prepare_preprocess()
        self.ns = official_functions(self.repo)
        dtype = rc_dtype()
        backbone, vinfo = load_vlm(self.vlm_dir, dtype, "cuda")
        planner, pinfo = load_planner(self.ckpt, self.ns, "cuda")
        self.agent = official_agent_class(self.ns)(backbone, planner)
        self.device = "cuda"
        matched = {"vlm": vinfo["weights_matched"], "planner": pinfo["weights_matched"]}
        self.info = {"vlm": f"{VLM_SOURCE.repo} model.safetensors (InternVLChatModel)",
                     "checkpoint": f"{PLANNER_SOURCE.repo} {PLANNER_CKPT}", "repo_sha": REPO_SHA,
                     "weights_matched": matched, "device": f"cuda {vinfo['dtype']}, llm {vinfo['llm_attn']}, flash off",
                     "lm_head": vinfo["lm_head"], "deps": self.versions,
                     "planner": {"dit": "small", "sampling": "ddim 5 steps", "seed": SEED, **pinfo}}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        from PIL import Image

        img = frames[-1]["cam_f0"]
        if img.shape != (CAM_H, CAM_W, 3):
            raise ValueError(f"ReCogDrive cam_f0 must be {CAM_W}x{CAM_H} (NAVSIM file size), got {img.shape}")
        self.frame_dir.mkdir(parents=True, exist_ok=True)
        path = self.frame_dir / "cam_f0.png"
        Image.fromarray(img).save(path)
        feats = features_from_ego(path, ego)
        question = question_text(feats["history_trajectory"][0], feats["high_command_one_hot"][0], format_number)
        return {**feats, "frame": path, "ego": ego, "question": question}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        features = {k: inputs[k].clone() for k in FEATURE_KEYS}  # the official forward moves them in place
        torch.manual_seed(SEED)
        with torch.no_grad():
            pred = self.agent(features)
        trajectory = pred["pred_traj"].detach().float().cpu()
        if tuple(trajectory.shape) != (1, 8, 3):
            raise RuntimeError(f"ReCogDrive pred_traj shape {tuple(trajectory.shape)} is not (1, 8, 3)")
        if not torch.isfinite(trajectory).all():
            raise RuntimeError("ReCogDrive trajectory has non-finite values (try RECOGDRIVE_DTYPE=fp32)")
        tok = getattr(self.agent.backbone, "tokenizer", None)
        return trajectory, {"prompt_tokens": getattr(tok, "last_tokens", None), "seed": SEED}

    def single(self) -> dict:
        """MODE=single: one forward on a gray-gradient 1920x1080 front camera, straight command, zero speed."""
        import numpy as np

        self.open()
        column = np.linspace(0.2 * 255, 0.8 * 255, CAM_H).round().astype(np.uint8)
        frame = {"cam_f0": np.repeat(np.repeat(column[:, None, None], CAM_W, 1), 3, 2)}
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [0.0, 0.0], "acceleration": [0.0, 0.0],
               "history": [[0.0, 0.0, 0.0]] * 4}
        trajectory, extra = self.forward(self.preprocess([frame], ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 1920x1080 front cam, straight command, zero speed, zero history",
                **extra, "poses": int(trajectory.shape[1]),
                "first_pose": [round(float(x), 4) for x in trajectory[0, 0]],
                "last_pose": [round(float(x), 4) for x in trajectory[0, -1]],
                "command": legacy_single_command(trajectory)}
