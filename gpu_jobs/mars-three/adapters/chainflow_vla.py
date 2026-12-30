"""ChainFlow-VLA (AFARI-Research/ChainFlow-VLA @0f3565f6, NeurIPS 2026; arXiv 2605.23270), camera only, NAVSIM v1.

Checkpoint weights/stage_2/stage2_navtrainval_9485.ckpt (HF AFARI-Research/ChainFlow-VLA, 569,006,258 B, sha256
054df427..., 843 tensors, 62.7M FP32 params): Stage 2 (Chain AR proposals + VLM-conditioned residual DDIM refiner +
PDM-sub-score scorer), trainval 103k, README PDMS 94.85. Every tensor loads strictly into ChainFlowVLAModel.

Official inference path:
  ChainFlowVLAFeatureBuilder: cameras[-1] in the order cam_f0, cam_b0, cam_l0, cam_r0 (config cam_f0/l0/r0/b0 = [3]),
    each PIL-resized to image_size [1148, 672], float32 / 255, ImageNet mean / std -> (1, 4, 3, 672, 1148).
    ego_status (1, frames, 11) = ego_pose(3), velocity(2), acceleration(2), driving_command(4); full_history_status
    false, so only the last frame is read, whose pose is (0, 0, 0).
  VLM hidden state: the released evaluation reads a cached InternVL last_hidden_state per NAVSIM token
    (InternVLHiddenStateFeatureBuilder, cache_hidden_state=True). Closed loop has no cache, so the same official
    computation runs online: cam_f0 file -> hf_internvl_load_image (448, max 12 patches, thumbnail), the prompt with the
    4 history ego poses and [TURN LEFT | GO STRAIGHT | TURN RIGHT], internvl2_5 template + PDM system message, left
    padded to 2800, hidden_states[-1] (1, 2800, 1536) -> float32. The VLM is the one the cache script names:
    owl10/ReCogDrive-VLM-2B (the same files as the recogdrive rover).
  ChainFlowVLAModel.forward: AR proposals -> 12-step DDIM residual refinement conditioned on the VLM hidden state and
    ego status[3:] -> scorer; trajectory = proposal with argmax pdm_score. 8 poses (x, y, heading), 0.5 s, NAVSIM ego.
Fairness: cameras + own velocity / acceleration + 4 own history poses + the turn command. No LiDAR (lidar_pc: []), no
target / goal / route point, no centreline.

Deviations (none changes a weight):
  - The four cameras are rendered at the native NAVSIM 1920x1080 and the planner images are PIL-resized to 1148x672 in
    preprocess, exactly as the official builder resizes the 1920x1080 files; the VLM reads the native cam_f0 PNG.
  - VLM: FP32 on CPU and CUDA (official bf16), as in recogdrive; use_flash_attn=False (official True): eager LLM
    and plain ViT attention. FP16 gave non-finite hidden states on both CPU and CUDA.
  - lm_head dropped (only hidden_states[-1] is read; saves the 2800 x vocab logits).
  - The official eval seeds the DDIM start noise from the NAVSIM scenario token (stable_seed(token, 27)). A closed-loop
    call has no token, so a fixed token "range" is passed: deterministic, independent of the scene.
  - timm's DINOv2 download skipped (pretrained=False): the checkpoint holds the whole ViT. pytorch_lightning stubbed
    (pylogger only). Config read with PyYAML into an attribute dict (no OmegaConf / Hydra).
  - Extra deps (transformers 4.47.1, timm 1.0.15, diffusers, ...) go into cache/pydeps/chainflow_vla; torch / numpy
    are never touched.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import torch

import navsim_path
import registry
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("chainflow_vla")
REPO = SPEC.repo
REPO_SHA = SPEC.repo_sha
CKPT_SOURCE, VLM_SOURCE = SPEC.weights
CKPT_REL = CKPT_SOURCE.files[0]  # weights/stage_2/stage2_navtrainval_9485.ckpt
CKPT_BYTES = 569_006_258
CKPT_SHA256 = dict(CKPT_SOURCE.known_sha256)[CKPT_REL]
VLM_SHA256 = dict(VLM_SOURCE.known_sha256)
CAMS = tuple(c.name for c in SPEC.cams)  # cam_f0, cam_b0, cam_l0, cam_r0
NATIVE_W, NATIVE_H = 1920, 1080
IMG_W, IMG_H = 1148, 672
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CONFIG_FILE = Path("navsim") / "planning" / "script" / "config" / "common" / "agent" / "chainflow_vla_stage2.yaml"
MODEL_FILE = Path("navsim") / "agents" / "chainflow_vla" / "chainflow_vla_model.py"
CKPT_PREFIX = "_chainflow_vla_model."
WEIGHTS_EXPECTED = 843
VLM_TENSORS = 685
STATUS_DIM = 11
POSES = 8
VLM_MAX_LENGTH = 2800
SCENARIO_TOKEN = "range"
NAV_COMMANDS = ("turn left", "go straight", "turn right")
DEPS = ("transformers==4.47.1", "tokenizers==0.21.4", "huggingface_hub==0.30.2", "timm==1.0.15", "einops==0.6.1",
        "diffusers==0.30.3", "safetensors==0.5.3", "accelerate==1.5.2", "pyyaml==6.0.2", "regex", "tqdm", "requests",
        "filelock", "packaging", "importlib_metadata", "zipp", "urllib3", "charset_normalizer", "idna", "certifi")
DEPS_SENTINEL = ".range_chainflow_deps"


class AttrDict(dict):
    def __init__(self, data: dict) -> None:
        super().__init__({k: AttrDict(v) if isinstance(v, dict) else v for k, v in data.items()})

    def __getattr__(self, key: str):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


# ---------------------------------------------------------------- deps, repo, weights

def ensure_deps(deps_dir: Path) -> dict:
    deps_dir = Path(deps_dir).resolve()
    sentinel = deps_dir / DEPS_SENTINEL
    before = torch.__version__
    if not sentinel.is_file():
        deps_dir.mkdir(parents=True, exist_ok=True)
        installed = False
        if importlib.util.find_spec("pip") is not None:
            installed = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps",
                                        "--target", str(deps_dir), *DEPS]).returncode == 0
        if not installed and shutil.which("uv") is not None:
            run(["uv", "pip", "install", "--python", sys.executable, "--no-deps", "--target", str(deps_dir), *DEPS])
            installed = True
        if not installed:
            raise RuntimeError("chainflow_vla: could not install isolated deps with pip or uv")
        sentinel.write_text(" ".join(DEPS) + "\n")
    if torch.__version__ != before:
        raise RuntimeError("chainflow_vla: torch changed while installing deps")
    s = str(deps_dir)
    if s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)
    for name in [m for m in sys.modules if m.split(".")[0] in
                 {"transformers", "tokenizers", "huggingface_hub", "timm", "einops", "diffusers", "safetensors",
                  "accelerate"}]:
        mod_file = getattr(sys.modules[name], "__file__", None) or ""
        if not mod_file.startswith(s):
            del sys.modules[name]
    import diffusers
    import timm
    import transformers

    if transformers.__version__ != "4.47.1":
        raise RuntimeError(f"chainflow_vla: transformers {transformers.__version__} from {transformers.__file__}")
    try:
        import pytorch_lightning  # noqa: F401
    except ImportError:
        pkg = types.ModuleType("pytorch_lightning")
        pkg.__path__ = []
        util = types.ModuleType("pytorch_lightning.utilities")
        util.rank_zero_only = lambda fn: fn
        sys.modules["pytorch_lightning"] = pkg
        sys.modules["pytorch_lightning.utilities"] = util
        pkg.utilities = util
    return {"torch": torch.__version__, "transformers": transformers.__version__, "timm": timm.__version__,
            "diffusers": diffusers.__version__, "deps_dir": s}


def ensure_repo(dest: Path) -> Path:
    if not (dest / MODEL_FILE).exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--quiet", "--filter=blob:none", "--sparse", REPO, str(dest)])
        run(["git", "sparse-checkout", "set", "navsim"], cwd=dest)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        run(["git", "fetch", "--quiet", "--depth", "1", "origin", REPO_SHA], cwd=dest)
        run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", REPO_SHA], cwd=dest)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        raise SystemExit(f"ChainFlow-VLA HEAD {sha} is not {REPO_SHA}")
    return dest


def sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_weights(root: Path, check_sha: bool = False) -> tuple[Path, Path]:
    ckpt = root / CKPT_SOURCE.subdir / CKPT_REL
    vlm = root / VLM_SOURCE.subdir
    missing = [str(p) for p in [ckpt, *(vlm / f for f in VLM_SOURCE.files)] if not p.is_file() or p.stat().st_size == 0]
    if missing:
        raise FileNotFoundError(f"ChainFlow-VLA weight missing: {missing}. Run ROVER=chainflow_vla bash "
                                "gpu_jobs/mars-three/download_weights.sh first.")
    if ckpt.stat().st_size != CKPT_BYTES:
        raise RuntimeError(f"{ckpt} is {ckpt.stat().st_size} B, expected {CKPT_BYTES}")
    if check_sha:
        if sha256_file(ckpt) != CKPT_SHA256:
            raise RuntimeError(f"{ckpt} sha256 mismatch")
        for f, digest in VLM_SHA256.items():
            if sha256_file(vlm / f) != digest:
                raise RuntimeError(f"{vlm / f} sha256 mismatch")
    return ckpt, vlm


# ---------------------------------------------------------------- model

@contextlib.contextmanager
def no_pretrained_download():
    import timm

    real = timm.create_model

    def create_model(name, *args, **kwargs):
        kwargs["pretrained"] = False
        return real(name[len("timm/"):] if name.startswith("timm/") else name, *args, **kwargs)

    timm.create_model = create_model
    try:
        yield
    finally:
        timm.create_model = real


def read_config(repo: Path) -> AttrDict:
    import yaml

    return AttrDict(yaml.safe_load((repo / CONFIG_FILE).read_text())["config"])


def load_planner(repo: Path, ckpt_path: Path) -> tuple[torch.nn.Module, dict]:
    navsim_path.use_navsim(repo)
    config = read_config(repo)
    from navsim.agents.chainflow_vla.chainflow_vla_model import ChainFlowVLAModel

    with no_pretrained_download():
        model = ChainFlowVLAModel(config)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = blob["state_dict"]
    state = {k[len(CKPT_PREFIX):]: v for k, v in raw.items() if k.startswith(CKPT_PREFIX)}
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in raw if not k.startswith(CKPT_PREFIX)] + [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if missing or unexpected or wrong or len(state) != WEIGHTS_EXPECTED or len(own) != WEIGHTS_EXPECTED:
        raise RuntimeError(f"ChainFlow-VLA checkpoint matched badly: {len(state)} tensors, missing {len(missing)} "
                           f"{missing[:6]}, unexpected {len(unexpected)} {unexpected[:6]}, wrong shape {len(wrong)}")
    model.load_state_dict(state, strict=True)
    model.float().eval()
    if model.num_cams != 4 or model.num_lidar != 0 or not model._use_diffusion_decoder:
        raise RuntimeError("ChainFlow-VLA config is not the camera-only 4-camera stage-2 model")
    dd = model.trajectory_decoder.diffusion_decoder
    info = {"planner_weights_matched": f"{len(state)}/{len(own)}", "checkpoint_tensors": len(raw),
            "planner_params": int(sum(p.numel() for p in model.parameters())),
            "diffusion": f"{dd._diffusion_type} {dd._num_inference_steps} steps, eval noise seed {dd._eval_noise_seed}",
            "ckpt_epoch": blob.get("epoch"), "ckpt_global_step": blob.get("global_step")}
    return model, info


def system_message(repo: Path) -> str:
    """internvl_agent.system_message, read from the pinned source (the module imports lmdeploy at top level)."""
    tree = ast.parse((repo / "navsim" / "agents" / "internvl_agent.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "system_message":
            return ast.literal_eval(node.value)
    raise RuntimeError("internvl_agent.py has no system_message")


def load_vlm(vlm_dir: Path, dtype: torch.dtype):
    from transformers import AutoModel, AutoTokenizer

    model, info = AutoModel.from_pretrained(str(vlm_dir), torch_dtype=dtype, low_cpu_mem_usage=True,
                                            trust_remote_code=True, use_flash_attn=False, output_loading_info=True)
    bad = {k: (info.get(k) or [])[:8] for k in ("missing_keys", "unexpected_keys", "mismatched_keys")}
    if any(bad.values()):
        raise RuntimeError(f"ReCogDrive-VLM-2B does not match InternVLChatModel: {bad}")
    total = len(model.state_dict())
    if total != VLM_TENSORS:
        raise RuntimeError(f"VLM has {total} tensors, expected {VLM_TENSORS}")
    model.eval()
    attn = model.language_model.config._attn_implementation
    if attn == "flash_attention_2" or any(getattr(m, "use_flash_attn", False) for m in model.vision_model.modules()):
        raise RuntimeError(f"flash attention on (llm {attn})")

    class NoLogits(torch.nn.Module):
        def forward(self, hidden):
            return hidden[..., :0]

    model.language_model.lm_head = NoLogits()
    tokenizer = AutoTokenizer.from_pretrained(str(vlm_dir), trust_remote_code=True, use_fast=False)
    model.img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
    return model, tokenizer, {"vlm_weights_matched": f"{total}/{total}", "vlm_llm_attn": attn,
                              "vlm_dtype": str(dtype).replace("torch.", "")}


def _fmt(n: float) -> str:
    """internvl_agent._format_number_hf_cache."""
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


def vlm_hidden_state(repo: Path, vlm, tokenizer, png: Path, history, command) -> tuple[torch.Tensor, dict]:
    from navsim.agents.chainflow_vla.encoders.vlm.utils.conversation import get_conv_template
    from navsim.agents.chainflow_vla.encoders.vlm.utils.internvl_preprocess import load_image

    device = next(vlm.parameters()).device
    dtype = next(vlm.parameters()).dtype
    pixel_values = load_image(str(png), input_size=448, max_num=12, use_thumbnail=True)
    num_patches = int(pixel_values.shape[0])
    template = get_conv_template("internvl2_5")
    template.system_message = system_message(repo)
    template.append_message(template.roles[0], question_text(history, command))
    template.append_message(template.roles[1], None)
    query = template.get_prompt().replace("<image>", "<img>" + "<IMG_CONTEXT>" * 256 * num_patches + "</img>", 1)
    tokenizer.padding_side = "left"
    inputs = tokenizer([query], return_tensors="pt", padding="max_length", max_length=VLM_MAX_LENGTH)
    ids, mask = inputs["input_ids"].to(device), inputs["attention_mask"].to(device)
    position_ids = mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(mask == 0, 1)
    with torch.no_grad():
        out = vlm(pixel_values=pixel_values.to(device=device, dtype=dtype), input_ids=ids, attention_mask=mask,
                  position_ids=position_ids, image_flags=torch.ones(num_patches, dtype=torch.long, device=device),
                  output_hidden_states=True, return_dict=True)
    hidden = out.hidden_states[-1].float()
    if hidden.shape[1:] != (VLM_MAX_LENGTH, 1536) or not torch.isfinite(hidden).all():
        raise RuntimeError(f"VLM hidden state {tuple(hidden.shape)} or non-finite")
    return hidden, {"vlm_patches": num_patches, "vlm_tokens": int(mask.sum())}


# ---------------------------------------------------------------- inputs

def image_tensor(images: list[np.ndarray]) -> torch.Tensor:
    """Native 1920x1080 RGB -> PIL resize (1148, 672) -> (1, 4, 3, 672, 1148) ImageNet-normalised (feature builder)."""
    from PIL import Image

    if len(images) != len(CAMS):
        raise ValueError(f"{len(images)} images, expected {len(CAMS)}")
    arrs = []
    for name, im in zip(CAMS, images):
        if im.shape != (NATIVE_H, NATIVE_W, 3) or im.dtype != np.uint8:
            raise ValueError(f"{name}: {im.shape} {im.dtype}, expected ({NATIVE_H}, {NATIVE_W}, 3) uint8")
        small = np.asarray(Image.fromarray(im).resize((IMG_W, IMG_H)), dtype=np.float32) / 255.0
        arrs.append(((small - MEAN) / STD).transpose(2, 0, 1))
    return torch.from_numpy(np.stack(arrs).astype(np.float32))[None]


def status_tensor(velocity, acceleration, command) -> torch.Tensor:
    vec = torch.tensor([0.0, 0.0, 0.0, *[float(v) for v in velocity], *[float(a) for a in acceleration],
                        *[float(c) for c in command]], dtype=torch.float32)
    if vec.numel() != STATUS_DIM:
        raise ValueError(f"status has {vec.numel()} values, expected {STATUS_DIM}")
    return vec[None, None]


def forward(repo: Path, model, vlm, tokenizer, inputs: dict) -> tuple[torch.Tensor, dict]:
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    hidden, extra = vlm_hidden_state(repo, vlm, tokenizer, inputs["front_png"], inputs["history"], inputs["command"])
    feats = {"image": inputs["image"].to(device), "ego_status": inputs["ego_status"].to(device),
             "vlm_hidden_state": hidden.to(device), "scenario_token": [SCENARIO_TOKEN]}
    with torch.no_grad():
        out = model(feats)
    trajectory = out["trajectory"].detach().float().cpu()
    if trajectory.shape != (1, POSES, 3) or not torch.isfinite(trajectory).all():
        raise RuntimeError(f"ChainFlow-VLA trajectory {tuple(trajectory.shape)} or non-finite")
    score = out["pdm_score"].detach().float().cpu()
    extra.update({"picked_proposal": int(score.argmax(dim=1)[0]), "pdm_score_max": round(float(score.max()), 4)})
    if cuda:
        extra["cuda_max_mem_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
    return trajectory, extra


class ChainflowVLAAdapter(Adapter):
    def prepare_preprocess(self) -> None:
        self.frame_dir = self.cache / "mars" / "chainflow_vla_frames"

    def setup(self) -> None:
        self.prepare_preprocess()
        self.deps = ensure_deps(self.cache / "pydeps" / self.rover)
        self.repo = ensure_repo(self.cache / "ChainFlow-VLA")
        self.ckpt, self.vlm_dir = ensure_weights(self.cache / "weights")

    def load(self) -> None:
        self.model, info = load_planner(self.repo, self.ckpt)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float32  # FP16 overflows to non-finite hidden states; same FP32 as recogdrive
        self.vlm, self.tokenizer, vinfo = load_vlm(self.vlm_dir, dtype)
        self.model.to(self.device)
        self.vlm.to(self.device)
        self.info = {**info, **vinfo, **self.deps, "checkpoint": CKPT_REL, "repo_sha": REPO_SHA,
                     "device": f"{self.device} planner fp32, vlm {vinfo['vlm_dtype']}"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        from PIL import Image

        frame = frames[-1]
        command = [float(c) for c in ego["command"]]
        if len(command) != 4 or sorted(command) != [0.0, 0.0, 0.0, 1.0] or command[3] == 1.0:
            raise ValueError(f"ChainFlow-VLA needs a LEFT/STRAIGHT/RIGHT one-hot, got {command}")
        history = [[float(v) for v in p] for p in ego["history"]]
        if len(history) != 4:
            raise ValueError(f"ChainFlow-VLA needs 4 history poses, got {len(history)}")
        front = frame["cam_f0"]
        if front.shape != (NATIVE_H, NATIVE_W, 3):
            raise ValueError(f"cam_f0 must be {NATIVE_W}x{NATIVE_H}, got {front.shape}")
        self.frame_dir.mkdir(parents=True, exist_ok=True)
        png = self.frame_dir / "cam_f0.png"
        Image.fromarray(front).save(png)
        return {"image": image_tensor([frame[n] for n in CAMS]),
                "ego_status": status_tensor(ego["velocity"], ego["acceleration"], command),
                "front_png": png, "history": history, "command": command}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.repo, self.model, self.vlm, self.tokenizer, inputs)

    def single(self) -> dict:
        self.open()
        grad = np.linspace(50, 200, NATIVE_W, dtype=np.float64)[None, :, None].repeat(NATIVE_H, 0).repeat(3, 2)
        grad = grad.astype(np.uint8)
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [0.0, 0.0], "acceleration": [0.0, 0.0],
               "history": [[0.0, 0.0, 0.0]] * 4}
        trajectory, extra = self.forward(self.preprocess([{n: grad for n in CAMS}], ego))
        return {"state": "loaded", **self.info, "input": "gradient 1920x1080 x4 cameras, straight command, zero speed",
                "poses": int(trajectory.shape[1]), "first_pose": [round(float(x), 4) for x in trajectory[0, 0]],
                "last_pose": [round(float(x), 4) for x in trajectory[0, -1]], **extra,
                "command": legacy_single_command(trajectory)}
