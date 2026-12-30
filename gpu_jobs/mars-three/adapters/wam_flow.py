"""WAM-Flow (Xu, Cui, Cai et al., CVPR 2026, arXiv:2512.06112), Parallel Coarse-to-Fine Motion Planning via
Discrete Flow Matching on FUDOKI / Janus-Pro.

Official code: fudan-generative-vision/WAM-Flow @747dad929a419e11c7fb2fcbd57fec90e9e31a55.
Official weights:
  - Hugging Face fudan-generative-ai/WAM-Flow: model.safetensors (8.69 GB), config.json, best_model_epoch95.pt (1.8 MB)
  - Hugging Face LucasJinWang/FUDOKI: processor/tokenizer files, image_embedding.pt (0.5 MB), text_embedding.pt (1.68 GB)

Official test path (navsim/agents/wam_flow_agent.py) -> this adapter:
  image    single front-view NAVSIM camera cam_f0, resize_pad to 384x384 (grey pad 127), normalized mean=0.5, std=0.5.
  ego      navigation direction ('left', 'straight', 'right', 'unknown'), velocity (vx, vy), acceleration (ax, ay),
           current position (0.00,0.00).
  sampler  MixtureDiscreteSoftmaxProbPath + MixtureDiscreteSoftmaxEulerSolver, discrete_fm_steps=2 (official
           run_wam_flow_agent_pdm_score_evaluation.sh; override with WAM_FLOW_STEPS).
  output   16 numbers -> 8 (x, y) waypoints at 0.5 s (4.0 s horizon) in NAVSIM ego frame + TrajectoryHeadingMLP
           predicted headings -> (1, 8, 3) Plan.

Deviations from upstream (none changes a weight):
  1. Loaded in FP16 on CUDA / FP32 on CPU (no BF16, no FlashAttention) so it runs natively on a 16 GB T4 (~8.5 GB VRAM).
  2. Isolated deps in cache/pydeps/wam_flow (transformers==4.42.4 matching requirements.txt + timm/attrdict/einops,
     with a rover-local NumPy 1.26.4; the global environment, torch and its NumPy are not changed).
  3. On CPU, embeddings go to CPU and the full attention uses plain PyTorch math attention, because xFormers'
     block-diagonal attention kernel requires CUDA. CUDA keeps the official xFormers kernel.
"""

from __future__ import annotations

from contextlib import contextmanager
import gc
import importlib
import importlib.metadata
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import pinned_fetch as provenance
import plan as plan_mod
import registry
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("wam_flow")
IMG_LEN = 576
TXT_MAX_LENGTH = 500
NUM_FUTURE = 8
QUANTIZE_MIN = -100
QUANTIZE_MAX = 100
QUANTIZE_INTERVAL = 0.01
DISCRETE_FM_STEPS = int(os.environ.get("WAM_FLOW_STEPS", "2"))

WAM_FLOW_DEPS = (
    "transformers==4.42.4",
    "tokenizers==0.19.1",
    "huggingface-hub==0.25.2",
    "safetensors==0.5.3",
    "accelerate==1.1.1",
    "timm==1.0.9",
    "attrdict==2.0.1",
    "einops==0.8.0",
    "sentencepiece==0.2.0",
    "packaging==24.2",
    "pyyaml==6.0.2",
    "requests==2.32.3",
    "urllib3==2.3.0",
    "charset-normalizer==3.4.1",
    "idna==3.10",
    "certifi==2025.1.31",
    "tqdm==4.67.1",
    "regex==2024.11.6",
    "filelock==3.16.1",
)
WAM_FLOW_EXTRA_DEPS = (
    "numpy==1.26.4",
    "torchdiffeq==0.2.5",
    "icecream==2.3.1",
    "pygments==2.21.1",
    "colorama==0.4.6",
    "executing==2.3.0",
    "xformers==0.0.33.post2",
)
DEPS_MARKER = ".deps_v1_tf4424"
EXTRA_DEPS_MARKER = ".deps_v2_runtime"


def _missing_extra_deps(deps_dir: Path) -> list[str]:
    installed = {}
    if deps_dir.is_dir():
        for dist in importlib.metadata.distributions(path=[str(deps_dir)]):
            name = dist.metadata["Name"]
            if name:
                installed.setdefault(name.lower().replace("_", "-"), set()).add(dist.version)
    missing = []
    for pin in WAM_FLOW_EXTRA_DEPS:
        name, version = pin.split("==")
        if version not in installed.get(name.lower(), set()):
            missing.append(pin)
    return missing


def ensure_deps(deps_dir: Path) -> Path:
    marker = deps_dir / DEPS_MARKER
    packages = [] if marker.is_file() else list(WAM_FLOW_DEPS)
    packages += _missing_extra_deps(deps_dir)
    if packages:
        deps_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, "-m", "pip", "install", "--no-deps", "--quiet",
            "--target", str(deps_dir), *packages,
        ]
        subprocess.run(cmd, check=True)
        marker.write_text("ok\n")
    extra_marker = deps_dir / EXTRA_DEPS_MARKER
    if not extra_marker.is_file():
        extra_marker.write_text("ok\n")
    s = str(deps_dir)
    while s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)
    importlib.invalidate_caches()
    return deps_dir


def _restart_with_pinned_numpy(deps_dir: Path) -> None:
    """infer.py imports NumPy before setup(); restart it once so every module uses the rover-local NumPy."""
    if np.__version__ == "1.26.4":
        return
    main = sys.modules.get("__main__")
    main_file = getattr(main, "__file__", None)
    infer = Path(__file__).resolve().parents[1] / "infer.py"
    if not main_file or Path(main_file).resolve() != infer:
        return
    if os.environ.get("_WAM_FLOW_NUMPY_RESTART"):
        raise RuntimeError(f"wam_flow: NumPy {np.__version__} is loaded; expected 1.26.4 from {deps_dir}")
    env = dict(os.environ)
    parts = [str(deps_dir.resolve())]
    if env.get("PYTHONPATH"):
        parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["_WAM_FLOW_NUMPY_RESTART"] = "1"
    sys.stdout.flush()
    sys.stderr.flush()
    args = [sys.executable, *sys.orig_argv[1:]]
    os.execve(sys.executable, args, env)


@contextmanager
def _embedding_device(path_cls, device: str):
    """Upstream MixtureDiscreteSoftmaxProbPath.get_embedding always calls .cuda(); place embeddings on device."""
    original = path_cls.get_embedding

    def get_embedding(self, embedding_path):
        embedding = torch.load(embedding_path, map_location="cpu", weights_only=False)
        embedding.requires_grad_(False)
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        return embedding.to(device)

    path_cls.get_embedding = get_embedding
    try:
        yield
    finally:
        path_cls.get_embedding = original


def _enable_cpu_attention() -> None:
    """xFormers has no CPU kernel for BlockDiagonalMask. Use the same block-wise full attention on CPU only."""
    import xformers.ops
    import xformers.ops.fmha as fmha

    original = xformers.ops.memory_efficient_attention
    if getattr(original, "_wam_flow_cpu", False):
        return

    def memory_efficient_attention(query, key, value, attn_bias=None, p=0.0, scale=None, **kwargs):
        if query.device.type != "cpu" or not isinstance(attn_bias, fmha.BlockDiagonalMask):
            return original(query, key, value, attn_bias=attn_bias, p=p, scale=scale, **kwargs)
        factor = scale if scale is not None else query.shape[-1] ** -0.5
        outputs = []
        for (qs, qe), (ks, ke) in zip(attn_bias.q_seqinfo.intervals(), attn_bias.k_seqinfo.intervals()):
            q = query[:, qs:qe].transpose(1, 2)
            k = key[:, ks:ke].transpose(1, 2)
            v = value[:, ks:ke].transpose(1, 2)
            attn = torch.softmax((q @ k.transpose(-2, -1)) * factor, dim=-1)
            if p:
                attn = torch.nn.functional.dropout(attn, p=p, training=True)
            outputs.append((attn @ v).transpose(1, 2))
        return torch.cat(outputs, dim=1)

    memory_efficient_attention._wam_flow_cpu = True
    xformers.ops.memory_efficient_attention = memory_efficient_attention


def fmt_signed_2dec(val: float) -> str:
    val = round(float(val), 2)
    if val == 0:
        val = 0.0
    return f"{val:.2f}"


def map_command_to_direction(command: list[float] | tuple[float, ...]) -> str:
    if not command:
        return "unknown"
    idx = int(np.argmax(np.asarray(command[:4], dtype=np.float64)))
    return {0: "left", 1: "straight", 2: "right"}.get(idx, "unknown")


def resize_pad(image: Image.Image, image_size: int = 384) -> Image.Image:
    w, h = image.size
    if w <= 0 or h <= 0:
        return image.resize((image_size, image_size), Image.Resampling.BILINEAR)
    scale = image_size / max(w, h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    canvas = Image.new("RGB", (image_size, image_size), (127, 127, 127))
    resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas.paste(resized, ((image_size - new_w) // 2, (image_size - new_h) // 2))
    return canvas


def extract_num_list(text: str) -> list[float]:
    """Official WamFlowAgent extract_num_list (always returns 16 floats = 8 (x, y) pairs)."""
    trajectory_numbers: list[float] = []
    if "Trajectory:" in text and "Driving decision:" in text:
        trajectory_part = text.split("Trajectory:", 1)[1]
        numbers_str = trajectory_part.split("Driving decision:", 1)[0].strip()
        if re.match(r"^-?\d+(\.\d+)?(,-?\d+(\.\d+)?)*$", numbers_str.replace(" ", "")):
            trajectory_numbers = [float(num.strip()) for num in numbers_str.split(",")]

    if not trajectory_numbers:
        nums = re.findall(r"[-+]?[0-9]*\.?[0-9]+", text.strip())
        trajectory_numbers = [float(n) for n in nums]

    if 0 < len(trajectory_numbers) < 16:
        if len(trajectory_numbers) % 2 == 0 and len(trajectory_numbers) >= 2:
            last_x, last_y = trajectory_numbers[-2], trajectory_numbers[-1]
        else:
            last_x = trajectory_numbers[-1]
            last_y = trajectory_numbers[-2] if len(trajectory_numbers) >= 2 else last_x
        need = 16 - len(trajectory_numbers)
        pad: list[float] = []
        for _ in range(need // 2):
            pad.extend([last_x, last_y])
        if need % 2 == 1:
            pad.append(last_x)
        trajectory_numbers += pad[:need]

    if len(trajectory_numbers) > 16:
        trajectory_numbers = trajectory_numbers[:16]
    elif len(trajectory_numbers) == 0:
        trajectory_numbers = [0.0] * 16
    return trajectory_numbers


def build_conversation(ego: dict) -> list[dict]:
    direction = map_command_to_direction(ego.get("command", [0.0, 1.0, 0.0, 0.0]))
    vel = ego.get("velocity", (0.0, 0.0))
    acc = ego.get("acceleration", (0.0, 0.0))
    vel_str = f"({fmt_signed_2dec(vel[0])},{fmt_signed_2dec(vel[1])})"
    acc_str = f"({fmt_signed_2dec(acc[0])},{fmt_signed_2dec(acc[1])})"
    return [
        {
            "role": "User",
            "content": (
                "Here is front views of a driving vehicle:\n"
                "<image_placeholder>\n"
                f"The navigation information is: {direction}\n"
                "The current position is (0.00,0.00)\n"
                f"Current velocity is: {vel_str}  and current accelerate is: {acc_str}\n"
                "Predict the optimal driving action for the next 4 seconds with 8 new waypoints."
            ),
        },
        {"role": "Assistant", "content": ""},
    ]


def build_inputs(frames: list[dict], ego: dict) -> dict:
    if not frames or "cam_f0" not in frames[-1]:
        raise ValueError("wam_flow: expected cam_f0 in frames[-1]")
    img = np.asarray(frames[-1]["cam_f0"])
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"wam_flow: expected (H, W, 3) RGB image, got {img.shape}")
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    pil_img = resize_pad(Image.fromarray(img, mode="RGB"), 384)
    arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    return {
        "image_tensor": tensor,
        "conversation": build_conversation(ego),
        "command": [float(c) for c in ego.get("command", [0.0, 1.0, 0.0, 0.0])],
    }


def load_models(repo_dir: Path, ckpt_dir: Path, fudoki_dir: Path, deps_dir: Path, device: str = "cpu") -> tuple[dict, dict]:
    ensure_deps(deps_dir)
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))

    from flow_matching.path import MixtureDiscreteSoftmaxProbPath
    from flow_matching.solver import MixtureDiscreteSoftmaxEulerSolver
    from fudoki.eval_loop import CFGScaledModel
    from fudoki.janus.models import MultiModalityCausalLM, VLChatProcessor
    from fudoki.janus.models.heading_mlp import TrajectoryHeadingMLP

    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    if torch.device(device).type == "cpu":
        _enable_cpu_attention()
    # Same initialization as WamFlowAgent.initialize (navsim/agents/wam_flow_agent.py), seed 99.
    torch.manual_seed(99)
    np.random.seed(99)
    vl_chat_processor = VLChatProcessor.from_pretrained(str(fudoki_dir))
    interval = int((QUANTIZE_MAX - QUANTIZE_MIN) / QUANTIZE_INTERVAL) + 1
    num_tokens = [f"{x:.2f}" for x in np.linspace(QUANTIZE_MIN, QUANTIZE_MAX, interval)]
    vl_chat_processor.tokenizer.add_tokens(num_tokens)

    model = MultiModalityCausalLM.from_pretrained(str(ckpt_dir)).to(device, dtype=dtype)
    model.eval()
    model.train(False)
    cfg_model = CFGScaledModel(model, g_or_u="understanding")

    text_emb_path = str(fudoki_dir / "text_embedding.pt")
    img_emb_path = str(fudoki_dir / "image_embedding.pt")
    with _embedding_device(MixtureDiscreteSoftmaxProbPath, device):
        path_txt = MixtureDiscreteSoftmaxProbPath(mode="text", embedding_path=text_emb_path)
        path_img = MixtureDiscreteSoftmaxProbPath(mode="image", embedding_path=img_emb_path)

    vocab_txt = int(max(len(vl_chat_processor.tokenizer), model.language_model.get_input_embeddings().weight.shape[0]))
    vocab_img = int(model.config.gen_vision_config.params.image_token_size)
    with torch.no_grad():
        path_txt.set_embedding(model.language_model.get_input_embeddings())
        solver = MixtureDiscreteSoftmaxEulerSolver(
            model=cfg_model,
            path_txt=path_txt,
            path_img=path_img,
            vocabulary_size_txt=vocab_txt,
            vocabulary_size_img=vocab_img,
        )

    heading_model = TrajectoryHeadingMLP(hidden_dims=[512, 512, 256, 128])
    heading_sd = torch.load(str(ckpt_dir / "best_model_epoch95.pt"), map_location=device)
    heading_model.load_state_dict(heading_sd)
    heading_model.eval().to(device)

    gc.collect()
    n_params = sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in heading_model.parameters())
    info = {
        "model": "WAM-Flow (FUDOKI / Janus-Pro + Discrete Flow Matching)",
        "checkpoint": str(ckpt_dir),
        "fudoki": str(fudoki_dir),
        "dtype": str(dtype),
        "device": device,
        "params": n_params,
        "discrete_fm_steps": DISCRETE_FM_STEPS,
    }
    return {
        "processor": vl_chat_processor,
        "solver": solver,
        "heading_model": heading_model,
        "vocab_txt": vocab_txt,
        "device": device,
        "dtype": dtype,
        "steps": DISCRETE_FM_STEPS,
    }, info


def run_forward(bundle: dict, inputs: dict) -> tuple[torch.Tensor, dict]:
    proc = bundle["processor"]
    solver = bundle["solver"]
    heading_model = bundle["heading_model"]
    device = bundle["device"]
    vocab_txt = bundle["vocab_txt"]
    steps = bundle["steps"]

    with torch.no_grad():
        sft_format = proc.apply_sft_template_for_multi_turn_prompts(
            conversations=inputs["conversation"],
            sft_format=proc.sft_format,
            system_prompt=proc.system_prompt,
        )
        input_ids = torch.LongTensor(proc.tokenizer.encode(sft_format))
        image_indices = (input_ids == proc.image_id).nonzero()
        input_ids, _ = proc.add_image_token(image_indices=image_indices, input_ids=input_ids)

        rows_to_pad = max(TXT_MAX_LENGTH + IMG_LEN - int(input_ids.shape[0]), 100)
        input_ids = torch.cat([input_ids, torch.LongTensor([proc.pad_id]).repeat(rows_to_pad)], dim=0)
        attention_mask = torch.zeros((input_ids.shape[0]), dtype=torch.bool)
        attention_mask[:] = True

        img_mask = (input_ids == proc.image_id).to(dtype=int)
        input_ids[torch.where(img_mask == 1)[0]] = 0

        txt_mask = torch.zeros_like(img_mask)
        split_token = proc.tokenizer.encode("Assistant:", add_special_tokens=False)
        split_token_length = len(split_token)
        start_index = -1
        for j in range(len(input_ids) - split_token_length + 1):
            if input_ids[j : j + split_token_length].numpy().tolist() == split_token:
                start_index = j
                break
        if start_index == -1:
            raise ValueError("Split token not found in input_ids")
        txt_mask[(start_index + split_token_length):] = 1

        # WamFlowAgent.compute_trajectory: 0 selects understanding of the input camera image.
        batch_size = 1
        data_info = dict()
        data_info["text_token_mask"] = txt_mask.unsqueeze(0).repeat(batch_size, 1).to(device)
        data_info["image_token_mask"] = img_mask.unsqueeze(0).repeat(batch_size, 1).to(device)
        data_info["generation_or_understanding_mask"] = (
            torch.Tensor([0]).unsqueeze(0).repeat(batch_size, 1).to(device).to(dtype=int)
        )
        data_info["attention_mask"] = attention_mask.unsqueeze(0).repeat(batch_size, 1).to(device)
        data_info["sft_format"] = sft_format
        # Official default is FP32; match the FP16 model used by this adapter on CUDA.
        data_info["understanding_img"] = (
            inputs["image_tensor"].unsqueeze(0).repeat(batch_size, 1, 1, 1).to(device, dtype=bundle["dtype"])
        )
        data_info["has_understanding_img"] = (
            torch.Tensor([True]).to(dtype=int).unsqueeze(0).repeat(batch_size, 1).to(device)
        )
        input_ids_b = torch.LongTensor(input_ids).unsqueeze(0).repeat(batch_size, 1).to(device)
        x_0_txt = torch.randint(vocab_txt, input_ids_b.shape, dtype=torch.long, device=device)
        x_init = x_0_txt * data_info["text_token_mask"] + input_ids_b * (1 - data_info["text_token_mask"])

        samples = solver.sample(
            x_init=x_init,
            step_size=1.0 / steps,
            return_intermediates=False,
            div_free=0,
            dtype_categorical=torch.float32,
            datainfo=data_info,
            cfg_scale=0,
        )
        sentence = proc.tokenizer.batch_decode(samples, skip_special_tokens=True)[0]
        nums = extract_num_list(sentence.strip())
        traj_xy = torch.tensor(nums, dtype=torch.float32, device=device).reshape(1, NUM_FUTURE, 2)
        heading_pred = heading_model(traj_xy).detach().cpu().reshape(NUM_FUTURE, 1)
        poses = torch.cat([traj_xy[0].detach().cpu(), heading_pred], dim=1)

    extra = {
        "discrete_fm_steps": steps,
        "raw_text": sentence.strip()[:300],
    }
    return poses, extra


class WamFlowAdapter(Adapter):
    rover = "wam_flow"

    def setup(self) -> None:
        """Pinned repo, deps and weight files (download_weights.sh fetches the same files; idempotent)."""
        provenance.ensure_repo(self.cache / "repos" / self.rover, SPEC.repo, SPEC.repo_sha)
        deps_dir = ensure_deps(Path(os.environ.get("WAM_FLOW_DEPS", str(self.cache / "pydeps" / self.rover))))
        _restart_with_pinned_numpy(Path(deps_dir))
        if not (os.environ.get("WAM_FLOW_CKPT") or os.environ.get("WAM_FLOW_FUDOKI")):
            provenance.ensure_weights(self.cache / "weights", SPEC.weights)

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        repo_dir = provenance.ensure_repo(self.cache / "repos" / SPEC.name, SPEC.repo, SPEC.repo_sha)
        ckpt_dir = Path(os.environ.get("WAM_FLOW_CKPT", str(self.cache / "weights" / "wam_flow" / "ckpt")))
        fudoki_dir = Path(os.environ.get("WAM_FLOW_FUDOKI", str(self.cache / "weights" / "wam_flow" / "fudoki")))
        deps_dir = Path(os.environ.get("WAM_FLOW_DEPS", str(self.cache / "pydeps" / self.rover)))
        self.model, self.info = load_models(repo_dir, ckpt_dir, fudoki_dir, deps_dir, device=self.device)

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        return build_inputs(frames, ego)

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return run_forward(self.model, inputs)

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        poses = torch.as_tensor(raw, dtype=torch.float32).reshape(1, NUM_FUTURE, 3)
        return plan_mod.Plan(trajectory=poses, dt=self.spec.plan.dt, frame="navsim_ego", heading_source="model")

    def single(self) -> dict:
        img = np.zeros((576, 1024, 3), dtype=np.uint8)
        img[:260] = [180, 200, 220]
        img[260:] = [90, 85, 80]
        img[260:, 400:624] = [60, 60, 65]
        ego = {
            "command": [0.0, 1.0, 0.0, 0.0],
            "velocity": [8.0, 0.0],
            "acceleration": [0.0, 0.0],
        }
        self.open()
        p, extra, _rec = self.step([{"cam_f0": img}], ego)
        return {
            "state": "loaded",
            **self.info,
            "input": "synthetic 1024x576 CAM_F0 resized+padded to 384x384, 8 m/s straight",
            "trajectory": p.trajectory[0].tolist(),
            "extra": extra,
            "command": legacy_single_command(p.trajectory),
        }


if __name__ == "__main__":
    run(WamFlowAdapter)
