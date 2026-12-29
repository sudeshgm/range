"""PWM (Policy World Model; Zhao, Fu, Wang, Wang, Lu, NeurIPS 2025, arXiv 2510.19654), official NAVSIM checkpoint.

Official code: 6550Zhao/Policy-World-Model @c67e4b90 (configs/sft_navsim/navsim.yaml, training/fine-tune_navsim.py,
data_utils/pwm_dataset.py, models/compressive_vq_model.py, models/modeling_showo.py, models/prompting_utils.py).
Official weights: zzzz12334/Policy_World_Model (Hugging Face):
  - tokenizer/unwrapped_model/diffusion_pytorch_model.safetensors (831,359,556 B, 904/904 tensors, 207.8M params, FP32)
  - ckpt_sft_navsim/unwrapped_model/pytorch_model.bin (2,986,682,940 B, 452/452 tensors, 1,493.3M params; BF16 on disk ->
    loaded into FP16 on CUDA T4 / FP32 on CPU, no BF16, no FlashAttention)
  - microsoft/phi-1_5 config & tokenizer files (public, not gated).

Inputs (exact DatasetNavsim match):
  - Single front camera cam_f0 at 10 Hz (sub_hz=10): 20 frames (2.0 s) buffered in a rolling ring buffer, left-padded
    with the earliest frame on warm-up calls (matching DatasetNavsim.check_len).
  - Context frames: Resize((256, 448), BICUBIC) + CenterCrop + ToTensor + Normalize([0.5]*3, [0.5]*3) -> [-1, 1].
      prev_1s context = frames[0:2], prev_2s context = frames[10:12], next context = frames[18:20].
  - Dynamic frames: Resize((128, 224), BICUBIC) + CenterCrop + ToTensor + Normalize([0.5]*3, [0.5]*3) -> [-1, 1].
      prev_1s dynamic = frames[0:10], prev_2s dynamic = frames[10:20], next dynamic = [frame[19], frame[19]] (produces
      the exact same 30 current-frame dynamic tokens as passing 10 future frames, since Compressive_magvit_v2.tokenize
      encodes each dynamic frame independently and drops the last frame).
  - Ego status (8,): [vx, vy, ax, ay, cmd_left, cmd_straight, cmd_right, cmd_unknown] (DatasetNavsim.EgoStatusFeatureBuilder).

Dependencies: upstream models/phi.py expects transformers 4.x DynamicCache (from_legacy_cache, to_legacy_cache,
get_usable_length) and PhiConfig rope_theta/partial_rotary_factor. setup() pins transformers==4.49.0 (+ tokenizers==0.21.4,
huggingface-hub==0.30.2, diffusers==0.30.1, omegaconf==2.3.0, antlr4-python3-runtime==4.9.3, jaxtyping, typeguard) into an
isolated folder cache/pydeps/pwm without touching torch or the host environment.
"""

from __future__ import annotations

import collections
import gc
import hashlib
import importlib.abc
import importlib.machinery
import json
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

import pinned_fetch as provenance
import registry
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("pwm")

FPS = 10
PREV_FRAMES = 20
CONTEXT_RES = (256, 448)  # (H, W) = config.dataset.ctd.c_resolution
DYNAMIC_RES = (128, 224)  # (H, W) = config.dataset.ctd.d_resolution
ACTION_LEN = 8
DYNAMIC_TOK_NUM = 30
SHOWO_TOTAL_VOCAB = 58498 + 8192
SPECIAL_TOKENS = (
    "<|soi|>", "<|eoi|>", "<|sod|>", "<|eod|>",
    "<|t2i|>", "<|mmu|>", "<|t2d|>", "<|act|>", "<|lvg|>",
)

PWM_DEPS = (
    "transformers==4.49.0",
    "tokenizers==0.21.4",
    "huggingface-hub==0.30.2",
    "diffusers==0.30.1",
    "omegaconf==2.3.0",
    "antlr4-python3-runtime==4.9.3",
    "jaxtyping",
    "typeguard",
)
DEPS_SENTINEL = ".pwm_deps_v1"

# Dataset / IO packages imported at module top level by unused repo helpers, never called in inference.
STUB_ROOTS = frozenset({
    "decord", "datasets", "nuscenes", "hydra", "pyquaternion", "matplotlib",
    "skimage", "cv2", "av", "imageio", "navsim", "nuplan", "shapely",
    "geopandas", "pyarrow", "pandas", "aioboto3", "boto3", "botocore",
    "s3fs", "sqlalchemy",
})

_IMPORTED: dict = {}


class _Stub(types.ModuleType):
    __path__ = []

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        v = _Stub(f"{self.__name__}.{name}")
        setattr(self, name, v)
        return v

    def __getitem__(self, _k):
        return self

    def __call__(self, *a, **k):
        return _Stub(f"{self.__name__}()")

    def __mro_entries__(self, _bases):
        return (object,)


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname: str, path, target=None):
        if fullname.split(".")[0] in STUB_ROOTS:
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        return _Stub(spec.name)

    def exec_module(self, module) -> None:
        pass


def ensure_deps(deps_dir: Path) -> Path:
    """Install pinned transformers 4.49.0 + PWM deps into an isolated folder without touching torch or numpy."""
    deps_dir = Path(deps_dir).resolve()
    sentinel = deps_dir / DEPS_SENTINEL
    if sentinel.is_file():
        return deps_dir
    before_torch = torch.__version__
    deps_dir.mkdir(parents=True, exist_ok=True)
    run([
        sys.executable, "-m", "pip", "install", "--quiet",
        "--only-binary=tokenizers", "--no-deps",
        "--target", str(deps_dir),
        *PWM_DEPS,
    ])
    if torch.__version__ != before_torch:
        raise RuntimeError(f"pwm: torch changed {before_torch} -> {torch.__version__}; refusing")
    sentinel.write_text("\n".join(PWM_DEPS) + "\n")
    return deps_dir


def _prepend_path(p: Path) -> None:
    s = str(Path(p).resolve())
    if s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)


def import_official(repo: Path, deps_dir: Path | None = None) -> dict:
    """Import official PWM model classes from repo using the pinned transformers in deps_dir."""
    repo = Path(repo).resolve()
    key = (str(repo), str(Path(deps_dir).resolve()) if deps_dir is not None else "")
    if _IMPORTED.get("key") == key:
        return _IMPORTED
    if deps_dir is not None:
        if "transformers" in sys.modules:
            tf_file = str(getattr(sys.modules["transformers"], "__file__", ""))
            if not tf_file.startswith(str(Path(deps_dir).resolve())):
                raise RuntimeError(
                    f"pwm: transformers already imported from {tf_file}, not {deps_dir}; start a fresh process"
                )
        _prepend_path(deps_dir)
    _prepend_path(repo)

    if not any(isinstance(f, _StubFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _StubFinder())

    import transformers
    if not transformers.__version__.startswith("4."):
        raise RuntimeError(f"pwm: expected transformers 4.x (pinned 4.49.0), got {transformers.__version__}")

    from omegaconf import OmegaConf
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    from models.compressive_vq_model import Compressive_magvit_v2
    from models.modeling_showo import Showo
    from models.prompting_utils import UniversalPrompting, create_attention_mask_for_nusc

    for mod_obj in (Compressive_magvit_v2, Showo, UniversalPrompting):
        mod_file = str(sys.modules[mod_obj.__module__].__file__)
        if not mod_file.startswith(str(repo)):
            raise RuntimeError(f"pwm: {mod_obj.__name__} imported from {mod_file}, not {repo}")

    _IMPORTED.clear()
    _IMPORTED.update({
        "key": key,
        "transformers_version": transformers.__version__,
        "OmegaConf": OmegaConf,
        "load_file": load_file,
        "AutoTokenizer": AutoTokenizer,
        "Compressive_magvit_v2": Compressive_magvit_v2,
        "Showo": Showo,
        "UniversalPrompting": UniversalPrompting,
        "create_attention_mask_for_nusc": create_attention_mask_for_nusc,
    })
    return _IMPORTED


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _transform_image(img_u8: np.ndarray, size_hw: tuple[int, int]) -> torch.Tensor:
    """Exact DatasetNavsim.data_augmentation transform: BICUBIC Resize -> CenterCrop -> ToTensor -> Normalize([-1, 1])."""
    pil = Image.fromarray(np.asarray(img_u8, dtype=np.uint8))
    pil = transforms.Resize(size_hw, interpolation=transforms.InterpolationMode.BICUBIC)(pil)
    pil = transforms.CenterCrop(size_hw)(pil)
    t = transforms.ToTensor()(pil)
    return transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)(t)


def build_inputs(ring_frames: list[np.ndarray], ego: dict) -> dict:
    """Build exact DatasetNavsim tensors from 20 RGB frames at 10 Hz (oldest first) + NAVSIM ego dict."""
    if not ring_frames:
        raise ValueError("pwm: build_inputs requires at least 1 frame")
    seq = list(ring_frames)
    if len(seq) < PREV_FRAMES:
        seq = [seq[0]] * (PREV_FRAMES - len(seq)) + seq
    seq = seq[-PREV_FRAMES:]

    ctx_1s = torch.stack([_transform_image(seq[0], CONTEXT_RES), _transform_image(seq[1], CONTEXT_RES)], dim=0).unsqueeze(0)
    dyn_1s = torch.stack([_transform_image(seq[i], DYNAMIC_RES) for i in range(0, FPS)], dim=0).unsqueeze(0)
    ctx_2s = torch.stack([_transform_image(seq[FPS], CONTEXT_RES), _transform_image(seq[FPS + 1], CONTEXT_RES)], dim=0).unsqueeze(0)
    dyn_2s = torch.stack([_transform_image(seq[i], DYNAMIC_RES) for i in range(FPS, PREV_FRAMES)], dim=0).unsqueeze(0)
    ctx_next = torch.stack([_transform_image(seq[-2], CONTEXT_RES), _transform_image(seq[-1], CONTEXT_RES)], dim=0).unsqueeze(0)
    curr_dyn = _transform_image(seq[-1], DYNAMIC_RES)
    dyn_next = torch.stack([curr_dyn, curr_dyn], dim=0).unsqueeze(0)

    vx, vy = float(ego["velocity"][0]), float(ego["velocity"][1])
    ax, ay = float(ego["acceleration"][0]), float(ego["acceleration"][1])
    cmd = [float(x) for x in ego["command"]]
    if len(cmd) != 4:
        raise ValueError(f"pwm: expected 4-element NAVSIM command one-hot, got {cmd!r}")
    ego_status = torch.tensor([[vx, vy, ax, ay, cmd[0], cmd[1], cmd[2], cmd[3]]], dtype=torch.float32)

    return {
        "prev_img_context_1s": ctx_1s,
        "prev_img_dynamic_1s": dyn_1s,
        "prev_img_context_2s": ctx_2s,
        "prev_img_dynamic_2s": dyn_2s,
        "next_img_context": ctx_next,
        "next_img_dynamic": dyn_next,
        "ego_status": ego_status,
        "ego": ego,
    }


def load_models(
    repo: Path,
    ckpt_dir: Path,
    phi_dir: Path | None = None,
    deps_dir: Path | None = None,
    device: str = "cpu",
    check_sha: bool = True,
) -> tuple[dict, dict]:
    """Load Compressive_magvit_v2 (FP32) + Showo (FP16 on CUDA, FP32 on CPU) with strict=True verification."""
    repo = Path(repo).resolve()
    ckpt_dir = Path(ckpt_dir).resolve()
    imp = import_official(repo, deps_dir=deps_dir)

    vq_cfg_path = ckpt_dir / "tokenizer/unwrapped_model/config.json"
    vq_wt_path = ckpt_dir / "tokenizer/unwrapped_model/diffusion_pytorch_model.safetensors"
    sh_cfg_path = ckpt_dir / "ckpt_sft_navsim/unwrapped_model/config.json"
    sh_wt_path = ckpt_dir / "ckpt_sft_navsim/unwrapped_model/pytorch_model.bin"
    for p in (vq_cfg_path, vq_wt_path, sh_cfg_path, sh_wt_path):
        if not p.is_file():
            raise FileNotFoundError(f"pwm: missing weight file {p}")

    if check_sha:
        expected = dict(SPEC.weights[0].known_sha256)
        for rel, want in expected.items():
            got = _sha256(ckpt_dir / rel)
            if got != want:
                raise RuntimeError(f"pwm: sha256 mismatch for {rel}: got {got}, expected {want}")

    phi_path = str(phi_dir) if (phi_dir is not None and (Path(phi_dir) / "config.json").is_file()) else "microsoft/phi-1_5"
    cfg_exps = imp["OmegaConf"].load(str(repo / "configs/sft_navsim/navsim.yaml"))
    tok = imp["AutoTokenizer"].from_pretrained(phi_path, padding_side="left")
    uni_prompting = imp["UniversalPrompting"](
        tok,
        max_text_len=int(cfg_exps.dataset.preprocessing.max_seq_length),
        special_tokens=SPECIAL_TOKENS,
        ignore_id=-100,
        cond_dropout_prob=0.0,
    )

    vq_cfg = {k: v for k, v in json.loads(vq_cfg_path.read_text()).items() if not k.startswith("_")}
    vq_cfg["config_exps"] = cfg_exps
    vq = imp["Compressive_magvit_v2"](**vq_cfg)
    vq_sd = imp["load_file"](str(vq_wt_path))
    vq_n = len(vq_sd)
    vq_params = sum(int(v.numel()) for v in vq_sd.values())
    vq.load_state_dict(vq_sd, strict=True)
    del vq_sd
    gc.collect()
    vq.eval()

    sh_cfg = {k: v for k, v in json.loads(sh_cfg_path.read_text()).items() if not k.startswith("_")}
    sh_cfg["llm_model_path"] = phi_path
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        showo = imp["Showo"](**sh_cfg)
        showo.showo.resize_token_embeddings(SHOWO_TOTAL_VOCAB, mean_resizing=False)
    showo.init_action(sequence_length=ACTION_LEN, out_dim=3)
    showo.init_ego(sequence_length=8)
    sh_sd = torch.load(str(sh_wt_path), map_location="cpu", weights_only=True)
    sh_n = len(sh_sd)
    sh_params = sum(int(v.numel()) for v in sh_sd.values())
    showo.load_state_dict(sh_sd, strict=True)
    del sh_sd
    gc.collect()
    showo.eval()

    dev = torch.device(device)
    showo_dtype = torch.float16 if dev.type == "cuda" else torch.float32
    vq = vq.to(device=dev, dtype=torch.float32)
    showo = showo.to(device=dev, dtype=showo_dtype)

    bundle = {
        "vq": vq,
        "showo": showo,
        "uni_prompting": uni_prompting,
        "cfg_exps": cfg_exps,
        "create_attention_mask_for_nusc": imp["create_attention_mask_for_nusc"],
        "device": dev,
        "showo_dtype": showo_dtype,
    }
    info = {
        "repo_sha": SPEC.repo_sha,
        "transformers_version": imp["transformers_version"],
        "vq_weights_matched": f"{vq_n}/{vq_n}",
        "vq_params": vq_params,
        "showo_weights_matched": f"{sh_n}/{sh_n}",
        "showo_params": sh_params,
        "weights_matched": f"{vq_n + sh_n}/{vq_n + sh_n}",
        "vq_dtype": "float32",
        "showo_dtype": str(showo_dtype).replace("torch.", ""),
        "attn_implementation": getattr(showo.showo.config, "_attn_implementation", "unknown"),
        "phi_source": phi_path,
    }
    return bundle, info


def run_forward(bundle: dict, inputs: dict) -> tuple[torch.Tensor, dict]:
    """Exact training/fine-tune_navsim.py evaluate() forward pass."""
    vq = bundle["vq"]
    showo = bundle["showo"]
    uni_prompting = bundle["uni_prompting"]
    cfg_exps = bundle["cfg_exps"]
    create_mask = bundle["create_attention_mask_for_nusc"]
    dev = bundle["device"]
    showo_dtype = bundle["showo_dtype"]
    cuda = dev.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(dev)

    vocab_offset = len(uni_prompting.text_tokenizer)
    n_special = len(uni_prompting.sptids_dict)

    def _tok_clip(dyn: torch.Tensor, ctx: torch.Tensor, return_label: bool):
        ids, lbls = vq.tokenize(
            dyn.to(device=dev, dtype=torch.float32),
            context_pixel_values=ctx.to(device=dev, dtype=torch.float32),
            context_length=2,
            special_token=uni_prompting.sptids_dict,
            return_label=return_label,
        )
        for k, v in ids.items():
            mask = (v > 0) & (v < (vocab_offset - n_special))
            ids[k][mask] += vocab_offset
        return ids, lbls

    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ids_1s, lbl_1s = _tok_clip(inputs["prev_img_dynamic_1s"], inputs["prev_img_context_1s"], False)
        ids_2s, lbl_2s = _tok_clip(inputs["prev_img_dynamic_2s"], inputs["prev_img_context_2s"], False)
        ids_nx, lbl_nx = _tok_clip(inputs["next_img_dynamic"], inputs["next_img_context"], True)

        ego_status = inputs["ego_status"].to(device=dev, dtype=torch.float32)
        texts = dict(input_caption=[""])
        input_ids, _ = uni_prompting(
            (texts, [ids_1s, ids_2s], ids_nx, [lbl_1s, lbl_2s], lbl_nx, ACTION_LEN, ego_status),
            "navsim",
        )
        input_ids = input_ids.to(dev)
        raw_mask = create_mask(
            input_ids,
            pad_id=int(uni_prompting.sptids_dict["<|pad|>"]),
            soi_id=int(uni_prompting.sptids_dict["<|soi|>"]),
            eoi_id=int(uni_prompting.sptids_dict["<|eoi|>"]),
            sod_id=int(uni_prompting.sptids_dict["<|sod|>"]),
            eod_id=int(uni_prompting.sptids_dict["<|eod|>"]),
            rm_pad_in_image=True,
            return_inverse_mask=True,
            mask_future_ratio=None,
        )
        attn_mask = torch.where(
            raw_mask < 0,
            torch.tensor(torch.finfo(showo_dtype).min, device=dev, dtype=showo_dtype),
            torch.tensor(0.0, device=dev, dtype=showo_dtype),
        )

        eot_idx = torch.where(input_ids == uni_prompting.sptids_dict["<|eot|>"].to(dev))[1].unique()
        cut = int(eot_idx[-1]) + DYNAMIC_TOK_NUM + 1
        input_embed = showo.showo.model.embed_tokens(input_ids[:, :cut])
        ego_token = showo.ego_forward(ego_status.to(input_embed.dtype))
        input_embed[:, int(eot_idx[0]) - 1, :] = ego_token
        in_mask = attn_mask[:, :, :cut, :cut]

        _gen_img, gen_trj = showo.navsim_gen(
            input_embed=input_embed,
            attention_mask=in_mask,
            config=cfg_exps,
            action_len=ACTION_LEN,
            uni_prompting=uni_prompting,
            ego_status=ego_status,
        )

    trj = gen_trj.detach().float().cpu()
    if trj.shape != (1, ACTION_LEN, 3) or not torch.isfinite(trj).all():
        raise RuntimeError(f"pwm: bad gen_trj shape {tuple(trj.shape)} or non-finite")
    extra: dict = {
        "input_seq_len": cut,
        "showo_dtype": str(showo_dtype).replace("torch.", ""),
        "ego_status": [round(float(x), 4) for x in inputs["ego_status"][0]],
    }
    if cuda:
        extra["cuda_max_mem_gib"] = round(torch.cuda.max_memory_allocated(dev) / 2**30, 3)
    return trj, extra


class PwmAdapter(Adapter):
    def __init__(self, spec: registry.RoverSpec, cache: Path) -> None:
        super().__init__(spec, cache)
        self._ring: collections.deque[np.ndarray] = collections.deque(maxlen=PREV_FRAMES)

    def reset(self) -> None:
        self._ring.clear()

    def setup(self) -> None:
        repo = self.cache / "repos" / self.rover
        provenance.ensure_repo(repo, self.spec.repo, self.spec.repo_sha)
        ensure_deps(self.cache / "pydeps" / self.rover)
        provenance.ensure_weights(self.cache / "weights", self.spec.weights)

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        repo = self.cache / "repos" / self.rover
        ckpt_dir = self.cache / "weights" / "pwm"
        phi_dir = self.cache / "weights" / "pwm" / "phi-1_5"
        deps_dir = self.cache / "pydeps" / self.rover
        self.model, self.info = load_models(
            repo, ckpt_dir, phi_dir=phi_dir, deps_dir=deps_dir, device=self.device, check_sha=True,
        )

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        for f in frames:
            self._ring.append(f["cam_f0"])
        return build_inputs(list(self._ring), ego)

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return run_forward(self.model, inputs)

    def single(self) -> dict:
        self.reset()
        blank = {"cam_f0": np.zeros((CONTEXT_RES[0], CONTEXT_RES[1], 3), dtype=np.uint8)}
        ego = {"velocity": (0.0, 0.0), "acceleration": (0.0, 0.0), "command": [0.0, 1.0, 0.0, 0.0]}
        inputs = self.preprocess([blank], ego)
        raw, extra = self.forward(inputs)
        self.forwards += 1
        return {
            "rover": self.rover,
            "trajectory": raw[0].tolist(),
            "command": legacy_single_command(raw),
            "extra": extra,
        }
