"""UniDriveVLA (Xiaomi Research, arXiv 2604.02190), official nuScenes 2B Stage-3 checkpoint adapter.

Official code: xiaomi-research/unidrivevla @9ab5308c (Apache-2.0):
  - nuScenes/projects/configs/UniDriveVLA/unidrivevla_stage2_2b.py
  - nuScenes/projects/mmdet3d_plugin/unidrivevla/detectors/unidrivevla.py
  - nuScenes/projects/mmdet3d_plugin/unidrivevla/dense_heads/qwenvl3_vla_planning_head.py
  - nuScenes/projects/mmdet3d_plugin/unidrivevla/dense_heads/unidrivevla_vlm_qwenvl3.py
  - nuScenes/projects/mmdet3d_plugin/unidrivevla/dense_heads/unified_perception_decoder.py
  - qwenvl3/transformers_replace/models/qwen3_vl/modeling_qwen3_vl.py

Official weights:
  - owl10/UniDriveVLA_Nusc_Base_Stage3 (HF): UniDriveVLA_Stage3_Nuscenes_2B.pt
    (6,119,289,574 B, sha256 3e0d8eeb662ae919bb989c2896d5653bc5068426e1e528ddd83fde7dd6dee0db).
    Contains 3,069 tensors (3,369.5M params, BF16 on disk): Qwen3-VL-2B VLM (with 196 LoRA layers r=64, alpha=128),
    Qwen3 perception expert, Qwen3 action expert, UnifiedPerceptionDecoder (SparseDrive-style with trained k-means
    det/map/motion anchors), and training-only occ_decoder.vae (227 tensors, unused in forward_test).
  - Qwen/Qwen3-VL-2B-Instruct (HF, ungated): 8 tokenizer/processor config files (~11.3 MB, all sha256-pinned).

Inputs (6 nuScenes cameras + calibration + ego pose history + 3-way turn command; no LiDAR, no target/goal/route points):
  - 6 nuScenes cameras in VAD/SparseDrive order (CAM_FRONT, CAM_FRONT_RIGHT, CAM_FRONT_LEFT, CAM_BACK, CAM_BACK_LEFT,
    CAM_BACK_RIGHT) rendered at 960x544 with ResizeCropFlipImage test geometry (scale=544/900, crop_left=3), fed as
    unnormalized BGR [0..255] float32 (embed_image_tensor flips BGR->RGB and feeds Qwen2VLImageProcessor do_resize=False).
  - projection_mat (K' @ inv(cam2ego) @ LIDAR2EGO), image_wh (960, 544), T_global / T_global_inv, timestamp.
  - 4-step ego history (1.5 s at 0.5 s intervals: t-1.5s .. t-0.0s) in nuScenes LiDAR frame (x right, y forward),
    anchored at (0, 0) for the current frame.
  - 3-way nuScenes navigation command one-hot [Right, Left, Straight] mapped from NAVSIM 4-way via adapters.vad.vad_command.
  - Ego status is NOT fed from GT (use_gt_ego_status=False per upstream forward_test; predicted by unified_decoder).

Output:
  - 6 waypoints at 0.5 s (3.0 s horizon) in nuScenes LiDAR frame (x right, y forward), converted via
    adapters.vad.lidar_to_plan to PlanSpec(poses=6, dt=0.5, fields="xy") NAVSIM ego FLU with derived_tangent headings.

Precision & VRAM:
  - Pure FP16 weights (with action_out_proj in FP32 per upstream line 1842, and RoPE inv_freq buffers in FP32) and
    PyTorch SDPA attention (no BF16, no FlashAttention). 196 LoRA layers merged in FP32 before FP16 cast.
  - Measured 9.20 GB peak RSS on CPU; expected ~7.5-8.5 GB peak VRAM on a 16 GB T4.

Isolated deps:
  - Installs transformers==4.57.1 + tokenizers, huggingface-hub, safetensors, einops, and light deps into
    cache/pydeps/unidrivevla without touching torch or numpy, and overlays qwenvl3/transformers_replace/models/qwen3_vl/
    modeling_qwen3_vl.py. Uses pure-PyTorch DeformableAggregationFunction and FlashAttention from adapters.sparsedrive_ops.

Deviations from upstream (none changes a weight):
  1. Loaded in FP16 with PyTorch SDPA (visual + language + experts) instead of BF16 / FlashAttention-2 so it runs
     natively on a 16 GB T4.
  2. Merges the 196 PEFT LoRA layers (r=64, lora_alpha=128, scale=2.0, lora_dropout=0.0, bias="none") into base_layer
     weights in FP32 at load time (mathematically identical to LoRAMergeHook / merge_and_unload; removes peft dependency).
  3. Skips training-only occ_decoder.vae (227 tensors, unused in forward_test) and disables torch._dynamo so
     adaptive_feature_fusion runs in eager PyTorch without a C++ compiler.
  4. Uses deterministic Gaussian noise seed (seed=42) for the 10-step Euler flow-matching sampler.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import importlib
import importlib.machinery
import importlib.util
import shutil
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import plan as plan_mod
import pinned_fetch as provenance
import registry
from adapters import sparsedrive as SD
from adapters import sparsedrive_ops as O
from adapters import vad as V
from adapters.base import Adapter, run

SPEC = registry.get("unidrivevla")
CKPT_FILE = "UniDriveVLA_Stage3_Nuscenes_2B.pt"
CKPT_BYTES = 6119289574
CKPT_SHA256 = "3e0d8eeb662ae919bb989c2896d5653bc5068426e1e528ddd83fde7dd6dee0db"
CONFIG_REL = Path("nuScenes/projects/configs/UniDriveVLA/unidrivevla_stage2_2b.py")
PATCH_SRC_REL = Path("qwenvl3/transformers_replace/models/qwen3_vl/modeling_qwen3_vl.py")

CAMS = tuple(c.name for c in SPEC.cams)
IMG_W = SPEC.cams[0].width   # 960
IMG_H = SPEC.cams[0].height  # 544
NUM_HISTORY = 4              # 1.5 s at 0.5 s intervals
DT = 0.5
NOISE_SEED = 42
LORA_ALPHA = 128.0
LORA_R = 64.0

UNIDRIVEVLA_DEPS = (
    "transformers==4.57.1",
    "tokenizers==0.22.2",
    "huggingface-hub==0.36.0",
    "safetensors==0.5.3",
    "einops==0.8.1",
    "packaging==24.2",
    "pyyaml==6.0.2",
    "regex==2024.11.6",
    "requests==2.32.3",
    "urllib3==2.3.0",
    "charset-normalizer==3.4.1",
    "idna==3.10",
    "certifi==2025.1.31",
    "tqdm==4.67.1",
    "filelock==3.18.0",
    "fsspec==2025.3.2",
)
DEPS_SENTINEL = ".unidrivevla_deps_v1"

ANCHOR_SHAPES = {
    "planning_head.unified_decoder.det_instance_bank.anchor": (900, 11),
    "planning_head.unified_decoder.map_instance_bank.anchor": (100, 40),
    "planning_head.unified_decoder.motion_anchor": (10, 6, 12, 2),
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_deps(deps_dir: Path, repo: Path) -> Path:
    """Install pinned transformers==4.57.1 + deps into an isolated folder and overlay upstream modeling_qwen3_vl.py."""
    deps_dir = Path(deps_dir).resolve()
    sentinel = deps_dir / DEPS_SENTINEL
    patch_src = Path(repo).resolve() / PATCH_SRC_REL
    patch_dst = deps_dir / "transformers" / "models" / "qwen3_vl" / "modeling_qwen3_vl.py"
    if sentinel.is_file() and patch_dst.is_file():
        return deps_dir
    before_torch = torch.__version__
    deps_dir.mkdir(parents=True, exist_ok=True)
    if importlib.util.find_spec("pip") is not None:
        run([
            sys.executable, "-m", "pip", "install", "--quiet",
            "--only-binary=tokenizers,safetensors,regex", "--no-deps",
            "--target", str(deps_dir),
            *UNIDRIVEVLA_DEPS,
        ])
    elif shutil.which("uv") is not None:
        run([
            "uv", "pip", "install", "--python", sys.executable,
            "--no-deps", "--target", str(deps_dir),
            *UNIDRIVEVLA_DEPS,
        ])
    else:
        raise RuntimeError("unidrivevla: neither pip nor uv is available to install isolated deps")
    if torch.__version__ != before_torch:
        raise RuntimeError(f"unidrivevla: torch version changed ({before_torch} -> {torch.__version__})")
    if not patch_src.is_file():
        raise FileNotFoundError(f"unidrivevla: missing upstream patch file {patch_src}")
    shutil.copy2(patch_src, patch_dst)
    sentinel.write_text(" ".join(UNIDRIVEVLA_DEPS) + "\n")
    return deps_dir


def _prepend_path(deps_dir: Path) -> None:
    s = str(Path(deps_dir).resolve())
    if s not in sys.path:
        sys.path.insert(0, s)


# -------------------- Pure-Python mmcv / mmdet / timm / deepspeed shim --------------------
def _mkmod(name: str, **attrs) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    return mod


class _Registry:
    def __init__(self, name: str):
        self._name = name
        self._module_dict: dict = {}

    def register_module(self, name=None, force=False, module=None):
        def _reg(cls):
            key = name if name is not None else cls.__name__
            self._module_dict[key] = cls
            return cls
        if module is not None:
            return _reg(module)
        return _reg

    def get(self, key):
        return self._module_dict.get(key)

    def __contains__(self, key):
        return key in self._module_dict


class _BaseModule(nn.Module):
    def __init__(self, init_cfg=None):
        super().__init__()
        self.init_cfg = init_cfg
        self._is_init = False

    def init_weights(self):
        self._is_init = True


class _Sequential(nn.Sequential):
    def __init__(self, *args, init_cfg=None):
        super().__init__(*args)
        self.init_cfg = init_cfg


class _Scale(nn.Module):
    def __init__(self, scale=1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(scale, dtype=torch.float32))

    def forward(self, x):
        return x * self.scale


def _xavier_init(module, gain=1, bias=0, distribution="normal"):
    if hasattr(module, "weight") and module.weight is not None:
        if distribution == "uniform":
            nn.init.xavier_uniform_(module.weight, gain=gain)
        else:
            nn.init.xavier_normal_(module.weight, gain=gain)
    if hasattr(module, "bias") and module.bias is not None:
        nn.init.constant_(module.bias, bias)


def _constant_init(module, val, bias=0):
    if hasattr(module, "weight") and module.weight is not None:
        nn.init.constant_(module.weight, val)
    if hasattr(module, "bias") and module.bias is not None:
        nn.init.constant_(module.bias, bias)


def _bias_init_with_prob(prior_prob: float) -> float:
    return float(-np.log((1 - prior_prob) / prior_prob))


def _build_norm_layer(cfg, num_features, postfix=""):
    cfg_ = cfg.copy()
    t = cfg_.pop("type")
    if t == "LN":
        return f"ln{postfix}", nn.LayerNorm(num_features, **cfg_)
    if t == "BN1d":
        return f"bn{postfix}", nn.BatchNorm1d(num_features, **cfg_)
    if t == "BN2d":
        return f"bn{postfix}", nn.BatchNorm2d(num_features, **cfg_)
    raise ValueError(f"Unsupported norm type: {t}")


def _build_activation_layer(cfg):
    cfg_ = cfg.copy()
    t = cfg_.pop("type")
    if t == "ReLU":
        return nn.ReLU(**cfg_)
    if t == "GELU":
        return nn.GELU(**cfg_)
    if t == "SiLU":
        return nn.SiLU(**cfg_)
    raise ValueError(f"Unsupported act type: {t}")


def _build_dropout(cfg, default_args=None):
    if cfg is None:
        return nn.Identity()
    cfg_ = cfg.copy()
    t = cfg_.pop("type")
    if t == "Dropout":
        return nn.Dropout(p=cfg_.get("drop_prob", cfg_.get("p", 0.0)))
    if t == "DropPath":
        return nn.Identity()
    raise ValueError(f"Unsupported dropout type: {t}")


class _MultiheadAttention(_BaseModule):
    def __init__(self, embed_dims, num_heads, attn_drop=0.0, proj_drop=0.0,
                 dropout_layer=None, init_cfg=None, batch_first=False, **kwargs):
        super().__init__(init_cfg)
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.batch_first = batch_first
        self.attn = nn.MultiheadAttention(embed_dims, num_heads, dropout=attn_drop, batch_first=batch_first)
        self.proj_drop = nn.Dropout(proj_drop)
        self.dropout_layer = _build_dropout(dropout_layer) if dropout_layer else nn.Identity()

    def forward(self, query, key=None, value=None, identity=None, query_pos=None,
                key_pos=None, attn_mask=None, key_padding_mask=None, **kwargs):
        if key is None:
            key = query
        if value is None:
            value = key
        if identity is None:
            identity = query
        if query_pos is not None:
            query = query + query_pos
        if key_pos is not None:
            key = key + key_pos
        if not self.batch_first:
            query, key, value = query.transpose(0, 1), key.transpose(0, 1), value.transpose(0, 1)
        out = self.attn(query=query, key=key, value=value, attn_mask=attn_mask,
                        key_padding_mask=key_padding_mask)[0]
        if not self.batch_first:
            out = out.transpose(0, 1)
        return identity + self.dropout_layer(self.proj_drop(out))


class _FFN(_BaseModule):
    def __init__(self, embed_dims=256, feedforward_channels=1024, num_fcs=2,
                 act_cfg=dict(type="ReLU", inplace=True), ffn_drop=0.0,
                 dropout_layer=None, add_identity=True, init_cfg=None, **kwargs):
        super().__init__(init_cfg)
        self.embed_dims = embed_dims
        self.feedforward_channels = feedforward_channels
        self.num_fcs = num_fcs
        self.activate = _build_activation_layer(act_cfg)
        layers = []
        in_ch = embed_dims
        for _ in range(num_fcs - 1):
            layers.append(nn.Sequential(nn.Linear(in_ch, feedforward_channels), self.activate, nn.Dropout(ffn_drop)))
            in_ch = feedforward_channels
        layers.append(nn.Linear(feedforward_channels, embed_dims))
        layers.append(nn.Dropout(ffn_drop))
        self.layers = nn.Sequential(*layers)
        self.dropout_layer = _build_dropout(dropout_layer) if dropout_layer else nn.Identity()
        self.add_identity = add_identity

    def forward(self, x, identity=None):
        out = self.layers(x)
        if not self.add_identity:
            return self.dropout_layer(out)
        return (x if identity is None else identity) + self.dropout_layer(out)


class _TimmMlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, norm_layer=None, bias=True, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.norm = norm_layer(hidden_features) if norm_layer is not None else nn.Identity()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        return self.drop2(self.fc2(self.norm(self.drop1(self.act(self.fc1(x))))))


def _install_shims() -> dict:
    attn_reg = _Registry("attention")
    plugin_reg = _Registry("plugin")
    pos_reg = _Registry("positional_encoding")
    ffn_reg = _Registry("feedforward_network")
    norm_reg = _Registry("norm")
    heads_reg = _Registry("heads")
    losses_reg = _Registry("losses")
    detectors_reg = _Registry("detectors")
    coders_reg = _Registry("bbox_coders")
    samplers_reg = _Registry("bbox_samplers")

    attn_reg.register_module(module=_MultiheadAttention)
    ffn_reg.register_module(module=_FFN)
    norm_reg.register_module(name="LN", module=nn.LayerNorm)
    norm_reg.register_module(name="BN1d", module=nn.BatchNorm1d)
    norm_reg.register_module(name="BN2d", module=nn.BatchNorm2d)

    def bfc(cfg, registry_obj, default_args=None):
        if cfg is None or not isinstance(cfg, dict):
            return cfg
        args = cfg.copy()
        if default_args is not None:
            for k, v in default_args.items():
                args.setdefault(k, v)
        obj_type = args.pop("type")
        if registry_obj is norm_reg and obj_type == "LN":
            return nn.LayerNorm(**args)
        cls = registry_obj.get(obj_type) if isinstance(obj_type, str) else obj_type
        if cls is None:
            raise KeyError(f"{obj_type} is not in {registry_obj._name} registry")
        return cls(**args)

    noop_deco = lambda *a, **k: (lambda fn: fn)

    _mkmod("mmcv")
    _mkmod("mmcv.utils", Registry=_Registry, build_from_cfg=bfc, deprecated_api_warning=noop_deco)
    _mkmod("mmcv.cnn", Linear=nn.Linear, Scale=_Scale, xavier_init=_xavier_init, constant_init=_constant_init,
           bias_init_with_prob=_bias_init_with_prob, build_norm_layer=_build_norm_layer,
           build_activation_layer=_build_activation_layer)
    _mkmod("mmcv.cnn.bricks")
    _mkmod("mmcv.cnn.bricks.registry", ATTENTION=attn_reg, PLUGIN_LAYERS=plugin_reg, POSITIONAL_ENCODING=pos_reg,
           FEEDFORWARD_NETWORK=ffn_reg, NORM_LAYERS=norm_reg)
    _mkmod("mmcv.cnn.bricks.transformer", MultiheadAttention=_MultiheadAttention, FFN=_FFN,
           build_feedforward_network=lambda c: bfc(c, ffn_reg))
    _mkmod("mmcv.cnn.bricks.drop", build_dropout=_build_dropout)
    _mkmod("mmcv.runner", BaseModule=_BaseModule, Sequential=_Sequential, force_fp32=noop_deco, auto_fp16=noop_deco)
    _mkmod("mmcv.runner.base_module", BaseModule=_BaseModule, Sequential=_Sequential)

    class _BaseDetector(_BaseModule):
        pass

    _mkmod("mmdet")
    _mkmod("mmdet.models", HEADS=heads_reg, LOSSES=losses_reg, DETECTORS=detectors_reg,
           BaseDetector=_BaseDetector, build_head=lambda cfg: bfc(cfg, heads_reg),
           build_loss=lambda cfg: bfc(cfg, losses_reg) if cfg is not None else None)
    _mkmod("mmdet.models.builder", HEADS=heads_reg, LOSSES=losses_reg, DETECTORS=detectors_reg,
           build_head=lambda cfg: bfc(cfg, heads_reg),
           build_loss=lambda cfg: bfc(cfg, losses_reg) if cfg is not None else None)
    _mkmod("mmdet.models.detectors")
    _mkmod("mmdet.models.detectors.base", BaseDetector=_BaseDetector)
    _mkmod("mmdet.core", reduce_mean=lambda x: x)
    _mkmod("mmdet.core.bbox")
    _mkmod("mmdet.core.bbox.builder", BBOX_CODERS=coders_reg, BBOX_SAMPLERS=samplers_reg)

    _mkmod("timm")
    _mkmod("timm.models")
    _mkmod("timm.models.layers", Mlp=_TimmMlp)
    _mkmod("deepspeed", checkpointing=types.SimpleNamespace(checkpoint=lambda fn, *a, **k: fn(*a, **k)))
    _mkmod("qwen_vl_utils", smart_resize=lambda h, w, **k: (h, w))
    if "cv2" not in sys.modules:
        try:
            import cv2  # noqa: F401
        except ImportError:
            _mkmod("cv2")

    for name, mod in O.flash_modules().items():
        mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
        sys.modules[name] = mod

    return {"HEADS": heads_reg, "DETECTORS": detectors_reg, "build_from_cfg": bfc}


def _import_official(repo: Path, deps_dir: Path) -> dict:
    _prepend_path(deps_dir)
    shims = _install_shims()
    repo = Path(repo).resolve()
    nusc = repo / "nuScenes"
    plugin = nusc / "projects" / "mmdet3d_plugin"

    for name in [m for m in sys.modules if m == "projects" or m.startswith("projects.")]:
        del sys.modules[name]

    for pkg, p in [
        ("projects", nusc / "projects"),
        ("projects.mmdet3d_plugin", plugin),
        ("projects.mmdet3d_plugin.core", plugin / "core"),
        ("projects.mmdet3d_plugin.datasets", plugin / "datasets"),
        ("projects.mmdet3d_plugin.losses", plugin / "losses"),
        ("projects.mmdet3d_plugin.models", plugin / "models"),
        ("projects.mmdet3d_plugin.models.detection3d", plugin / "models" / "detection3d"),
        ("projects.mmdet3d_plugin.models.map", plugin / "models" / "map"),
        ("projects.mmdet3d_plugin.models.ego", plugin / "models" / "ego"),
        ("projects.mmdet3d_plugin.models.motion", plugin / "models" / "motion"),
        ("projects.mmdet3d_plugin.unidrivevla", plugin / "unidrivevla"),
        ("projects.mmdet3d_plugin.unidrivevla.dense_heads", plugin / "unidrivevla" / "dense_heads"),
        ("projects.mmdet3d_plugin.unidrivevla.detectors", plugin / "unidrivevla" / "detectors"),
    ]:
        m = types.ModuleType(pkg)
        m.__path__ = [str(p)]
        sys.modules[pkg] = m

    _mkmod("projects.mmdet3d_plugin.ops.deformable_aggregation",
           DeformableAggregationFunction=types.SimpleNamespace(apply=O.apply))
    _mkmod("projects.mmdet3d_plugin.losses.collision_loss", CollisionLoss=object)
    _mkmod("projects.mmdet3d_plugin.losses.plan_map_loss", GTMapBoundLoss=object, GTMapDirectionLoss=object)
    _mkmod("projects.mmdet3d_plugin.models.detection3d.target", SparseBox3DTarget=object)
    _mkmod("projects.mmdet3d_plugin.models.detection3d.losses", SparseBox3DLoss=object)
    _mkmod("projects.mmdet3d_plugin.models.map.target", SparsePoint3DTarget=object)
    _mkmod("projects.mmdet3d_plugin.models.map.loss", SparseLineLoss=object)
    _mkmod("projects.mmdet3d_plugin.unidrivevla.dense_heads.flex_attention_opt",
           build_blockmask_unidrive=None, flex_attention_forward_optimized=None)

    class _DummyOcc(nn.Module):
        def __init__(self, *a, **k):
            super().__init__()

    _mkmod("projects.mmdet3d_plugin.unidrivevla.dense_heads.modules",
           OccLatentDecoder=_DummyOcc, DenseDepthNet=nn.Identity)

    importlib.import_module("projects.mmdet3d_plugin.ops")
    for m in [
        "models.attention", "models.separate_attn", "models.blocks", "models.instance_bank",
        "models.detection3d.detection3d_blocks", "models.detection3d.decoder",
        "models.map.map_blocks", "models.map.decoder",
        "models.ego.blocks", "models.ego.instance_bank",
        "models.motion.blocks", "models.motion.motion_blocks", "models.motion.decoder", "models.motion.instance_queue",
        "unidrivevla.dense_heads.unified_perception_decoder",
    ]:
        importlib.import_module(f"projects.mmdet3d_plugin.{m}")

    # Remove flash_attn stubs before importing transformers so is_flash_attn_2_available() stays False
    for name in list(sys.modules):
        if name == "flash_attn" or name.startswith("flash_attn."):
            del sys.modules[name]

    for m in [
        "unidrivevla.dense_heads.qwenvl3_vla_planning_head",
        "unidrivevla.detectors.unidrivevla",
    ]:
        importlib.import_module(f"projects.mmdet3d_plugin.{m}")

    # Parameter-free pure-PyTorch FlashAttention wrapper preserving FP16 dtype
    att = sys.modules["projects.mmdet3d_plugin.models.attention"]

    def _flash_fwd_preserve_dtype(self, q, kv, *args, **kwargs):
        in_dtype = q.dtype
        out, w = O.plain_flash_forward(self, q.float(), kv.float(), *args, **kwargs)
        return out.to(in_dtype), w

    att.FlashAttention.forward = _flash_fwd_preserve_dtype

    # Load Qwen2VLImageProcessor + AutoTokenizer directly (avoids AutoVideoProcessor -> torchvision)
    from transformers import AutoTokenizer, Qwen2VLImageProcessor
    vlm_mod = sys.modules["projects.mmdet3d_plugin.unidrivevla.dense_heads.unidrivevla_vlm_qwenvl3"]

    def _load_processor(path):
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        ip = Qwen2VLImageProcessor.from_pretrained(path, local_files_only=True)
        return types.SimpleNamespace(tokenizer=tok, image_processor=ip)

    vlm_mod.AutoProcessor = types.SimpleNamespace(from_pretrained=_load_processor)
    return {"shims": shims, "vlm_mod": vlm_mod}


def merge_lora_and_extract_sd(raw_sd: dict, lora_alpha: float = LORA_ALPHA, lora_r: float = LORA_R) -> tuple[dict, int]:
    """Merge PEFT LoRA weights into base_layer weights in FP32 and drop training-only occ_decoder / loss_planning keys."""
    scale = lora_alpha / lora_r
    merged: dict = {}
    lora_a: dict = {}
    lora_b: dict = {}
    base_layers: dict = {}

    for k in list(raw_sd.keys()):
        v = raw_sd.pop(k)
        if k.startswith("planning_head.occ_decoder.") or k.startswith("planning_head.loss_planning."):
            continue
        if ".lora_A.default.weight" in k:
            stem = k.replace(".base_model.model.", ".").replace(".lora_A.default.weight", "")
            lora_a[stem] = v
        elif ".lora_B.default.weight" in k:
            stem = k.replace(".base_model.model.", ".").replace(".lora_B.default.weight", "")
            lora_b[stem] = v
        elif ".base_layer.weight" in k:
            stem = k.replace(".base_model.model.", ".").replace(".base_layer.weight", "")
            base_layers[stem] = v
        else:
            nk = k.replace(".base_model.model.", ".")
            merged[nk] = v

    if not (set(lora_a) == set(lora_b) == set(base_layers)):
        raise RuntimeError(f"unidrivevla: LoRA key mismatch A={len(lora_a)} B={len(lora_b)} base={len(base_layers)}")
    for stem, w_base in base_layers.items():
        w_m = w_base.float() + scale * (lora_b[stem].float() @ lora_a[stem].float())
        merged[f"{stem}.weight"] = w_m.to(torch.float16)
    return merged, len(base_layers)


def _check_known_shas(weights_root: Path) -> None:
    for ws in SPEC.weights:
        sub = weights_root / ws.subdir
        for rel, expected in ws.known_sha256:
            p = sub / rel
            if not p.is_file():
                raise FileNotFoundError(f"unidrivevla: missing weight file {p}")
            got = _sha256(p)
            if got != expected:
                raise RuntimeError(f"unidrivevla: sha256 mismatch for {ws.subdir}/{rel}: got {got}, expected {expected}")


def load_model(
    repo: Path,
    deps_dir: Path,
    ckpt_path: Path,
    vlm_cfg_dir: Path,
    device: str = "cpu",
    check_sha: bool = False,
) -> tuple[nn.Module, dict]:
    """Load official UniDriveVLA nuScenes 2B Stage-3 weights in FP16 with SDPA (no BF16, no FlashAttn)."""
    torch._dynamo.config.disable = True
    ckpt_path = Path(ckpt_path).resolve()
    vlm_cfg_dir = Path(vlm_cfg_dir).resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"unidrivevla: missing checkpoint {ckpt_path}")
    size = ckpt_path.stat().st_size
    if size != CKPT_BYTES:
        raise RuntimeError(f"unidrivevla: {ckpt_path} is {size} B, expected {CKPT_BYTES} B")
    if check_sha:
        got = _sha256(ckpt_path)
        if got != CKPT_SHA256:
            raise RuntimeError(f"unidrivevla: checkpoint sha256 {got} != {CKPT_SHA256}")

    imp = _import_official(repo, deps_dir)
    shims = imp["shims"]
    vlm_mod = imp["vlm_mod"]

    # Build Qwen3VL + experts on meta device (0 RAM), materialized directly from checkpoint via assign=True
    _orig_q3vl = vlm_mod.Qwen3VLForConditionalGeneration
    _orig_q3txt = vlm_mod.Qwen3VLTextModel
    vlm_mod.Qwen3VLForConditionalGeneration = lambda *a, **k: _with_meta(_orig_q3vl, *a, **k)
    vlm_mod.Qwen3VLTextModel = lambda *a, **k: _with_meta(_orig_q3txt, *a, **k)

    cfg_path = Path(repo).resolve() / CONFIG_REL
    ns: dict = {}
    exec(compile(cfg_path.read_text(), str(cfg_path), "exec"), ns)
    model_cfg = copy.deepcopy(ns["model"])
    ph = model_cfg["planning_head"]
    ph["pretrained_path"] = str(vlm_cfg_dir)
    ph["dtype"] = "float32"  # avoids ValueError in to_bfloat16_for_selected_params; we cast to FP16 below
    ph["lora_cfg"] = None
    ph["loss_planning"] = None
    ph["inference_attn_impl"] = "sdpa"

    ud = ph["unified_decoder_cfg"]
    for k in ("det_sampler", "map_sampler", "motion_sampler",
              "loss_det_cls", "loss_det_reg", "loss_map_cls", "loss_map_reg",
              "loss_ego_status", "loss_motion_cls", "loss_motion_reg"):
        ud[k] = None

    try:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            np.save(tdp / "det.npy", np.full((900, 11), np.nan, dtype=np.float32))
            np.save(tdp / "map.npy", np.full((100, 40), np.nan, dtype=np.float32))
            np.save(tdp / "motion.npy", np.full((10, 6, 12, 2), np.nan, dtype=np.float32))
            ud["det_instance_bank"]["anchor"] = str(tdp / "det.npy")
            ud["map_instance_bank"]["anchor"] = str(tdp / "map.npy")
            ud["motion_anchor"] = str(tdp / "motion.npy")

            torch.set_default_dtype(torch.float16)
            try:
                model = shims["build_from_cfg"](model_cfg, shims["DETECTORS"])
            finally:
                torch.set_default_dtype(torch.float32)
    finally:
        vlm_mod.Qwen3VLForConditionalGeneration = _orig_q3vl
        vlm_mod.Qwen3VLTextModel = _orig_q3txt

    # Keep visual attention on SDPA (upstream forward_test sets flash_attention_2 before calling embed_prefix)
    vis_mod = model.planning_head.qwen3_vl_with_expert.qwen3_vl.visual
    _orig_vis_fwd = vis_mod.forward

    def _vis_fwd_sdpa(*a, **k):
        vis_mod.config._attn_implementation = "sdpa"
        return _orig_vis_fwd(*a, **k)

    vis_mod.forward = _vis_fwd_sdpa

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_sd = ckpt["module"]
    del ckpt
    gc.collect()

    sd, n_lora = merge_lora_and_extract_sd(raw_sd)
    del raw_sd
    gc.collect()

    for k in list(sd.keys()):
        v = sd[k]
        if not v.is_floating_point():
            continue
        if k.startswith("planning_head.action_out_proj."):
            sd[k] = v.to(torch.float32)  # upstream line 1842 casts suffix_out to float32 before action_out_proj
        elif v.dtype != torch.float16:
            sd[k] = v.to(torch.float16)

    emb_k = "planning_head.qwen3_vl_with_expert.qwen3_vl.model.language_model.embed_tokens.weight"
    lm_k = "planning_head.qwen3_vl_with_expert.qwen3_vl.lm_head.weight"
    if emb_k in sd and lm_k not in sd:
        sd[lm_k] = sd[emb_k]

    for _, p in list(model.named_parameters()):
        if not p.is_meta and p.is_floating_point() and p.dtype != torch.float16:
            p.data = p.data.to(torch.float16)
    for _, b in list(model.named_buffers()):
        if not b.is_meta and b.is_floating_point() and b.dtype != torch.float16:
            b.data = b.data.to(torch.float16)

    n_loaded = len(sd)
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    del sd
    gc.collect()
    if missing or unexpected:
        raise RuntimeError(f"unidrivevla: state_dict mismatch missing={len(missing)} {missing[:5]} "
                           f"unexpected={len(unexpected)} {unexpected[:5]}")

    # Re-materialize non-persistent meta RoPE inv_freq buffers in FP32
    for mod_name, mod in model.named_modules():
        for bname, buf in list(mod.named_buffers(recurse=False)):
            if buf is not None and buf.is_meta:
                if bname == "inv_freq" and hasattr(mod, "rope_init_fn"):
                    inv_freq, attn_sc = mod.rope_init_fn(mod.config, device=torch.device("cpu"))
                    mod.register_buffer("inv_freq", inv_freq, persistent=False)
                    if hasattr(mod, "attention_scaling"):
                        mod.attention_scaling = attn_sc
                elif bname == "inv_freq":
                    dim = buf.shape[0] * 2
                    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
                    mod.register_buffer("inv_freq", inv_freq, persistent=False)
                else:
                    raise RuntimeError(f"unidrivevla: unmaterialized meta buffer {mod_name}.{bname}")

    own = model.state_dict()
    for aname, shape in ANCHOR_SHAPES.items():
        t = own[aname]
        if tuple(t.shape) != shape or not torch.isfinite(t).all():
            raise RuntimeError(f"unidrivevla: invalid anchor {aname}: shape={tuple(t.shape)}")

    bf16 = [n for n, p in model.named_parameters() if p.dtype == torch.bfloat16]
    bf16 += [n for n, b in model.named_buffers() if b.dtype == torch.bfloat16]
    if bf16:
        raise RuntimeError(f"unidrivevla: BF16 tensors found: {bf16[:5]}")

    model.eval()
    if device != "cpu":
        model.to(device)
    gc.collect()

    import transformers
    info = {
        "weights_matched": f"{n_loaded}/{len(own)}",
        "lora_merged": n_lora,
        "params": int(sum(p.numel() for p in model.parameters())),
        "dtype": "float16 (action_out_proj + RoPE inv_freq float32)",
        "attn_implementation": "sdpa",
        "transformers_version": transformers.__version__,
        "device": device,
        "checkpoint": CKPT_FILE,
        "checkpoint_sha256": CKPT_SHA256,
        "repo_sha": SPEC.repo_sha,
    }
    return model, info


def _with_meta(fn, *a, **k):
    with torch.device("meta"):
        return fn(*a, **k)


# -------------------- Inputs --------------------
def lidar2img_all() -> np.ndarray:
    """(6, 4, 4) float32 projection_mat: K' (960x544, scale 544/900, crop_left 3) @ inv(cam2ego) @ LIDAR2EGO."""
    out = []
    for c in SPEC.cams:
        fx, fy, cx, cy = c.intrinsics
        k = np.eye(4, dtype=np.float64)
        k[0, 0], k[1, 1], k[0, 2], k[1, 2] = fx, fy, cx, cy
        out.append(k @ np.linalg.inv(V.cam2ego(c)) @ SD.LIDAR2EGO)
    return np.stack(out, axis=0).astype(np.float32)


def image_tensor(frame: dict) -> torch.Tensor:
    """6 rendered RGB uint8 960x544 images -> (1, 6, 3, 544, 960) float32 BGR [0..255].

    embed_image_tensor flips channels [2, 1, 0] (BGR->RGB) and clamps to [0, 255] uint8 before Qwen2VLImageProcessor.
    """
    out = np.zeros((1, len(CAMS), 3, IMG_H, IMG_W), dtype=np.float32)
    for i, name in enumerate(CAMS):
        img = np.asarray(frame[name])
        if img.shape != (IMG_H, IMG_W, 3) or img.dtype != np.uint8:
            raise ValueError(f"unidrivevla: {name} expected uint8 ({IMG_H}, {IMG_W}, 3), got {img.dtype} {img.shape}")
        bgr = img[:, :, ::-1]
        out[0, i] = np.transpose(bgr, (2, 0, 1))
    return torch.from_numpy(out)


def ego_history_to_lidar(ego: dict) -> torch.Tensor:
    """4 NAVSIM ego FLU [x_fwd, y_left, ...] poses -> (1, 4, 2) float32 nuScenes LiDAR [x_right, y_fwd], ending at (0, 0)."""
    raw_hist = list(ego.get("history") or [[0.0, 0.0, 0.0]])
    if len(raw_hist) < NUM_HISTORY:
        raw_hist = [raw_hist[0]] * (NUM_HISTORY - len(raw_hist)) + raw_hist
    pts = raw_hist[-NUM_HISTORY:]
    lidar_xy = np.array([[-float(p[1]), float(p[0])] for p in pts], dtype=np.float32)
    lidar_xy = lidar_xy - lidar_xy[-1:]
    return torch.from_numpy(lidar_xy[None])


def build_inputs(frames: list[dict], ego: dict) -> dict:
    """Build weight-free inputs matching UniDriveVLA forward_test."""
    if not frames:
        raise ValueError("unidrivevla: empty frames")
    img = image_tensor(frames[-1])
    proj = torch.from_numpy(lidar2img_all()[None])  # (1, 6, 4, 4)
    image_wh = torch.tensor([[[float(IMG_W), float(IMG_H)]] * len(CAMS)], dtype=torch.float32)
    can_frames = list(ego.get("can_bus_frames") or [])
    if can_frames:
        snap = can_frames[-1]
        t_global = SD.lidar2global(snap)
        ts = float(snap.get("time", 0.0))
    else:
        t_global = np.eye(4, dtype=np.float64)
        ts = 0.0
    t_global_inv = np.linalg.inv(t_global)
    cmd_idx = V.vad_command(ego.get("command", [0.0, 1.0, 0.0, 0.0]))
    hist_traj = ego_history_to_lidar(ego)
    return {
        "img": img,
        "projection_mat": proj,
        "image_wh": image_wh,
        "T_global": torch.from_numpy(t_global),
        "T_global_inv": torch.from_numpy(t_global_inv),
        "timestamp": torch.tensor([ts], dtype=torch.float64),
        "command": torch.tensor([cmd_idx], dtype=torch.long),
        "hist_traj": hist_traj,
    }


def run_forward(model: nn.Module, inputs: dict, device: str = "cpu", noise_seed: int = NOISE_SEED) -> tuple[torch.Tensor, dict]:
    """Run one deterministic FP16 SDPA UniDriveVLA forward_test pass; returns (1, 6, 2) LiDAR waypoints."""
    ud = model.planning_head.unified_decoder
    for bank_name in ("det_instance_bank", "map_instance_bank", "ego_instance_bank"):
        bank = getattr(ud, bank_name, None)
        if bank is not None and hasattr(bank, "reset"):
            bank.reset()

    gen = torch.Generator(device="cpu").manual_seed(noise_seed)
    noise = torch.randn((1, 6, 2), generator=gen, dtype=torch.float32).to(device)
    img_metas = [{
        "T_global": inputs["T_global"].numpy(),
        "T_global_inv": inputs["T_global_inv"].numpy(),
        "timestamp": float(inputs["timestamp"][0].item()),
    }]
    cmd_idx = int(inputs["command"][0].item())
    cmd_oh = torch.zeros((1, 3), dtype=torch.float32, device=device)
    cmd_oh[0, cmd_idx] = 1.0
    with torch.no_grad():
        out = model.planning_head.forward_test(
            img=inputs["img"].to(device),
            timestamp=inputs["timestamp"].to(device),
            projection_mat=inputs["projection_mat"].to(device),
            image_wh=inputs["image_wh"].to(device),
            gt_ego_fut_cmd=cmd_oh,
            hist_traj=inputs["hist_traj"].to(device),
            noise=noise,
            img_metas=img_metas,
        )
    traj = out["traj"].detach().float().cpu()  # (1, 6, 2) in nuScenes LiDAR frame
    return traj, {"noise_seed": noise_seed, "cmd_idx": cmd_idx}


class UniDriveVlaAdapter(Adapter):
    def prepare_preprocess(self) -> None:
        """preprocess() is pure numpy/torch; nothing to fetch."""

    def setup(self) -> None:
        self.repo = self.cache / "repos" / self.rover
        provenance.ensure_repo(self.repo, self.spec.repo, self.spec.repo_sha)
        provenance.ensure_weights(self.cache / "weights", self.spec.weights)
        self.deps_dir = ensure_deps(self.cache / "pydeps" / self.rover, self.repo)
        self.ckpt_path = self.cache / "weights" / self.spec.weights[0].subdir / CKPT_FILE
        self.vlm_cfg_dir = self.cache / "weights" / self.spec.weights[1].subdir

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.info = load_model(
            self.repo, self.deps_dir, self.ckpt_path, self.vlm_cfg_dir, device=self.device, check_sha=False
        )

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        return build_inputs(frames, ego)

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return run_forward(self.model, inputs, device=self.device)

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(
            trajectory=V.lidar_to_plan(raw),
            dt=DT,
            frame="navsim_ego",
            heading_source="derived_tangent",
        )

    def single(self) -> dict:
        self.open()
        grad = np.linspace(50, 200, IMG_W, dtype=np.float64)[None, :, None].repeat(IMG_H, 0).repeat(3, 2)
        frame = {n: grad.astype(np.uint8) for n in CAMS}
        ego = {
            "command": [0.0, 1.0, 0.0, 0.0],
            "history": [[-6.0, 0.0, 0.0], [-4.0, 0.0, 0.0], [-2.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            "can_bus_frames": [{"pos": [0.0, 0.0, 0.0], "yaw": 0.0, "pitch": 0.0, "roll": 0.0, "time": 0.0}],
        }
        inputs = self.preprocess([frame], ego)
        raw, extra = self.forward(inputs)
        p = self.to_plan(raw)
        return {
            "state": "loaded",
            **self.info,
            "input": "gradient 960x544 images x 6 nuScenes cameras, Straight, 4 m/s history",
            "poses": int(p.trajectory.shape[1]),
            "first_pose": [round(float(x), 4) for x in p.trajectory[0, 0]],
            "last_pose": [round(float(x), 4) for x in p.trajectory[0, -1]],
            **extra,
        }
