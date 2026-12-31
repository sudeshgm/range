"""Trajectory-aware VLM planner (BiroAd/trajectory-aware-vlm), Qwen3.5-4B + LoRA, 16,384-trajectory vocabulary.

Official code: BiroAd/trajectory-aware-vlm @a6e87bc80f2190d4420ca1a4bf994e80b86d5b3c.
Official weights: Hugging Face BiroAd/trajectory-aware-vlm
  final_policy/stage4_rl_policy.ckpt (364,368,368 B, sha256 15205d07..., FP32, trained parameters only)
  scorer/stage3_scorer.ckpt (395,187,739 B, sha256 e390ca1f..., FP32, LoRA, heads and sub-score heads)
  The frozen backbone is the public Qwen/Qwen3.5-4B (two safetensors shards, 9.32 GB, stored BF16).

Official path (vision_llm_lora_features.py, agent yaml, select_trajectory) -> adapter:
  cameras   current frame only. Panorama layout: front row L0[:,416:-416] | F0 | R0[:,416:-416], rear row
            R1 | B0 | L1; each row centre-cropped to 6:1 and resized to 768x128. Front zoom F0[290:674, 768:1152].
            12 tiles of 128 plus the zoom, qwen normalization (mean = std = 0.5), strips layout.
  ego       velocity (2), acceleration (2), driving command argmax (left, straight, right, unknown) as prompt text.
  selection mixture: argmax of log p + 10 * log predicted PDM total from the scorer's sub-score heads.
            The offline consistency rule against the previous plan is not applied (it is a post-process on saved
            predictions that re-simulates both plans with the PDM simulator).
  output    (1, 8, 3) poses at 0.5 s with heading.
Merge: the policy checkpoint holds every parameter the stage-4 run trained; the scorer supplies the frozen
sub-score heads (and the training-only aux decoder, which is not built at inference). Policy keys win.
FP16 on CUDA, FP32 on CPU. BF16 backbone tensors are cast tensor by tensor.
CPU check: tiny random-init model of the same architecture (4 language layers, 2 vision blocks) unless
TRAJ_VLM_FULL_CPU=1.
Deps: transformers==5.20.2, peft==0.21.2 isolated in cache/pydeps/traj_vlm. flash-linear-attention is optional;
without it transformers uses its reference PyTorch kernel for the Gated DeltaNet layers.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import types
import urllib.request
from pathlib import Path

import numpy as np
import torch

import pinned_fetch
from adapters.base import Adapter, legacy_single_command

REPO = "https://github.com/BiroAd/trajectory-aware-vlm.git"
REPO_SHA = "a6e87bc80f2190d4420ca1a4bf994e80b86d5b3c"
HF_REPO = "BiroAd/trajectory-aware-vlm"
QWEN_REPO = "Qwen/Qwen3.5-4B"
POLICY = "final_policy/stage4_rl_policy.ckpt"
SCORER = "scorer/stage3_scorer.ckpt"
POLICY_BYTES = 364368368
SCORER_BYTES = 395187739
QWEN_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json", "vocab.json",
              "merges.txt", "chat_template.jinja", "video_preprocessor_config.json")
QWEN_WEIGHTS = ("model.safetensors-00001-of-00002.safetensors", "model.safetensors-00002-of-00002.safetensors",
                "model.safetensors.index.json")
CAMS = ("cam_l0", "cam_f0", "cam_r0", "cam_r1", "cam_b0", "cam_l1")
TILE = 128
POSES = 8
MIXTURE_LAMBDA = 10.0
PDM_KEYS = ("no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance",
            "traffic_light_compliance", "ego_progress", "time_to_collision_within_bound", "lane_keeping",
            "history_comfort")
MULT_KEYS = PDM_KEYS[:4]
WEIGHTS = {"ego_progress": 5.0, "time_to_collision_within_bound": 5.0, "lane_keeping": 2.0, "history_comfort": 2.0}
DEPS_MARKER = ".traj_vlm_deps_v1"


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def _install(deps_dir: Path, pkgs, idx=()) -> None:
    if importlib.util.find_spec("pip") is not None:
        cmd = [sys.executable, "-m", "pip", "install"]
    elif shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--python", sys.executable]
    else:
        raise RuntimeError("neither pip nor uv available")
    subprocess.run([*cmd, "--quiet", "--no-deps", "--target", str(deps_dir), *idx, *pkgs], check=True)


def ensure_deps(deps_dir: Path) -> str:
    deps_dir = Path(deps_dir)
    marker = deps_dir / DEPS_MARKER
    if not marker.is_file():
        deps_dir.mkdir(parents=True, exist_ok=True)
        _install(deps_dir, ["transformers==5.20.2", "peft==0.21.2", "accelerate", "huggingface_hub", "safetensors",
                            "tokenizers", "regex", "pyyaml", "filelock", "tqdm", "packaging"])
        _install(deps_dir, ["opencv-python-headless"], ["--default-index", "https://pypi.org/simple"])
        tv = "torchvision==0.29.2+cpu" if torch.version.cuda is None else "torchvision==0.29.2"
        idx = ["--index-url", "https://download.pytorch.org/whl/cpu"] if torch.version.cuda is None else []
        _install(deps_dir, [tv], idx)
        for d in deps_dir.iterdir():
            if d.name in ("torch", "triton", "functorch", "torchgen") or d.name.startswith(
                    ("torch-", "nvidia", "cuda_", "triton-")):
                shutil.rmtree(d) if d.is_dir() else d.unlink()
        marker.write_text("ok\n")
    p = str(deps_dir)
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)
    import transformers
    if transformers.__version__ != "5.20.2":
        raise RuntimeError(f"trajectory VLM needs transformers 5.20.2, found {transformers.__version__}")
    return p


def ensure_qwen_side(folder: Path) -> Path:
    """Config and tokenizer files of Qwen/Qwen3.5-4B (small)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in QWEN_FILES:
        dst = folder / name
        if dst.is_file() and dst.stat().st_size > 0:
            continue
        tmp = dst.with_suffix(dst.suffix + ".part")
        urllib.request.urlretrieve(f"https://huggingface.co/{QWEN_REPO}/resolve/main/{name}", tmp)
        tmp.replace(dst)
    return folder


def _find(folder: Path, rel: str, size: int) -> Path:
    folder = Path(folder)
    for path in (folder / rel, folder / "traj_vlm" / rel, folder / Path(rel).name):
        if path.is_file() and path.stat().st_size == size:
            return path
    raise FileNotFoundError(
        f"trajectory VLM weight {rel} missing or not {size} bytes under {folder}. "
        "Run ROVER=traj_vlm bash gpu_jobs/mars-three/download_weights.sh first."
    )


def ensure_weights(folder: Path, qwen: Path) -> tuple[Path, Path, Path]:
    policy = _find(folder, POLICY, POLICY_BYTES)
    scorer = _find(folder, SCORER, SCORER_BYTES)
    qwen = Path(qwen)
    for name in QWEN_WEIGHTS[:2]:
        if not (qwen / name).is_file():
            raise FileNotFoundError(
                f"Qwen3.5-4B backbone {name} missing under {qwen}. "
                "Run ROVER=traj_vlm bash gpu_jobs/mars-three/download_weights.sh first."
            )
    return policy, scorer, qwen


def _stub_imports() -> None:
    """nuplan, pytorch_lightning and NAVSIM data classes are imported by the official modules but unused at inference."""
    import navsim_path
    navsim_path.stub_nuplan_for_pad()
    for name in ("nuplan.common.actor_state.oriented_box", "nuplan.common.actor_state.state_representation"):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
    sys.modules["nuplan.common.actor_state.oriented_box"].OrientedBox = object
    sys.modules["nuplan.common.actor_state.state_representation"].StateSE2 = object
    if "pytorch_lightning" not in sys.modules:
        pl = types.ModuleType("pytorch_lightning")
        pl.LightningModule = torch.nn.Module
        pl.Callback = object
        sys.modules["pytorch_lightning"] = pl
    for nm in ("navsim.common.dataclasses", "navsim.planning.scenario_builder.navsim_scenario_utils"):
        if nm not in sys.modules:
            sys.modules[nm] = types.ModuleType(nm)
    dc = sys.modules["navsim.common.dataclasses"]
    for a in ("AgentInput", "Scene", "SensorConfig", "Trajectory"):
        if not hasattr(dc, a):
            setattr(dc, a, object)
    su = sys.modules["navsim.planning.scenario_builder.navsim_scenario_utils"]
    if not hasattr(su, "tracked_object_types"):
        su.tracked_object_types = {}


def _import_official(repo: Path):
    repo = str(repo)
    if repo not in sys.path:
        sys.path.insert(1, repo)
    _stub_imports()
    for pkg, path in (("navsim", "navsim"), ("navsim.agents", "navsim/agents"),
                      ("navsim.agents.vision_llm_lora", "navsim/agents/vision_llm_lora")):
        if pkg not in sys.modules or not getattr(sys.modules[pkg], "__path__", None):
            mm = types.ModuleType(pkg)
            mm.__path__ = [str(Path(repo) / path)]
            mm.__package__ = pkg
            mm.__spec__ = importlib.machinery.ModuleSpec(pkg, loader=None, is_package=True)
            sys.modules[pkg] = mm
    from navsim.agents.vision_llm_lora.vision_llm_lora_config import VisionLLMLoRAConfig
    from navsim.agents.vision_llm_lora import vision_llm_lora_model as vlm
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    return VisionLLMLoRAConfig, vlm, TrajectorySampling


def _config(VisionLLMLoRAConfig, repo: Path, qwen: Path, dtype: str):
    return VisionLLMLoRAConfig(
        codebook_path=str(Path(repo) / "navsim/agents/vision_llm_lora/codebook/16384_8step.npy"),
        architecture=str(qwen),
        camera_layout="panorama", thumbnail="front_zoom", camera_width=TILE, camera_height=TILE,
        swap_red_blue=False, image_normalization="qwen", patch_order="merge_window", image_layout="strips",
        image_tokens="qwen",
        llm_lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                                 "in_proj_qkv", "in_proj_z", "out_proj"],
        late_ego_fusion=False, command_in_prompt=True, ego_state_tokens=True,
        torch_dtype=dtype, attn_implementation="sdpa",
        training_phase=3, head_type="trajectory_embedding", head_hidden_dim=1024, num_planner_queries=8,
        vision_lora_r=16, vision_lora_alpha=32, pdm_score_loss_weight=5.0,
    )


def _random_init(model: torch.nn.Module) -> None:
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, prm in model.named_parameters():
            if "norm" in name.lower() and name.endswith("weight"):
                prm.fill_(1.0)
            elif name.endswith("bias"):
                prm.zero_()
            else:
                prm.normal_(0.0, 0.02, generator=gen)


def _tiny_qwen(qwen: Path, out: Path) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name in QWEN_FILES:
        shutil.copy2(Path(qwen) / name, out / name)
    cfg = json.loads((Path(qwen) / "config.json").read_text())
    tc = cfg["text_config"]
    tc["num_hidden_layers"] = 4
    tc["layer_types"] = tc["layer_types"][:4]
    cfg["vision_config"]["depth"] = 2
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    return out


def _clean(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        kk = k.replace("agent.", "", 1) if k.startswith("agent.") else k
        kk = kk.replace("_vlm_model._orig_mod.", "_vlm_model.")
        if kk.startswith("_vlm_model."):
            kk = kk[len("_vlm_model."):]
        if kk.startswith("vision_encoder."):
            kk = "model.visual." + kk[len("vision_encoder."):]
        out[kk] = v
    return out


def load_model(repo: Path, qwen: Path, policy: Path | None, scorer: Path | None, device: str, tiny_dir: Path):
    VisionLLMLoRAConfig, vlm, TrajectorySampling = _import_official(repo)
    tiny = device == "cpu" and os.environ.get("TRAJ_VLM_FULL_CPU") != "1"
    dtype = torch.float16 if device == "cuda" else torch.float32
    src = _tiny_qwen(qwen, tiny_dir) if tiny else Path(qwen)
    cfg = _config(VisionLLMLoRAConfig, repo, src, "float16" if dtype == torch.float16 else "float32")

    from transformers import AutoModel
    orig = AutoModel.from_pretrained
    if tiny:
        from transformers import AutoConfig

        def from_cfg(path, **kw):
            c = AutoConfig.from_pretrained(path)
            return AutoModel.from_config(c, attn_implementation=kw.get("attn_implementation")).to(dtype)

        AutoModel.from_pretrained = staticmethod(from_cfg)
    try:
        model = vlm.VisionLLMLoRAModel(TrajectorySampling(time_horizon=4, interval_length=0.5), cfg)
    finally:
        AutoModel.from_pretrained = orig

    if tiny:
        _random_init(model)
        matched, loaded = "n/a", "tiny random-init (CPU)"
    else:
        if policy is None or scorer is None:
            raise FileNotFoundError("trajectory VLM checkpoints required")
        base = _clean(torch.load(scorer, map_location="cpu", weights_only=False)["state_dict"])
        pol = _clean(torch.load(policy, map_location="cpu", weights_only=False)["state_dict"])
        merged = {**base, **pol}
        own = model.state_dict()
        load = {}
        for k, v in merged.items():
            if k.startswith("aux_decoder."):
                continue
            if k not in own:
                raise RuntimeError(f"trajectory VLM checkpoint key not in model: {k}")
            if tuple(own[k].shape) != tuple(v.shape):
                raise RuntimeError(f"trajectory VLM shape mismatch {k}: {tuple(v.shape)} vs {tuple(own[k].shape)}")
            load[k] = v.to(dtype) if v.is_floating_point() else v
        missing = [k for k in own if k not in load and "lora_" not in k]
        # Backbone tensors come from Qwen3.5-4B; everything trained must be in the merged checkpoints.
        trained_missing = [k for k in missing if not k.startswith("model.")]
        if trained_missing:
            raise RuntimeError(f"trajectory VLM missing trained tensors: {trained_missing[:5]}")
        model.load_state_dict(load, strict=False)
        matched = f"{len(load)}/{len(load)}"
        loaded = "real BiroAd/trajectory-aware-vlm stage4 policy + stage3 scorer + Qwen/Qwen3.5-4B"
        del base, pol, merged, load

    model.to(device=device, dtype=dtype).eval().requires_grad_(False)
    bad = [n for n, p in model.named_parameters() if p.dtype == torch.bfloat16]
    if bad:
        raise RuntimeError(f"BF16 parameters remain: {bad[:3]}")
    info = {
        "model": "trajectory-aware VLM planner (Qwen3.5-4B + LoRA, 16384-trajectory vocabulary)",
        "params": int(sum(p.numel() for p in model.parameters())),
        "weights": loaded,
        "checkpoint_tensors": matched,
        "dtype": str(dtype),
        "tiny": tiny,
        "selection": "mixture log p + 10 log predicted score",
    }
    return model, info


def panorama_tiles(cams: dict) -> torch.Tensor:
    """Official panorama layout + front zoom, from RGB uint8 1920x1080 images. Returns (13, 3, 128, 128)."""
    import cv2
    from PIL import Image

    def row(images):
        strip = np.concatenate(images, axis=1)
        height = round(strip.shape[1] / 6)
        y0 = (strip.shape[0] - height) // 2
        return cv2.resize(strip[y0: y0 + height], (6 * TILE, TILE), interpolation=cv2.INTER_LANCZOS4)

    front = row([cams["cam_l0"][:, 416:-416], cams["cam_f0"], cams["cam_r0"][:, 416:-416]])
    rear = row([cams["cam_r1"], cams["cam_b0"], cams["cam_l1"]])
    canvas = np.concatenate([front, rear], axis=0)
    img = Image.fromarray(np.ascontiguousarray(canvas))
    tiles = [img.crop((c * TILE, r * TILE, (c + 1) * TILE, (r + 1) * TILE)) for r in range(2) for c in range(6)]
    zoom = cv2.resize(np.ascontiguousarray(cams["cam_f0"][290:674, 768:1152]), (TILE, TILE),
                      interpolation=cv2.INTER_LANCZOS4)
    tiles.append(Image.fromarray(zoom))
    arr = np.stack([np.asarray(t, dtype=np.uint8) for t in tiles])  # (13, 128, 128, 3)
    x = torch.from_numpy(arr.copy()).permute(0, 3, 1, 2).float() / 255.0
    return (x - 0.5) / 0.5


def mixture(traj_logits: torch.Tensor, score_logits: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    sub = score_logits.float().sigmoid()
    index = {k: i for i, k in enumerate(PDM_KEYS)}
    multi = torch.stack([sub[:, index[k]] for k in MULT_KEYS]).prod(dim=0)
    weighted = sum(w * sub[:, index[k]] for k, w in WEIGHTS.items())
    total = multi * weighted / sum(WEIGHTS.values())
    log_p = traj_logits.float().log_softmax(dim=-1)
    best = (log_p + MIXTURE_LAMBDA * total.clamp_min(1e-6).log()).argmax(dim=-1)
    return codebook[best]


def forward(model, camera_feature: torch.Tensor, velocity, acceleration, command):
    p = next(model.parameters())
    cmd = [float(x) for x in (command if command is not None else [0.0, 1.0, 0.0, 0.0])][:4]
    idx = int(np.argmax(cmd)) if any(cmd) else 3
    v = [float(x) for x in np.asarray(velocity, dtype=np.float64).reshape(-1)[:2]]
    a = [float(x) for x in np.asarray(acceleration, dtype=np.float64).reshape(-1)[:2]]
    feats = {
        "camera_feature": camera_feature.unsqueeze(0).to(p.device, p.dtype),
        "velocity": torch.tensor([v], dtype=torch.float32, device=p.device),
        "acceleration": torch.tensor([a], dtype=torch.float32, device=p.device),
        "driving_command": torch.tensor([idx], dtype=torch.long, device=p.device),
    }
    with torch.inference_mode():
        out = model(feats, teacher_forcing_seq=None, teacher_forcing_ratio=1.0)
        traj = mixture(out["trajectory_logits"], out["pdm_score_logits"], model.codebook)
    traj = traj.detach().float().cpu()
    if traj.ndim == 2:
        traj = traj[None]
    traj = traj[:, :POSES, :3]
    return traj, {"finite": bool(torch.isfinite(traj).all()), "command_index": idx,
                  "policy_argmax": int(out["trajectory_tokens"].reshape(-1)[0])}


class TrajVLMAdapter(Adapter):
    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "trajectory-aware-vlm")
        ensure_deps(self.cache / "pydeps" / "traj_vlm")
        self.qwen = ensure_qwen_side(self.cache / "weights" / "traj_vlm" / "qwen")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.policy = self.scorer = None
        if not (self.device == "cpu" and os.environ.get("TRAJ_VLM_FULL_CPU") != "1"):
            self.policy, self.scorer, self.qwen = ensure_weights(self.cache / "weights" / "traj_vlm", self.qwen)

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, info = load_model(self.repo, self.qwen, self.policy, self.scorer, self.device,
                                      self.cache / "weights" / "traj_vlm" / "tiny_qwen")
        self.info = {**info, "device": f"{self.device} {'fp16' if self.device == 'cuda' else 'fp32'}"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        cur = frames[-1]
        cams = {c: np.asarray(cur[c], dtype=np.uint8) for c in CAMS}
        return {"camera_feature": panorama_tiles(cams),
                "velocity": ego.get("velocity", (0.0, 0.0)),
                "acceleration": ego.get("acceleration", (0.0, 0.0)),
                "command": ego.get("command", [0.0, 1.0, 0.0, 0.0])}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.model, inputs["camera_feature"], inputs["velocity"], inputs["acceleration"],
                       inputs["command"])

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, 1920)[None, :, None].repeat(1080, 0).repeat(3, 2).astype(np.uint8)
        frame = {c: g for c in CAMS}
        ego = {"velocity": (6.0, 0.0), "acceleration": (0.0, 0.0), "command": [0.0, 1.0, 0.0, 0.0]}
        traj, extra = self.forward(self.preprocess([frame], ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 1920x1080 panorama (L0, F0, R0, R1, B0, L1) + front zoom, GO STRAIGHT, 6 m/s",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(x), 4) for x in traj[0, 0]],
                "last_pose": [round(float(x), 4) for x in traj[0, -1]],
                **extra,
                "command": legacy_single_command(traj)}
