"""SGDrive (LogosIntelligenceLab/SGDrive) InternVLChatModel_WM + stage3_rl planner, FP32, SDPA with flash off.

The functions below are moved unchanged from infer.py (2026-12-07), except that sg_setup is split into sg_prepare
(setup) and sg_load (load) with the same steps in the same order. SgdriveAdapter wires them to the Adapter contract.
"""

from __future__ import annotations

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

SPEC = registry.get("sgdrive")
SG_REPO = SPEC.repo
SG_SHA = SPEC.repo_sha
SG_STAGE1_FILES = ("model.safetensors", "config.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                   "added_tokens.json", "special_tokens_map.json", "generation_config.json")
SG_PLANNER_CKPT = "stage3_rl.ckpt"  # SGDrive-RL, the final stage (NAVSIM v1 PDMS 91.1)
# Pins from internvl_chat/internvl_chat.txt + pyproject.toml (transformers 4.37.2, timm 0.9.12, peft 0.10.0,
# accelerate<1). Installed with --no-deps into a private dir, so Kaggle's torch is never touched.
SG_PIP = ("transformers==4.37.2", "tokenizers==0.15.2", "huggingface_hub==0.24.7", "accelerate==0.34.2",
          "peft==0.10.0", "timm==0.9.12", "diffusers==0.30.3", "omegaconf==2.3.0",
          "antlr4-python3-runtime==4.9.3", "einops")
# Same values as scripts/evaluation/run_sgdrive_agent_pdm_score_evaluation.sh
SG_ENV = {"use_world_token": "True", "OCC_TOKEN_NUMBER": "625", "AGENT_TOKEN_NUMBER": "50", "GP_TOKEN_NUMBER": "1",
          "dream_world": "True", "_CHECK_PEFT": "0", "SGDRIVE_SYSTEM_PROMPT": "pdm",
          "SGDRIVE_ATTN_IMPLEMENTATION": "sdpa", "SGDRIVE_CACHE_MAX_LENGTH": "5000",
          "SGDRIVE_CACHE_ATTENTION_MASK": "world", "SGDRIVE_HISTORY_PROMPT_FORMAT": "legacy"}


def ensure_sg_repo(dest: Path) -> Path:
    if not (dest / "navsim" / "agents" / "sgdrive" / "sgdrive_backbone.py").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", SG_REPO, str(dest)])
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != SG_SHA:
        run(["git", "fetch", "--depth", "1", "origin", SG_SHA], cwd=dest)
        run(["git", "checkout", "--quiet", SG_SHA], cwd=dest)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != SG_SHA:
        raise SystemExit(f"SGDrive HEAD {sha} is not {SG_SHA}")
    return dest


def sg_weights(folder: Path) -> tuple[Path, Path]:
    """Files from `ROVER=sgdrive bash download_weights.sh`. Never downloaded here."""
    need = [folder / "stage1" / name for name in SG_STAGE1_FILES] + [folder / SG_PLANNER_CKPT]
    missing = [str(p) for p in need if not p.is_file() or p.stat().st_size == 0]
    if missing:
        raise FileNotFoundError(
            f"SGDrive weight missing: {missing}. Run ROVER=sgdrive bash gpu_jobs/mars-three/download_weights.sh "
            "first. No command invented."
        )
    return folder / "stage1", folder / SG_PLANNER_CKPT


def ensure_sg_deps(cache: Path) -> dict:
    torch_before = torch.__version__
    target = cache / "sgdeps"
    stamp = target / ".range_sgdeps"
    if not stamp.exists() or stamp.read_text() != "\n".join(SG_PIP):
        if target.exists():
            subprocess.check_call(["rm", "-rf", str(target)])
        target.mkdir(parents=True)
        run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--target", str(target), *SG_PIP])
        stamp.write_text("\n".join(SG_PIP))
    for name in [m for m in sys.modules if m.split(".")[0] in
                 {"transformers", "tokenizers", "huggingface_hub", "accelerate", "peft", "timm", "diffusers"}]:
        del sys.modules[name]
    sys.path.insert(0, str(target))
    try:
        import decord  # noqa: F401
    except Exception:  # noqa: BLE001 - internvl_preprocess imports decord for video only; images never use it
        mod = types.ModuleType("decord")

        def _no_video(*_a, **_k):
            raise RuntimeError("decord is not installed; SGDrive image path does not need it")

        mod.VideoReader, mod.cpu = _no_video, _no_video
        mod.__spec__ = importlib.machinery.ModuleSpec("decord", None)  # importlib.util.find_spec needs a real spec
        sys.modules["decord"] = mod
    import transformers

    if transformers.__version__ != "4.37.2":
        raise RuntimeError(f"transformers {transformers.__version__} loaded from {transformers.__file__}, need 4.37.2")
    if torch.__version__ != torch_before:
        raise RuntimeError(f"torch changed {torch_before} -> {torch.__version__}; refusing")
    import diffusers
    import peft
    import timm

    return {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
            "timm": timm.__version__, "diffusers": diffusers.__version__}


def sg_backbone_constants(repo: Path) -> dict:
    """Read the official system prompt and token strings straight from sgdrive_backbone.py (no copy drift)."""
    import ast

    tree = ast.parse((repo / "navsim" / "agents" / "sgdrive" / "sgdrive_backbone.py").read_text())
    want = {"IMG_CONTEXT_TOKEN", "IMG_START_TOKEN", "IMG_END_TOKEN", "WORLD_TOKEN", "WORLD_START_TOKEN",
            "WORLD_END_TOKEN", "DREAM_TOKEN", "DREAM_START_TOKEN", "DREAM_END_TOKEN", "PDM_SYSTEM_MESSAGE"}
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in want:
                found[node.targets[0].id] = ast.literal_eval(node.value)
    if set(found) != want:
        raise RuntimeError(f"sgdrive_backbone.py constants missing: {sorted(want - set(found))}")
    return found


def sg_dtype() -> torch.dtype:
    choice = os.environ.get("SGDRIVE_DTYPE", "fp32").lower()
    if choice not in {"fp32", "fp16"}:
        raise SystemExit("SGDRIVE_DTYPE must be fp32 or fp16 (no bf16 on a T4)")
    return torch.float32 if choice == "fp32" else torch.float16


def load_sg_vlm(repo: Path, stage1: Path, dtype: torch.dtype, device: str):
    """SGDriveBackbone(model_type='internvl_wm') loading, with bf16 replaced by fp32/fp16 and a strict key check."""
    from internvl.model.internvl_chat import InternVLChatConfig_WM, InternVLChatModel_WM
    from transformers import AutoTokenizer

    consts = sg_backbone_constants(repo)
    config = InternVLChatConfig_WM.from_pretrained(str(stage1))
    config.output_hidden_states = True
    config.system_message = consts["PDM_SYSTEM_MESSAGE"]
    attn = os.environ["SGDRIVE_ATTN_IMPLEMENTATION"]
    config.llm_config._attn_implementation = attn
    config.llm_config._attn_implementation_internal = attn
    config.occ_token_number = int(os.environ["OCC_TOKEN_NUMBER"])
    config.agent_token_number = int(os.environ["AGENT_TOKEN_NUMBER"])
    config.gp_token_number = int(os.environ["GP_TOKEN_NUMBER"])
    model, info = InternVLChatModel_WM.from_pretrained(
        str(stage1), config=config, torch_dtype=dtype, device_map=device, output_loading_info=True
    )
    if info.get("missing_keys") or info.get("unexpected_keys") or info.get("mismatched_keys"):
        raise RuntimeError(
            f"stage1/model.safetensors does not match InternVLChatModel_WM: missing {info.get('missing_keys')[:8]}, "
            f"unexpected {info.get('unexpected_keys')[:8]}, mismatched {info.get('mismatched_keys')[:8]}"
        )
    vlm_total = len(model.state_dict())
    model.range_weights_matched = f"{vlm_total - len(info.get('missing_keys') or [])}/{vlm_total}"
    model.config.llm_config._attn_implementation = attn
    model.config.llm_config.attn_implementation = attn
    model.language_model.config._attn_implementation = attn
    model.language_model.config.attn_implementation = attn
    model.eval()
    if os.environ.get("SGDRIVE_KEEP_LM_HEAD", "0") != "1":
        # cache_forward returns logits=None and SGDrive only reads hidden_states[-1]. Skipping the vocab projection
        # (5000 x 151688 fp32 = 3 GB) keeps the T4 under 16 GB. Hidden states are unchanged.
        class NoLogits(torch.nn.Module):
            def forward(self, hidden):
                return hidden[..., :0]

        model.language_model.lm_head = NoLogits()
        torch.cuda.empty_cache()
    tokenizer = AutoTokenizer.from_pretrained(str(stage1), trust_remote_code=True)
    model.system_message = consts["PDM_SYSTEM_MESSAGE"]
    model.img_context_token_id = tokenizer.convert_tokens_to_ids(consts["IMG_CONTEXT_TOKEN"])
    model.world_token_id = tokenizer.convert_tokens_to_ids(consts["WORLD_TOKEN"])
    model.dream_token_id = tokenizer.convert_tokens_to_ids(consts["DREAM_TOKEN"])
    for name in ("img_context_token_id", "world_token_id", "dream_token_id"):
        if getattr(model, name) in (None, tokenizer.unk_token_id):
            raise RuntimeError(f"tokenizer has no id for {name}")
    return model, tokenizer, consts


def sg_compile_mode() -> str:
    """sgdrive_dit.py decorates two `modulate` helpers with @torch.compile. Inductor needs a C compiler; without one
    (or with SGDRIVE_EAGER=1) the decorator is made an identity while the module is imported, i.e. plain eager."""
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc and os.environ.get("SGDRIVE_EAGER", "0") != "1":
        import torch._dynamo

        torch._dynamo.config.suppress_errors = True  # a failing compile falls back to eager instead of raising
        return f"torch.compile ({Path(cc).name}), eager on compile error"
    return "eager (no C compiler)" if not cc else "eager (SGDRIVE_EAGER=1)"


def load_sg_planner(ckpt_path: Path, device: str):
    """SGDriveAgent(dit_type='small', vlm_size='small', sampling_method='ddim', grpo=False).action_head."""
    mode = sg_compile_mode()
    compile_fn = torch.compile
    if mode.startswith("eager"):
        torch.compile = lambda model=None, **_kw: model if model is not None else (lambda fn: fn)
    try:
        from navsim.agents.sgdrive.sgdrive_diffusion_planner import (
            SGDriveDiffusionPlanner,
            SGDriveDiffusionPlannerConfig,
        )
    finally:
        torch.compile = compile_fn

    # make_sgdrive_config('small', action_dim=3, action_horizon=8, input_embedding_dim=384, sampling_method='ddim')
    dit = {"num_heads": 8, "head_dim": 48, "num_layers": 16, "output_dim": 512,
           "dropout": 0.0, "attention_bias": True, "norm_eps": 1e-5, "interleave_attention": True}
    cfg = SGDriveDiffusionPlannerConfig(diffusion_model_cfg=dit, action_dim=3, action_horizon=8,
                                        input_embedding_dim=384, sampling_method="ddim", num_inference_steps=5,
                                        grpo=False, model_dtype="float16")
    cfg.vlm_size = "small"
    planner = SGDriveDiffusionPlanner(cfg)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    prefix = "agent.action_head."
    state = {k[len(prefix):]: v for k, v in raw.items() if k.startswith(prefix)}
    own = planner.state_dict()
    missing = [k for k in own if k not in state]
    mismatched = [k for k in own if k in state and tuple(state[k].shape) != tuple(own[k].shape)]
    # stage3_rl.ckpt also stores the frozen GRPO reference policy (old_policy.*), which inference does not build.
    unexpected = [k for k in state if k not in own and not k.startswith("old_policy.")]
    other = [k for k in raw if not k.startswith(prefix)]
    if missing or mismatched or unexpected or other:
        raise RuntimeError(
            f"{ckpt_path.name} does not match SGDriveDiffusionPlanner: missing {missing[:8]}, "
            f"mismatched {mismatched[:8]}, unexpected {unexpected[:8]}, non-planner {other[:8]}"
        )
    planner.load_state_dict({k: state[k] for k in own}, strict=True)
    planner.to(device).eval()
    return planner, {"tensors": len(own), "skipped_old_policy": sum(k.startswith("old_policy.") for k in state),
                     "compile": mode, "weights_matched": f"{len(own)}/{len(own)}"}


def sg_forward(repo: Path, model, tokenizer, consts: dict, planner, cache: Path, dtype, device: str,
               frames: list[Path] | None = None, ego: dict | None = None):
    """frames: 4 cam_f0 image files, oldest first (cameras[0..3]); ego: command(4), velocity(2), acceleration(2),
    history (4, 3) ego poses in the current frame. Defaults are the original gray-gradient load check."""
    from navsim.agents.sgdrive.utils.conversation import get_conv_template
    from navsim.agents.sgdrive.utils.internvl_preprocess import load_image
    from navsim.agents.sgdrive.utils.utils import format_history_context, format_number, get_navigation_command
    from PIL import Image
    from transformers.feature_extraction_utils import BatchFeature

    if frames is None:
        # Input: 4 identical front-camera frames (1920x1080 NAVSIM size), vertical gray gradient.
        frame = cache / "sgdrive_input" / "gradient_1920x1080.png"
        frame.parent.mkdir(parents=True, exist_ok=True)
        column = torch.linspace(0.2 * 255, 0.8 * 255, 1080).round().to(torch.uint8)
        pixels = column[:, None, None].expand(1080, 1920, 3).contiguous().numpy()
        Image.fromarray(pixels, "RGB").save(frame)
        frames = [frame] * 4
    if len(frames) != 4:
        raise ValueError("SGDrive takes 4 cam_f0 frames")

    if ego is None:
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [0.0, 0.0], "acceleration": [0.0, 0.0],
               "history": [[0.0, 0.0, 0.0]] * 4}
    command_one_hot = torch.tensor(ego["command"], dtype=torch.float32)  # NAVSIM: left, straight, right, unknown
    velocity = torch.tensor(ego["velocity"], dtype=torch.float32)
    acceleration = torch.tensor(ego["acceleration"], dtype=torch.float32)
    pose = torch.zeros(3)  # current ego pose in its own frame
    history_trajectory = torch.tensor(ego["history"], dtype=torch.float32)  # 4 history ego poses, current last

    # sgdrive_features.SGDriveFeatureBuilder (cache_hidden_state=True, "our methods" branch)
    pixel_values_list = [load_image(str(f), max_num=4).to(dtype) for f in frames]
    pixel_values = torch.cat(pixel_values_list, dim=0)
    num_patches_list = [pv.size(0) for pv in pixel_values_list]
    command_str = get_navigation_command(command_one_hot)
    history_str = format_history_context(history_trajectory)
    prompt = f"<image><image><image><image>\nAs an autonomous driving system, predict the vehicle's trajectory based on:\n1. Visual perception from front camera view (last 4 timesteps)\n2. Historical motion context (last 4 timesteps):{history_str}\n3. Active navigation command: [{command_str.upper()}]"
    output_requirements = "\nOutput requirements:\n- Predict 8 future trajectory points\n- Each point format: (x:float, y:float, heading:float)\n- Use [PT, ...] to encapsulate the trajectory\n- Maintain numerical precision to 2 decimal places"
    question = f"{prompt}{output_requirements}"

    # sgdrive_backbone.SGDriveBackbone.forward, model_type == "internvl_wm"
    question = question + "\n<world>" + "\n<dream>"
    template = get_conv_template("internvl2_5")
    template.system_message = consts["PDM_SYSTEM_MESSAGE"]
    template.append_message(template.roles[0], question)
    template.append_message(template.roles[1], None)
    query = template.get_prompt()
    for num_patches in num_patches_list:
        image_tokens = consts["IMG_START_TOKEN"] + consts["IMG_CONTEXT_TOKEN"] * 256 * num_patches + consts["IMG_END_TOKEN"]
        query = query.replace("<image>", image_tokens, 1)
    occ_n, agent_n, gp_n = (int(os.environ[k]) for k in ("OCC_TOKEN_NUMBER", "AGENT_TOKEN_NUMBER", "GP_TOKEN_NUMBER"))
    query = query.replace("<world>", consts["WORLD_START_TOKEN"] + consts["WORLD_TOKEN"] * (occ_n + agent_n + gp_n)
                          + consts["WORLD_END_TOKEN"], 1)
    query = query.replace("<dream>", consts["DREAM_START_TOKEN"] + consts["DREAM_TOKEN"] * (occ_n + agent_n)
                          + consts["DREAM_END_TOKEN"], 1)
    tokenizer.padding_side = "left"
    max_len = int(os.environ["SGDRIVE_CACHE_MAX_LENGTH"])
    model_inputs = tokenizer(query, padding="max_length", max_length=max_len, return_tensors="pt")
    input_ids = model_inputs["input_ids"].to(device)
    attention_mask = model_inputs["attention_mask"].to(device)
    position_ids = attention_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 1)
    image_flags = torch.tensor([1] * pixel_values.size(0), dtype=torch.long)
    # preprocess_ego_status_hist_traj: [command(4), acceleration(2), pose(3), velocity(2)] and rounded history
    ego_status = torch.cat([command_one_hot, acceleration, pose, velocity]).unsqueeze(0)
    hist_traj = torch.tensor([[float(format_number(float(v))) for v in row] for row in history_trajectory]).unsqueeze(0)

    with torch.inference_mode():
        outputs = model.cache_forward(
            pixel_values=pixel_values.to(device),
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            image_flags=image_flags.squeeze(-1),
            output_hidden_states=True,
            ego_status=ego_status,
            hist_traj=hist_traj,
            return_dict=True,
        )
    last = outputs.hidden_states[-1]
    B, N, C = last.shape
    flat_ids = input_ids.reshape(B * N)
    world = last.view(-1, C)[flat_ids == model.world_token_id].view(B, -1, C)
    dream = last.view(-1, C)[flat_ids == model.dream_token_id].view(B, -1, C)
    feats = {
        "occ": world[:, :occ_n], "agent": world[:, occ_n:occ_n + agent_n],
        "gp": world[:, occ_n + agent_n:occ_n + agent_n + gp_n],
        "dream_occ": dream[:, :occ_n], "dream_agent": dream[:, occ_n:occ_n + agent_n],
    }
    shapes = {k: tuple(v.shape) for k, v in feats.items()}
    if shapes["occ"][1] != occ_n or shapes["agent"][1] != agent_n or shapes["gp"][1] != gp_n \
            or shapes["dream_occ"][1] != occ_n or shapes["dream_agent"][1] != agent_n:
        raise RuntimeError(f"world/dream token slices have the wrong size: {shapes}")
    bad = [k for k, v in feats.items() if not torch.isfinite(v).all()]
    if bad:
        raise FloatingPointError(f"non-finite SGDrive hidden states: {bad} (try SGDRIVE_DTYPE=fp32)")
    del outputs, last

    # SGDriveAgent.forward, eval branch -> action_head.get_action
    planner_dtype = next(planner.parameters()).dtype
    vl = [feats[k].float().to(device).to(planner_dtype) for k in ("occ", "agent", "gp", "dream_occ", "dream_agent")]
    status_feature = torch.cat([command_one_hot, velocity, acceleration]).unsqueeze(0).to(device)
    his = history_trajectory.unsqueeze(0).to(device).view(1, -1)
    action_inputs = BatchFeature({
        "state": torch.cat([status_feature, his], dim=1).to(planner_dtype),
        "his_traj": his.to(planner_dtype),
        "status_feature": status_feature.to(planner_dtype),
    })
    torch.manual_seed(0)
    with torch.no_grad():
        pred = planner.get_action(vl, action_inputs)
    trajectory = pred["pred_traj"].detach().float().cpu()
    if tuple(trajectory.shape) != (1, 8, 3):
        raise RuntimeError(f"SGDrive pred_traj shape {tuple(trajectory.shape)} is not (1, 8, 3)")
    if not torch.isfinite(trajectory).all():
        raise RuntimeError("SGDrive trajectory has non-finite values")
    return trajectory, {"prompt_tokens": int(attention_mask.sum().item()), "sequence": int(N), "patches": num_patches_list,
                        "hidden": {k: list(v) for k, v in shapes.items()}}


def sg_prepare(cache: Path) -> dict:
    """Weights present, SGDrive env, CUDA, deps, pinned repo, import shims (first half of the old sg_setup)."""
    stage1, planner_ckpt = sg_weights(cache / "weights" / "sgdrive")
    for key, value in SG_ENV.items():
        os.environ.setdefault(key, value)
    os.environ.setdefault("MPLBACKEND", "Agg")
    if not torch.cuda.is_available():
        raise RuntimeError("SGDrive needs the T4 (about 9.5 GB in fp32); no CUDA device")
    torch.backends.cuda.enable_flash_sdp(False)  # T4 has no FlashAttention; SDPA uses mem-efficient/math
    versions = ensure_sg_deps(cache)
    repo = ensure_sg_repo(cache / "SGDrive")
    navsim_path.use_navsim(repo)
    navsim_path.stub_navsim_for_sg()
    sys.path.insert(0, str(repo / "internvl_chat"))
    return {"stage1": stage1, "planner_ckpt": planner_ckpt, "versions": versions, "repo": repo}


def sg_load(prep: dict) -> dict:
    """VLM + planner with every tensor matched (second half of the old sg_setup)."""
    repo, stage1, planner_ckpt, versions = prep["repo"], prep["stage1"], prep["planner_ckpt"], prep["versions"]
    dtype = sg_dtype()
    device = "cuda"
    model, tokenizer, consts = load_sg_vlm(repo, stage1, dtype, device)
    planner, pinfo = load_sg_planner(planner_ckpt, device)
    matched = {"vlm": model.range_weights_matched, "planner": pinfo["weights_matched"]}
    for part, text in matched.items():
        have, total = (int(v) for v in text.split("/"))
        if have != total:
            raise RuntimeError(f"SGDrive {part} weights matched {text}; need every tensor")
    return {"repo": repo, "model": model, "tokenizer": tokenizer, "consts": consts, "planner": planner,
            "dtype": dtype, "device": device, "versions": versions, "pinfo": pinfo, "matched": matched}


def sg_setup(cache: Path) -> dict:
    return sg_load(sg_prepare(cache))


class SgdriveAdapter(Adapter):
    def setup(self) -> None:
        self.prep = sg_prepare(self.cache)

    def load(self) -> None:
        self.sg = sg_load(self.prep)
        self.info = {"vlm": "stage1/model.safetensors (InternVLChatModel_WM)", "checkpoint": SG_PLANNER_CKPT,
                     "repo_sha": SG_SHA, "weights_matched": self.sg["matched"],
                     "device": f"cuda {str(self.sg['dtype']).replace('torch.', '')}, sdpa (flash off)",
                     "deps": self.sg["versions"],
                     "planner": {"dit": "small", "sampling": "ddim 5 steps", "seed": 0, **self.sg["pinfo"]}}
        self.device = "cuda"

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        from PIL import Image

        paths = []
        folder = self.cache / "mars" / "sgdrive_frames"
        folder.mkdir(parents=True, exist_ok=True)
        for k, fr in enumerate(frames[-4:]):
            path = folder / f"cam_f0_{k}.png"
            Image.fromarray(fr["cam_f0"]).resize((1920, 1080), Image.BICUBIC).save(path)  # NAVSIM cam_f0 size
            paths.append(path)
        return {"frames": paths, "ego": ego}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        sg = self.sg
        traj, info = sg_forward(sg["repo"], sg["model"], sg["tokenizer"], sg["consts"], sg["planner"], self.cache,
                                sg["dtype"], sg["device"], frames=inputs["frames"], ego=inputs["ego"])
        return traj, {"prompt_tokens": info["prompt_tokens"], "patches": info["patches"]}

    def single(self) -> dict:
        """MODE=single: the original run_sgdrive (gradient frames)."""
        return run_sgdrive(self.cache)


def run_sgdrive(cache: Path) -> dict:
    sg = sg_setup(cache)
    versions, pinfo, dtype = sg["versions"], sg["pinfo"], sg["dtype"]
    trajectory, info = sg_forward(sg["repo"], sg["model"], sg["tokenizer"], sg["consts"], sg["planner"], cache,
                                  dtype, sg["device"])
    cmd = legacy_single_command(trajectory)
    return {
        "state": "loaded",
        "vlm": "stage1/model.safetensors (InternVLChatModel_WM)",
        "checkpoint": SG_PLANNER_CKPT,
        "repo_sha": SG_SHA,
        "weights_matched": sg["matched"],
        "device": f"cuda {str(dtype).replace('torch.', '')}, sdpa (flash off)",
        "deps": versions,
        "planner": {"dit": "small", "sampling": "ddim 5 steps", "seed": 0, **pinfo},
        "input": "gradient 1920x1080 front cam, 4 identical frames, straight command, zero speed, PDM system prompt",
        **info,
        "poses": int(trajectory.shape[1]),
        "first_pose": [round(float(x), 4) for x in trajectory[0, 0].tolist()],
        "command": cmd,
    }


