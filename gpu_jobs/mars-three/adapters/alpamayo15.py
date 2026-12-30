"""Alpamayo 1.5 (NVlabs/alpamayo1.5 @36aeb4c5, Apache-2.0; nvidia/Alpamayo-1.5-10B, OpenMDW-1.1, not gated, 10 B parameters:
Cosmos-Reason2 8.2 B backbone + 2.3 B flow-matching action expert, 22.2 GB bf16), ROVER=alpamayo15. A100 job (card: 24 GB+, tested on H100).

Inputs, as the official test_inference.py / load_physical_aiavdataset.py build them, rebuilt from the rover's own cameras and ego state:
  4 cameras x 4 frames at 10 Hz (-0.3, -0.2, -0.1, 0 s): cross left (id 0), front wide (1), cross right (2), front tele (6), sorted by
              camera id, oldest first. sub_hz=10 (the adapter keeps a 4-frame rolling buffer of the rover's 10 Hz frames).
  ego history: 16 poses 0.1 s apart (-1.5 .. 0 s) in the ego frame at t0, xyz and rotation matrices, interpolated from the rover's own
              pose history (ego["history"], 4 poses 0.5 s apart; the oldest segment is extended backwards). Own motion only.
  navigation text: EMPTY by default (the official default: no route section in the prompt). ALPAMAYO_NAV=command puts the fixed string of
              adapters/nav_text.py ("Turn left" / "Go straight" / "Turn right", from the turn-level command only, no distance, constant
              while the command is unchanged) between <|route_start|> and <|route_end|>, as helper.create_message does. Either way the
              exact nav text (or null) is logged on every call (extra["nav_text"], extra["nav_mode"]).
Output: 64 poses 0.1 s apart (xyz + rotation) in the ego frame at t0, taken as NAVSIM ego (x forward, y left, heading = atan2(R10, R00));
one trajectory (num_traj_samples = num_traj_sets = 1, top_p 0.98, temperature 0.6, 256 generated tokens, seed 42 + call index). The
chain-of-causation text is logged.

RUNTIME REQUIREMENTS the code cannot hide: the model repo loads the tokenizer/config of nvidia/Cosmos-Reason2-8B (config vlm_name_or_path),
a GATED repo (auto-approved licence click): the account whose token is on the A100 must have accepted it, otherwise setup() stops with
the URL. The processor comes from Qwen/Qwen3-VL-2B-Instruct (not gated). transformers==4.57.1 (pins.py switches it in place);
flash-attn is used when installed, otherwise sdpa (ALPAMAYO_ATTN overrides; logged).
CAMERA RIG IS APPROXIMATE AND UNVERIFIED (as for alpamayo2_edge): the PhysicalAI-AV calibration is gated; pinhole stand-ins with the cameras'
fields of view (120 / 120 / 120 / 30 deg), mounting yaws guessed. The real cameras are f-theta fisheyes. Results are indicative.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import registry
from adapters import nav_text as NT
from adapters import pins
from adapters.base import Adapter, run

SPEC = registry.get("alpamayo15")
WEIGHT_DIR = SPEC.weights[0].subdir
SHARDS = tuple(f for f in SPEC.weights[0].files if f.endswith(".safetensors"))
SHA = dict(SPEC.weights[0].known_sha256)
CAMERAS = ((0, "cam_cross_left"), (1, "cam_front_wide"), (2, "cam_cross_right"), (6, "cam_front_tele"))  # sorted by camera id
FRAME_BACK = (3, 2, 1, 0)        # -0.3 .. 0 s at 10 Hz, oldest first
BUFFER = 4
HISTORY_N, HISTORY_DT, POSE_HISTORY_DT = 16, 0.1, 0.5
SETTINGS = dict(seed=42, top_p=0.98, temperature=0.6, num_traj_samples=1, num_traj_sets=1, max_generation_length=256)
GATED = "nvidia/Cosmos-Reason2-8B"
PINS = (("transformers", "transformers==4.57.1", "4.57.1"), ("hydra-core", "hydra-core==1.3.2", "1.3.2"),
        ("omegaconf", "omegaconf==2.3.0", "2.3.0"), ("einops", "einops>=0.8.1", None), ("accelerate", "accelerate>=1.12.0", None),
        ("pillow", "pillow>=12.0.0", None), ("colorlog", "colorlog>=6.0", None))


def nav_mode() -> str:
    mode = os.environ.get("ALPAMAYO_NAV", "none").strip().lower()
    if mode not in ("none", "command"):
        raise ValueError(f"ALPAMAYO_NAV must be 'none' (default) or 'command', got {mode!r}")
    return mode


def nav_for(ego: dict) -> tuple[str | None, int]:
    """(nav text or None, command index). None = the official no-navigation prompt."""
    text, idx = NT.nav_text_for(ego["command"])
    return (text if nav_mode() == "command" else None), idx


def ego_history(history) -> tuple[torch.Tensor, torch.Tensor]:
    """ego["history"] (oldest first, current last; [x, y, yaw] in the current ego frame, 0.5 s apart) -> xyz [1, 1, 16, 3] and rotation
    matrices [1, 1, 16, 3, 3] at -1.5 .. 0 s in 0.1 s steps (linear; the oldest segment extended backwards), t0 = identity."""
    h = np.asarray(history, dtype=np.float64).reshape(-1, 3)
    n = len(h)
    knots = -POSE_HISTORY_DT * np.arange(n - 1, -1, -1)
    yaw = np.unwrap(h[:, 2])
    times = -HISTORY_DT * np.arange(HISTORY_N - 1, -1, -1)
    out = np.zeros((HISTORY_N, 3))
    for col, series in enumerate((h[:, 0], h[:, 1], yaw)):
        vals = np.interp(times, knots, series)
        slope = (series[1] - series[0]) / (knots[1] - knots[0]) if n > 1 else 0.0
        early = times < knots[0]
        vals[early] = series[0] + slope * (times[early] - knots[0])
        out[:, col] = vals
    shift = out[-1].copy()
    out[:, 0] -= shift[0]
    out[:, 1] -= shift[1]
    xyz = np.zeros((HISTORY_N, 3))
    xyz[:, :2] = out[:, :2]
    c, s = np.cos(out[:, 2] - shift[2]), np.sin(out[:, 2] - shift[2])
    rot = np.zeros((HISTORY_N, 3, 3))
    rot[:, 0, 0], rot[:, 0, 1], rot[:, 1, 0], rot[:, 1, 1], rot[:, 2, 2] = c, -s, s, c, 1.0
    return torch.from_numpy(xyz).float()[None, None], torch.from_numpy(rot).float()[None, None]


def build_frames(buffer: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    """image_frames (16, 3, H, W) uint8, flattened camera-major then time (what data["image_frames"].flatten(0, 1) is), camera_indices (4,)."""
    frames = []
    for _cid, name in CAMERAS:
        for b in FRAME_BACK:
            img = buffer[max(len(buffer) - 1 - b, 0)][name]  # a buffer shorter than 4 frames repeats its oldest frame
            frames.append(torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1))
    return torch.stack(frames).contiguous(), torch.tensor([c for c, _ in CAMERAS], dtype=torch.int64)


def ensure_repo(dest: Path) -> Path:
    if not (dest / "src" / "alpamayo1_5" / "helper.py").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", SPEC.repo, str(dest)])
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != SPEC.repo_sha:
        run(["git", "fetch", "--depth", "1", "origin", SPEC.repo_sha], cwd=dest)
        run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", SPEC.repo_sha], cwd=dest)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != SPEC.repo_sha:
        raise SystemExit(f"alpamayo1.5 HEAD {sha} is not {SPEC.repo_sha}")
    return dest


def check_gated_access() -> None:
    """The model repo reads nvidia/Cosmos-Reason2-8B (gated, auto-approved licence). Fail early with the reason."""
    try:
        from huggingface_hub import hf_hub_download

        hf_hub_download(GATED, "config.json")
    except Exception as exc:  # noqa: BLE001 - any hub error means the model repo cannot build its processor either
        raise RuntimeError(f"cannot read {GATED} ({type(exc).__name__}). Accept its licence at https://huggingface.co/{GATED} with the Hugging Face "
                           "account whose token is on this machine (hf auth login), then run again. Nothing is substituted.") from exc


class Alpamayo15Adapter(Adapter):
    def weight_dir(self) -> Path:
        return self.cache / "weights" / WEIGHT_DIR

    def setup(self) -> None:
        import provenance as H

        d = self.weight_dir()
        missing = [f for f in SPEC.weights[0].files if not (d / f).is_file()]
        if missing:
            raise FileNotFoundError(f"Alpamayo 1.5 files missing in {d}: {missing}. Run ROVER=alpamayo15 bash gpu_jobs/mars-three/download_weights.sh first.")
        for f in SHARDS:
            if H.sha256_file(d / f) != SHA[f]:
                raise RuntimeError(f"{d / f} sha256 does not match registry.py")
        self.versions = pins.ensure(self.cache, PINS, "alpamayo15", imported=("transformers",))
        self.repo = ensure_repo(self.cache / "alpamayo1.5")
        check_gated_access()

    def load(self) -> None:
        sys.path.insert(0, str(self.repo / "src"))
        from alpamayo1_5 import helper
        from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5

        self.helper = helper
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype_name = os.environ.get("ALPAMAYO_DTYPE", "bfloat16")
        if self.dtype_name not in ("bfloat16", "float16"):
            raise ValueError("alpamayo15: ALPAMAYO_DTYPE must be bfloat16 or float16")
        dtype = getattr(torch, self.dtype_name)
        attn = os.environ.get("ALPAMAYO_ATTN", "auto")
        if attn == "auto":
            import importlib.util

            attn = "flash_attention_2" if importlib.util.find_spec("flash_attn") else "sdpa"
        kwargs = {"dtype": dtype}
        if attn != "flash_attention_2":  # the repo's config asks for flash_attention_2; without flash-attn use sdpa
            kwargs["attn_implementation"] = attn
        self.model = Alpamayo1_5.from_pretrained(str(self.weight_dir()), **kwargs).to(self.device).eval()
        self.processor = helper.get_processor(self.model.tokenizer)
        self.buffer: list[dict] = []
        self.info = {"checkpoint": "nvidia/Alpamayo-1.5-10B (local files, sha256 checked)", "repo_sha": SPEC.repo_sha, "device": f"{self.device} {self.dtype_name}",
                     "attention": attn, "deps": self.versions, "parameters": sum(p.numel() for p in self.model.parameters()),
                     "weights_matched": "from_pretrained (HF loader: missing / unexpected keys are warned, see log)",
                     "settings": dict(SETTINGS), "nav": nav_mode(), "nav_text_by_command": list(NT.NAV_TEXT_BY_COMMAND[:3])}

    def prepare_preprocess(self) -> None:
        self.buffer = getattr(self, "buffer", [])

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        self.prepare_preprocess()
        self.buffer.extend(frames)  # sub_hz=10: every 10 Hz frame since the previous call, oldest first, the current last
        del self.buffer[:-BUFFER]
        image_frames, camera_indices = build_frames(self.buffer)
        nav, idx = nav_for(ego)
        xyz, rot = ego_history(ego["history"])
        return {"image_frames": image_frames, "camera_indices": camera_indices, "ego_history_xyz": xyz, "ego_history_rot": rot,
                "nav_text": nav if nav is not None else "<none>", "nav_mode": nav_mode(), "command_index": idx}

    @torch.no_grad()
    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        nav = None if inputs["nav_text"] == "<none>" else inputs["nav_text"]
        messages = self.helper.create_message(frames=inputs["image_frames"], camera_indices=inputs["camera_indices"], nav_text=nav)
        tok = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, continue_final_message=True,
                                                 return_dict=True, return_tensors="pt")
        data = self.helper.to_device({"tokenized_data": tok, "ego_history_xyz": inputs["ego_history_xyz"],
                                      "ego_history_rot": inputs["ego_history_rot"]}, self.device)
        seed = SETTINGS["seed"] + self.forwards
        torch.manual_seed(seed)
        if self.device == "cuda":
            torch.cuda.manual_seed_all(seed)
        with torch.autocast(self.device, dtype=getattr(torch, getattr(self, "dtype_name", "bfloat16")), enabled=self.device == "cuda"):
            xyz, rot, extra = self.model.sample_trajectories_from_data_with_vlm_rollout(
                data=data, top_p=SETTINGS["top_p"], temperature=SETTINGS["temperature"], num_traj_samples=1,
                max_generation_length=SETTINGS["max_generation_length"], return_extra=True)
        if tuple(xyz.shape) != (1, 1, 1, 64, 3) or not torch.isfinite(xyz).all():
            raise RuntimeError(f"unexpected Alpamayo 1.5 output {tuple(xyz.shape)}")
        p, r = xyz[0, 0, 0].float().cpu(), rot[0, 0, 0].float().cpu()
        yaw = torch.atan2(r[:, 1, 0], r[:, 0, 0])
        raw = torch.stack([p[:, 0], p[:, 1], yaw], dim=-1)[None]  # (1, 64, 3): NAVSIM ego x, y, heading, 0.1 s apart
        cot = extra.get("cot") if isinstance(extra, dict) else None
        return raw, {"nav_text": nav, "nav_mode": inputs["nav_mode"], "command_index": inputs["command_index"], "seed": seed,
                     "reasoning": (str(cot[0])[:600] if cot else "")}

    def single(self) -> dict:
        self.open()
        gray = np.full((360, 640, 3), 128, dtype=np.uint8)
        frames = [{n: gray for _, n in CAMERAS}] * BUFFER
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [0.0, 0.0], "acceleration": [0.0, 0.0], "history": [[0.0, 0.0, 0.0]] * 4}
        plan, extra, _rec = self.step(frames, ego)
        return {"state": "loaded", **self.info, "input": f"uniform grey x4 cams (16 frames), nav={nav_mode()}", "poses": int(plan.trajectory.shape[1]),
                "first_pose": [round(float(x), 4) for x in plan.trajectory[0, 0].tolist()], **extra}
