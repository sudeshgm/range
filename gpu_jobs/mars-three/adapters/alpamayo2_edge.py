"""Alpamayo 2 Edge (NVlabs/alpamayo2-edge @02f55a7a, Apache-2.0; weights nvidia/Alpamayo2-Edge, OpenMDW-1.1, not gated,
2.65 B parameters: Cosmos 3 Edge VLM + 0.2 B flow-matching action expert), ROVER=alpamayo2_edge.

Inputs the official loader builds (load_physical_aiavdataset.py, helper.py, chat_template.py), rebuilt here from the
rover's own cameras and ego state:
  6 cameras, 22 frames: front wide (id 1) and front tele (id 6) at -2.0, -1.0, -0.5, -0.1, 0 s; cross left (0), cross right (2),
                        rear left (3), rear right (5) at -1.0, -0.1, 0 s. One common H x W for all frames; the official
                        code resizes each camera (bicubic, uint8) into its pixel budget (front 163,840-196,608 px, others
                        81,920-98,304 px). The adapter keeps a rolling buffer of the rover's 10 Hz frames (RoverSpec.sub_hz=10).
  ego history: 20 poses 0.1 s apart (-1.9 .. 0 s) in the ego frame at t0 (x forward, y left, rotation matrices about z),
               interpolated from the rover's own pose history (ego["history"], 4 poses 0.5 s apart; linear, extrapolated
               along the oldest segment for the first 0.4 s). Own motion only, nothing about the road.
  navigation text: REQUIRED by the model (the official loader refuses an empty one). adapters/nav_text.py: "Turn left" /
               "Go straight" / "Turn right" from the turn-level command, nothing else. The prompt line is
               "Navigation input is: <string>". The exact string is logged on every call (inputs["nav_text"], extra["nav_text"],
               extra["nav_prompt"]) and is constant while the command is unchanged.
Output: 64 poses 0.1 s apart (xyz + rotation) in the ego frame at t0, taken as NAVSIM ego (x forward, y left, heading =
atan2(R10, R00)); one trajectory (num_traj_sets = num_traj_samples = 1, the official defaults: seed 43, top_p 0.98,
temperature 0.6, 256 generated tokens, 10 flow steps). The generated reasoning text is logged.

CAMERA RIG IS APPROXIMATE AND UNVERIFIED: the PhysicalAI-AV calibration is behind a gated dataset. Pinhole stand-ins with the
names' fields of view (120 deg wide / cross, 70 deg rear, 30 deg tele); mounting yaws (cross +-70, rear +-150 deg) are guesses. The real
cameras are f-theta fisheyes, so the 120 deg views are not pixel-identical to training images. Results are indicative.

Environment: transformers==5.17.0 (the Cosmos3-Edge backbone), hydra-core, einops, accelerate, colorlog, scipy; torch is never
changed. The repo is put on sys.path (not pip-installed). Memory: the card measured 12.06 GiB peak on an H100, bf16.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import plan as plan_mod
import registry
from adapters import nav_text as NT
from adapters.base import Adapter, run

SPEC = registry.get("alpamayo2_edge")
WEIGHT_DIR = SPEC.weights[0].subdir
SAFETENSORS = tuple(f for f in SPEC.weights[0].files if f.endswith(".safetensors"))
SHA = dict(SPEC.weights[0].known_sha256)
#: camera id -> (our CamSpec name, frame offsets in 0.1 s steps back from now)
CAMERAS = ((0, "cam_cross_left"), (1, "cam_front_wide"), (2, "cam_cross_right"), (3, "cam_rear_left"),
           (5, "cam_rear_right"), (6, "cam_front_tele"))
FRONT_BACK = (20, 10, 5, 1, 0)   # -2.0, -1.0, -0.5, -0.1, 0 s
OTHER_BACK = (10, 1, 0)          # -1.0, -0.1, 0 s
BUFFER = 21                      # 2.0 s at 10 Hz, current frame included
HISTORY_N, HISTORY_DT = 20, 0.1
POSE_HISTORY_DT = 0.5            # ego["history"]: NAVSIM rows, 0.5 s apart, current last
T0_US = 10_000_000
NAV_PREFIX = "Navigation input is: "
SETTINGS = dict(seed=43, top_p=0.98, top_k=None, temperature=0.6, num_traj_sets=1, num_traj_samples=1,
                max_generation_length=256, diffusion_kwargs={"inference_step": 10})


def back_offsets(camera_id: int) -> tuple[int, ...]:
    return FRONT_BACK if camera_id in (1, 6) else OTHER_BACK


def ego_history(history) -> tuple[torch.Tensor, torch.Tensor]:
    """ego["history"] (oldest first, current last; [x, y, yaw] in the current ego frame, 0.5 s apart) -> xyz [1, 20, 3] and
    rotation matrices [1, 20, 3, 3] at -1.9 .. 0 s in 0.1 s steps (linear; the oldest segment extended backwards)."""
    h = np.asarray(history, dtype=np.float64).reshape(-1, 3)
    n = len(h)
    knots = -POSE_HISTORY_DT * np.arange(n - 1, -1, -1)  # -1.5, -1.0, -0.5, 0.0 for four poses
    yaw = np.unwrap(h[:, 2])
    times = -HISTORY_DT * np.arange(HISTORY_N - 1, -1, -1)
    out = np.zeros((HISTORY_N, 3))
    for col, series in enumerate((h[:, 0], h[:, 1], yaw)):
        vals = np.interp(times, knots, series)
        slope = (series[1] - series[0]) / (knots[1] - knots[0]) if n > 1 else 0.0
        early = times < knots[0]
        vals[early] = series[0] + slope * (times[early] - knots[0])
        out[:, col] = vals
    shift = out[-1].copy()  # the last pose is the current one: identity by construction
    out[:, 0] -= shift[0]
    out[:, 1] -= shift[1]
    xyz = np.zeros((HISTORY_N, 3))
    xyz[:, :2] = out[:, :2]
    c, s = np.cos(out[:, 2] - shift[2]), np.sin(out[:, 2] - shift[2])
    rot = np.zeros((HISTORY_N, 3, 3))
    rot[:, 0, 0], rot[:, 0, 1], rot[:, 1, 0], rot[:, 1, 1], rot[:, 2, 2] = c, -s, s, c, 1.0
    return torch.from_numpy(xyz).float()[None], torch.from_numpy(rot).float()[None]


def select_frames(buffer: list[dict], camera_id: int, name: str) -> list[np.ndarray]:
    """The camera's frames at its offsets, oldest first. A buffer shorter than the offset (the first 2 s of a lap) repeats its
    oldest frame, the same 'parked before t = 0' assumption as the other rovers' history."""
    return [buffer[max(len(buffer) - 1 - b, 0)][name] for b in back_offsets(camera_id)]


def build_sample(buffer: list[dict], ego: dict, nav_text: str) -> dict:
    frames, ids, stamps = [], [], []
    for cid, name in CAMERAS:
        for b, img in zip(back_offsets(cid), select_frames(buffer, cid, name)):
            frames.append(torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None])
            ids.append(cid)
            stamps.append(T0_US - int(round(b * HISTORY_DT * 1_000_000)))
    xyz, rot = ego_history(ego["history"])
    bounds = {cid: ((163840, 196608) if cid in (1, 6) else (81920, 98304)) for cid, _ in CAMERAS}
    return {"image_frames": torch.stack(frames).contiguous(), "camera_indices": torch.tensor(ids, dtype=torch.int64),
            "absolute_timestamps": torch.tensor(stamps, dtype=torch.int64), "ego_history_xyz": xyz, "ego_history_rot": rot,
            "nav_text": [nav_text], "camera_pixel_bounds": bounds, "min_pixels": 163840, "max_pixels": 196608,
            "input_profile": "camera_subsampled", "history_num_steps": HISTORY_N}


def ensure_repo(dest: Path) -> Path:
    if not (dest / "src" / "alpamayo2_edge" / "checkpoint.py").exists():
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
        raise SystemExit(f"alpamayo2-edge HEAD {sha} is not {SPEC.repo_sha}")
    return dest


def ensure_deps(cache: Path) -> dict:
    """transformers 5.17.0 (Cosmos3-Edge backbone) and the small pins below, installed in place by adapters/pins.py (torch never changed)."""
    from adapters import pins

    got = pins.ensure(cache, (("transformers", "transformers==5.17.0", "5.17.0"), ("hydra-core", "hydra-core==1.3.2", "1.3.2"),
                              ("omegaconf", "omegaconf==2.3.0", "2.3.0"), ("einops", "einops>=0.8.1", None), ("accelerate", "accelerate>=1.12.0", None),
                              ("colorlog", "colorlog>=6.0", None), ("scipy", "scipy", None)), "alpamayo2_edge", imported=("transformers",))
    return {"torch": torch.__version__, "transformers": got["transformers"]}


class Alpamayo2EdgeAdapter(Adapter):
    def weight_dir(self) -> Path:
        return self.cache / "weights" / WEIGHT_DIR

    def setup(self) -> None:
        import provenance as H

        d = self.weight_dir()
        missing = [f for f in SPEC.weights[0].files if not (d / f).is_file()]
        if missing:
            raise FileNotFoundError(f"Alpamayo 2 Edge files missing in {d}: {missing}. Run "
                                    "ROVER=alpamayo2_edge bash gpu_jobs/mars-three/download_weights.sh first.")
        for f in SAFETENSORS:
            if H.sha256_file(d / f) != SHA[f]:
                raise RuntimeError(f"{d / f} sha256 does not match registry.py")
        self.versions = ensure_deps(self.cache)
        self.repo = ensure_repo(self.cache / "alpamayo2-edge")

    def load(self) -> None:
        sys.path.insert(0, str(self.repo / "src"))
        from alpamayo2_edge.checkpoint import load_model

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = os.environ.get("ALPAMAYO_DTYPE", "bfloat16")
        self.model, loading_info = load_model(str(self.weight_dir()), device=self.device, dtype=dtype)  # rejects any missing key
        self.buffer: list[dict] = []
        n = sum(p.numel() for p in self.model.parameters())
        self.info = {"checkpoint": "nvidia/Alpamayo2-Edge (local files, sha256 checked)", "repo_sha": SPEC.repo_sha,
                     "device": f"{self.device} {dtype}", "deps": self.versions, "parameters": n,
                     "weights_matched": "load_model: no missing, unexpected or mismatched keys",
                     "settings": {k: v for k, v in SETTINGS.items()}, "nav_text_by_command": list(NT.NAV_TEXT_BY_COMMAND[:3])}

    def prepare_preprocess(self) -> None:
        self.buffer = getattr(self, "buffer", [])

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        self.prepare_preprocess()
        self.buffer.extend(frames)  # sub_hz=10: every 10 Hz frame since the previous call, oldest first, the current last
        del self.buffer[:-BUFFER]
        nav, idx = NT.nav_text_for(ego["command"])
        sample = build_sample(self.buffer, ego, nav)
        sample["nav_text_exact"] = nav
        sample["nav_prompt"] = NAV_PREFIX + nav
        sample["command_index"] = idx
        return sample

    @torch.no_grad()
    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        from alpamayo2_edge.helper import prepare_model_inputs, to_device

        data = {k: v for k, v in inputs.items() if k not in ("nav_text_exact", "nav_prompt", "command_index")}
        prepared = to_device(prepare_model_inputs(data, self.model.config, self.model.tokenizer), device=self.device)
        seed = SETTINGS["seed"] + self.forwards
        torch.manual_seed(seed)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        with torch.inference_mode(), torch.autocast(device_type=torch.device(self.device).type, dtype=self.model.dtype,
                                                    enabled=self.model.dtype != torch.float32):
            xyz, rot, _, extra = self.model.sample_trajectories_from_data(
                prepared, num_traj_sets=1, num_traj_samples=1, top_p=SETTINGS["top_p"], top_k=SETTINGS["top_k"],
                temperature=SETTINGS["temperature"], max_generation_length=SETTINGS["max_generation_length"],
                diffusion_kwargs={**SETTINGS["diffusion_kwargs"], "generator": gen}, return_extra=True)
        if tuple(xyz.shape) != (1, 1, 1, 64, 3) or not torch.isfinite(xyz).all():
            raise RuntimeError(f"unexpected Edge output {tuple(xyz.shape)}")
        p, r = xyz[0, 0, 0].float().cpu(), rot[0, 0, 0].float().cpu()
        yaw = torch.atan2(r[:, 1, 0], r[:, 0, 0])
        raw = torch.stack([p[:, 0], p[:, 1], yaw], dim=-1)[None]  # (1, 64, 3): NAVSIM ego x, y, heading, 0.1 s apart
        text = {k: (v if isinstance(v, str) else str(v)[:600]) for k, v in extra.items() if k in ("cot", "answer")}
        return raw, {"nav_text": inputs["nav_text_exact"], "nav_prompt": inputs["nav_prompt"],
                     "command_index": inputs["command_index"], "seed": seed, "reasoning": text}

    def single(self) -> dict:
        self.open()
        gray = np.full((360, 640, 3), 128, dtype=np.uint8)
        frames = [{n: gray for _, n in CAMERAS}] * 5
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [0.0, 0.0], "acceleration": [0.0, 0.0], "history": [[0.0, 0.0, 0.0]] * 4}
        plan, extra, _rec = self.step(frames, ego)
        return {"state": "loaded", **self.info, "input": "uniform grey x6 cams, 'Go straight'", "poses": int(plan.trajectory.shape[1]),
                "first_pose": [round(float(x), 4) for x in plan.trajectory[0, 0].tolist()], **extra}
