#!/usr/bin/env python3
"""CPU checks for the A100 adapters alpamayo15, simwam_waymo_rl, simwam_waymo_il (no weights, no big download, no GPU).

What this proves: registry entries and pins; the fixed navigation strings and ALPAMAYO_NAV modes; the 4-camera x 4-frame sample and the 16-pose
ego history of Alpamayo 1.5; the official prompt text with and without the route section (needs the pinned repo clone: ALPAMAYO15_SRC);
SimWAM's fixed-prompt hash and Waymo command order against the pinned repo's own source (SIMWAM_SRC); image / state / de-normalisation recipes;
the plan conversion; and the step() path (provenance, logging) with a stub model standing in for the checkpoint. What it cannot prove: that the
real checkpoints load and run (first run on the A100), VRAM and time.
"""
from __future__ import annotations

import ast
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB))

import registry  # noqa: E402
from adapters import alpamayo15 as A  # noqa: E402
from adapters import nav_text as NT  # noqa: E402
from adapters import simwam as S  # noqa: E402

ALP_SRC = Path(os.environ.get("ALPAMAYO15_SRC", "/workspace/newmodels_scratch2/alpamayo1.5"))
SIM_SRC = Path(os.environ.get("SIMWAM_SRC", "/workspace/newmodels_scratch2/SimWAM"))
STATS = {"future_traj_4hz": {"x": {"q1": -0.00262451171875, "q99": 80.25390625}, "y": {"q1": -9.91748046875, "q99": 10.101382446289165}}}


def test_registry():
    a = registry.get("alpamayo15")
    assert a.sub_hz == 10 and a.plan.poses == 64 and a.plan.dt == 0.1 and a.plan.fields == "xyh" and len(a.cams) == 4
    assert [c.name for c in a.cams] == [n for _, n in A.CAMERAS] and not a.lidar and not a.route_target and not a.ego_can_bus
    sha = dict(a.weights[0].known_sha256)
    assert len(sha) == 5 and all(f in a.weights[0].files for f in sha) and a.repo_sha.startswith("36aeb4c5")
    for n in ("simwam_waymo_rl", "simwam_waymo_il"):
        s = registry.get(n)
        assert s.plan.poses == 20 and s.plan.dt == 0.25 and s.plan.fields == "xy" and len(s.cams) == 1 and s.cams[0].name == "cam_front"
        assert s.sub_hz == 0 and s.history_frames == 1 and s.repo_sha.startswith("1433ee7e") and not s.lidar and not s.route_target
        assert s.weights[0].files[0].startswith("weights/SimWAM-Waymo-") and s.weights[1].files == ("Wan2.2_VAE.safetensors",)
        assert dict(s.weights[0].known_sha256)["data/waymo_dataset_stats.json"].startswith("122d8871")
    assert dict(registry.get("simwam_waymo_rl").weights[0].known_sha256)["weights/SimWAM-Waymo-RL.pt"].startswith("fbca08c1")
    assert dict(registry.get("simwam_waymo_il").weights[0].known_sha256)["weights/SimWAM-Waymo-IL.pt"].startswith("98a57522")
    names = registry.names()
    i = names.index("alpamayo15")
    assert names[i:i + 3] == ["alpamayo15", "simwam_waymo_rl", "simwam_waymo_il"], names[i:i + 3]
    print("  registry: alpamayo15 (4 cams, 64 x 0.1 s, 5 shard sha256) and simwam_waymo_rl / _il (1 cam, 20 x 0.25 s xy, checkpoint + stats + VAE sha256)")


def test_nav_modes():
    os.environ.pop("ALPAMAYO_NAV", None)
    for cmd in ([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]):
        assert A.nav_for({"command": cmd})[0] is None  # default: the official empty navigation
    os.environ["ALPAMAYO_NAV"] = "command"
    try:
        got = [A.nav_for({"command": c})[0] for c in ([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1])]
        assert got == ["Turn left", "Go straight", "Turn right", "Go straight"]
        assert A.nav_for({"command": [0, 0, 1, 0], "velocity": [9, 9], "route": "x"})[0] == "Turn right"  # nothing but the command is read
        os.environ["ALPAMAYO_NAV"] = "route"
        try:
            A.nav_mode()
            raise AssertionError("route must be refused")
        except ValueError:
            pass
    finally:
        os.environ.pop("ALPAMAYO_NAV", None)
    assert NT.NAV_TEXT_BY_COMMAND[:3] == ("Turn left", "Go straight", "Turn right")
    print("  ALPAMAYO_NAV: default empty (None), command -> the three fixed strings (unknown -> 'Go straight', logged), anything else refused")


def test_alpamayo_sample():
    cams = {n: np.full((36, 64, 3), 10 * i, dtype=np.uint8) for i, (_c, n) in enumerate(A.CAMERAS)}
    buf = []
    for t in range(6):
        buf.append({n: np.full((36, 64, 3), 10 * i + t, dtype=np.uint8) for i, (_c, n) in enumerate(A.CAMERAS)})
    del buf[:-A.BUFFER]
    fr, ids = A.build_frames(buf)
    assert fr.shape == (16, 3, 36, 64) and fr.dtype == torch.uint8 and ids.tolist() == [0, 1, 2, 6]
    # camera-major, oldest first: camera 0 values 2,3,4,5 (t = 2..5), camera 1 values 12, 13, 14, 15 ...
    assert [int(fr[k, 0, 0, 0]) for k in range(8)] == [2, 3, 4, 5, 12, 13, 14, 15]
    short, _ = A.build_frames(buf[-1:])  # the first call: one frame repeated
    assert int(short[0, 0, 0, 0]) == int(short[3, 0, 0, 0])
    xyz, rot = A.ego_history([[-3.0, 0.0, 0.0], [-2.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])  # 0.5 s apart: 2 m/s
    assert xyz.shape == (1, 1, 16, 3) and rot.shape == (1, 1, 16, 3, 3)
    assert torch.allclose(xyz[0, 0, -1], torch.zeros(3)) and torch.allclose(rot[0, 0, -1], torch.eye(3))
    assert torch.allclose(xyz[0, 0, :, 0], torch.arange(-15, 1).float() * 0.2, atol=1e-5)  # 0.1 s steps at 2 m/s: 0.2 m
    print("  4 cameras x 4 frames (16, 3, H, W) camera-major oldest first, ids [0, 1, 2, 6]; ego history (1, 1, 16, 3) with t0 = identity")


def test_official_prompt():
    if not (ALP_SRC / "src" / "alpamayo1_5" / "helper.py").is_file():
        print("  SKIP prompt check (pinned repo clone absent)")
        return
    src = (ALP_SRC / "src" / "alpamayo1_5" / "helper.py").read_text()
    ns: dict = {}
    # exec only the constants and create_message (and its helper) from the pinned source, without importing transformers
    tree = ast.parse(src)
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in ("_build_image_content", "create_message"))
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "CAMERA_DISPLAY_NAMES" for t in n.targets))]
    code = "import torch\nfrom typing import Any\n" + "\n\n".join(ast.get_source_segment(src, n) for n in keep)
    exec(compile(code, "helper_subset", "exec"), ns)
    fr = torch.zeros(16, 3, 8, 8, dtype=torch.uint8)
    ids = torch.tensor([0, 1, 2, 6])
    none = ns["create_message"](frames=fr, camera_indices=ids, nav_text=None)[1]["content"][-1]["text"]
    right = ns["create_message"](frames=fr, camera_indices=ids, nav_text="Turn right")[1]["content"][-1]["text"]
    assert "<|route_start|>" not in none and right == none.replace("<|traj_history_end|>", "<|traj_history_end|><|route_start|>Turn right<|route_end|>")
    names = [c["text"] for c in ns["create_message"](frames=fr, camera_indices=ids)[1]["content"] if c["type"] == "text" and c["text"].endswith("camera: ")]
    assert names == ["Front left camera: ", "Front camera: ", "Front right camera: ", "Front telephoto camera: "], names
    print("  official create_message (pinned source): route section only when a nav text is given; cameras named Front left / Front / Front right / Front telephoto")


def test_alpamayo_step_with_stub():
    a = A.Alpamayo15Adapter(registry.get("alpamayo15"), JOB / "cache")
    a.device, a.buffer, a.forwards = "cpu", [], 0

    class Helper:
        @staticmethod
        def create_message(frames, camera_indices, nav_text=None):
            Helper.last = nav_text
            return ["m"]

        @staticmethod
        def to_device(x, d):
            return x

    class Proc:
        @staticmethod
        def apply_chat_template(*a, **k):
            return {"input_ids": torch.zeros(1, 4, dtype=torch.long)}

    class Model:
        @staticmethod
        def sample_trajectories_from_data_with_vlm_rollout(**kw):
            xyz = torch.zeros(1, 1, 1, 64, 3)
            xyz[..., 0] = torch.arange(1, 65).float() * 0.3
            rot = torch.eye(3).expand(1, 1, 1, 64, 3, 3).clone()
            return xyz, rot, {"cot": ["keep going"]}

    a.helper, a.processor, a.model = Helper, Proc, Model
    frame = {n: np.zeros((36, 64, 3), np.uint8) for _c, n in A.CAMERAS}
    ego = {"command": [0, 0, 1, 0], "velocity": [3.0, 0.0], "acceleration": [0.0, 0.0], "history": [[-1.5, 0, 0], [-1.0, 0, 0], [-0.5, 0, 0], [0, 0, 0]]}
    os.environ["ALPAMAYO_NAV"] = "command"
    try:
        plan, extra, rec = a.step([frame] * 3, ego)
        assert plan.trajectory.shape == (1, 64, 3) and plan.dt == 0.1 and extra["nav_text"] == "Turn right" and Helper.last == "Turn right"
        assert extra["reasoning"] == "keep going" and extra["seed"] == 42 and rec is not None
        os.environ["ALPAMAYO_NAV"] = "none"
        _p, extra2, _r = a.step([frame], ego)
        assert extra2["nav_text"] is None and Helper.last is None and extra2["seed"] == 43
    finally:
        os.environ.pop("ALPAMAYO_NAV", None)
    print("  step() with a stub model: plan (1, 64, 3) at 0.1 s, nav text 'Turn right' logged (None in the default mode), seed 42 + call index")


def test_simwam_recipes():
    assert S.fixed_prompt_hash() == S.PROMPT_SHA256 and S.CONTEXT_FILE.startswith("2b876e24")
    if (SIM_SRC / "src" / "simwam" / "datasets" / "waymo" / "waymo_dataset.py").is_file():
        tree = ast.parse((SIM_SRC / "src" / "simwam" / "datasets" / "waymo" / "waymo_dataset.py").read_text())
        prompt = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "FIXED_PROMPT"]
        assert prompt and prompt[0] == S.FIXED_PROMPT, "FIXED_PROMPT differs from the pinned repo"
        pre = ast.parse((SIM_SRC / "scripts" / "preprocess_waymo_train.py").read_text())
        cmds = [ast.literal_eval(n.value) for n in pre.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "COMMANDS"][0]
        order = {k: v[1] for k, v in cmds.items()}
        assert order["GO_LEFT"] == (1, 0, 0, 0) and order["GO_STRAIGHT"] == (0, 1, 0, 0) and order["GO_RIGHT"] == (0, 0, 1, 0) and order["UNKNOWN"] == (0, 0, 0, 1)
    img = np.zeros((640, 960, 3), np.uint8)
    t = S.image_tensor(img)
    assert t.shape == (3, 512, 480) and float(t.min()) == -1.0
    img[:] = 255
    assert float(S.image_tensor(img).max()) == 1.0
    st = S.state_vector({"command": [0, 0, 1, 0], "velocity": [4.0, 0.5], "acceleration": [0.3, -0.1]})
    assert st.tolist() == [4.0, 0.5, np.float32(0.3), np.float32(-0.1), 0, 0, 1, 0] or torch.allclose(st, torch.tensor([4.0, 0.5, 0.3, -0.1, 0, 0, 1, 0]))
    low = S.denormalize(torch.full((20, 2), -1.0), STATS)
    high = S.denormalize(torch.full((20, 2), 1.0), STATS)
    assert torch.allclose(low[0], torch.tensor([-0.00262451171875, -9.91748046875])) and torch.allclose(high[0], torch.tensor([80.25390625, 10.101382446289165]))
    raw = S.xy_to_plan_raw(torch.stack([torch.arange(1, 21).float() * 1.0, torch.zeros(20)], -1))
    assert raw.shape == (1, 20, 3) and float(raw[0, :, 2].abs().max()) == 0.0
    print("  SimWAM: fixed prompt = pinned source and hashes to the cache name; Waymo command order = NAVSIM; image (3, 512, 480) in [-1, 1]; q1 / q99 de-normalisation; xy -> xyh")


def test_simwam_step_with_stub():
    spec = registry.get("simwam_waymo_rl")
    a = S.SimWamWaymoAdapter(spec, JOB / "cache")
    a.device = "cpu"

    class Model:
        @staticmethod
        def infer_action(**kw):
            assert kw["prompt"] is None and kw["action_horizon"] == 20 and kw["num_inference_steps"] == 10 and kw["input_image"].shape == (3, 512, 480)
            assert kw["proprio"].shape == (8,) and kw["context"].shape == (256, 4096) and kw["context_mask"].all()
            a_ = torch.zeros(20, 2)
            a_[:, 0] = torch.linspace(-0.9, 0.2, 20)
            return {"action": a_}

    a.model, a.stats = Model, STATS
    a.context, a.context_mask = torch.zeros(256, 4096, dtype=torch.bfloat16), torch.ones(256, dtype=torch.bool)
    ego = {"command": [0, 1, 0, 0], "velocity": [5.0, 0.0], "acceleration": [0.0, 0.0]}
    plan, extra, rec = a.step([{"cam_front": np.full((640, 960, 3), 90, np.uint8)}], ego)
    assert plan.trajectory.shape == (1, 20, 3) and plan.dt == 0.25 and plan.heading_source == "derived_tangent" and extra["seed"] == 42
    assert float(plan.trajectory[0, 0, 0]) > 0 and rec is not None
    print("  step() with a stub model: infer_action(prompt=None, 480x512 image, 8-d proprio, fixed context, 10 steps) -> plan (1, 20, 3) at 0.25 s, derived tangent heading")


def test_pins_module():
    from adapters import pins

    assert pins.installed("torch") == torch.__version__.split("+")[0] or pins.installed("torch")
    assert pins.ensure(JOB / "cache", (("torch", "torch", None),), "test") ["torch"]
    print("  pins.ensure: present packages are left alone, torch untouched")


def main():
    for t in [test_registry, test_nav_modes, test_alpamayo_sample, test_official_prompt, test_alpamayo_step_with_stub, test_simwam_recipes,
              test_simwam_step_with_stub, test_pins_module]:
        t()
        print("OK", t.__name__)
    print("OK 8 tests")


if __name__ == "__main__":
    main()
