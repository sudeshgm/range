#!/usr/bin/env python3
"""CPU tests for the ReCogDrive adapter (adapters/recogdrive.py). No weights, no GPU, no network.

  /workspace/range-prep/venv/bin/python gpu_jobs/mars-three/test_recogdrive.py

The 2B VLM and the planner are mocked; everything around them is real: the registry entry, preprocess (the official
ReCogDriveFeatureBuilder no-cache features, the saved 1920x1080 cam_f0 file), the prompt and command encoding, and
to_plan + provenance. With the pinned clone in cache/ReCogDrive (and torchvision), the official
ReCogDriveAgent.forward, load_image and format_number run from their source with a mocked backbone and planner, and
the test checks they see exactly what the adapter prepared. Without the clone those checks are skipped.
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import infer  # noqa: E402
import mars_scene as ms  # noqa: E402
import provenance  # noqa: E402
import registry  # noqa: E402
import replay  # noqa: E402
from adapters.base import make_adapter  # noqa: E402

import adapters.recogdrive as rc  # noqa: E402

LEFT, STRAIGHT, RIGHT, UNKNOWN = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]
EGO = {"command": RIGHT, "velocity": [4.2, -0.03], "acceleration": [0.31, 0.02],
       "history": [[-6.1, 0.12, 0.021], [-4.05, 0.05, 0.004], [-2.0, 0.0, 0.0], [0.0, 0.0, 0.0]]}
REPO = JOB / "cache" / "ReCogDrive"

# The prompt the official ReCogDriveAgent.forward builds for EGO (recogdrive cdf669af, recogdrive_agent.py 170-197)
EXPECTED_QUESTION = (
    "<image>\nAs an autonomous driving system, predict the vehicle's trajectory based on:\n"
    "1. Visual perception from front camera view\n"
    "2. Historical motion context (last 4 timesteps):   - t-3: (-6.10, +0.12, +0.02)    - t-2: (-4.05, +0.05, 0.0)"
    "    - t-1: (-2.00, 0.0, 0.0)    - t-0: (0.0, 0.0, 0.0)\n"
    "3. Active navigation command: [TURN RIGHT]\n"
    "Output requirements:\n- Predict 8 future trajectory points\n- Each point format: (x:float, y:float, heading:float)\n"
    "- Use [PT, ...] to encapsulate the trajectory\n- Maintain numerical precision to 2 decimal places")


@contextlib.contextmanager
def env(**kwargs):
    import os

    old = {k: os.environ.get(k) for k in kwargs}
    try:
        for k, v in kwargs.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def frame(seed: int = 0) -> dict:
    g = np.random.default_rng(seed)
    return {"cam_f0": g.integers(0, 256, (1080, 1920, 3), dtype=np.uint8)}


def adapter(tmp: Path) -> rc.RecogdriveAdapter:
    a = make_adapter("recogdrive", tmp)
    a.prepare_preprocess()
    return a


def test_registry_entry():
    spec = registry.get("recogdrive")
    assert spec.adapter == "adapters.recogdrive:RecogdriveAdapter" and isinstance(adapter(Path("/tmp")), rc.RecogdriveAdapter)
    assert spec.repo == "https://github.com/xiaomi-research/recogdrive.git"
    assert spec.repo_sha == "cdf669afb02f0e04dd9c089f4ef5cf4c8d572842"
    assert (spec.history_frames, spec.spawn_back, spec.route) == (1, 16.0, "navsim4")
    assert (spec.plan.frame, spec.plan.poses, spec.plan.dt, spec.plan.fields) == ("navsim_ego", 8, 0.5, "xyh")
    (cam,) = ms.rover_cams("recogdrive")
    assert (cam.name, cam.width, cam.height, cam.fx, cam.cx, cam.cy) == ("cam_f0", 1920, 1080, 1545.0, 960.0, 560.0)
    assert cam.yaw_deg == registry.NAVSIM_RIG["cam_f0"][3] and cam.pitch_deg == registry.NAVSIM_RIG["cam_f0"][4]
    vlm, planner = spec.weights
    assert (vlm.repo, vlm.subdir, planner.repo, planner.subdir) == (
        "owl10/ReCogDrive-VLM-2B", "recogdrive/vlm", "owl10/ReCogDrive-2B-RL", "recogdrive")
    assert planner.files == ("ReCogDrive_Diffusion_Planner_2B_RL.ckpt",)
    files = registry.expected_files("recogdrive")
    known = registry.known_digests()
    assert len(files) == 14 and all(f in known for f in files), [f for f in files if f not in known]
    assert known["recogdrive/vlm/model.safetensors"] == "79fb39297e322cd2d3dc68d4f23b86ff85806b336a4d5d0ed5db9b66e4034a3c"
    assert known["recogdrive/ReCogDrive_Diffusion_Planner_2B_RL.ckpt"] == \
        "23fb949b10387efeff87e093703d5faf41b61b9e5ead16d4076661e3c7c08a20"
    lines = registry.fetch_lines("recogdrive")
    assert [ln.split("\t")[:5] for ln in lines] == [["hf", "recogdrive", "recogdrive/vlm", "owl10/ReCogDrive-VLM-2B", "model"],
                                                    ["hf", "recogdrive", "recogdrive", "owl10/ReCogDrive-2B-RL", "model"]]
    print("  registry: repo cdf669af, 2 HF sources, 14 pinned files, cam_f0 1920x1080 NAVSIM rig, 1 frame")


def test_preprocess_features_and_prompt():
    from PIL import Image

    with tempfile.TemporaryDirectory() as tmp:
        a = adapter(Path(tmp))
        fr = frame(1)
        inp = a.preprocess([frame(0), fr], EGO)  # only the current (last) frame is read
        assert inp["frame"] == Path(tmp) / "mars" / "recogdrive_frames" / "cam_f0.png"
        assert np.array_equal(np.asarray(Image.open(inp["frame"])), fr["cam_f0"])  # lossless, 1920x1080, no resize
        path = "".join(chr(int(c)) for c in inp["image_path_tensor"][0])
        assert path == str(inp["frame"]) and inp["image_path_tensor"].dtype == torch.long
        assert inp["history_trajectory"].shape == (1, 4, 3) and inp["high_command_one_hot"].shape == (1, 4)
        assert inp["status_feature"].shape == (1, 8)
        assert torch.equal(inp["history_trajectory"][0], torch.tensor(EGO["history"]))
        assert torch.equal(inp["high_command_one_hot"][0], torch.tensor(RIGHT))
        assert torch.equal(inp["status_feature"][0], torch.tensor(RIGHT + EGO["velocity"] + EGO["acceleration"]))
        assert inp["question"] == EXPECTED_QUESTION, inp["question"]
        for cmd, text in ((LEFT, "[TURN LEFT]"), (STRAIGHT, "[GO STRAIGHT]"), (RIGHT, "[TURN RIGHT]")):
            q = a.preprocess([fr], dict(EGO, command=cmd))["question"]
            assert q.count("Active navigation command: ") == 1 and f"Active navigation command: {text}\n" in q, q
        for bad in (UNKNOWN, [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]):
            try:
                a.preprocess([fr], dict(EGO, command=bad))
            except ValueError:
                pass
            else:
                raise AssertionError(f"command {bad} accepted")
        try:
            a.preprocess([{"cam_f0": np.zeros((540, 960, 3), np.uint8)}], EGO)
        except ValueError:
            pass
        else:
            raise AssertionError("half-size frame accepted")
    # official quirk kept: |round(n, 2)| must be > 0.01, so 0.012 prints as 0.0 and 0.021 as +0.02
    assert (rc.format_number(0.004), rc.format_number(-6.1), rc.format_number(0.012), rc.format_number(0.021)) == \
        ("0.0", "-6.10", "0.0", "+0.02")
    print("  preprocess: features (1,4,3) (1,4) (1,8) + path ordinals, lossless 1920x1080 file, prompt per command")


class MockBackbone(torch.nn.Module):
    """Stands in for RecogDriveBackbone (the 2B VLM): records what the official forward hands it."""

    def __init__(self):
        super().__init__()
        self.calls = []
        self.tokenizer = types.SimpleNamespace(last_tokens=2787)

    def forward(self, pixel_values, questions, num_patches_list):
        self.calls.append({"pixel_values": pixel_values.clone(), "questions": list(questions),
                           "num_patches_list": list(num_patches_list)})
        g = torch.Generator().manual_seed(len(self.calls))
        return types.SimpleNamespace(hidden_states=[torch.randn(1, 2800, 1536, generator=g)])


class MockPlanner(torch.nn.Module):
    """Stands in for ReCogDriveDiffusionPlanner: returns a plan that depends on the command and on the RNG state."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.calls = []

    def get_action(self, vl, inputs):
        self.calls.append({"vl": vl.clone(), **{k: inputs[k].clone() for k in ("state", "his_traj", "status_feature")}})
        noise = torch.randn(1, 8, 3)
        t = torch.arange(1, 9, dtype=torch.float32)[None, :, None]
        y = inputs["status_feature"][:, 0] - inputs["status_feature"][:, 2]
        return {"pred_traj": torch.cat([2.0 * t, y[:, None, None] * t / 8.0, 0.0 * t], dim=2) + 1e-3 * noise}


@contextlib.contextmanager
def cuda_is_identity():
    real = torch.Tensor.cuda
    torch.Tensor.cuda = lambda self, *a, **k: self  # the official forward calls .cuda(); on CPU it is a no-op
    try:
        yield
    finally:
        torch.Tensor.cuda = real


def test_official_forward_mocked():
    try:
        import torchvision  # noqa: F401
    except ImportError as exc:
        print(f"  SKIP official forward check: {exc}")
        return
    if not (REPO / rc.AGENT_DIR / "recogdrive_agent.py").exists():
        print(f"  SKIP official forward check: no {REPO / rc.AGENT_DIR}")
        return
    ns = rc.official_functions(REPO)
    for v in (-6.1, 0.004, 0.0, 0.012, -0.011, 12.345, -0.005):
        assert ns["format_number"](v) == rc.format_number(v), v
    with tempfile.TemporaryDirectory() as tmp, cuda_is_identity():
        a = adapter(Path(tmp))
        backbone, planner = MockBackbone(), MockPlanner()
        a.agent = rc.official_agent_class(ns)(backbone, planner)
        fr = frame(3)
        trajs = {}
        for name, cmd in (("left", LEFT), ("straight", STRAIGHT), ("right", RIGHT)):
            inp = a.preprocess([fr], dict(EGO, command=cmd))
            before = {k: inp[k].clone() for k in rc.FEATURE_KEYS}
            traj, extra = a.forward(inp)
            assert all(torch.equal(before[k], inp[k]) for k in rc.FEATURE_KEYS)  # forward works on a copy
            b, p = backbone.calls[-1], planner.calls[-1]
            # the official forward built the same prompt the adapter logs, from the same features
            assert b["questions"] == [inp["question"]], b["questions"]
            # official load_image on the saved file: 16:9 -> 4x2 tiles of 448 + thumbnail
            assert b["num_patches_list"] == [9] and tuple(b["pixel_values"].shape) == (9, 3, 448, 448)
            assert torch.equal(b["pixel_values"], ns["load_image"](str(inp["frame"])))
            # planner inputs: state = [status_feature(8), history flat(12)], his_traj, status_feature, VLM hidden
            hist = inp["history_trajectory"].view(1, -1)
            assert torch.equal(p["status_feature"], inp["status_feature"]) and torch.equal(p["his_traj"], hist)
            assert torch.equal(p["state"], torch.cat([inp["status_feature"], hist], dim=1))
            assert p["vl"].shape == (1, 2800, 1536)
            assert traj.shape == (1, 8, 3) and traj.dtype == torch.float32 and extra["seed"] == rc.SEED
            again, _ = a.forward(inp)
            assert torch.equal(traj, again)  # seeded DDIM start noise -> deterministic
            trajs[name] = traj
        assert trajs["left"][0, -1, 1] > 0.5 > -0.5 > trajs["right"][0, -1, 1]  # the command reached the planner
        assert abs(float(trajs["straight"][0, -1, 1])) < 0.1
    print("  official forward (source of cdf669af) + mocked VLM/planner: same prompt, 9 tiles, planner inputs, seeded")


def test_to_plan_and_provenance():
    with tempfile.TemporaryDirectory() as tmp:
        a = adapter(Path(tmp))
        raw = torch.tensor([[[1.0 * (k + 1), 0.05 * k, 0.01 * k] for k in range(8)]])
        a.forward = lambda inputs: (raw.clone(), {"prompt_tokens": 2787, "seed": 0})
        plan, extra, rec = a.step([frame(4)], EGO)
        assert torch.equal(plan.trajectory, raw) and plan.dt == 0.5 and plan.frame == "navsim_ego"
        assert rec["adapter"] == "RecogdriveAdapter" and rec["repo_sha"] == rc.REPO_SHA and rec["forward_index"] == 1
        assert provenance.check_record(rec, a.to_plan) == []
        assert rec["inputs"]["frame"]["sha256"] == provenance.sha256_file(Path(tmp) / "mars" / "recogdrive_frames" / "cam_f0.png")
        assert rec["inputs"]["status_feature"]["shape"] == [1, 8] and rec["inputs"]["question"] == EXPECTED_QUESTION
        rec["raw"]["values"][0][0][0] += 0.5
        assert provenance.check_record(rec, a.to_plan)  # an edited raw plan is caught
    print("  to_plan: identity (1,8,3) navsim_ego dt 0.5; provenance has frame sha256, features, prompt")


def test_lap_loop_turn_and_straight():
    """ROUTE_CMD=turn / straight through infer.run_mars with the real adapter preprocess (forward replaced by a
    logged plan): the command lands in status_feature, high_command_one_hot and the prompt text."""
    plan = torch.tensor([[[2.0 * (k + 1), 0.0, 0.0] for k in range(8)]], dtype=torch.float32)
    for mode, want, text in (("turn", RIGHT, "[TURN RIGHT]"), ("straight", STRAIGHT, "[GO STRAIGHT]")):
        seen = []

        class Recorder(replay.AdapterReplayPlanner):
            def __init__(self, cache):
                super().__init__("recogdrive", [{"raw_plan": plan[0].tolist()}] * 20, cache)
                real = self.adapter.preprocess

                def preprocess(frames, ego):
                    inputs = real(frames, ego)
                    seen.append(inputs)
                    return inputs

                self.adapter.preprocess = preprocess

        with tempfile.TemporaryDirectory() as tmp, env(SAME_START="1", STEPS="24", PLAN_HOLD="8", ROUTE_CMD=mode):
            out = Path(tmp)
            with contextlib.redirect_stdout(io.StringIO()):
                res = infer.run_mars("recogdrive", cache=out / "cache", out=out, planner=Recorder(out / "cache"),
                                     renderer=replay.DummyRenderer())
            log = json.loads((out / f"mars_recogdrive_{mode}.json").read_text())
        assert len(seen) == 3 and res["output_tag"] == f"recogdrive_{mode}" and res["commands_fed"] == [want] * 3
        for inputs in seen:
            assert inputs["status_feature"][0, :4].tolist() == want and inputs["high_command_one_hot"][0].tolist() == want
            assert f"Active navigation command: {text}" in inputs["question"]
            assert inputs["history_trajectory"].shape == (1, 4, 3)
        assert [c["command_fed"] for c in log["calls"]] == [want] * 3
    print("  lap loop: ROUTE_CMD=turn -> [TURN RIGHT], straight -> [GO STRAIGHT] in features and prompt")


def main() -> None:
    tests = [test_registry_entry, test_preprocess_features_and_prompt, test_official_forward_mocked,
             test_to_plan_and_provenance, test_lap_loop_turn_and_straight]
    for t in tests:
        t()
        print(f"OK {t.__name__}")
    print(f"OK {len(tests)} tests")


if __name__ == "__main__":
    main()
