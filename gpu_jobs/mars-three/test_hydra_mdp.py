#!/usr/bin/env python3
"""CPU tests for the Hydra-MDP adapter (adapters/hydra_mdp.py). No GPU, no network.

  PYTHONPATH=<cv2/einops/timm> /workspace/range-prep/venv/bin/python gpu_jobs/mars-three/test_hydra_mdp.py
  HYDRA_CPU_FORWARD=1 ... test_hydra_mdp.py   # + the real checkpoint on CPU (~1 GB weights, ~9 GB peak RAM, ~2 min)

Always: the registry entry, the rendered cameras, preprocess, to_plan + provenance for a 40 x 0.1 s plan, and the lap
loop with ROUTE_CMD=turn / straight (forward replaced by a fixed plan). With the pinned clone in cache/gtrs-hydra (and
cv2 + torchvision): preprocess equals the official HydraFeatureBuilder._get_camera_feature / compute_features run
from source on the equivalent 1920x1080 frames, the official config yaml values, and the vocabulary digest. With
HYDRA_CPU_FORWARD=1 and cache/weights/hydra_mdp/hydra_mdp_vov.ckpt: strict 797/797 load, forward on rendered Hellas
frames (deterministic, trajectory == vocab[selected_index]), MODE=single, and one real model call through the lap loop.
"""
from __future__ import annotations

import ast
import contextlib
import io
import json
import os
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
import registry  # noqa: E402
import replay  # noqa: E402
from adapters.base import make_adapter  # noqa: E402

import adapters.hydra_mdp as hm  # noqa: E402

LEFT, STRAIGHT, RIGHT = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]
EGO = {"command": RIGHT, "velocity": [4.2, -0.03], "acceleration": [0.31, 0.02],
       "history": [[-6.1, 0.12, 0.021], [-4.05, 0.05, 0.004], [-2.0, 0.0, 0.0], [0.0, 0.0, 0.0]]}
CACHE = JOB / "cache"
REPO = CACHE / "gtrs-hydra"


@contextlib.contextmanager
def env(**kwargs):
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


def frames(n: int = 1, seed: int = 0) -> list[dict]:
    g = np.random.default_rng(seed)
    return [{c.name: g.integers(1, 256, (c.height, c.width, 3), dtype=np.uint8) for c in ms.rover_cams("hydra_mdp")}
            for _ in range(n)]


def have_repo() -> bool:
    return (REPO / hm.MODEL_FILE).exists()


def test_registry_entry():
    spec = registry.get("hydra_mdp")
    assert spec.adapter == "adapters.hydra_mdp:HydraMdpAdapter" and spec.route == "navsim4"
    assert spec.repo == "https://github.com/NVlabs/GTRS.git"
    assert spec.repo_sha == "92a740def80610e4096962d25cc837b21e72ef78"
    (w,) = spec.weights
    assert (w.kind, w.subdir, w.repo, w.files) == ("hf", "hydra_mdp", "Zzxxxxxxxx/gtrs", ("hydra_mdp_vov.ckpt",))
    assert dict(w.known_sha256) == {"hydra_mdp_vov.ckpt":
                                    "118a158bd5831b482e72591664021b3961362d240c4081583240888833473e1e"}
    assert (spec.plan.poses, spec.plan.dt, spec.plan.frame, spec.plan.fields) == (40, 0.1, "navsim_ego", "xyh")
    assert spec.history_frames == 1 and spec.spawn_back == 16.0
    assert "stepankonev" not in spec.repo + w.repo
    cams = ms.rover_cams("hydra_mdp")
    assert [(c.name, c.width, c.height) for c in cams] == [("cam_l0", 544, 512), ("cam_f0", 960, 512),
                                                           ("cam_r0", 544, 512)]
    assert sum(c.width for c in cams) == hm.CAM_W and {c.height for c in cams} == {hm.CAM_H}
    l0, f0, r0 = cams
    # each camera is the official crop at exactly half size: f = 1545 / 2, principal point shifted by the crop
    assert (l0.fx, l0.fy, l0.cx, l0.cy) == (1545 / 2, 1545 / 2, (960 - 416) / 2, (560 - 28) / 2)
    assert (f0.fx, f0.fy, f0.cx, f0.cy) == (1545 / 2, 1545 / 2, 960 / 2, (560 - 28) / 2)
    ltf = ms.rover_cams("ltf")  # same rig poses as LTF, same crops, twice the resolution
    for a, b in zip(cams, ltf):
        assert (a.name, a.yaw_deg, a.pitch_deg, a.forward, a.left, a.up) == \
               (b.name, b.yaw_deg, b.pitch_deg, b.forward, b.left, b.up)
        assert (a.width, a.height) == (2 * b.width, 2 * b.height)
    world = ms.World()
    assert "hydra_mdp" not in world.spawn
    with env(SAME_START=None):
        a = ms.Car.spawn(world, "hydra_mdp")
    with env(SAME_START="1"):
        b = ms.Car.spawn(world, "hydra_mdp")
    assert (a.x, a.z, a.yaw) == (b.x, b.z, b.yaw) and world.project(a.x, a.z)["dist"] < 1.0
    print("  registry: GTRS 92a740de, Zzxxxxxxxx/gtrs hydra_mdp_vov.ckpt, l0/f0/r0 544/960/544 x 512, 40 x 0.1 s")


def test_preprocess():
    ad = make_adapter("hydra_mdp", Path(tempfile.gettempdir()))
    fr = frames(1, seed=3)
    inp = ad.preprocess(fr, EGO)
    cam = inp["camera_feature"]
    assert cam.shape == (1, 3, 512, 2048) and cam.dtype == torch.float32
    want = np.concatenate([fr[0]["cam_l0"], fr[0]["cam_f0"], fr[0]["cam_r0"]], axis=1)
    assert torch.equal(cam[0], torch.from_numpy(want).float().permute(2, 0, 1) / 255.0)
    assert torch.equal(inp["status_feature"], torch.tensor([RIGHT + EGO["velocity"] + EGO["acceleration"]]))
    try:
        hm.camera_feature([fr[0]["cam_l0"], fr[0]["cam_f0"]])
    except ValueError:
        pass
    else:
        raise AssertionError("a 1504-wide stitch was accepted")
    print("  preprocess: l0|f0|r0 2048x512 RGB/255, status = command, velocity, acceleration")


def _official_fn(path: Path, cls_name: str, fn_name: str, ns: dict):
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == fn_name)
    fn.returns = None
    for a in fn.args.args:
        a.annotation = None
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), str(path), "exec"), ns)  # noqa: S102
    return ns[fn_name]


def test_preprocess_equals_official():
    """camera_feature on the rendered 544/960/544 x 512 frames == the official _get_camera_feature on the equivalent
    1920x1080 frames (each rendered pixel a 2x2 block, crop margins zero); status_feature == compute_features."""
    try:
        import cv2
        from torchvision import transforms
    except ImportError as exc:
        print(f"  SKIP official preprocess check: {exc}")
        return
    if not have_repo():
        print(f"  SKIP official preprocess check: no {REPO / hm.FEATURES_FILE}")
        return
    ns = {"np": np, "cv2": cv2, "transforms": transforms, "torch": torch}
    official_cam = _official_fn(REPO / hm.FEATURES_FILE, "HydraFeatureBuilder", "_get_camera_feature", ns)
    official_all = _official_fn(REPO / hm.FEATURES_FILE, "HydraFeatureBuilder", "compute_features", ns)
    fr = frames(2, seed=21)  # previous, current (the builder's seq_len = 2)
    cameras = []
    for f in fr:
        full = {}
        for c, sc in zip(ms.rover_cams("hydra_mdp"), registry.get("hydra_mdp").cams):
            img = np.zeros((1080, 1920, 3), dtype=np.uint8)
            img[sc.crop_top:1080 - sc.crop_bottom, sc.crop_left:1920 - sc.crop_right] = f[c.name].repeat(2, 0).repeat(2, 1)
            full[c.name] = types.SimpleNamespace(image=img)
        cameras.append(types.SimpleNamespace(**full))
    statuses = [types.SimpleNamespace(driving_command=np.array(LEFT), ego_velocity=np.array([1.0, 0.0]),
                                      ego_acceleration=np.array([0.0, 0.0]), ego_pose=np.zeros(3)),
                types.SimpleNamespace(driving_command=np.array(EGO["command"]), ego_velocity=np.array(EGO["velocity"]),
                                      ego_acceleration=np.array(EGO["acceleration"]), ego_pose=np.zeros(3))]
    agent_input = types.SimpleNamespace(cameras=cameras, ego_statuses=statuses)
    cfg = types.SimpleNamespace(seq_len=2, camera_width=2048, camera_height=512, num_ego_status=1, use_lr_view=False,
                                use_hist_ego_status=False)
    builder = types.SimpleNamespace(_config=cfg)
    builder._get_camera_feature = lambda ai: official_cam(builder, ai)
    builder._get_camera_feature_back_multiple = lambda ai: None
    feats = official_all(builder, agent_input)
    assert len(feats["camera_feature"]) == 2 and feats["camera_feature"][-1].shape == (3, 512, 2048)
    mine = make_adapter("hydra_mdp", Path(tempfile.gettempdir())).preprocess(fr, EGO)
    assert torch.equal(mine["camera_feature"][0], feats["camera_feature"][-1]), \
        float((mine["camera_feature"][0] - feats["camera_feature"][-1]).abs().max())
    assert len(feats["status_feature"]) == 1 and torch.equal(mine["status_feature"][0], feats["status_feature"][0])
    # HydraModel.forward reads camera_feature[-1] and status_feature[0] only (use_back_view False)
    src = (REPO / hm.MODEL_FILE).read_text()
    assert 'status_feature: torch.Tensor = features["status_feature"][0]' in src
    assert "camera_feature = camera_feature[-1]" in src
    print("  official: _get_camera_feature[-1] and compute_features status_feature == adapter preprocess (bit-exact)")


def test_official_config_and_vocab():
    if not have_repo():
        print(f"  SKIP official config check: no {REPO}")
        return
    yaml = (REPO / hm.CONFIG_YAML).read_text()
    for key, val in (("vocab_size", "16384"), ("lidar_seq_len", "4"), ("vocab_dropout", "False"),
                     ("normalize_vocab_pos", "True"), ("camera_width", "2048"), ("camera_height", "512"),
                     ("img_vert_anchors", "16"), ("img_horz_anchors", "64"), ("backbone_type", "'vov'"),
                     ("time_horizon", "4"), ("interval_length", "0.1"), ("sigma", "0.5"),
                     ("trajectory_imi_weight", "1.0"), ("progress_weight", "2.0")):
        assert f"{key}: {val}" in yaml, (key, val)
    agent_src = (REPO / "navsim" / "agents" / "gtrs_dense" / "gtrs_agent.py").read_text()
    assert "lidar_pc=[]," in agent_src.replace(" ", "")  # camera-only sensors (no LiDAR frames requested)
    assert hm.sha256_file(REPO / hm.VOCAB_FILE) == hm.VOCAB_SHA256
    vocab = np.load(REPO / hm.VOCAB_FILE)
    assert vocab.shape == hm.VOCAB_SHAPE and vocab.dtype == np.float32
    # x forward, y left, heading: per-pose segment direction agrees with the heading column
    seg = np.diff(np.concatenate([np.zeros((vocab.shape[0], 1, 3), np.float32), vocab], 1), axis=1)
    moving = np.hypot(seg[..., 0], seg[..., 1]) > 0.2
    err = np.abs(np.angle(np.exp(1j * (np.arctan2(seg[..., 1], seg[..., 0]) - vocab[..., 2]))))[moving]
    assert np.median(err) < np.deg2rad(1.0), np.rad2deg(np.median(err))
    print("  official: hydra_mdp_vov.yaml values, camera-only sensors, 16384.npy digest + (x, y, heading) layout")


def test_to_plan_and_provenance():
    ad = make_adapter("hydra_mdp", Path(tempfile.gettempdir()))
    raw = torch.tensor([[[0.4 * (k + 1), -0.01 * k * k / 40, -0.002 * k] for k in range(40)]], dtype=torch.float32)
    ad.forward = lambda inputs: (raw, {"selected_index": 7})
    ad.device = "cpu"
    plan, extra, rec = ad.step(frames(1, seed=5), EGO)
    assert plan.dt == 0.1 and plan.trajectory is raw and extra == {"selected_index": 7}
    assert plan.pose_at(0.5) == raw[0, 4].double().tolist() and plan.pose_at(4.0) == raw[0, 39].double().tolist()
    mid = plan.pose_at(0.55)
    assert all(abs(m - (a + b) / 2) < 1e-9 for m, a, b in zip(mid, raw[0, 4].double().tolist(), raw[0, 5].double().tolist()))
    assert rec["adapter"] == "HydraMdpAdapter" and rec["repo_sha"] == hm.REPO_SHA
    assert rec["inputs"]["camera_feature"]["shape"] == [1, 3, 512, 2048]
    assert rec["raw"]["shape"] == [1, 40, 3]
    print("  to_plan: identity, dt 0.1, pose_at interpolates the 40 poses; provenance records the inputs")


def test_lap_loop_turn_and_straight():
    plan = torch.tensor([[[0.4 * (k + 1), 0.0, 0.0] for k in range(40)]], dtype=torch.float32)
    for mode, want in (("turn", RIGHT), ("straight", STRAIGHT)):
        seen = []

        class Recorder(replay.AdapterReplayPlanner):
            def __init__(self, cache):
                super().__init__("hydra_mdp", [{"raw_plan": plan[0].tolist()}] * 20, cache)
                real = self.adapter.preprocess

                def preprocess(fr, ego):
                    inputs = real(fr, ego)
                    seen.append(inputs)
                    return inputs

                self.adapter.preprocess = preprocess

        with tempfile.TemporaryDirectory() as tmp, env(SAME_START="1", STEPS="24", PLAN_HOLD="8", ROUTE_CMD=mode):
            out = Path(tmp)
            with contextlib.redirect_stdout(io.StringIO()):
                res = infer.run_mars("hydra_mdp", cache=out / "cache", out=out, planner=Recorder(out / "cache"),
                                     renderer=replay.DummyRenderer())
            log = json.loads((out / f"mars_hydra_mdp_{mode}.json").read_text())
            assert sorted(json.loads((out / "trace.json").read_text())["cars"]) == [f"hydra_mdp_{mode}"]
        assert len(seen) == 3 and res["output_tag"] == f"hydra_mdp_{mode}" and res["commands_fed"] == [want] * 3
        for inputs in seen:
            assert inputs["status_feature"][0, :4].tolist() == want
            assert inputs["camera_feature"].shape == (1, 3, 512, 2048)
        assert [c["command_fed"] for c in log["calls"]] == [want] * 3
        assert all(len(c["raw_plan"]) == 40 for c in log["calls"]) and len(log["steps"]) == 24
        assert log["steps"][0]["plan_time"] == 0.5 and log["steps"][0]["target_at_call"][0] == 2.0
    print("  lap loop: ROUTE_CMD=turn -> RIGHT, straight -> STRAIGHT in status_feature; 40-pose plans held 8 rows")


def test_real_checkpoint_cpu():
    if os.environ.get("HYDRA_CPU_FORWARD", "") != "1":
        print("  SKIP real checkpoint (set HYDRA_CPU_FORWARD=1; ~9 GB RAM)")
        return
    ckpt = CACHE / "weights" / "hydra_mdp" / hm.CKPT_FILE
    if not ckpt.is_file() or not have_repo():
        print(f"  SKIP real checkpoint: need {ckpt} and {REPO}")
        return
    torch.set_num_threads(int(os.environ.get("HYDRA_THREADS", "4")))
    ad = make_adapter("hydra_mdp", CACHE).open()
    assert ad.info["weights_matched"] == "797/797" and ad.info["device"] == "cpu fp32", ad.info
    assert (ad.info["ckpt_epoch"], ad.info["ckpt_global_step"]) == (19, 3920) and ad.info["num_poses"] == 40
    assert ad.info["sdpa_backends_enabled"]["flash"] is False
    assert all(p.dtype == torch.float32 for p in ad.model.parameters())
    # rendered Hellas frames at the same-start spawn (CPU renderer), RIGHT command, 4 m/s
    world = ms.World()
    with env(SAME_START="1"):
        car = ms.Car.spawn(world, "hydra_mdp")
    renderer = ms.Renderer(world, CACHE / "mars")
    fr = [{cam.name: renderer.render(car, cam) for cam in ms.rover_cams("hydra_mdp")}]
    ego = {**EGO, "command": RIGHT, "velocity": [4.0, 0.0], "acceleration": [0.0, 0.0]}
    inputs = ad.preprocess(fr, ego)
    t1, e1 = ad.forward(inputs)
    t2, e2 = ad.forward(inputs)
    assert t1.shape == (1, 40, 3) and torch.isfinite(t1).all() and torch.equal(t1, t2) and e1 == e2
    vocab = ad.model._trajectory_head.vocab.data
    assert torch.equal(t1[0], vocab[e1["selected_index"]].cpu())
    print(f"  real: 797/797, rendered spawn RIGHT 4 m/s -> index {e1['selected_index']}, end pose "
          f"{[round(v, 3) for v in t1[0, -1].tolist()]}, p_dac {e1['p_drivable_area_compliance']}")
    single = ad.single()
    assert single["state"] == "loaded" and single["poses"] == 40 and len(single["command"]) == 3
    # one real model call through the lap loop, ROUTE_CMD=turn, the adapter opened above
    with tempfile.TemporaryDirectory() as tmp, env(SAME_START="1", STEPS="2", PLAN_HOLD="8", ROUTE_CMD="turn"):
        out = Path(tmp)

        class Opened:
            info = ad.info

            def step(self, history, e):
                return ad.step(history, e)

        with contextlib.redirect_stdout(io.StringIO()):
            res = infer.run_mars("hydra_mdp", cache=CACHE, out=out, planner=Opened(), renderer=renderer)
        log = json.loads((out / "mars_hydra_mdp_turn.json").read_text())
    assert res["commands_fed"] == [RIGHT] and len(log["calls"]) == 1 and len(log["calls"][0]["raw_plan"]) == 40
    assert "selected_index" in log["calls"][0] and log["calls"][0]["provenance"]["raw"]["shape"] == [1, 40, 3]
    print(f"  real lap call: index {log['calls'][0]['selected_index']}, rows {log['calls'][0]['rows']}")


def main() -> None:
    tests = [test_registry_entry, test_preprocess, test_preprocess_equals_official, test_official_config_and_vocab,
             test_to_plan_and_provenance, test_lap_loop_turn_and_straight, test_real_checkpoint_cpu]
    for t in tests:
        t()
        print(f"OK {t.__name__}")
    print(f"OK {len(tests)} tests")


if __name__ == "__main__":
    main()
