#!/usr/bin/env python3
"""CPU checks for the LAW adapter (adapters/law.py). No checkpoint is downloaded (LAW.pth is 475 MB on Google Drive).

  PYTHONPATH=<cv2 dir> /workspace/range-prep/venv/bin/python gpu_jobs/mars-three/test_law.py

Always (no repo needed): registry entry (6 nuScenes cameras at 640x360, K x 0.4, 1 frame, 6 x 0.5 s xy plan, no CAN bus);
the committed index of the real checkpoint (ckpt_shapes/law.json: names / shapes read with HTTP Range on the Drive file)
has 368 tensors in the three official modules, its recorded pickle globals are the safe-load set, and its training config
equals the pinned repo's; the size check (exact 475,149,415 bytes, loud on a missing / wrong-size file); strict matching
raises on a missing / unexpected / wrong-shape tensor and on a wrong count; heading_source derived_tangent; preprocess reads
`ego["command"]` only (AST) and carries only the image / calibration / pad / command keys; lidar2img = the renderer's
projection on all 6 cameras.
With the LAW checkout and the merged mmcv (cache/LAW, cache/bench2drivezoo-vad) and cv2: the model built from the official
modules has exactly the committed index's 368 names and shapes; a random-weight forward on CPU through the adapter
(preprocess -> forward -> to_plan, six rendered-size images) is finite, depends on the command (3 modes) and on the
images, ignores everything in `ego` but the command, and the head reads only lidar2img, pad_shape and ego_fut_cmd from
the metas; a fake in-memory checkpoint loads strictly and a tampered one is rejected.
"""
from __future__ import annotations

import ast
import copy
import inspect
import json
import os
import sys
import tempfile
import textwrap
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import mars_scene as ms  # noqa: E402
import registry  # noqa: E402
import adapters.law as L  # noqa: E402
import adapters.vad as V  # noqa: E402
from adapters.base import make_adapter  # noqa: E402
from test_vad import body_axes, car  # noqa: E402
import sanity  # noqa: E402


def cache_dir() -> Path:
    for c in (os.environ.get("LAW_CACHE"), JOB / "cache", "/workspace/range-generic/gpu_jobs/mars-three/cache"):
        if c and (Path(c) / "LAW" / L.CONFIG_FILE).exists() and (Path(c) / "bench2drivezoo-vad" / V.LIB_MARKER).exists():
            return Path(c)
    return JOB / "cache"


CACHE = cache_dir()
INDEX = json.loads(L.INDEX_FILE.read_text())
EGO = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [4.2, -0.03], "acceleration": [0.31, 0.02],
       "history": [[-6.1, 0.12, 0.021], [0.0, 0.0, 0.0]]}


def have_repo() -> bool:
    try:
        import cv2  # noqa: F401
    except ImportError:
        return False
    return (CACHE / "LAW" / L.CONFIG_FILE).exists() and (CACHE / "bench2drivezoo-vad" / V.LIB_MARKER).exists()


def frame(seed: int = 0) -> list[dict]:
    g = np.random.default_rng(seed)
    return [{c.name: g.integers(1, 256, (c.height, c.width, 3), dtype=np.uint8) for c in registry.get("law").cams}]


def test_registry_entry():
    s = registry.get("law")
    assert s.adapter == "adapters.law:LawAdapter" and s.repo.endswith("BraveGroup/LAW.git")
    assert s.repo_sha == "b2f6a784247072923c477ab92324d3aa5a9759bf"
    assert (s.history_frames, s.ego_can_bus, s.lidar, s.route_target) == (1, False, "", "")
    assert (s.plan.poses, s.plan.dt, s.plan.fields) == (6, 0.5, "xy")
    assert [c.name for c in s.cams] == ["cam_f0", "cam_r0", "cam_l0", "cam_b0", "cam_l2", "cam_r2"]
    assert all((c.width, c.height) == (640, 360) for c in s.cams)
    f = s.cams[0]
    assert abs(f.intrinsics[0] - registry.NUSCENES_RIG["CAM_FRONT"][6] * 0.4) < 1e-9
    w = s.weights[0]
    assert (w.kind, w.subdir, w.files) == ("gdrive_file", "law", ("LAW.pth",))
    assert "1lpSDtBv79SeDOOK2xwZ7vNeWXGyhcwqA" in w.url
    assert L.CKPT_BYTES == 475_149_415 == INDEX["bytes"]
    print("  registry: 6 nuScenes cameras 640x360 (K x 0.4), 1 frame, 6 x 0.5 s xy plan, no CAN bus")


def test_index():
    shapes = L.committed_index()
    assert len(shapes) == L.WEIGHTS_EXPECTED == 368
    groups = {}
    for k in shapes:
        groups[k.split(".")[0]] = groups.get(k.split(".")[0], 0) + 1
    assert groups == {"img_backbone": 183, "pts_bbox_head": 183, "swin_img_mlp": 2}, groups
    assert shapes["swin_img_mlp.weight"] == (256, 768) and shapes["pts_bbox_head.view_query_feat"] == (1, 6, 256, 6)
    # no detector / map / motion / occupancy / ego-status head exists in the checkpoint
    assert not [k for k in shapes if any(w in k for w in ("ego_his", "ego_lcf", "can_bus", "target", "route", "bev"))]
    assert {tuple(g) for g in INDEX["pickle_globals"]} == {("collections", "OrderedDict"), ("torch", "FloatStorage"),
                                                           ("torch", "LongStorage"), ("torch._utils", "_rebuild_tensor_v2")}
    print("  index: 368 tensors = img_backbone 183 + pts_bbox_head 183 + swin_img_mlp 2; safe-load globals only; "
          "no ego-status tensor")


def test_size_check():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        try:
            L.ensure_weights(d)
            raise AssertionError("missing file accepted")
        except FileNotFoundError as e:
            assert "download_weights.sh" in str(e)
        (d / "LAW.pth").write_bytes(b"x" * 1000)
        try:
            L.ensure_weights(d)
            raise AssertionError("wrong size accepted")
        except RuntimeError as e:
            assert "475149415" in str(e) and "1000" in str(e)
        try:
            L.load_model(d, d, d / "LAW.pth")
            raise AssertionError("load_model accepted a wrong-size file")
        except RuntimeError as e:
            assert "expected exactly 475149415" in str(e)
    print("  size check: missing and wrong-size files stop the run, naming the exact byte count")


def test_strict_matching():
    own = {k: v for k, v in L.committed_index().items()}
    L.check_strict(own, dict(own))
    for label, mutate in (("missing", lambda c: c.pop("swin_img_mlp.bias")),
                          ("unexpected", lambda c: c.update({"pts_bbox_head.stray": (1,)})),
                          ("wrong shape", lambda c: c.update({"swin_img_mlp.weight": (256, 767)}))):
        bad = dict(own)
        mutate(bad)
        try:
            L.check_strict(own, bad)
            raise AssertionError(f"{label} accepted")
        except RuntimeError as e:
            assert label.split()[0] in str(e), (label, str(e))
    # a tensor renamed (one missing and one unexpected at once) and a count mismatch with identical names
    bad = dict(own)
    bad["img_backbone.patch_embed.proj.weight2"] = bad.pop("img_backbone.patch_embed.proj.weight")
    try:
        L.check_strict(own, bad)
        raise AssertionError("renamed accepted")
    except RuntimeError as e:
        assert "missing 1" in str(e) and "unexpected 1" in str(e)
    print("  strict match: a missing, unexpected, wrong-shape or renamed tensor raises with the names")


def test_preprocess_reads_command_only():
    tree = ast.parse(textwrap.dedent(inspect.getsource(L.LawAdapter.preprocess)))
    keys = {n.slice.value for n in ast.walk(tree) if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name)
            and n.value.id == "ego" and isinstance(n.slice, ast.Constant)}
    names = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "ego"]
    assert keys == {"command"}, keys
    assert len(names) == 1, "preprocess uses `ego` only once, to read the command"
    assert L.INPUT_KEYS == ("images", "lidar2img", "pad_shape", "command")
    sig = inspect.signature(L.LawNet.forward)
    assert list(sig.parameters) == ["self", "images", "metas"]
    assert registry.get("law").ego_can_bus is False
    meta = L.metas_for(L.lidar2img_all(), L.command_meta(0))
    assert set(meta[0]) == {"lidar2img", "pad_shape", "ego_fut_cmd"}
    print("  fairness: preprocess reads ego['command'] only; metas = lidar2img, pad_shape, ego_fut_cmd; no status / target")


def test_image_command_plan():
    im = L.image_tensor(frame()[0])
    assert im.shape == (1, 6, 3, 384, 640) and float(im[0, :, :, 360:].abs().max()) == 0.0
    raw = np.full((1, 6, 3), 200, dtype=np.uint8)
    assert [V.vad_command(c) for c in ([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1])] == [1, 2, 0, 2]
    assert L.command_meta(1).shape == (1, 1, 3) and L.command_meta(1)[0, 0].tolist() == [0.0, 1.0, 0.0]
    xy = torch.tensor([[[0.0, 0.5 * k] for k in range(1, 7)]])  # straight ahead, LiDAR y forward
    plan = L.LawAdapter(registry.get("law"), CACHE).to_plan(xy)
    assert plan.heading_source == "derived_tangent" and plan.trajectory.shape == (1, 6, 3)
    assert torch.allclose(plan.trajectory[0, :, 2], plan.trajectory[0, 0, 2])  # a straight path: one tangent
    print("  image tensor (1, 6, 3, 384, 640) zero-padded; command one-hot (1, 1, 3); plan heading_source derived_tangent")


def test_lidar2img_matches_renderer():
    l2i = L.lidar2img_all()
    e2l = np.linalg.inv(L.LIDAR2EGO)
    worst = 0.0
    for c_ in (car(), car(yaw=-2.1, pitch=0.05, roll=-0.04)):
        f2, left2, up3 = body_axes(c_)
        base = np.array([c_.x, c_.h, c_.z])
        for k, cam in enumerate(ms.rover_cams("law")):
            for along, left, up in ((12.0, 1.5, -0.8), (6.0, -2.0, 0.6), (30.0, 0.0, 0.0)):
                p = sanity.marker_world(c_, cam, along, left, up)
                d = np.array(p) - base
                ego = np.array([d @ f2, d @ left2, d @ up3, 1.0])
                q = l2i[k] @ (e2l @ ego)
                u, v = q[0] / q[2], q[1] / q[2]
                ur, vr = sanity.renderer_pixel(cam, along, left, up)
                worst = max(worst, abs(u - ur), abs(v - vr))
    assert worst < 1e-6, worst
    print(f"  lidar2img = renderer projection on all 6 cameras (max {worst:.1e} px)")


# ---------------------------------------------------------------- with the checkouts
class Spy(dict):
    """The metas dict the head receives: records every key it reads."""
    reads: set = set()

    def __getitem__(self, k):
        Spy.reads.add(k)
        return super().__getitem__(k)

    def get(self, k, default=None):
        Spy.reads.add(k)
        return super().get(k, default)


def build_model(seed: int = 0):
    imp = L.import_official(CACHE / "LAW", CACHE / "bench2drivezoo-vad")
    cfg = L.model_config(CACHE / "LAW")
    torch.manual_seed(seed)
    return L.LawNet(cfg, imp).float().eval(), cfg


def test_model_matches_index():
    model, cfg = build_model()
    own = L.shapes_of(model.state_dict())
    L.check_strict(own, L.committed_index(), "model from the official modules vs index")
    ck = INDEX["model_config"]
    for needle in ("use_swin=True", "swin_input_channel=768", "hidden_channel=256", "arch='tiny'", "window_size=(8, 7, 7)",
                   "num_traj_modal=3", "num_proposals=6", "num_views=6", "dropout=0.1", "use_wm=True"):
        assert needle in ck, needle
    assert (cfg["use_swin"], cfg["pts_bbox_head"]["num_traj_modal"], cfg["img_backbone"]["window_size"]) == (True, 3, (8, 7, 7))
    imp = L.import_official(CACHE / "LAW", CACHE / "bench2drivezoo-vad")
    print(f"  official modules: {len(own)} tensors, names and shapes identical to the real LAW.pth index; training config "
          f"matches the repo's; stubbed {imp['stubbed_modules']}")


def test_random_forward_through_adapter():
    model, _ = build_model(1)
    ad = make_adapter("law", CACHE)
    ad.model, ad.device = model, "cpu"
    fr = frame(0)
    outs = {}
    for name, cmd in (("left", [1, 0, 0, 0]), ("straight", [0, 1, 0, 0]), ("right", [0, 0, 1, 0])):
        # note the NAVSIM order is (left, straight, right, unknown); EGO's other fields vary below
        ego = {**EGO, "command": [float(x) for x in cmd]}
        plan, extra, rec = ad.step(fr, ego)
        assert plan.trajectory.shape == (1, 6, 3) and torch.isfinite(plan.trajectory).all()
        assert plan.heading_source == "derived_tangent" and plan.dt == 0.5
        outs[name] = plan.trajectory.clone()
        assert extra["command"] == {"left": "Left", "straight": "Straight", "right": "Right"}[name]
    assert not torch.allclose(outs["left"], outs["right"]) and not torch.allclose(outs["left"], outs["straight"])
    # nothing in ego but the command matters: speed, acceleration, history, a target and a CAN bus are ignored
    poisoned = {**EGO, "command": [0.0, 1.0, 0.0, 0.0], "velocity": [30.0, 5.0], "acceleration": [9.0, -9.0],
                "target_point": [1e6, -1e6], "can_bus_frames": [{"pos": [1e9, 0, 0]}], "history": [[1e5, 1e5, 3.0]]}
    p2, _, _ = ad.step(fr, poisoned)
    assert torch.equal(p2.trajectory, outs["straight"]), "plan changed with ego status / target"
    # the image matters
    p3, _, _ = ad.step(frame(7), {**EGO, "command": [0.0, 1.0, 0.0, 0.0]})
    assert not torch.allclose(p3.trajectory, outs["straight"])
    # the head's reads of the metas
    Spy.reads = set()
    orig = L.metas_for
    L.metas_for = lambda a, b: [Spy(orig(a, b)[0])]
    try:
        ad.step(fr, EGO)
    finally:
        L.metas_for = orig
    assert Spy.reads == {"lidar2img", "pad_shape", "ego_fut_cmd"}, Spy.reads
    print(f"  random-weight CPU forward through the adapter: finite, 3 commands -> 3 plans, ego status / target / CAN bus "
          f"ignored (bit-identical), image changes the plan; head reads {sorted(Spy.reads)}")


def test_fake_checkpoint_strict_load():
    model, _ = build_model(2)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    L.check_strict(L.shapes_of(model.state_dict()), L.shapes_of(state))
    model.load_state_dict(state, strict=True)
    for label, mutate in (("missing", lambda s: s.pop("pts_bbox_head.waypoint_head.4.bias")),
                          ("unexpected", lambda s: s.update({"pts_bbox_head.ego_fc.weight": torch.zeros(2, 2)})),
                          ("wrong shape", lambda s: s.update({"swin_img_mlp.bias": torch.zeros(255)}))):
        bad = dict(state)
        mutate(bad)
        try:
            L.check_strict(L.shapes_of(model.state_dict()), L.shapes_of(bad))
            raise AssertionError(f"{label} accepted")
        except RuntimeError as e:
            assert label.split()[0] in str(e)
    print("  fake in-memory checkpoint: loads strictly; a missing / unexpected / wrong-shape tensor raises")


def main() -> int:
    plain = [test_registry_entry, test_index, test_size_check, test_strict_matching, test_preprocess_reads_command_only,
             test_image_command_plan, test_lidar2img_matches_renderer]
    heavy = [test_model_matches_index, test_random_forward_through_adapter, test_fake_checkpoint_strict_load]
    for t in plain:
        t()
    if have_repo():
        for t in heavy:
            t()
    else:
        print("  (skipped: needs cv2 and cache/LAW + cache/bench2drivezoo-vad: model, forward and fake-checkpoint checks)")
    print("test_law OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
