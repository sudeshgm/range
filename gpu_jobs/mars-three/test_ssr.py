#!/usr/bin/env python3
"""CPU checks for the SSR adapter (adapters/ssr.py). No checkpoint is downloaded (ssr.pth is 401 MB on Google Drive).

  PYTHONPATH=<cv2 dir> /workspace/range-prep/venv/bin/python gpu_jobs/mars-three/test_ssr.py

Always (no repo needed): registry entry (6 nuScenes cameras at 640x360, K x 0.4, 3 frames, 6 x 0.5 s xy plan, CAN bus);
the committed index of the real checkpoint (ckpt_shapes/ssr.json: names / shapes read with HTTP Range on the Drive file)
has 583 tensors, no ego-history / ego-status / target tensor, and the safe-load pickle globals only; the size check (exact
401,048,428 bytes, loud on a missing / wrong-size file); strict matching raises on a missing / unexpected / wrong-shape /
renamed tensor; heading_source derived_tangent; preprocess reads only ego["command"], ["can_bus_frames"] and ["gravity"] (AST)
and carries only images / can_bus / lidar2img / command; lidar2img = the renderer's projection on all 6 cameras.
With the SSR checkout and the merged mmcv (cache/SSR, cache/bench2drivezoo-vad) and cv2: the model built from the
official classes has exactly the committed index's 583 names and shapes; a random-weight forward on CPU through the
adapter is finite, depends on the command (3 modes), the images and the CAN bus, and is bit-identical when every other
ego field (velocity, history, a target point, a route, a centreline offset, ...) is replaced by garbage (POISON TEST:
the ego dict handed to the adapter raises on any read other than command / can_bus_frames / gravity); the head reads only
can_bus, lidar2img and img_shape from the metas; a fake in-memory checkpoint loads strictly and a tampered one is rejected.
"""
from __future__ import annotations

import ast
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
import adapters.ssr as S  # noqa: E402
import adapters.vad as V  # noqa: E402
from adapters.base import make_adapter  # noqa: E402
from test_vad import body_axes, car  # noqa: E402
import sanity  # noqa: E402


def cache_dir() -> Path:
    for c in (os.environ.get("SSR_CACHE"), JOB / "cache", "/workspace/range-generic/gpu_jobs/mars-three/cache"):
        if c and (Path(c) / "SSR" / S.CONFIG_FILE).exists() and (Path(c) / "bench2drivezoo-vad" / V.LIB_MARKER).exists():
            return Path(c)
    return JOB / "cache"


CACHE = cache_dir()
INDEX = json.loads(S.INDEX_FILE.read_text())
ALLOWED_EGO = {"command", "can_bus_frames", "gravity"}
SNAP = {"pos": [0.0, 0.0, 0.0], "yaw": 0.0, "pitch": 0.0, "roll": 0.0, "vel": [3.0, 0.0], "acc": [0.1, 0.0], "yaw_rate": 0.0}
EGO = {"command": [0.0, 1.0, 0.0, 0.0], "gravity": 9.81,
       "can_bus_frames": [{**SNAP, "pos": [-3.0 + 1.5 * i, 0.0, 0.0]} for i in range(3)]}


class GuardedEgo(dict):
    """The ego dict as the adapter sees it: other keys exist (garbage) but any read outside the allowed set raises."""

    reads: set = set()

    def __getitem__(self, k):
        GuardedEgo.reads.add(k)
        if k not in ALLOWED_EGO:
            raise AssertionError(f"preprocess read ego[{k!r}]")
        return super().__getitem__(k)

    def get(self, k, default=None):
        GuardedEgo.reads.add(k)
        if k not in ALLOWED_EGO:
            raise AssertionError(f"preprocess read ego.get({k!r})")
        return super().get(k, default)

    def items(self):
        raise AssertionError("preprocess iterated ego")

    values = keys = __iter__ = items


def have_repo() -> bool:
    try:
        import cv2  # noqa: F401
    except ImportError:
        return False
    return (CACHE / "SSR" / S.CONFIG_FILE).exists() and (CACHE / "bench2drivezoo-vad" / V.LIB_MARKER).exists()


def frames(seed: int = 0) -> list[dict]:
    g = np.random.default_rng(seed)
    return [{c.name: g.integers(1, 256, (c.height, c.width, 3), dtype=np.uint8) for c in registry.get("ssr").cams}
            for _ in range(S.QUEUE)]


def test_registry_entry():
    s = registry.get("ssr")
    assert s.adapter == "adapters.ssr:SsrAdapter" and s.repo.endswith("PeidongLi/SSR.git")
    assert s.repo_sha == "9b17910e1f86c6f324583efd71045b3b8eb1819e"
    assert (s.history_frames, s.ego_can_bus, s.lidar, s.route_target) == (3, True, "", "")
    assert (s.plan.poses, s.plan.dt, s.plan.fields) == (6, 0.5, "xy")
    assert [c.name for c in s.cams] == ["cam_f0", "cam_r0", "cam_l0", "cam_b0", "cam_l2", "cam_r2"]
    assert all((c.width, c.height) == (640, 360) for c in s.cams)
    assert abs(s.cams[0].intrinsics[0] - registry.NUSCENES_RIG["CAM_FRONT"][6] * 0.4) < 1e-9
    w = s.weights[0]
    assert (w.kind, w.subdir, w.files) == ("gdrive_file", "ssr", ("ssr.pth",))
    assert "190YmrH4A8EpJphTTgOkj718Hw9lcxR2-" in w.url
    assert S.CKPT_BYTES == 401_048_428 == INDEX["bytes"] and INDEX["drive_id"] == "190YmrH4A8EpJphTTgOkj718Hw9lcxR2-"
    print("  registry: 6 nuScenes cameras 640x360 (K x 0.4), 3 frames, 6 x 0.5 s xy plan, CAN bus (as vad)")


def test_index():
    shapes = S.committed_index()
    assert len(shapes) == S.WEIGHTS_EXPECTED == 583
    groups = {}
    for k in shapes:
        groups[k.split(".")[0]] = groups.get(k.split(".")[0], 0) + 1
    assert set(groups) == {"img_backbone", "img_neck", "pts_bbox_head", "latent_world_model", "tokenfuser"}, groups
    assert any(v == (2, 256) for k, v in shapes.items() if "ego_fut_decoder" in k), "one (x, y) offset per waypoint query"
    # the ego decoder input is embed_dims only, and nothing in the checkpoint encodes ego history / status / a target
    assert not [k for k in shapes if any(w in k for w in ("ego_his", "ego_lcf", "ego_feat", "target", "route", "goal"))]
    assert {tuple(g) for g in INDEX["pickle_globals"]} == {("collections", "OrderedDict"), ("torch", "FloatStorage"),
                                                           ("torch", "LongStorage"), ("torch._utils", "_rebuild_tensor_v2")}
    print(f"  index: 583 tensors {dict(sorted(groups.items()))}; safe-load globals only; no ego-history / status / target tensor")


def test_size_check():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        try:
            S.ensure_weights(d)
            raise AssertionError("missing file accepted")
        except FileNotFoundError as e:
            assert "download_weights.sh" in str(e)
        (d / "ssr.pth").write_bytes(b"x" * 1000)
        try:
            S.ensure_weights(d)
            raise AssertionError("wrong size accepted")
        except RuntimeError as e:
            assert "401048428" in str(e) and "1000" in str(e)
        try:
            S.load_model(d, d, d / "ssr.pth")
            raise AssertionError("load_model accepted a wrong-size file")
        except RuntimeError as e:
            assert "expected exactly 401048428" in str(e)
    print("  size check: missing and wrong-size files stop the run, naming the exact byte count")


def test_strict_matching():
    own = dict(S.committed_index())
    S.check_strict(own, dict(own))
    for label, mutate in (("missing", lambda c: c.pop("tokenfuser.dense.bias")),
                          ("unexpected", lambda c: c.update({"pts_bbox_head.stray": (1,)})),
                          ("wrong shape", lambda c: c.update({"tokenfuser.dense.weight": (63, 16)}))):
        bad = dict(own)
        mutate(bad)
        try:
            S.check_strict(own, bad)
            raise AssertionError(f"{label} accepted")
        except RuntimeError as e:
            assert label.split()[0] in str(e), (label, str(e))
    bad = dict(own)
    bad["tokenfuser.dense.weight2"] = bad.pop("tokenfuser.dense.weight")
    try:
        S.check_strict(own, bad)
        raise AssertionError("renamed accepted")
    except RuntimeError as e:
        assert "missing 1" in str(e) and "unexpected 1" in str(e)
    print("  strict match: a missing, unexpected, wrong-shape or renamed tensor raises with the names (583 expected)")


def test_preprocess_reads_allowed_ego_only():
    tree = ast.parse(textwrap.dedent(inspect.getsource(S.SsrAdapter.preprocess)))
    keys = {n.slice.value for n in ast.walk(tree) if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name)
            and n.value.id == "ego" and isinstance(n.slice, ast.Constant)}
    uses = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "ego"]
    assert keys == ALLOWED_EGO == set(S.EGO_KEYS_READ), keys
    assert S.INPUT_KEYS == ("images", "can_bus", "lidar2img", "command")
    sig = inspect.signature(S.SsrNet.forward)
    assert list(sig.parameters) == ["self", "images", "metas", "prev_bev", "cmd", "only_bev"]
    meta = S.metas_for(np.zeros(18), S.lidar2img_all())
    assert set(meta[0]) == {"lidar2img", "img_shape", "pad_shape", "can_bus"}
    assert registry.get("ssr").ego_can_bus is True and registry.get("ssr").lidar == "" and registry.get("ssr").route_target == ""
    print("  fairness: preprocess reads ego['command' / 'can_bus_frames' / 'gravity'] only; metas = lidar2img, img_shape, "
          "pad_shape, can_bus; no status / target / centreline")


def test_image_command_plan():
    fr = frames()[0]
    im = S.image_tensor(fr)
    assert im.shape == (1, 6, 3, 384, 640) and float(im[0, :, :, 360:].abs().max()) == 0.0
    assert S.command_tensor(1).shape == (1, 1, 1, 3) and S.command_tensor(1)[0, 0, 0].tolist() == [0.0, 1.0, 0.0]
    assert [V.vad_command(c) for c in ([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1])] == [1, 2, 0, 2]
    xy = torch.tensor([[[0.0, 0.5 * k] for k in range(1, 7)]])
    plan = S.SsrAdapter(registry.get("ssr"), CACHE).to_plan(xy)
    assert plan.heading_source == "derived_tangent" and plan.trajectory.shape == (1, 6, 3)
    print("  image tensor (1, 6, 3, 384, 640) zero-padded; command one-hot (1, 1, 1, 3); plan heading_source derived_tangent")


def test_lidar2img_matches_renderer():
    l2i = S.lidar2img_all()
    e2l = np.linalg.inv(S.LIDAR2EGO)
    worst = 0.0
    for c_ in (car(), car(yaw=-2.1, pitch=0.05, roll=-0.04)):
        f2, left2, up3 = body_axes(c_)
        base = np.array([c_.x, c_.h, c_.z])
        for k, cam in enumerate(ms.rover_cams("ssr")):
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
    reads: set = set()

    def __getitem__(self, k):
        Spy.reads.add(k)
        return super().__getitem__(k)

    def get(self, k, default=None):
        Spy.reads.add(k)
        return super().get(k, default)


def build_model(seed: int = 0):
    torch.manual_seed(seed)
    model, cfg, imp = S.build_model(CACHE / "SSR", CACHE / "bench2drivezoo-vad")
    return model.float().eval(), cfg, imp


def test_model_matches_index():
    model, cfg, imp = build_model()
    own = S.L.shapes_of(model.state_dict())
    S.check_strict(own, S.committed_index(), "model from the official classes vs index")
    h = cfg["pts_bbox_head"]
    assert (h["ego_his_encoder"], h["ego_lcf_feat_idx"]) == (None, None)
    sh = model.pts_bbox_head
    assert (sh.ego_fut_mode, sh.fut_ts, sh.num_scenes) == (3, 6, 16)
    assert not model.pts_bbox_head.ego_lcf_feat_idx and (model.pts_bbox_head.bev_h, model.pts_bbox_head.bev_w) == (100, 100)
    print(f"  official classes: {len(own)} tensors, names and shapes identical to the real ssr.pth index; ego_his_encoder / "
          f"ego_lcf_feat_idx are None in the config; stubbed {imp['stubbed_modules']}")


def test_random_forward_through_adapter():
    model, _, _ = build_model(1)
    ad = make_adapter("ssr", CACHE)
    ad.model, ad.device = model, "cpu"
    fr = frames(0)
    outs = {}
    for name, cmd in (("left", [1, 0, 0, 0]), ("straight", [0, 1, 0, 0]), ("right", [0, 0, 1, 0])):
        plan, extra, rec = ad.step(fr, GuardedEgo({**EGO, "command": [float(x) for x in cmd]}))
        assert plan.trajectory.shape == (1, 6, 3) and torch.isfinite(plan.trajectory).all()
        assert plan.heading_source == "derived_tangent" and plan.dt == 0.5
        outs[name] = plan.trajectory.clone()
        assert extra["vad_command"] == {"left": "Left", "straight": "Straight", "right": "Right"}[name]
    assert not torch.allclose(outs["left"], outs["right"]) and not torch.allclose(outs["left"], outs["straight"])
    assert GuardedEgo.reads <= ALLOWED_EGO, GuardedEgo.reads
    # POISON: every ego field other than command / can_bus_frames / gravity is garbage; reading one would raise (GuardedEgo)
    poisoned = GuardedEgo({**EGO, "command": [0.0, 1.0, 0.0, 0.0], "velocity": [30.0, 5.0], "acceleration": [9.0, -9.0],
                           "target_point": [1e6, -1e6], "route": [[1e6, 1e6]] * 8, "centreline_offset": 1e9,
                           "lateral_error": -1e9, "goal": [9e9, 9e9], "history": [[1e5, 1e5, 3.0]], "lidar": "garbage"})
    p2, _, _ = ad.step(fr, poisoned)
    assert torch.equal(p2.trajectory, outs["straight"]), "plan changed with a target / centreline / status value"
    assert GuardedEgo.reads <= ALLOWED_EGO
    # the CAN bus (the rover's own pose and motion) is the one vehicle-state input, as for vad: it does reach the model
    moved = GuardedEgo({**EGO, "can_bus_frames": [{**SNAP, "pos": [5.0 + 4.0 * i, 2.0, 0.0], "yaw": 0.4, "vel": [12.0, 1.0]}
                                                  for i in range(3)]})
    p4, _, _ = ad.step(fr, moved)
    assert not torch.allclose(p4.trajectory, outs["straight"])
    p3, _, _ = ad.step(frames(7), GuardedEgo(EGO))
    assert not torch.allclose(p3.trajectory, outs["straight"])
    # a repeat of the first call is bit-identical: no state leaks between calls
    p5, _, _ = ad.step(fr, GuardedEgo({**EGO, "command": [1.0, 0.0, 0.0, 0.0]}))
    assert torch.equal(p5.trajectory, outs["left"])
    # the head reads of the metas
    Spy.reads = set()
    orig = S.metas_for
    S.metas_for = lambda a, b: [Spy(orig(a, b)[0])]
    try:
        ad.step(fr, GuardedEgo(EGO))
    finally:
        S.metas_for = orig
    assert Spy.reads == {"lidar2img", "img_shape", "can_bus"}, Spy.reads
    print("  random-weight CPU forward through the adapter: finite, 3 commands -> 3 plans, target / centreline / status "
          "poison ignored (bit-identical), CAN bus and image change the plan, repeat call identical; "
          f"head reads {sorted(Spy.reads)}")


def test_fake_checkpoint_strict_load():
    model, _, _ = build_model(2)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    own = S.L.shapes_of(model.state_dict())
    S.check_strict(own, S.L.shapes_of(state))
    model.load_state_dict(state, strict=True)
    for label, mutate in (("missing", lambda s: s.pop("pts_bbox_head.way_point.weight")),
                          ("unexpected", lambda s: s.update({"pts_bbox_head.ego_fc.weight": torch.zeros(2, 2)})),
                          ("wrong shape", lambda s: s.update({"tokenfuser.dense.bias": torch.zeros(63)}))):
        bad = dict(state)
        mutate(bad)
        try:
            S.check_strict(own, S.L.shapes_of(bad))
            raise AssertionError(f"{label} accepted")
        except RuntimeError as e:
            assert label.split()[0] in str(e)
    print("  fake in-memory checkpoint: loads strictly; a missing / unexpected / wrong-shape tensor raises")


def main() -> int:
    plain = [test_registry_entry, test_index, test_size_check, test_strict_matching, test_preprocess_reads_allowed_ego_only,
             test_image_command_plan, test_lidar2img_matches_renderer]
    heavy = [test_model_matches_index, test_random_forward_through_adapter, test_fake_checkpoint_strict_load]
    for t in plain:
        t()
    if have_repo():
        for t in heavy:
            t()
    else:
        print("  (skipped: needs cv2 and cache/SSR + cache/bench2drivezoo-vad: model, forward and fake-checkpoint checks)")
    print("test_ssr OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
