#!/usr/bin/env python3
"""CPU checks for the SparseDrive adapter (adapters/sparsedrive.py). The 1,033,678,905-byte stage-2 checkpoint is never
downloaded here: its names / shapes come from ckpt_shapes/sparsedrive.json (read with HTTP Range on the release asset).

  PYTHONPATH=<cv2 dir> /workspace/range-prep/venv/bin/python gpu_jobs/mars-three/test_sparsedrive.py

Always (no repo needed): registry entry (6 nuScenes cameras resized x 0.44 and bottom-cropped to 704x256, 4 keyframes,
6 x 0.5 s xy plan, CAN-bus snapshots for the pose only); the committed index has 1324 tensors, the four k-means anchor
placeholders, safe-load pickle globals only, no ego-status / target tensor; size check; strict matching; preprocess reads
only ego["command"] / ["can_bus_frames"] and of each snapshot only pos / yaw / pitch / roll (AST + guarded dicts);
projection_mat = the renderer's projection on all 6 cameras; the flash_attn stand-in = torch MultiheadAttention (no mask
and key-padding mask, flash polarity True = keep).
With the SparseDrive checkout + merged mmcv (cache/SparseDrive, cache/bench2drivezoo-vad) and cv2: the official classes
give exactly the index's 1324 names / shapes; the anchor placeholders are NaN until a strict load overwrites them (a
checkpoint without one, or one left NaN, is rejected); a random-weight forward through the adapter is finite, depends
on the command (3 branches), the images and the pose history, is bit-identical with garbage target / route / centreline /
velocity / acceleration / yaw rate (POISON TEST: the ego dict and every snapshot raise on any other read), and a repeat
call is bit-identical (the replay resets the banks); the planning ego anchor's velocity is the model's own previous
plan_status, never rover data; the head sees only the test-time Collect keys (no ego_status).
"""
from __future__ import annotations

import ast
import inspect
import json
import math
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
import adapters.sparsedrive as S  # noqa: E402
import adapters.sparsedrive_ops as O  # noqa: E402
import adapters.vad as V  # noqa: E402
from adapters.base import make_adapter  # noqa: E402
from test_vad import body_axes, car  # noqa: E402
import sanity  # noqa: E402


def cache_dir() -> Path:
    for c in (os.environ.get("SPARSEDRIVE_CACHE"), JOB / "cache", "/workspace/range-generic/gpu_jobs/mars-three/cache"):
        if c and (Path(c) / "SparseDrive" / S.CONFIG_FILE).exists() and (Path(c) / "bench2drivezoo-vad" / V.LIB_MARKER).exists():
            return Path(c)
    return JOB / "cache"


CACHE = cache_dir()
INDEX = json.loads(S.INDEX_FILE.read_text())
ALLOWED_EGO = {"command", "can_bus_frames"}
ALLOWED_SNAP = set(S.POSE_KEYS_READ)


def snap(i: int, **kw) -> dict:
    return {"pos": [-6.0 + 2.0 * i, 0.0, 0.0], "yaw": 0.0, "pitch": 0.0, "roll": 0.0, "vel": [4.0, 0.0],
            "acc": [0.0, 0.0], "yaw_rate": 0.0, **kw}


EGO = {"command": [0.0, 1.0, 0.0, 0.0], "can_bus_frames": [snap(i) for i in range(S.QUEUE)]}


class Guarded(dict):
    """A dict that exists with garbage in it but raises on any read outside `allowed`."""

    allowed: set = set()
    reads: set = set()

    def __getitem__(self, k):
        type(self).reads.add(k)
        if k not in self.allowed:
            raise AssertionError(f"read [{k!r}]")
        return super().__getitem__(k)

    def get(self, k, default=None):
        type(self).reads.add(k)
        if k not in self.allowed:
            raise AssertionError(f"read .get({k!r})")
        return super().get(k, default)

    def items(self):
        raise AssertionError("iterated")

    values = keys = __iter__ = items


class GuardedEgo(Guarded):
    allowed, reads = ALLOWED_EGO, set()


class GuardedSnap(Guarded):
    allowed, reads = ALLOWED_SNAP, set()


def guarded(ego: dict) -> GuardedEgo:
    return GuardedEgo({**ego, "can_bus_frames": [GuardedSnap(s) for s in ego["can_bus_frames"]]})


def have_repo() -> bool:
    try:
        import cv2  # noqa: F401
    except ImportError:
        return False
    return (CACHE / "SparseDrive" / S.CONFIG_FILE).exists() and (CACHE / "bench2drivezoo-vad" / V.LIB_MARKER).exists()


def frames(seed: int = 0) -> list[dict]:
    g = np.random.default_rng(seed)
    return [{c.name: g.integers(1, 256, (c.height, c.width, 3), dtype=np.uint8) for c in registry.get("sparsedrive").cams}
            for _ in range(S.QUEUE)]


def test_registry_entry():
    s = registry.get("sparsedrive")
    assert s.adapter == "adapters.sparsedrive:SparseDriveAdapter" and s.repo.endswith("swc-17/SparseDrive.git")
    assert s.repo_sha == "fbadea693cbef3f3daea7705e521c0dd3321605c"
    assert (s.history_frames, s.ego_can_bus, s.lidar, s.route_target) == (4, True, "", "")
    assert (s.plan.poses, s.plan.dt, s.plan.fields) == (6, 0.5, "xy")
    assert [c.name for c in s.cams] == ["cam_f0", "cam_r0", "cam_l0", "cam_b0", "cam_l2", "cam_r2"]
    assert all((c.width, c.height) == (704, 256) for c in s.cams)
    fx, fy, cx, cy = s.cams[0].intrinsics
    rig = registry.NUSCENES_RIG["CAM_FRONT"]
    assert abs(fx - rig[6] * 0.44) < 1e-9 and abs(cy - (rig[9] * 0.44 - 140)) < 1e-9, (s.cams[0].intrinsics, rig)
    w = s.weights[0]
    assert (w.kind, w.subdir, w.files) == ("url_file", "sparsedrive", ("sparsedrive_stage2.pth",))
    assert w.url == INDEX["url"] == "https://github.com/swc-17/SparseDrive/releases/download/v1.0/sparsedrive_stage2.pth"
    assert S.CKPT_BYTES == 1_033_678_905 == INDEX["bytes"]
    print("  registry: 6 nuScenes cameras 704x256 (K x 0.44, cy - 140: the test resize + bottom crop), 4 keyframes, "
          "6 x 0.5 s xy plan, pose snapshots")


def test_index():
    shapes = S.committed_index()
    assert len(shapes) == S.WEIGHTS_EXPECTED == 1324
    groups = {}
    for k in shapes:
        groups[k.split(".")[0]] = groups.get(k.split(".")[0], 0) + 1
    assert set(groups) == {"img_backbone", "img_neck", "head", "depth_branch"}, groups
    for what, (name, npy_shape) in S.ANCHORS.items():
        assert shapes.get(name) == S.ANCHOR_STATE_SHAPES[what], (what, name, shapes.get(name))
        assert math.prod(npy_shape) == math.prod(S.ANCHOR_STATE_SHAPES[what])
    # nothing in the checkpoint encodes a target / route / goal; ego status enters only via the model's own status head
    assert not [k for k in shapes if any(w in k for w in ("target", "route", "goal", "ego_his", "can_bus"))]
    assert {tuple(g) for g in INDEX["pickle_globals"]} == {("collections", "OrderedDict"), ("torch", "FloatStorage"),
                                                           ("torch", "LongStorage"), ("torch._utils", "_rebuild_tensor_v2")}
    print(f"  index: 1324 tensors {dict(sorted(groups.items()))}; 4 anchor tensors present (det 900x11, map 100x40, "
          "motion 10x6x12x2, plan 3x6x6x2); safe-load globals only; no target / route tensor")


def test_size_check():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        try:
            S.ensure_weights(d)
            raise AssertionError("missing file accepted")
        except FileNotFoundError as e:
            assert "download_weights.sh" in str(e)
        (d / S.CKPT_FILE).write_bytes(b"x" * 1000)
        try:
            S.ensure_weights(d)
            raise AssertionError("wrong size accepted")
        except RuntimeError as e:
            assert "1033678905" in str(e) and "1000" in str(e)
        try:
            S.load_model(d, d, d / S.CKPT_FILE)
            raise AssertionError("load_model accepted a wrong-size file")
        except RuntimeError as e:
            assert "expected exactly 1033678905" in str(e)
    print("  size check: missing and wrong-size files stop the run, naming the exact byte count")


def test_strict_matching():
    own = dict(S.committed_index())
    S.check_strict(own, dict(own))
    name = S.ANCHORS["plan"][0]
    for label, mutate in (("missing", lambda c: c.pop(name)),
                          ("unexpected", lambda c: c.update({"head.stray": (1,)})),
                          ("wrong shape", lambda c: c.update({name: (3, 6, 6, 3)}))):
        bad = dict(own)
        mutate(bad)
        try:
            S.check_strict(own, bad)
            raise AssertionError(f"{label} accepted")
        except RuntimeError as e:
            assert label.split()[0] in str(e), (label, str(e))
    print("  strict match: a missing, unexpected or wrong-shape tensor raises with the names (1324 expected)")


def test_preprocess_reads_allowed_ego_only():
    tree = ast.parse(textwrap.dedent(inspect.getsource(S.SparseDriveAdapter.preprocess)))
    keys = {n.slice.value for n in ast.walk(tree) if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name)
            and n.value.id == "ego" and isinstance(n.slice, ast.Constant)}
    assert keys == ALLOWED_EGO == set(S.EGO_KEYS_READ), keys
    assert S.INPUT_KEYS == ("images", "T_global", "timestamp", "projection_mat", "command")
    GuardedSnap.reads = set()
    T = S.lidar2global(GuardedSnap(snap(0, vel=[1e9, 1e9], acc=[1e9, 1e9], yaw_rate=1e9)))
    assert GuardedSnap.reads == ALLOWED_SNAP and np.isfinite(T).all()
    meta = S.metas_for(T, 0.0, np.stack(S.lidar2img_all()), 2)
    assert set(meta) == S.META_KEYS and "ego_status" not in meta
    assert set(meta["img_metas"][0]) == {"T_global", "T_global_inv", "timestamp"}
    s = registry.get("sparsedrive")
    assert s.ego_can_bus is True and s.lidar == "" and s.route_target == ""
    print("  fairness: preprocess reads ego['command' / 'can_bus_frames'] only, of each snapshot pos / yaw / pitch / roll "
          "only; metas = projection_mat, image_wh, timestamp, img_metas (T_global), gt_ego_fut_cmd; no ego_status")


def test_image_command_plan():
    im = S.image_tensor(frames()[0])
    assert im.shape == (1, 6, 3, 256, 704) and torch.isfinite(im).all()
    assert S.command_onehot(1).tolist() == [[0.0, 1.0, 0.0]]
    xy = torch.tensor([[[0.0, 0.5 * k] for k in range(1, 7)]])
    plan = S.SparseDriveAdapter(registry.get("sparsedrive"), CACHE).to_plan(xy)
    assert plan.heading_source == "derived_tangent" and plan.trajectory.shape == (1, 6, 3)
    assert torch.allclose(plan.trajectory[0, :, 0], torch.tensor([0.5 * k for k in range(1, 7)]), atol=0.05)
    print("  image tensor (1, 6, 3, 256, 704); command one-hot (Right, Left, Straight); LiDAR plan -> NAVSIM, derived_tangent")


def test_projection_matches_renderer():
    l2i = S.lidar2img_all()
    e2l = np.linalg.inv(S.LIDAR2EGO)
    worst = 0.0
    for c_ in (car(), car(yaw=-2.1, pitch=0.05, roll=-0.04)):
        f2, left2, up3 = body_axes(c_)
        base = np.array([c_.x, c_.h, c_.z])
        for k, cam in enumerate(ms.rover_cams("sparsedrive")):
            for along, left, up in ((12.0, 1.5, -0.8), (6.0, -2.0, 0.6), (30.0, 0.0, 0.0)):
                p = sanity.marker_world(c_, cam, along, left, up)
                d = np.array(p) - base
                ego = np.array([d @ f2, d @ left2, d @ up3, 1.0])
                q = l2i[k] @ (e2l @ ego)
                u, v = q[0] / q[2], q[1] / q[2]
                ur, vr = sanity.renderer_pixel(cam, along, left, up)
                worst = max(worst, abs(u - ur), abs(v - vr))
    assert worst < 1e-6, worst
    print(f"  projection_mat = renderer projection on all 6 cameras (max {worst:.1e} px)")


def _flash_mha(embed=64, heads=4):
    """The official FlashMHA with the stand-in (needs the repo) or a local copy of its data flow."""
    if have_repo():
        S.import_official(CACHE / "SparseDrive", CACHE / "bench2drivezoo-vad")
        from projects.mmdet3d_plugin.models.attention import FlashMHA
        return FlashMHA(embed, heads, batch_first=True).eval(), "official FlashMHA"
    return None, "stand-in function only"


def test_flash_standin_numerics():
    torch.manual_seed(0)
    B, T, Sk, H, D = 2, 5, 7, 4, 16
    q, k, v = torch.randn(B, T, H, D), torch.randn(B, Sk, H, D), torch.randn(B, Sk, H, D)
    kv = torch.stack([k, v], dim=2)
    ref = torch.softmax(torch.einsum("bthd,bshd->bhts", q, k) / math.sqrt(D), -1)
    ref = torch.einsum("bhts,bshd->bthd", ref, v)
    holder = type("FA", (), {"dropout_p": 0.0, "softmax_scale": None, "training": False})()
    out, _ = O.plain_flash_forward(holder, q, kv)
    err = float((out - ref).abs().max())
    assert err < 1e-5, err
    keep = torch.ones(B, Sk, dtype=torch.bool)
    keep[0, 4:] = False
    keep[1, :2] = False
    out_m, _ = O.plain_flash_forward(holder, q, kv, key_padding_mask=keep)
    worst_m = 0.0
    for b in range(B):
        kk, vv = k[b, keep[b]], v[b, keep[b]]
        att = torch.softmax(torch.einsum("thd,shd->hts", q[b], kk) / math.sqrt(D), -1)
        worst_m = max(worst_m, float((torch.einsum("hts,shd->thd", att, vv) - out_m[b]).abs().max()))
    assert worst_m < 1e-5, worst_m
    mha, how = _flash_mha()
    worst_mha = float("nan")
    if mha is not None:
        torch.manual_seed(1)
        E = 64
        ref_mha = torch.nn.MultiheadAttention(E, 4, batch_first=True).eval()
        with torch.no_grad():
            ref_mha.in_proj_weight.copy_(torch.randn(3 * E, E) * 0.1)
            ref_mha.in_proj_bias.copy_(torch.randn(3 * E) * 0.1)
            ref_mha.out_proj.weight.copy_(torch.randn(E, E) * 0.1)
            ref_mha.out_proj.bias.copy_(torch.randn(E) * 0.1)
            mha.in_proj_weight.copy_(ref_mha.in_proj_weight)
            mha.in_proj_bias.copy_(ref_mha.in_proj_bias)
            mha.out_proj.load_state_dict(ref_mha.out_proj.state_dict())
            x, y = torch.randn(2, 9, E), torch.randn(2, 11, E)
            a, _ = mha(x, y, y)
            b, _ = ref_mha(x, y, y, need_weights=False)
            keep = torch.ones(2, 11, dtype=torch.bool)
            keep[0, 7:] = False
            a2, _ = mha(x, y, y, key_padding_mask=keep)  # flash polarity: True = keep
            b2, _ = ref_mha(x, y, y, key_padding_mask=~keep, need_weights=False)  # torch polarity: True = ignore
        worst_mha = max(float((a - b).abs().max()), float((a2 - b2).abs().max()))
        assert worst_mha < 1e-5, worst_mha
    try:
        O.flash_attn_unpadded_kvpacked_func(q[0], kv[0], torch.tensor([0, T]), torch.tensor([0, Sk]), T, Sk, 0.1)
        raise AssertionError("dropout accepted")
    except NotImplementedError:
        pass
    print(f"  flash_attn stand-in = softmax attention (max {err:.1e}; key-padding True = keep {worst_m:.1e}); "
          f"{how} vs torch MultiheadAttention, same weights, with / without mask: max {worst_mha:.1e}")


# ---------------------------------------------------------------- with the checkouts
class Spy(dict):
    reads: set = set()

    def __getitem__(self, k):
        Spy.reads.add(k)
        return super().__getitem__(k)

    def get(self, k, default=None):
        Spy.reads.add(k)
        return super().get(k, default)

    def __contains__(self, k):
        Spy.reads.add(k)
        return super().__contains__(k)


def build_model(seed: int = 0, finite_anchors: bool = True):
    torch.manual_seed(seed)
    model, imp = S.build_model(CACHE / "SparseDrive", CACHE / "bench2drivezoo-vad")
    model = model.float().eval()
    if finite_anchors:  # stand-in for the checkpoint's k-means anchors in the random-weight runs
        g = torch.Generator().manual_seed(seed)
        sd = model.state_dict()
        with torch.no_grad():
            for name in S.placeholder_names():
                t = sd[name]
                t.copy_(torch.rand(t.shape, generator=g) * 2 - 1)
    return model, imp


def test_model_matches_index_and_placeholders():
    model, imp = build_model(finite_anchors=False)
    own = S.L.shapes_of(model.state_dict())
    S.check_strict(own, S.committed_index(), "model from the official classes vs index")
    sd = model.state_dict()
    assert all(torch.isnan(sd[n]).all() for n in S.placeholder_names()), "placeholders must start NaN"
    hp = model.net.head.motion_plan_head
    assert (hp.ego_fut_mode, hp.ego_fut_ts) == (6, 6)
    # a strict load overwrites every placeholder; the check passes
    state = {k: (torch.rand_like(v) if k in S.placeholder_names() else v.clone()) for k, v in sd.items()}
    model.load_state_dict(state, strict=True)
    rep = S.check_placeholders_overwritten(model, state)
    assert set(rep) == set(S.placeholder_names())
    # a checkpoint whose anchor is NaN (or not loaded) is rejected
    for label, bad in (("nan", {**state, S.ANCHORS["det"][0]: torch.full(S.ANCHOR_STATE_SHAPES["det"], float("nan"))}),
                       ("absent", {k: v for k, v in state.items() if k != S.ANCHORS["map"][0]})):
        m2, _ = build_model(finite_anchors=False)
        m2.load_state_dict(bad, strict=False)
        try:
            S.check_placeholders_overwritten(m2, bad)
            raise AssertionError(f"{label} placeholder accepted")
        except RuntimeError:
            pass
    print(f"  official classes: {len(own)} tensors, names and shapes identical to the real stage-2 index; anchors NaN "
          f"until a strict load overwrites them (NaN / absent rejected); stubbed {imp['stubbed_modules']}")


def test_random_forward_through_adapter():
    model, _ = build_model(1)
    ad = make_adapter("sparsedrive", CACHE)
    ad.model, ad.device = model, "cpu"
    fr = frames(0)
    q = model.net.head.motion_plan_head.instance_queue
    log = {"cached": [], "anchor": []}
    orig_cache, orig_prep = q.cache_planning, q.prepare_planning

    def cache_planning(ego_feature, ego_status):
        log["cached"].append(ego_status.detach().clone())
        return orig_cache(ego_feature, ego_status)

    def prepare_planning(*a, **k):
        f, anchor = orig_prep(*a, **k)
        log["anchor"].append(anchor.detach().clone())
        return f, anchor

    q.cache_planning, q.prepare_planning = cache_planning, prepare_planning
    outs = {}
    GuardedEgo.reads, GuardedSnap.reads = set(), set()
    for name, cmd in (("left", [1, 0, 0, 0]), ("straight", [0, 1, 0, 0]), ("right", [0, 0, 1, 0])):
        log["cached"].clear(), log["anchor"].clear()
        plan, extra, _ = ad.step(fr, guarded({**EGO, "command": [float(x) for x in cmd]}))
        assert plan.trajectory.shape == (1, 6, 3) and torch.isfinite(plan.trajectory).all()
        assert plan.heading_source == "derived_tangent" and plan.dt == 0.5 and extra["temporal"] == "replay"
        outs[name] = plan.trajectory.clone()
        assert extra["vad_command"] == {"left": "Left", "straight": "Straight", "right": "Right"}[name]
        # EGO VELOCITY ANCHOR: frame 0 starts from the learned ego anchor (banks reset), frame k from the model's own
        # plan_status of frame k-1, never from the rover's snapshots (their vel / acc / yaw_rate raise if read)
        assert len(log["anchor"]) == len(log["cached"]) == S.QUEUE
        VY = 9
        base = q.ego_anchor[..., VY]
        assert torch.equal(log["anchor"][0][..., VY], base.expand_as(log["anchor"][0][..., VY]))
        for k_ in range(1, S.QUEUE):
            assert torch.equal(log["anchor"][k_][..., VY], log["cached"][k_ - 1][..., 6]), k_
        assert extra["ego_velocity_estimate"] == round(float(log["cached"][-1][0, 0, 6]), 4)
    assert not torch.allclose(outs["left"], outs["right"]) and not torch.allclose(outs["left"], outs["straight"])
    assert GuardedEgo.reads <= ALLOWED_EGO and GuardedSnap.reads <= ALLOWED_SNAP, (GuardedEgo.reads, GuardedSnap.reads)
    # POISON: garbage target / route / centreline / status in the ego dict, garbage velocity / acceleration / yaw rate in
    # every snapshot; any read of them raises, and the plan is bit-identical
    poisoned = guarded({"command": [0.0, 1.0, 0.0, 0.0], "velocity": [30.0, 5.0], "acceleration": [9.0, -9.0],
                        "target_point": [1e6, -1e6], "route": [[1e6, 1e6]] * 8, "centreline_offset": 1e9,
                        "lateral_error": -1e9, "goal": [9e9, 9e9], "history": [[1e5, 1e5, 3.0]], "lidar": "garbage",
                        "steer": 1.0, "throttle": 1.0, "brake": 1.0,
                        "can_bus_frames": [snap(i, vel=[1e7, -1e7], acc=[1e7, 1e7], yaw_rate=1e7) for i in range(S.QUEUE)]})
    p2, _, _ = ad.step(fr, poisoned)
    assert torch.equal(p2.trajectory, outs["straight"]), "plan changed with a target / centreline / status value"
    assert GuardedEgo.reads <= ALLOWED_EGO and GuardedSnap.reads <= ALLOWED_SNAP
    # the pose history (the rover's own motion) does reach the model through T_global
    moved = guarded({**EGO, "can_bus_frames": [snap(i, pos=[3.0 * i, 0.4 * i * i, 0.0], yaw=0.15 * i) for i in range(S.QUEUE)]})
    p4, _, _ = ad.step(fr, moved)
    assert not torch.allclose(p4.trajectory, outs["straight"])
    p3, _, _ = ad.step(frames(7), guarded(EGO))
    assert not torch.allclose(p3.trajectory, outs["straight"])
    # replay: a repeat of the first call is bit-identical (no state leaks between calls)
    p5, _, _ = ad.step(fr, guarded({**EGO, "command": [1.0, 0.0, 0.0, 0.0]}))
    assert torch.equal(p5.trajectory, outs["left"])
    # what the head reads of the metas
    Spy.reads = set()
    orig = S.metas_for
    S.metas_for = lambda *a, **k: Spy(orig(*a, **k))
    try:
        ad.step(fr, guarded(EGO))
    finally:
        S.metas_for = orig
        q.cache_planning, q.prepare_planning = orig_cache, orig_prep
    assert Spy.reads <= S.META_KEYS and "ego_status" not in Spy.reads, Spy.reads
    print("  random-weight CPU forward through the adapter: finite, 3 commands -> 3 plans, poison (target / route / "
          "centreline / velocity / acceleration / yaw rate) ignored bit-identically, pose history and images change the "
          "plan, repeat call identical; ego anchor velocity = the model's previous plan_status[..., 6]; "
          f"head reads {sorted(Spy.reads)}")


def test_fake_checkpoint_strict_load():
    model, _ = build_model(2)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    own = S.L.shapes_of(model.state_dict())
    S.check_strict(own, S.L.shapes_of(state))
    model.load_state_dict(state, strict=True)
    for label, mutate in (("missing", lambda s: s.pop(S.ANCHORS["motion"][0])),
                          ("unexpected", lambda s: s.update({"head.ego_status_encoder.weight": torch.zeros(2, 2)})),
                          ("wrong shape", lambda s: s.update({S.ANCHORS["plan"][0]: torch.zeros(3, 6, 6, 3)}))):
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
             test_image_command_plan, test_projection_matches_renderer, test_flash_standin_numerics]
    heavy = [test_model_matches_index_and_placeholders, test_random_forward_through_adapter, test_fake_checkpoint_strict_load]
    for t in plain:
        t()
    if have_repo():
        for t in heavy:
            t()
    else:
        print("  (skipped: needs cv2 and cache/SparseDrive + cache/bench2drivezoo-vad: model, forward and load checks)")
    print("test_sparsedrive OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
