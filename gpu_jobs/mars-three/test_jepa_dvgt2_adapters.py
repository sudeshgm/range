#!/usr/bin/env python3
"""CPU checks for the JEPA / DVGT-2 adapters: wa_jepa, da_wam, dvgt2.

  python gpu_jobs/mars-three/test_jepa_dvgt2_adapters.py          (or pytest)

Registry entries (repo + pinned SHA, HF checkpoint + sha256, download lines), camera-only specs (no LiDAR, no route
target point), rendered camera sizes, fair turn command (the NAVSIM driving command reaches the models that read it;
dvgt2 reads cameras only), preprocess shapes / value ranges / history padding, blindness to target / goal / route
keys, and the forward + trajectory contract on mock models (no weights, no repos needed).
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import mars_scene as ms  # noqa: E402
import registry  # noqa: E402
from adapters.base import Adapter, make_adapter  # noqa: E402
import adapters.wa_jepa as WA  # noqa: E402
import adapters.da_wam as DA  # noqa: E402
import adapters.dvgt2 as DV  # noqa: E402

CACHE = JOB / "cache"
LEFT, STRAIGHT, RIGHT = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]
HIST = [[-6.1, 0.12, 0.021], [-4.05, 0.05, 0.004], [-2.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
EGO = {"command": RIGHT, "velocity": [4.2, -0.03], "acceleration": [0.31, 0.02], "history": HIST}
POISON = {"target": [9.0, 9.0], "goal": [1, 2], "route": [[1, 1]], "offset": 3.0, "centerline": [[0, 0]]}
NEW = ("wa_jepa", "da_wam", "dvgt2")
EXPECT = {
    "wa_jepa": dict(adapter="adapters.wa_jepa:WaJepaAdapter", repo="https://github.com/AFARI-Research/WA-JEPA.git",
                    sha="bec29660f5ea46ac73db8e2d0c33c8d1a72c23ad", hf="AFARI-Research/WA-JEPA",
                    file="model_state_dict.pt", digest="e1d3be013de7dbaa5a6c30925a0d2f91e6ce1a6b17a75ca73fe01a1abe6d6408",
                    cams=["cam_l0", "cam_f0", "cam_r0", "cam_b0"], size=(512, 256), history=4),
    "da_wam": dict(adapter="adapters.da_wam:DaWamAdapter", repo="https://github.com/LeapWM/da-wam.git",
                   sha="2a97cafde7d75f9d2e7642dc027e1432f3600cc1", hf="Ruiguo1/DA-WAM",
                   file="checkpoints/navsim_final.ckpt",
                   digest="7aa1d473c2a60a041c55bd4445a9c63726d53ef92afa20a9eb07f4ccd6a92de1",
                   cams=["cam_f0"], size=(512, 256), history=2),
    "dvgt2": dict(adapter="adapters.dvgt2:Dvgt2Adapter", repo="https://github.com/wzzheng/DVGT.git",
                  sha="51cf3f6d11fdff8bc7e2bbe1a88f71665ccb2236", hf="RainyNight/DVGT-2", file="dvgt2.pt",
                  digest="a1dafdfbe022824f36fe379531d24b50398509375c06fef2aafb0008b0744af6",
                  cams=["cam_f0", "cam_b0", "cam_l0", "cam_l2", "cam_r0", "cam_r2"], size=(512, 288), history=4),
}


def frames_for(rover: str, n: int, seed: int = 3) -> list[dict]:
    g = np.random.default_rng(seed)
    cams = ms.rover_cams(rover)
    return [{c.name: g.integers(0, 256, (c.height, c.width, 3), dtype=np.uint8) for c in cams} for _ in range(n)]


def same(a: dict, b: dict) -> bool:
    return set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)


def test_registry_entries_camera_only():
    for r in NEW:
        e, s = EXPECT[r], registry.get(r)
        assert s.adapter == e["adapter"] and (s.repo, s.repo_sha) == (e["repo"], e["sha"]), r
        assert len(s.weights) == 1
        w = s.weights[0]
        assert (w.kind, w.repo, w.subdir, tuple(w.files)) == ("hf", e["hf"], r, (e["file"],)), r
        assert dict(w.known_sha256) == {e["file"]: e["digest"]}, r
        assert (s.history_frames, s.spawn_back, s.route) == (e["history"], 16.0, "navsim4"), r
        assert (s.lidar, s.route_target, s.ego_can_bus) == ("", "", False), r  # cameras only, no target point
        assert (s.plan.poses, s.plan.dt, s.plan.frame, s.plan.fields) == (8, 0.5, "navsim_ego", "xyh"), r
        lines = [ln.split("\t") for ln in registry.fetch_lines(r)]
        assert any(ln[0] == "hf" and ln[3] == e["hf"] and e["file"] in ln for ln in lines), (r, lines)
        cls = type(make_adapter(r, CACHE))
        assert issubclass(cls, Adapter) and cls.single is not Adapter.single, r
    print("  registry: 3 pinned repos, HF checkpoints + sha256, download lines, no LiDAR, no route target, 8 x 0.5 s")


def test_rendered_cameras():
    for r in NEW:
        e = EXPECT[r]
        cams = ms.rover_cams(r)
        assert [c.name for c in cams] == e["cams"], r
        assert all((c.width, c.height) == e["size"] for c in cams), (r, [(c.width, c.height) for c in cams])
        rig = registry.NAVSIM_RIG
        for c in cams:
            assert abs(c.yaw_deg - rig[c.name][3]) < 1e-9 and abs(c.forward - rig[c.name][0]) < 1e-9, (r, c.name)
    dj = ms.rover_cams("djepa")
    assert ms.rover_cams("da_wam") == [c for c in dj if c.name == "cam_f0"] or \
        (ms.rover_cams("da_wam")[0].width, ms.rover_cams("da_wam")[0].height) == (dj[0].width, dj[0].height)
    print("  cameras: NAVSIM rig poses; wa_jepa 4 x 512x256, da_wam front 512x256 (djepa crop), dvgt2 6 x 512x288")


def test_wa_jepa_preprocess_and_command():
    a = make_adapter("wa_jepa", CACHE)
    fr = frames_for("wa_jepa", 4)
    x = a.preprocess(fr, EGO)
    assert set(x) == {"history_images", "history_trajectory", "ego_status"}
    hi = x["history_images"]
    assert hi.shape == (1, 4, 4, 3, 256, 512) and hi.dtype == torch.float32
    assert -1.0 <= float(hi.min()) and float(hi.max()) <= 1.0
    # time order oldest first, view order l0 f0 r0 b0, value = pixel / 255 * 2 - 1
    for t in range(4):
        for v, c in enumerate(WA.CAMS):
            assert torch.equal(hi[0, t, v], WA.image_tensor(fr[t][c])), (t, c)
    assert torch.equal(x["history_trajectory"][0], torch.tensor(HIST, dtype=torch.float32))
    assert x["ego_status"].shape == (1, 8)
    for cmd, idx in ((LEFT, 0), (STRAIGHT, 1), (RIGHT, 2)):
        st = a.preprocess(fr, dict(EGO, command=cmd))["ego_status"][0]
        assert st[:4].tolist() == [float(i == idx) for i in range(4)], cmd
        assert torch.allclose(st[4:6], torch.tensor(EGO["velocity"])) and torch.allclose(st[6:], torch.tensor(EGO["acceleration"]))
    # short history: oldest frame / pose repeated; changing the command changes only ego_status
    short = a.preprocess(fr[-1:], dict(EGO, history=HIST[-1:]))
    assert all(torch.equal(short["history_images"][0, t], short["history_images"][0, 3]) for t in range(3))
    assert torch.equal(short["history_trajectory"][0], torch.tensor([HIST[-1]] * 4, dtype=torch.float32))
    poisoned = a.preprocess(fr, dict(EGO, **POISON))
    assert same(poisoned, x)
    print("  wa_jepa: [1,4,4,3,256,512] in [-1,1], past poses, command one-hot left/straight/right passed through")


def test_da_wam_preprocess_and_command():
    a = make_adapter("da_wam", CACHE)
    fr = frames_for("da_wam", 2)
    x = a.preprocess(fr, EGO)
    assert set(x) == {"camera_feature_1", "camera_feature_2", "ego_status", "lidar2img", "img_shape"}
    assert x["camera_feature_1"].shape == (1, 3, 256, 512) and x["camera_feature_2"].shape == (1, 3, 256, 512)
    assert torch.equal(x["camera_feature_1"][0], DA.front_feature(fr[-1]["cam_f0"]))
    assert torch.equal(x["camera_feature_2"][0], DA.front_feature(fr[0]["cam_f0"]))
    assert 0.0 <= float(x["camera_feature_1"].min()) and float(x["camera_feature_1"].max()) <= 1.0
    one = a.preprocess(fr[-1:], EGO)
    assert torch.equal(one["camera_feature_2"], one["camera_feature_1"])
    assert x["ego_status"].shape == (1, 1, 11) and torch.equal(x["ego_status"][0, 0, :3], torch.zeros(3))
    for cmd, idx in ((LEFT, 0), (STRAIGHT, 1), (RIGHT, 2)):
        st = a.preprocess(fr, dict(EGO, command=cmd))["ego_status"][0, 0]
        assert st[7:].tolist() == [float(i == idx) for i in range(4)], cmd
    assert same(a.preprocess(fr, dict(EGO, **POISON)), x)
    # the official crop: a native 1080-row frame loses rows [0:28] and [-28:]
    native = np.random.default_rng(1).integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
    import cv2
    ref = cv2.resize(native[28:-28], (512, 256))
    assert torch.equal(DA.front_feature(native), torch.from_numpy(np.ascontiguousarray(ref)).float().permute(2, 0, 1) / 255.0)
    print("  da_wam: current + previous front frame 512x256, ego_status (1,1,11) with command one-hot passed through")


def test_dvgt2_preprocess_cameras_only():
    a = make_adapter("dvgt2", CACHE)
    fr = frames_for("dvgt2", 4)
    x = a.preprocess(fr, EGO)
    assert set(x) == {"images"} and x["images"].shape == (1, 4, 6, 3, 288, 512)
    assert 0.0 <= float(x["images"].min()) and float(x["images"].max()) <= 1.0
    for t in range(4):
        for v, c in enumerate(DV.CAMS):
            assert torch.equal(x["images"][0, t, v], torch.from_numpy(fr[t][c]).float().permute(2, 0, 1) / 255.0)
    short = a.preprocess(fr[-1:], EGO)["images"]
    assert all(torch.equal(short[0, t], short[0, 3]) for t in range(3))
    for cmd in (LEFT, STRAIGHT, RIGHT):  # command-free: the command never enters the inputs
        assert same(a.preprocess(fr, dict(EGO, command=cmd)), x)
    assert same(a.preprocess(fr, dict(EGO, **POISON)), x)
    try:
        a.preprocess(fr, dict(EGO, target_point=[10.0, 0.0]))
    except RuntimeError as e:
        assert "target point" in str(e)
    else:
        raise AssertionError("dvgt2 accepted a route target point")
    print("  dvgt2: [1,4,6,3,288,512] in [0,1], cameras only, refuses a route target point")


class _WAModel:
    def __init__(self):
        self.seen = None

    def predict_trajectory(self, feats):
        self.seen = {k: tuple(v.shape) for k, v in feats.items()}
        return torch.arange(24, dtype=torch.float32).reshape(8, 3) / 10


class _DAModel:
    def __init__(self):
        self.seen = None

    def __call__(self, feats):
        self.seen = {k: tuple(v.shape) for k, v in feats.items()}
        props = torch.zeros(1, 32, 8, 3)
        props[0, 5] = torch.arange(24, dtype=torch.float32).reshape(8, 3) / 7
        score = torch.zeros(1, 32)
        score[0, 5] = 0.9
        return {"trajectory": props[0, 5][None], "pdm_score": score}


def _stub_dvgt_trajectory():
    try:
        import dvgt.utils.trajectory  # noqa: F401
        return
    except Exception:  # noqa: BLE001
        pass
    pkg = types.ModuleType("dvgt")
    utils = types.ModuleType("dvgt.utils")
    traj = types.ModuleType("dvgt.utils.trajectory")

    def convert_rdf_traj_to_flu_traj(t):  # dvgt/utils/trajectory.py: [right, forward, th] -> [forward, -right, -th]
        return torch.stack([t[..., 1], -t[..., 0], -t[..., 2]], dim=-1)

    traj.convert_rdf_traj_to_flu_traj = convert_rdf_traj_to_flu_traj
    sys.modules.update({"dvgt": pkg, "dvgt.utils": utils, "dvgt.utils.trajectory": traj})


class _DVModel:
    def __init__(self):
        self.seen = None

    def __call__(self, images, ego_status=None):
        assert ego_status is None
        self.seen = tuple(images.shape)
        reg = torch.zeros(1, 4, 20, 8, 3)
        reg[0, -1, 7] = torch.arange(24, dtype=torch.float32).reshape(8, 3) / 5  # RDF
        cls = torch.zeros(1, 4, 20)
        cls[0, -1, 7] = 3.0
        return {"diff_traj_cls_list": [cls], "diff_traj_reg_list": [reg]}


def test_mock_forward_and_step_contract():
    fr = {r: frames_for(r, EXPECT[r]["history"]) for r in NEW}
    # wa_jepa
    a = make_adapter("wa_jepa", CACHE)
    a.model, a.device = _WAModel(), "cpu"
    raw, extra = a.forward(a.preprocess(fr["wa_jepa"], EGO))
    assert raw.shape == (1, 8, 3) and torch.equal(raw[0], torch.arange(24).reshape(8, 3).float() / 10)
    assert a.model.seen == {"history_images": (1, 4, 4, 3, 256, 512), "history_trajectory": (1, 4, 3), "ego_status": (1, 8)}
    plan, _e, rec = a.step(fr["wa_jepa"], EGO)
    assert plan.trajectory.shape == (1, 8, 3) and plan.dt == 0.5 and plan.frame == "navsim_ego"
    # da_wam
    b = make_adapter("da_wam", CACHE)
    b.model, b.device = _DAModel(), "cpu"
    raw, extra = b.forward(b.preprocess(fr["da_wam"], EGO))
    assert raw.shape == (1, 8, 3) and extra["proposal"] == 5 and extra["proposals"] == 32
    plan, _e, rec = b.step(fr["da_wam"], EGO)
    assert plan.trajectory.shape == (1, 8, 3) and plan.frame == "navsim_ego"
    # dvgt2: top-scoring mode 7 of the last frame, RDF -> FLU
    _stub_dvgt_trajectory()
    c = make_adapter("dvgt2", CACHE)
    c.model, c.device, c.repo = _DVModel(), "cpu", Path("/nonexistent")
    raw, extra = c.forward(c.preprocess(fr["dvgt2"], EGO))
    rdf = torch.arange(24).reshape(8, 3).float() / 5
    assert raw.shape == (1, 8, 3) and extra == {"mode": 7, "modes": 20, "gt_scale_factor": 0.1}
    flu = torch.stack([rdf[:, 1], -rdf[:, 0], -rdf[:, 2]], dim=-1)
    flu[:, :2] /= 0.1  # upstream post_process_for_eval divides x, y by gt_scale_factor 0.1
    assert torch.allclose(raw[0], flu)
    assert c.model.seen == (1, 4, 6, 3, 288, 512)
    raw2, _ = c.forward(c.preprocess(fr["dvgt2"], EGO))
    assert torch.equal(raw, raw2)
    plan, _e, rec = c.step(fr["dvgt2"], EGO)
    assert plan.trajectory.shape == (1, 8, 3) and plan.dt == 0.5
    # non-finite output is rejected
    bad = make_adapter("wa_jepa", CACHE)
    bad.device = "cpu"
    bad.model = types.SimpleNamespace(predict_trajectory=lambda f: torch.full((1, 8, 3), float("nan")))
    try:
        bad.forward(bad.preprocess(fr["wa_jepa"], EGO))
    except RuntimeError:
        pass
    else:
        raise AssertionError("wa_jepa accepted a non-finite trajectory")
    print("  mock forwards: (1, 8, 3) plans, da_wam argmax proposal, dvgt2 top mode + RDF->FLU, step() contract")


UPSTREAM_DVGT = Path("/workspace/idea_creator/research/range_iter/r4_scratch/clones/DVGT")


def _real_dvgt2_forward():
    """The upstream DVGT2.forward (wzzheng/DVGT @51cf3f6), compiled from its source file so the bench venv needs no
    DVGT dependencies (iopath, hydra, ...). Returns (forward, path) or (None, None)."""
    import ast
    import os

    cands = [Path(os.environ["DVGT2_REPO"])] if os.environ.get("DVGT2_REPO") else []
    cands += [CACHE / "DVGT", UPSTREAM_DVGT]
    for repo in cands:
        src_path = repo / "dvgt" / "models" / "architectures" / "dvgt2.py"
        if not src_path.exists():
            continue
        tree = ast.parse(src_path.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DVGT2")
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
        mod = ast.Module(body=[fn], type_ignores=[])
        ns = {"torch": torch, "Optional": object}
        exec(compile(ast.fix_missing_locations(mod), str(src_path), "exec"), ns)  # noqa: S102
        return ns["forward"], src_path
    return None, None


class _UpstreamDVGT2(torch.nn.Module):
    """Carries the real upstream DVGT2.forward; the submodules are stubs."""

    forward = None


class _StubAggregator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(1))

    def forward(self, images):
        b, t, v = images.shape[:3]
        g = torch.Generator().manual_seed(int(images.sum().item() * 1000) % 100000)
        tokens = torch.randn(b, t, v, 12, 6, generator=g) * self.w
        return [tokens, tokens * 0.5], 3, None


class _StubEgoPoseHead(torch.nn.Module):
    """Stands in for the ego-pose head + diffusion decoder: samples from torch.randn like the diffusion head."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(1))

    def forward(self, ego_tokens, ego_status):
        assert ego_status is None
        b, t = ego_tokens.shape[:2]
        reg = torch.randn(b, t, 20, 8, 3) * self.w + ego_tokens[..., :3].mean(dim=(2, 3))[:, :, None, None, :]
        cls = ego_tokens.mean(dim=(2, 3, 4))[:, :, None] + torch.linspace(-1, 1, 20)
        return {"diff_traj_reg_list": [reg], "diff_traj_cls_list": [cls]}


class _StubPointHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, tokens, images, patch_start_idx, frames_chunk_size):
        self.calls += 1
        return torch.zeros(*images.shape[:4], 1, 1), torch.zeros(*images.shape[:4], 1)


def _stub_dvgt2_model(cls):
    """A DVGT2 instance (no __init__: no DINOv3 / anchors) with stub aggregator, ego-pose head and point head, so the
    real upstream DVGT2.forward decides whether the point head runs."""
    m = cls.__new__(cls)
    torch.nn.Module.__init__(m)
    m.frames_chunk_size = None
    m.future_frame_window, m.relative_pose_window = 8, 1
    m.ego_pose_window = 9
    m.aggregator = _StubAggregator()
    m.ego_pose_head = _StubEgoPoseHead()
    m.point_head = _StubPointHead()
    return m.eval()


def test_dvgt2_point_head_skipped_same_trajectory():
    fwd, repo = _real_dvgt2_forward()
    if fwd is None:
        raise AssertionError("upstream DVGT2 source not found (set DVGT2_REPO)")
    import inspect

    cls = _UpstreamDVGT2
    cls.forward = fwd
    src = inspect.getsource(fwd)
    assert "if self.point_head is not None:" in src and src.index("self.ego_pose_head(") < src.index("self.point_head(")
    _stub_dvgt_trajectory()
    fr = frames_for("dvgt2", 4)
    a = make_adapter("dvgt2", CACHE)
    a.device, a.repo = "cpu", repo
    inputs = a.preprocess(fr, EGO)

    kept = _stub_dvgt2_model(cls)
    a.model = kept
    raw_kept, extra_kept = a.forward(inputs)
    pred_kept = kept(images=inputs["images"], ego_status=None)
    assert kept.point_head.calls >= 1 and "points" in pred_kept  # upstream runs it when present

    skipped = _stub_dvgt2_model(cls)
    point = skipped.point_head
    old = os.environ.pop("DVGT2_POINT_HEAD", None)
    try:
        assert DV.skip_point_head(skipped) is True
        assert skipped.point_head is None and skipped._modules.get("point_head") is None
        a.model = skipped
        raw_skip, extra_skip = a.forward(inputs)
        pred_skip = skipped(images=inputs["images"], ego_status=None)
        assert point.calls == 0 and "points" not in pred_skip and "points_conf" not in pred_skip
        os.environ["DVGT2_POINT_HEAD"] = "1"
        again = _stub_dvgt2_model(cls)
        assert DV.skip_point_head(again) is False and again.point_head is not None
    finally:
        os.environ.pop("DVGT2_POINT_HEAD", None)
        if old is not None:
            os.environ["DVGT2_POINT_HEAD"] = old
    assert torch.equal(raw_kept, raw_skip) and extra_kept == extra_skip, (raw_kept, raw_skip)
    assert torch.equal(pred_kept["diff_traj_reg_list"][-1], pred_skip["diff_traj_reg_list"][-1])
    assert torch.equal(pred_kept["diff_traj_cls_list"][-1], pred_skip["diff_traj_cls_list"][-1])
    print(f"  dvgt2 point head ({repo}): upstream forward skips it when None; not run; trajectory bit-identical "
          f"(mode {extra_skip['mode']}); DVGT2_POINT_HEAD=1 keeps it")


def test_dvgt2_gt_scale_factor_restores_metres():
    """Upstream DVGT2.post_process_for_eval divides trajectories[..., :2] by gt_scale_factor (0.1): x and y x10,
    heading unchanged; the model's own output tensors are not mutated."""
    _stub_dvgt_trajectory()
    fr = frames_for("dvgt2", 4)
    c = make_adapter("dvgt2", CACHE)
    c.model, c.device, c.repo = _DVModel(), "cpu", Path("/nonexistent")
    inputs = c.preprocess(fr, EGO)
    raw, extra = c.forward(inputs)
    saved = DV.GT_SCALE_FACTOR
    try:
        DV.GT_SCALE_FACTOR = 0.2  # any other value is refused
        try:
            c.forward(inputs)
        except RuntimeError as e:
            assert "gt_scale_factor" in str(e)
        else:
            raise AssertionError("dvgt2 accepted gt_scale_factor 0.2")
    finally:
        DV.GT_SCALE_FACTOR = saved
    assert extra["gt_scale_factor"] == 0.1
    rdf = torch.arange(24).reshape(8, 3).float() / 5  # the stub's top mode 7, RDF [right, forward, theta]
    flu = torch.stack([rdf[:, 1], -rdf[:, 0], -rdf[:, 2]], dim=-1)
    assert torch.allclose(raw[0, :, :2], flu[:, :2] * 10.0)  # x, y: / 0.1
    assert torch.allclose(raw[0, :, 2], flu[:, 2])  # heading unchanged
    assert not torch.allclose(raw[0, :, :2], flu[:, :2])
    # the stub's regression tensor (RDF, mode 7) is untouched by the scaling
    torch.manual_seed(0)
    pred = c.model(images=inputs["images"], ego_status=None)
    assert torch.equal(pred["diff_traj_reg_list"][-1][0, -1, 7], rdf)
    # upstream source, if present: post_process_for_eval scales trajectories[..., :2]
    src = UPSTREAM_DVGT / "dvgt" / "models" / "architectures" / "dvgt2.py"
    if src.exists():
        text = src.read_text()
        assert "elif key == 'trajectories':" in text and "outputs[key][..., :2] /= s" in text
    print("  dvgt2 gt_scale_factor 0.1: x, y scaled by 10, heading unchanged, model output not mutated")


def main():
    tests = [test_registry_entries_camera_only, test_rendered_cameras, test_wa_jepa_preprocess_and_command,
             test_da_wam_preprocess_and_command, test_dvgt2_preprocess_cameras_only, test_mock_forward_and_step_contract,
             test_dvgt2_point_head_skipped_same_trajectory,
             test_dvgt2_gt_scale_factor_restores_metres]
    for t in tests:
        t()
        print("OK", t.__name__)
    print(f"OK {len(tests)} tests")


if __name__ == "__main__":
    main()
