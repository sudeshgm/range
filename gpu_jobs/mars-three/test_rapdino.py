#!/usr/bin/env python3
"""CPU checks for the RAP-DINO adapter (adapters/rapdino.py), ROVER=rapdino and ROVER=rapdino_waymo.

  PYTHONPATH=<mmengine mmcv-lite 2.1 mmdet 3.3 transformers 4.x shapely scipy matplotlib timm> python gpu_jobs/mars-three/test_rapdino.py
  RAPDINO_CPU_FORWARD=1 ...   # + one forward of the real architecture with random weights on CPU (3.8 GB RAM, ~2 min)

Always: registry entries (rig, 10 x 0.5 s plan, Apache-2.0 ungated checkpoints with sha256), the NAVSIM rig equals iPad's
rig matrices, projection geometry of both rigs, camera_feature == iPad's with RGB order (no flip), the Waymo rear
camera padding, the model sees cameras and ego status only. With cache/RAP and the pip packages: the official RAPModel
(DINOv3 backbone built from DINO_CONFIG, nothing downloaded) has exactly the 926 checkpoint tensors (fingerprint of
the real checkpoints' headers, read with HTTP range requests, 270 KB each) and a plan that is blind to extra keys.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import registry  # noqa: E402
import adapters.rapdino as R  # noqa: E402
from adapters.base import make_adapter  # noqa: E402

CACHE = JOB / "cache"
# sha256 of sorted "key (shape)" lines of the 926 model tensors in RAP_DINO_navsimv1.ckpt and RAP_DINO_waymo_seed1.ckpt
# (identical in both; names without the "agent._rap_model." prefix; read from the checkpoint headers 2026-12-16)
FINGERPRINT = "14418330815fcb6137d83c7963481b1df61f524565ca1f40f07ee7bb7bc5f8b0"


def test_registry_entries():
    for name, file, sha in (("rapdino", "RAP_DINO_navsimv1.ckpt", "4823cc6c1dcb7801138eef2dd835287380817741d88d0c9e02b2b93cc4baf4da"),
                            ("rapdino_waymo", "RAP_DINO_waymo_seed1.ckpt", "3e8a884eed17353cf06ee466e33aba87c5c38b14d7c11ddfb1b2c242086a796f")):
        s = registry.get(name)
        assert s.adapter == "adapters.rapdino:RapdinoAdapter"
        assert (s.repo, s.repo_sha) == (R.REPO, R.REPO_SHA) == ("https://github.com/vita-epfl/RAP.git", "5fd8630ae54442dd41827de4a9afe1690e3f02bb")
        assert (s.history_frames, s.spawn_back, s.route, s.lidar, s.route_target, s.ego_can_bus, s.sub_hz) == (1, 16.0, "navsim4", "", "", False, 0)
        assert (s.plan.poses, s.plan.dt, s.plan.fields, s.plan.frame) == (10, 0.5, "xyh", "navsim_ego")
        w = s.weights[0]
        files = (file,) if name == "rapdino" else (file, "RAP_DINO_waymo_seed2.ckpt")
        shas = {file: sha} if name == "rapdino" else {file: sha, "RAP_DINO_waymo_seed2.ckpt":
                                                    "b5e7ea0a5332ea039237c13f5e93fbd2a92d2d6a71a01b6f802d93491ea0f28e"}
        assert (w.kind, w.repo, w.files) == ("hf", "Lanl11/RAP_ckpts", files) and dict(w.known_sha256) == shas
        assert [c.name for c in s.cams] == list(R.CAMS)
    n = registry.get("rapdino")
    assert [(c.width, c.height) for c in n.cams] == [(768, 432)] * 4
    assert n.cams == tuple(registry.get("ipad").cams)  # iPad's rig exactly
    w = registry.get("rapdino_waymo")
    assert [(c.width, c.height) for c in w.cams] == [(768, 354), (768, 512), (768, 512), (768, 512)]
    print("  registry: both entries, 10 x 0.5 s plan, ungated HF checkpoints + sha256, NAVSIM rig == iPad's")


def project(l2i, point):
    p = l2i @ torch.tensor([*point, 1.0], dtype=torch.float32)
    return float(p[0] / p[2]), float(p[1] / p[2]), float(p[2])


def test_rigs():
    import adapters.ipad as I

    a = make_adapter("rapdino", CACHE)
    a.prepare_preprocess()
    ref = I.ipad_rig(768, 432, shape=(448, 768))
    assert torch.allclose(a.rig[0], ref[0], rtol=1e-5, atol=1e-3) and torch.equal(a.rig[1], ref[1])
    # the front camera sees a point 20 m ahead near the image centre; the side cameras see a point at their yaw
    h0 = registry.NAVSIM_EGO_ORIGIN_HEIGHT
    u, v, z = project(a.rig[0][0, 1], (20.0, 0.0, 1.5 - 0.0))
    assert z > 0 and abs(u - 384) < 40 and 150 < v < 280, (u, v)
    for idx, yaw in ((2, 54.9), (3, -55.46)):
        y = np.radians(yaw)
        u, v, z = project(a.rig[0][0, idx], (20 * np.cos(y), 20 * np.sin(y), 1.5))
        assert z > 0 and abs(u - 384) < 60, (idx, u)
    # Waymo rig: cameras at +-45 deg, rear at 180
    wa = make_adapter("rapdino_waymo", CACHE)
    wa.prepare_preprocess()
    assert wa.rig[0].shape == (1, 4, 4, 4) and tuple(wa.rig[1][0, 0].tolist()) == (512.0, 768.0, 3.0)
    for idx, yaw in ((1, 0.0), (2, 45.0), (3, -45.0), (0, 180.0)):
        y = np.radians(yaw)
        u, v, z = project(wa.rig[0][0, idx], (30 * np.cos(y), 30 * np.sin(y), 2.0))
        cy = 177.0 if idx == 0 else 256.0  # rear: cy not shifted by the 79-row pad (upstream return_cameras leaves K[1, 2])
        assert z > 0 and abs(u - 384) < 45 and abs(v - cy) < 40, (idx, u, v)  # camera offsets from the origin shift the bearing by a few degrees
    print("  rigs: NAVSIM lidar2img == iPad's; centre-ray checks for NAVSIM (f0 l0 r0) and Waymo (f0 l0 r0 rear)")


def test_camera_feature():
    import adapters.ipad as I

    g = np.random.default_rng(3)
    imgs = [g.integers(0, 256, (432, 768, 3), dtype=np.uint8) for _ in range(4)]
    mine = R.camera_feature(imgs)
    theirs = I.ipad_camera_feature([np.ascontiguousarray(i[:, :, ::-1]) for i in imgs])  # iPad flips RGB -> BGR first; RAP does not
    assert mine.shape == theirs.shape == (1, 4, 3, 448, 768)
    assert torch.allclose(mine, theirs, atol=1e-5)
    assert (mine[:, :, :, 432:] == 0).all()
    # Waymo: the rear image (354 rows) is centred in 512 rows of zeros
    wimgs = [g.integers(1, 256, (354, 768, 3), dtype=np.uint8)] + [g.integers(1, 256, (512, 768, 3), dtype=np.uint8) for _ in range(3)]
    wa = make_adapter("rapdino_waymo", CACHE)
    wa.prepare_preprocess()
    f = R.camera_feature(wimgs, wa.pad_top, R.WAYMO_H, pad_before_norm=True)  # as rapdino_waymo preprocess
    assert f.shape == (1, 4, 3, 512, 768) and wa.pad_top == [79, 0, 0, 0]
    black = ((0.0 - torch.tensor(R.MEAN)) / torch.tensor(R.STD)).view(3, 1, 1)
    for strip in (f[0, 0, :, :79], f[0, 0, :, 433:]):
        assert torch.allclose(strip, black.expand_as(strip), atol=1e-6)  # black pixels, normalized: (0 - mean) / std
    assert (f[0, 0, :, 79:433] != 0).any()
    # the other three Waymo cameras are not padded vertically
    assert not torch.allclose(f[0, 1, :, :79], black.expand_as(f[0, 1, :, :79]), atol=1e-6)
    print("  camera_feature: iPad's with RGB order, bottom pad to 32; Waymo rear padded 79 rows top and bottom with black")


def test_preprocess_cameras_and_status_only():
    for rover in ("rapdino", "rapdino_waymo"):
        a = make_adapter(rover, CACHE)
        a.prepare_preprocess()
        g = np.random.default_rng(5)
        fr = [{c.name: g.integers(1, 256, (c.height, c.width, 3), dtype=np.uint8) for c in a.spec.cams}]
        ego = {"command": [1.0, 0.0, 0.0, 0.0], "velocity": [3.0, 0.1], "acceleration": [0.2, -0.1], "target_point": [99.0, 9.0],
               "centreline_offset": 7.0}
        inp = a.preprocess(fr, ego)
        assert set(inp) == {"camera_feature", "ego_status", "lidar2img", "img_shape"}
        assert inp["ego_status"].shape == (1, 1, 11)
        assert inp["ego_status"][0, 0].tolist() == [0, 0, 0, 3.0, np.float32(0.1), np.float32(0.2), np.float32(-0.1), 1, 0, 0, 0]
        ego2 = dict(ego, target_point=[-5.0, 1.0], centreline_offset=-3.0)
        inp2 = a.preprocess(fr, ego2)
        assert all(torch.equal(inp[k], inp2[k]) for k in inp)  # no target / goal / offset reaches the model
    print("  preprocess: cameras + pose 0 + velocity + acceleration + command only; extra ego keys change nothing")


def build_meta():
    repo = CACHE / "RAP"
    if not (repo / "navsim" / "agents" / "rap_dino" / "rap_model.py").exists():
        print("  SKIP model checks: no cache/RAP")
        return None
    try:
        import mmdet  # noqa: F401
        import transformers  # noqa: F401
    except Exception as e:  # noqa: BLE001
        print(f"  SKIP model checks: {e}")
        return None
    with torch.device("meta"):
        model, config = R.build_model(repo)
    return model, config


def test_architecture_matches_checkpoint_headers():
    built = build_meta()
    if built is None:
        return
    model, config = built
    shapes = {k: tuple(v.shape) for k, v in model.state_dict().items() if not k.startswith("domain_classifier.")}
    assert len(shapes) == R.TENSORS == 926
    assert R.tensor_fingerprint(shapes) == FINGERPRINT
    assert sum(1 for k in model.state_dict() if k.startswith("domain_classifier.")) == 6
    assert (config.trajectory_sampling.num_poses, config.proposal_num, config.tf_d_model) == (10, 64, 1280)
    n = sum(int(np.prod(s)) for s in shapes.values())
    assert n == 956_812_780, n
    print(f"  RAPModel at the pinned sha: 926 tensors, {n / 1e6:.1f} M params, fingerprint == both checkpoint headers")


def test_forward_random_weights():
    if os.environ.get("RAPDINO_CPU_FORWARD") != "1":
        print("  SKIP forward (RAPDINO_CPU_FORWARD=1 runs the real architecture with random weights)")
        return
    repo = CACHE / "RAP"
    torch.manual_seed(0)
    model, _ = R.build_model(repo)
    model.eval()
    a = make_adapter("rapdino", CACHE)
    a.prepare_preprocess()
    a.model, a.device = model, "cpu"
    g = np.random.default_rng(1)
    fr = [{c.name: g.integers(0, 256, (c.height, c.width, 3), dtype=np.uint8) for c in a.spec.cams}]
    ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [2.0, 0.0], "acceleration": [0.0, 0.0]}
    plan, extra, rec = a.step(fr, ego)
    t = plan.trajectory
    assert t.shape == (1, 10, 3) and torch.isfinite(t).all() and plan.dt == 0.5 and extra["proposals"] == 64
    print(f"  forward (random weights, CPU fp32): plan {tuple(t.shape)}, best proposal {extra['proposal']} of 64, "
          f"first pose {[round(x, 3) for x in t[0, 0].tolist()]}")


def test_waymo_rear_matches_upstream_padding_and_cy():
    """rapdino_waymo: black pad before normalization and unshifted cy, as vita-epfl/RAP dataset.return_cameras +
    bev_feature_build (normalize, scale 0.4, pad to 32). rapdino (NAVSIM) keeps its old camera_feature exactly."""
    g = np.random.default_rng(7)
    wimgs = [g.integers(0, 256, (354, 768, 3), dtype=np.uint8)] + [g.integers(0, 256, (512, 768, 3), dtype=np.uint8) for _ in range(3)]
    wa = make_adapter("rapdino_waymo", CACHE)
    wa.prepare_preprocess()
    inp = wa.preprocess([{n: im for n, im in zip(R.CAMS, wimgs)}],
                        {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [1.0, 0.0], "acceleration": [0.0, 0.0]})
    f = inp["camera_feature"]
    # upstream order: pad the rear image with 0 at the rendered size, then (x - mean) / std
    mean = np.array(R.MEAN, np.float32)
    std = np.array(R.STD, np.float32)
    rear = np.zeros((512, 768, 3), np.float32)
    rear[79:433] = wimgs[0].astype(np.float32)
    ref = [(im.astype(np.float32) - mean) / std for im in [rear] + wimgs[1:]]
    for i in range(4):
        assert np.allclose(f[0, i].permute(1, 2, 0).numpy(), ref[i], atol=1e-5), i
    # cy: the rear camera's principal point stays at the rendered cy (177), not 177 + 79
    l2i = inp["lidar2img"][0]
    u, v, z = project(l2i[0], (-0.9 - 30.0, 0.0, 2.1))  # 30 m behind the rear camera, on its optical axis height
    assert z > 0 and abs(v - 177.0) < 1.0, (u, v, z)
    unpadded = R.rig_matrices(wa.spec.cams, 0.0, (R.WAYMO_H, R.WAYMO_W))
    assert torch.equal(inp["lidar2img"], unpadded[0])
    shifted = R.rig_matrices(wa.spec.cams, 0.0, (R.WAYMO_H, R.WAYMO_W), dict(zip(R.CAMS, wa.pad_top)))
    assert not torch.equal(inp["lidar2img"], shifted[0])
    # NAVSIM rapdino: unchanged, bottom pad to 448 with 0 after normalization
    na = make_adapter("rapdino", CACHE)
    na.prepare_preprocess()
    nimgs = [g.integers(0, 256, (432, 768, 3), dtype=np.uint8) for _ in range(4)]
    nf = na.preprocess([{n: im for n, im in zip(R.CAMS, nimgs)}],
                       {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [1.0, 0.0], "acceleration": [0.0, 0.0]})["camera_feature"]
    assert torch.equal(nf, R.camera_feature(nimgs)) and (nf[:, :, :, 432:] == 0).all()
    print("  rapdino_waymo rear: black pad before normalization, cy unshifted (177); rapdino NAVSIM camera_feature unchanged")


class _StubRap:
    """Stands in for RAPModel: returns fixed proposals / scores; checks the return_score contract."""

    def __init__(self, props, scores):
        self.props = torch.tensor(props, dtype=torch.float32)[None]
        self.scores = torch.tensor(scores, dtype=torch.float32)[None]
        self.calls = 0

    def __call__(self, features, targets, return_score=False):
        self.calls += 1
        assert return_score is True and targets is None
        return {"trajectory": self.props, "score": self.scores}


def test_waymo_ensemble_selects_best_across_checkpoints():
    rng = np.random.default_rng(11)
    p1 = rng.normal(size=(64, 10, 3)).astype(np.float32)
    p2 = rng.normal(size=(64, 10, 3)).astype(np.float32)
    s1 = rng.uniform(0, 1, 64).astype(np.float32)
    s2 = rng.uniform(0, 1, 64).astype(np.float32)
    s2[5] = 1.5  # seed2 holds the global best
    names = ["RAP_DINO_waymo_seed1.ckpt", "RAP_DINO_waymo_seed2.ckpt"]
    feats = {"camera_feature": torch.zeros(1)}
    m1, m2 = _StubRap(p1, s1), _StubRap(p2, s2)
    traj, extra = R.rap_ensemble_forward([m1, m2], names, feats, "cpu")
    # upstream nms_trajectories: cat over checkpoints, argmax over all scores
    allt = torch.cat([torch.tensor(p1)[None], torch.tensor(p2)[None]], dim=1)
    alls = torch.cat([torch.tensor(s1)[None], torch.tensor(s2)[None]], dim=1)
    best = alls.argmax(dim=1)
    assert torch.equal(traj, allt[torch.arange(1), best]) and torch.equal(traj[0], torch.tensor(p2[5]))
    assert extra["ensemble"]["winning_seed"] == "seed2" and extra["proposal"] == 5
    assert m1.calls == 1 and m2.calls == 1
    s1b = s1.copy()
    s1b[9] = 2.0  # now seed1 wins
    traj, extra = R.rap_ensemble_forward([_StubRap(p1, s1b), _StubRap(p2, s2)], names, feats, "cpu")
    assert torch.equal(traj[0], torch.tensor(p1[9])) and extra["ensemble"]["winning_seed"] == "seed1" and extra["proposal"] == 9
    # one checkpoint: same proposal as the single-model argmax
    traj, extra = R.rap_ensemble_forward([_StubRap(p1, s1)], names[:1], feats, "cpu")
    assert torch.equal(traj[0], torch.tensor(p1[int(s1.argmax())]))
    # adapter dispatch: two loaded models -> ensemble; the NAVSIM rover -> single path
    wa = make_adapter("rapdino_waymo", CACHE)
    wa.device, wa.models, wa.ckpts = "cpu", [_StubRap(p1, s1), _StubRap(p2, s2)], [Path(n) for n in names]
    wa.model = wa.models[0]
    _, extra = wa.forward(feats)
    assert extra["ensemble"]["winning_seed"] == "seed2"
    print("  rapdino_waymo ensemble: highest score across both seeds' proposals, winning seed recorded in extra")


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in [test_registry_entries, test_rigs, test_camera_feature, test_waymo_rear_matches_upstream_padding_and_cy,
              test_waymo_ensemble_selects_best_across_checkpoints, test_preprocess_cameras_and_status_only,
              test_architecture_matches_checkpoint_headers, test_forward_random_weights]:
        t()
        print("OK", t.__name__)
    print(f"OK {8} tests")


if __name__ == "__main__":
    main()
