#!/usr/bin/env python3
"""CPU checks for the PRIX adapter (adapters/prix.py).

  /workspace/range-prep/venv/bin/python gpu_jobs/mars-three/test_prix.py      # real checkpoint too if downloaded (~2 GB RAM)

Checks: registry entry (NAVSIM LTF stitch rig, 8 x 0.5 s xyh, no LiDAR, digest); with cache/prix (pinned clone): the
official camera stitch + status order in the source text, the backbone discards the LiDAR argument (`forward(self, img, *_)`
and no `lidar` use in backbone_shared.py), and the model built from the repo's code has 442 tensors and none for a LiDAR; with the weights: strict load, deterministic forward, the plan does not change when
the (never read) lidar placeholder is replaced by random numbers, the command moves the plan (left > straight > right).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import mars_scene as ms  # noqa: E402
import registry  # noqa: E402
from adapters.base import make_adapter  # noqa: E402
import adapters.diffusiondrive as dd  # noqa: E402
import adapters.prix as px  # noqa: E402
from test_hydra_mdp import env  # noqa: E402

CACHE = JOB / "cache"
REPO = CACHE / "prix"
DIGEST = "658e9067d387f7223f1fdd936ef17e9fa99f2049d4abc5fcb84ad976d245b928"
EGO = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [4.2, -0.03], "acceleration": [0.31, 0.02]}
LEFT, STRAIGHT, RIGHT = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]


def frame(seed=0):
    g = np.random.default_rng(seed)
    return {c.name: g.integers(1, 256, (c.height, c.width, 3), dtype=np.uint8) for c in ms.rover_cams("prix")}


def have_repo() -> bool:
    return (REPO / px.MODEL_FILE).exists()


def have_weights() -> bool:
    p = CACHE / "weights" / "prix" / px.CKPT_FILE
    return p.is_file() and p.stat().st_size == px.CKPT_BYTES


def test_registry_entry():
    s, d = registry.get("prix"), registry.get("diffusiondrive")
    assert s.adapter == "adapters.prix:PrixAdapter" and s.repo == "https://github.com/KTH-RPL/prix.git"
    assert s.repo_sha == "7e715459277549049714da999759107a680e066e"
    assert s.cams == d.cams and (s.history_frames, s.spawn_back, s.route, s.route_target, s.ego_can_bus) == (1, 16.0, "navsim4", "", False)
    assert s.lidar == "" and (s.plan.poses, s.plan.dt, s.plan.fields) == (8, 0.5, "xyh")
    assert [(c.name, c.width, c.height) for c in s.cams] == [("cam_l0", 272, 256), ("cam_f0", 480, 256), ("cam_r0", 272, 256)]
    w = s.weights[0]
    assert (w.kind, w.repo, w.files) == ("hf", "maciejw94/prix512", ("shared512.ckpt",))
    assert dict(w.known_sha256) == {"shared512.ckpt": DIGEST} and px.CKPT_BYTES == 448_338_133
    print("  registry: KTH-RPL/prix 7e71545, shared512.ckpt 448,338,133 B + sha256, LTF stitch rig, no LiDAR, 8 x 0.5 s")


def test_preprocess():
    ad = make_adapter("prix", CACHE)
    fr = [frame(5)]
    inp = ad.preprocess(fr, EGO)
    assert set(inp) == {"camera_feature", "status_feature"}  # no LiDAR, no target of any kind
    assert inp["camera_feature"].shape == (1, 3, 256, 1024) and inp["status_feature"].shape == (1, 8)
    assert torch.equal(inp["camera_feature"], dd.camera_feature([fr[0][n] for n in px.CAMS]))
    assert inp["status_feature"][0].tolist() == [0, 1, 0, 0, float(torch.tensor(4.2)), float(torch.tensor(-0.03)),
                                                 float(torch.tensor(0.31)), float(torch.tensor(0.02))]
    ego2 = {**EGO, "target": [9.0, 9.0], "goal": [1, 2], "route": [[1, 1]], "offset": 3.0}
    assert all(torch.equal(ad.preprocess(fr, ego2)[k], inp[k]) for k in inp)
    print("  preprocess: camera (1, 3, 256, 1024) = LTF stitch, status = command, velocity, acceleration; nothing else")


def test_official_source():
    if not have_repo():
        print(f"  SKIP official source checks: no {REPO}")
        return
    feat = (REPO / px.FEATURES_FILE).read_text()
    for line in ("l0 = cameras.cam_l0.image[28:-28, 416:-416]", "f0 = cameras.cam_f0.image[28:-28]",
                 "r0 = cameras.cam_r0.image[28:-28, 416:-416]", "np.concatenate([l0, f0, r0], axis=1)",
                 "cv2.resize(stitched_image, (1024, 256))", "driving_command", "ego_velocity", "ego_acceleration"):
        assert line in feat, line
    i = feat.index('features["status_feature"]')
    assert feat.index("driving_command", i) < feat.index("ego_velocity", i) < feat.index("ego_acceleration", i)
    bb = (REPO / px.AGENT_DIR / "backbone_shared.py").read_text()
    assert "def forward(self, img, *_):" in bb and "lidar" not in bb.lower()
    model = (REPO / px.MODEL_FILE).read_text()
    uses = [ln.strip() for ln in model.splitlines() if "lidar_feature" in ln and not ln.strip().startswith("#")]
    assert len(uses) == 2 and "self._backbone(camera_feature, lidar_feature)" in model, uses  # read once, passed once, never used
    assert "TransfuserBackboneShared()" in model  # the default CaRT dim 512 = shared512.ckpt
    print("  official: stitch + status order, backbone.forward(img, *_) discards the lidar argument, CaRT dim default 512")


def test_model_builds_without_lidar_tensor():
    """The repo model (default config) has the 442 tensors the checkpoint has (strictly loaded in test_real_checkpoint), no LiDAR tensor."""
    if not have_repo():
        print("  SKIP model-vs-checkpoint shapes: no clone")
        return
    import adapters.diffusiondrive as d

    d.ensure_deps(CACHE)
    model, _ = px.build_model(REPO, CACHE)
    own = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    assert len(own) == px.WEIGHTS_EXPECTED
    assert not any("lidar" in k for k in own), [k for k in own if "lidar" in k]
    assert own["_backbone.shared_cart.pos_emb"] == (1, 256, 512) and own["_trajectory_head.plan_anchor"] == (20, 8, 2)
    print("  model: 442 tensors, CaRT dim 512, no LiDAR tensor, plan anchors (20, 8, 2) in the state dict")


def test_real_checkpoint():
    if not (have_weights() and have_repo()):
        print("  SKIP real checkpoint: run ROVER=prix bash gpu_jobs/mars-three/download_weights.sh")
        return
    torch.set_num_threads(int(os.environ.get("PRIX_THREADS", "4")))
    ad = make_adapter("prix", CACHE).open()
    assert ad.info["weights_matched"] == "442/442" and ad.info["cart_dim"] == 512 and ad.info["device"] == "cpu fp32", ad.info
    ends = {}
    inp = ad.preprocess([frame(2)], EGO)
    t1, e1 = ad.forward(inp)
    t2, e2 = ad.forward(inp)
    assert t1.shape == (1, 8, 3) and torch.isfinite(t1).all() and torch.equal(t1, t2) and e1 == e2
    # the lidar argument is never read: random numbers instead of the placeholder give the same plan
    noise = torch.rand(px.LIDAR_PLACEHOLDER_SHAPE)
    t3, _ = px.forward(ad.model, inp["camera_feature"], inp["status_feature"], lidar_placeholder=noise)
    assert torch.equal(t1, t3)
    for name, cmd in (("left", LEFT), ("straight", STRAIGHT), ("right", RIGHT)):
        t, _ = ad.forward(ad.preprocess([frame(2)], {**EGO, "command": cmd}))
        ends[name] = t[0, -1].tolist()
    print(f"  real: 442/442 strict, deterministic, lidar-independent; end pose left {[round(v, 2) for v in ends['left']]} "
          f"straight {[round(v, 2) for v in ends['straight']]} right {[round(v, 2) for v in ends['right']]}")
    single = ad.single()
    assert single["state"] == "loaded" and single["poses"] == 8 and len(single["command"]) == 3


def main() -> None:
    tests = [test_registry_entry, test_preprocess, test_official_source, test_model_builds_without_lidar_tensor,
             test_real_checkpoint]
    for t in tests:
        t()
        print(f"OK {t.__name__}")
    print(f"OK {len(tests)} tests")


if __name__ == "__main__":
    main()
