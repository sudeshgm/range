#!/usr/bin/env python3
"""CPU checks for the DrivoR adapter (adapters/drivor.py).

  /workspace/range-prep/venv/bin/python gpu_jobs/mars-three/test_drivor.py      # real checkpoint too if downloaded (~1.5 GB RAM)

Checks: registry entry (NAVSIM rig f0, b0, l0, r0 at 1148x672, 8 x 0.5 s xyh, no LiDAR, digest); the preprocess output is
only the four images and the 11-value status (no target / goal / route); with cache/DrivoR (pinned sparse clone): the
official camera order + normalisation + status order are in the source text, the config has no LiDAR (`lidar_pc: []`),
the model never reads cam_K / world_2_cam / a LiDAR key and uses only the last ego-status frame, and the model built from
the repo's code has 467 tensors and none for a LiDAR; with the weights: strict load, deterministic forward, the command
moves the plan, the image moves the plan, and the plan does not depend on anything but images + status.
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
import adapters.drivor as dv  # noqa: E402

CACHE = JOB / "cache"
REPO = CACHE / "DrivoR"
DIGEST = "0c4d66b0022826972571ab5c7519c6b1b6f49d3257accd7f66bb119d14b3f89d"
EGO = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [4.2, -0.03], "acceleration": [0.31, 0.02]}
LEFT, STRAIGHT, RIGHT = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]


def frame(seed=0):
    g = np.random.default_rng(seed)
    return {c.name: g.integers(1, 256, (c.height, c.width, 3), dtype=np.uint8) for c in ms.rover_cams("drivor")}


def have_repo() -> bool:
    return (REPO / dv.MODEL_FILE).exists()


def have_weights() -> bool:
    p = CACHE / "weights" / "drivor" / dv.CKPT_FILE
    return p.is_file() and p.stat().st_size == dv.CKPT_BYTES


def test_registry_entry():
    s = registry.get("drivor")
    assert s.adapter == "adapters.drivor:DrivorAdapter" and s.repo == "https://github.com/valeoai/DrivoR.git"
    assert s.repo_sha == "fc6e5aa144bbcb5a046e22c18f1bd5cf3af8634a"
    assert (s.history_frames, s.spawn_back, s.route, s.route_target, s.ego_can_bus) == (1, 16.0, "navsim4", "", False)
    assert s.lidar == "" and (s.plan.poses, s.plan.dt, s.plan.fields) == (8, 0.5, "xyh")
    assert [(c.name, c.width, c.height) for c in s.cams] == [(n, 1148, 672) for n in ("cam_f0", "cam_b0", "cam_l0", "cam_r0")]
    assert all(c.crop_top == c.crop_bottom == c.crop_left == c.crop_right == 0 for c in s.cams)  # whole frame, resized
    w = s.weights[0]
    assert (w.kind, w.files) == ("url_file", ("drivor_Nav1_train_only_85k_25epochs.ckpt",))
    assert w.url.startswith("https://github.com/valeoai/DrivoR/releases/download/model_weights/")
    assert dict(w.known_sha256) == {dv.CKPT_FILE: DIGEST} and dv.CKPT_BYTES == 305_525_829
    print("  registry: valeoai/DrivoR fc6e5aa, 305,525,829 B + sha256, NAVSIM f0 b0 l0 r0 at 1148x672, no LiDAR, 8 x 0.5 s")


def test_preprocess():
    ad = make_adapter("drivor", CACHE)
    fr = [frame(5)]
    inp = ad.preprocess(fr, EGO)
    assert set(inp) == {"image", "ego_status"}  # no LiDAR, no target of any kind
    assert inp["image"].shape == (1, 4, 3, 672, 1148) and inp["ego_status"].shape == (1, 1, 11)
    for i, n in enumerate(dv.CAMS):
        want = ((fr[0][n].astype(np.float32) / 255.0 - dv.MEAN) / dv.STD).transpose(2, 0, 1)
        assert np.array_equal(inp["image"][0, i].numpy(), want), n
    f32 = lambda x: float(torch.tensor(x))
    assert inp["ego_status"][0, 0].tolist() == [0, 0, 0, f32(4.2), f32(-0.03), f32(0.31), f32(0.02), 0, 1, 0, 0]
    ego2 = {**EGO, "target": [9.0, 9.0], "goal": [1, 2], "route": [[1, 1]], "offset": 3.0, "history": [[1, 2, 3]]}
    assert all(torch.equal(ad.preprocess(fr, ego2)[k], inp[k]) for k in inp)
    print("  preprocess: image (1, 4, 3, 672, 1148) f0 b0 l0 r0 ImageNet-normalised, status = pose 0, velocity, acceleration, command; nothing else")


def test_official_source():
    if not have_repo():
        print(f"  SKIP official source checks: no {REPO}")
        return
    feat = (REPO / dv.FEATURES_FILE).read_text()
    for line in ("cameras = [cameras.cam_f0, cameras.cam_b0, cameras.cam_l0, cameras.cam_l1, cameras.cam_l2, cameras.cam_r0, cameras.cam_r1, cameras.cam_r2]",
                 "im = im.resize(self._config.image_size)", "np.asarray(im, dtype=np.float32) / 255.0",
                 "mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)", "std = np.array([0.229, 0.224, 0.225], dtype=np.float32)",
                 "ego_feature=torch.cat([pose,velocity, acceleration, driving_command], dim=-1)",
                 "if len(self._config.lidar_pc) > 0:"):
        assert line in feat, line
    cfg = dv.read_config(REPO)
    assert cfg["lidar_pc"] == [] and [cfg[k] for k in ("cam_f0", "cam_b0", "cam_l0", "cam_r0")] == [[3]] * 4
    assert all(cfg[k] == [] for k in ("cam_l1", "cam_l2", "cam_r1", "cam_r2"))  # the f0, b0, l0, r0 order is then exact
    assert cfg["image_size"] == [1148, 672] and cfg["full_history_status"] is False and cfg["num_poses"] == 8
    model = (REPO / dv.MODEL_FILE).read_text()
    assert 'features["ego_status"][:, -1]' in model  # only the current frame's status
    for banned in ("cam_K", "world_2_cam", "lidar_feature", "target", "goal", "route", "centerline"):
        body = model.split("def forward", 1)[1]
        if banned == "lidar_feature":
            assert body.count("lidar_feature") == 1 and "if self.num_lidar > 0" in body  # only behind num_lidar > 0
        else:
            assert banned not in body, banned
    print("  official: camera order + resize + ImageNet norm + status order, lidar_pc [], last ego-status frame only, "
          "no cam_K / target / route read")


def test_model_builds_without_lidar_tensor():
    if not have_repo():
        print("  SKIP model-vs-checkpoint shapes: no clone")
        return
    dv.ensure_deps()
    model, _ = dv.build_model(REPO)
    own = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    assert len(own) == dv.WEIGHTS_EXPECTED
    assert not any("lidar" in k for k in own), [k for k in own if "lidar" in k]
    assert own["scene_embeds"] == (1, 4, 16, 384) and own["hist_encoding.weight"] == (256, 11)
    assert own["image_backbone.model.lora_vit.pos_embed"] == (1, 3936, 384) and own["init_feature.weight"] == (64, 256)
    print("  model: 467 tensors, 4 cameras x 16 register tokens, 64 proposals, hist_encoding 11 -> 256, no LiDAR tensor")


def test_real_checkpoint():
    if not (have_weights() and have_repo()):
        print("  SKIP real checkpoint: run ROVER=drivor bash gpu_jobs/mars-three/download_weights.sh")
        return
    torch.set_num_threads(int(os.environ.get("DRIVOR_THREADS", "4")))
    ad = make_adapter("drivor", CACHE).open()
    assert ad.info["weights_matched"] == "467/467" and ad.info["num_lidar"] == 0 and ad.info["device"] == "cpu fp32", ad.info
    inp = ad.preprocess([frame(2)], EGO)
    t1, e1 = ad.forward(inp)
    t2, e2 = ad.forward(inp)
    assert t1.shape == (1, 8, 3) and torch.isfinite(t1).all() and torch.equal(t1, t2) and e1 == e2
    ends = {}
    for name, cmd in (("left", LEFT), ("straight", STRAIGHT), ("right", RIGHT)):
        t, _ = ad.forward(ad.preprocess([frame(2)], {**EGO, "command": cmd}))
        ends[name] = t[0, -1].tolist()
    assert ends["left"] != ends["right"]  # the command is read (the real-world ordering is a sanity-job metric)
    t_other, _ = ad.forward(ad.preprocess([frame(3)], EGO))
    assert not torch.equal(t1, t_other)  # the images are read
    print(f"  real: 467/467 strict, deterministic; end pose left {[round(v, 2) for v in ends['left']]} "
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
