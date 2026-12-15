#!/usr/bin/env python3
"""CPU tests of kaggle_b1/train_b1.py with synthetic data (no download, no Kaggle, no GPU). Nothing here launches the kernel.

Checks: the S1 homographies against direct 3D projection (yaw and lateral), the OpenScene pose and label construction, the training loop and
all offline checks end to end on a synthetic cache (heads saved, strict-loadable by the Range adapter's loader, symmetric arms odd, the control
not), the kernel build is current and its embedded model equals mirror_tied_model.py.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB))
sys.path.insert(0, str(JOB / "kaggle_b1"))
os.environ["B1_OUT"] = tempfile.mkdtemp()
os.environ["B1_TMP"] = tempfile.mkdtemp()

import mirror_tied_model as MT  # noqa: E402
import train_b1 as T  # noqa: E402


def project(name: str, p_ego: np.ndarray, scale: float = 0.25) -> np.ndarray:
    r, c = T.cam_to_ego(name)
    pc = r.T @ (p_ego - c)
    k = T.K_FULL * np.array([[scale], [scale], [1.0]])
    uv = k @ pc
    return uv[:2] / uv[2]


def test_homography_matches_direct_projection():
    rng = np.random.default_rng(0)
    for cam in T.CAMS:
        r, c = T.cam_to_ego(cam)
        fwd_dir = r[:, 2]
        worst = 0.0
        for _ in range(40):
            # ground points in front of this camera
            d = rng.uniform(6, 30)
            side = rng.uniform(-0.3, 0.3)
            ang = math.atan2(fwd_dir[1], fwd_dir[0]) + side
            p = np.array([d * math.cos(ang) + c[0], d * math.sin(ang) + c[1], -T.EGO_ORIGIN_HEIGHT])
            for dyaw, dlat in ((0.0, 0.0), (0.0, 1.0), (0.0, -0.5), (math.radians(3), 0.0), (math.radians(-2), 0.0)):
                # the rover moves dlat left and yaws dyaw left: point in the new ego frame
                p_new = T.rz(-dyaw) @ (p - np.array([0.0, dlat, 0.0]))
                if dyaw:  # pure camera rotation about the camera centre is the model for yaw; compare against exactly that
                    p_new = p_new + (T.rz(-dyaw) @ c - c) * 0 + (c - T.rz(-dyaw) @ c)
                want = project(cam, p_new)
                hmat = T.perturb_homography(cam, dyaw, dlat)
                got = hmat @ np.array([*project(cam, p), 1.0])
                got = got[:2] / got[2]
                worst = max(worst, float(np.abs(got - want).max()))
        assert worst < 0.5, (cam, worst)  # quarter-scale pixels
    h = T.perturb_homography("CAM_F0", math.radians(3), 0.0)
    g = h @ np.array([240.0, 135.0, 1.0])
    assert abs(g[0] / g[2] - (240 + 1545 * math.tan(math.radians(3)) / 4)) < 1.0 and g[0] / g[2] > 240  # yawing left moves the scene right
    assert np.abs(T.perturb_homography("CAM_F0", 0.0, 0.0) - np.eye(3)).max() < 1e-9
    print("  homographies agree with direct 3D projection (worst < 0.5 px at quarter scale); 3 deg yaw = 20 px on f0")


def test_build_samples():
    frames = []
    th = 0.3
    for k in range(12):
        s = 5.0 * 0.5 * k
        frames.append({"ego2global_translation": [100 + s * math.cos(th), 50 + s * math.sin(th), 0.0],
                       "ego2global_rotation": [math.cos(th / 2), 0, 0, math.sin(th / 2)], "driving_command": [0, 1, 0, 0],
                       "ego_dynamic_state": [5.0, 0.0, 0.1, 0.0], "token": f"t{k}",
                       "cams": {c: {"data_path": f"sensor_blobs/mini/log/{c}/{k}.jpg"} for c in T.CAMS}})
    ss = T.build_samples(frames, "log")
    assert len(ss) == 12 - T.N_POSE and ss[0]["keys"]["CAM_F0"] == ("log", "CAM_F0", "0.jpg")
    assert np.allclose(ss[0]["plan"][:, 0], 2.5 * np.arange(1, 9), atol=1e-4) and np.abs(ss[0]["plan"][:, 1:]).max() < 1e-4  # straight in its own frame
    assert list(ss[0]["u"]) == [0, 1, 0, 0, 5.0, 0.0, 0.1, 0.0] or np.allclose(ss[0]["u"], [0, 1, 0, 0, 5.0, 0.0, 0.1, 0.0])
    # curve to the LEFT: positive y and heading
    frames2 = []
    for k in range(12):
        a = 0.1 * k
        frames2.append({**frames[k], "ego2global_translation": [20 * math.sin(a), 20 * (1 - math.cos(a)), 0.0],
                        "ego2global_rotation": [math.cos(a / 2), 0, 0, math.sin(a / 2)]})
    s2 = T.build_samples(frames2, "log2")[0]
    assert s2["plan"][7, 1] > 0.5 and s2["plan"][7, 2] > 0.5
    assert T.is_held_out("x") in (True, False) and sum(T.is_held_out(f"log{i}") for i in range(400)) in range(60, 140)
    print("  OpenScene pose/label construction ok (straight, left curve), log split about 1/4")


def synthetic_cache(n: int = 480) -> dict:
    g = torch.Generator().manual_seed(0)
    z = torch.rand(n, generator=g) * 2 - 1
    a = torch.randn(n, 324, 384, generator=g) * 0.1
    a[..., 0] += z[:, None]
    b = torch.randn(n, 324, 384, generator=g) * 0.1
    b[..., 0] -= z[:, None]  # the flipped scene: mirrored lateral cue
    cmd = torch.eye(4)[torch.randint(0, 3, (n,), generator=g)]
    u = torch.cat([cmd, torch.rand(n, 1, generator=g) * 5 + 2, torch.zeros(n, 3)], 1)
    t = torch.arange(1, 9).float()
    y = torch.stack([2.5 * t[None].repeat(n, 1), (0.4 * z[:, None] + 0.2 * (cmd[:, 0] - cmd[:, 2])[:, None]) * t[None], (0.1 * z[:, None]) * t[None]], -1)
    split = (torch.arange(n) % 4 == 0).long()
    d = {"a": a.half(), "b": b.half(), "u": u, "y": y, "frame": torch.arange(n), "split": split, "dyaw": torch.zeros(n), "dlat": torch.zeros(n)}
    # two perturbed train rows and fixed perturbed held-out rows for the near-straight STRAIGHT frames
    extra = []
    for i in range(n):
        if split[i] == 0:
            for _ in range(2):
                extra.append((i, 0, float(torch.empty(1).uniform_(-0.05, 0.05)), float(torch.empty(1).uniform_(-1, 1))))
        elif cmd[i, 1] == 1 and abs(float(y[i, 7, 1])) < 0.5:
            extra += [(i, 1, dy, dl) for dy, dl in T.FIXED_PERTURB]
    for (i, sp, dy, dl) in extra:
        for k in ("a", "b", "u", "y", "frame"):
            d[k] = torch.cat([d[k], d[k][i:i + 1]])
        d["split"] = torch.cat([d["split"], torch.tensor([sp])])
        d["dyaw"] = torch.cat([d["dyaw"], torch.tensor([dy])])
        d["dlat"] = torch.cat([d["dlat"], torch.tensor([dl])])
    return d


def test_training_and_checks_end_to_end():
    data = synthetic_cache()
    res: dict = {}
    T.train_and_check(data, None, [], "cpu", 3, 360, res)
    out = Path(os.environ["B1_OUT"])
    for arm in "ABC":
        assert (out / f"head_{arm}.pt").is_file()
        h = res["arms"][arm]["history"]
        assert h[-1]["train_loss"] < h[0]["train_loss"], (arm, h)
        c = res["arms"][arm]["checks"]
        assert "4_restoring" in c and "2_command_order_pass_frac" in c and "5_overturn_ratio_q25_q50_q75" in c, c
    for arm, odd in (("A", True), ("B", True), ("C", False)):
        c = res["arms"][arm]["checks"]["1_oddness_cached"]
        assert (c < 1e-4) == odd, (arm, c)
        ck = torch.load(out / f"head_{arm}.pt", map_location="cpu", weights_only=True)
        assert ck["format"] == "mirror_tied-v1" and ck["symmetric"] is (arm != "C") and ck["trunk"]["sha256"] == T.TRUNK_SHA256
        MT.Head().load_state_dict(ck["state_dict"], strict=True)
    assert set(res["arms"]["B"]["checks"]["4_restoring"]) == {"yaw+", "yaw-", "lat+", "lat-"}
    json.dumps(res)
    print("  3 arms train (loss falls), heads saved + strict-loadable, A/B odd, C not; checks 1-5 run:",
          {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res["arms"]["B"]["checks"].items() if k in ("1_oddness_cached", "2_command_order_pass_frac", "held_ade_xy_m")})


def test_kernel_build_is_current():
    import build_kernel as B

    built = (JOB / "kaggle_b1" / "kernel" / "train_b1_kernel.py")
    assert built.is_file() and built.read_text() == B.build(), "run kaggle_b1/build_kernel.py"
    ns: dict = {}
    src = built.read_text()
    assert hashlib.sha256((JOB / "mirror_tied_model.py").read_bytes()).hexdigest() in src
    compile(src, str(built), "exec")
    meta = json.loads((JOB / "kaggle_b1" / "kernel" / "kernel-metadata.json").read_text())
    assert meta["enable_internet"] == "true" and meta["enable_gpu"] == "true" and meta["is_private"] == "true" and meta["dataset_sources"] == []
    urls = set(re.findall(r"https?://[^\s'\"}]+", src))
    assert urls and all(u.startswith("https://huggingface.co/") for u in urls), urls  # the only network sources are the public HF trunk and OpenScene
    print("  kernel single-file build is current; metadata: private, GPU, internet, no dataset sources")


def test_main_end_to_end_with_fake_shard():
    """T.main() on 10 synthetic logs of random JPEGs through the REAL DINOv2 trunk on CPU (skipped if the trunk file is absent)."""
    trunk = JOB / "cache" / "weights" / "mirror_tied" / "vit_small_patch14_dinov2.lvd142m.safetensors"
    if not trunk.is_file():
        print("  SKIP main e2e (trunk file absent)")
        return
    import cv2

    root = Path(tempfile.mkdtemp())
    rng = np.random.default_rng(0)
    logs, idx = {}, {}
    for li in range(10):
        name = f"log{li}"
        frames = []
        for k in range(12):
            tok = f"{name}_{k}"
            for c in T.CAMS:
                p = root / name / c / f"{tok}.jpg"
                p.parent.mkdir(parents=True, exist_ok=True)
                if k == 0:
                    pass
                cv2.imwrite(str(p), rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8))
                idx[(name, c, p.name)] = str(p)
            frames.append({"ego2global_translation": [2.5 * k, 0.0, 0.0], "ego2global_rotation": [1.0, 0, 0, 0], "driving_command": [0, 1, 0, 0],
                           "ego_dynamic_state": [5.0, 0.0, 0.0, 0.0], "token": tok, "cams": {c: {"data_path": f"x/{name}/{c}/{tok}.jpg"} for c in T.CAMS}})
        logs[name] = frames
    T.fetch_metadata = lambda: logs
    T.fetch_shard = lambda i: idx
    T.download_trunk = lambda dst: trunk
    out = Path(tempfile.mkdtemp())
    T.WORK = out
    os.environ.update({"B1_SHARDS": "0", "B1_EPOCHS": "1", "B1_MAX_TRAIN": "12", "B1_MAX_HELD": "4", "B1_BUDGET_MIN": "30"})
    T.main()
    r = json.loads((out / "results.json").read_text())
    assert r["cache"]["train_frames"] == 12 and r["cache"]["held_frames"] == 4 and (out / "head_B.pt").is_file()
    assert r["arms"]["B"]["checks"]["1_oddness_full_trunk_fp32"] < 1e-3, r["arms"]["B"]["checks"]
    print("  main() end to end on fake JPEGs with the real trunk: rows", r["cache"]["rows"], "step0", {k: round(v, 3) for k, v in r["step0"].items() if v})


def main():
    for t in (test_homography_matches_direct_projection, test_build_samples, test_training_and_checks_end_to_end, test_kernel_build_is_current, test_main_end_to_end_with_fake_shard):
        t()
        print("OK", t.__name__)
    print("OK 5 tests")


if __name__ == "__main__":
    main()
