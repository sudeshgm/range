#!/usr/bin/env python3
"""CPU property tests for D1 v2 (heading_mem_model.py, adapters/heading_mem.py). Synthetic tensors only, no downloads.

  PYTHONPATH=/workspace/range-plans/pydeps <python with timm for the real-trunk part> gpu_jobs/mars-three/test_heading_mem_d1.py

Mirror equivariance with the heading memory (a trunk with a built-in side bias), memory-token mirror consistency, reset on a command
change, bounded turn prior under a constant RIGHT, perturbation of view AND memory, command-order hinge, registry entry, and (with the
real trunk) the adapter end to end with a random head: oddness through camera mirroring including the memory, the memory logged per call,
an infer.py-style sequence of calls with a command change.
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB))

import heading_mem_model as HM  # noqa: E402
import mirror_tied_model as MT  # noqa: E402
import registry  # noqa: E402
from adapters.base import make_adapter  # noqa: E402

TRUNK = JOB / "cache" / "weights" / "mirror_tied" / "vit_small_patch14_dinov2.lvd142m.safetensors"
if not TRUNK.is_file() and os.environ.get("D1_TRUNK_FILE"):  # the repo symlink may be dangling; point at any copy of the pinned file
    TRUNK = Path(os.environ["D1_TRUNK_FILE"])
L, S, R = [1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]


class FakeTrunk(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.c = torch.nn.Conv2d(3, 384, 14, stride=14)
        self.bias = torch.nn.Parameter(torch.randn(384))

    def forward(self, x):
        z = torch.nn.functional.avg_pool2d(self.c(x), 2)
        return (z + self.bias[None, :, None, None]).flatten(2).transpose(1, 2)


def run_memory(seq):
    m = HM.HeadingMemory()
    out = []
    for cmd, w, v in seq:
        reset = m.update(cmd, w, v)
        out.append((reset, m.raw(), m.t, m.token(v)))
    return out


def mirror_seq(seq):
    return [([c[2], c[1], c[0], c[3]], -w, v) for c, w, v in seq]


def test_registry_entry():
    s, l = registry.get("heading_mem_d1"), registry.get("ltfv7")
    assert s.cams == l.cams and s.plan == l.plan and s.history_frames == 1 and s.route == "navsim4"
    assert not s.lidar and not s.route_target and s.ego_can_bus and s.sub_hz == 0
    assert s.adapter == "adapters.heading_mem:HeadingMemAdapter"
    assert registry.get("mirror_tied").ego_can_bus is False  # B1 unchanged


def test_memory_mirror_and_reset():
    rng = np.random.default_rng(0)
    seq = []
    cmds = [S] * 6 + [R] * 30 + [L] * 10 + [R] * 5
    for c in cmds:
        seq.append((c, float(rng.normal(0, 0.1)), float(rng.uniform(0.5, 5))))
    a, b = run_memory(seq), run_memory(mirror_seq(seq))
    for (ra, rawa, ta, toka), (rb, rawb, tb, tokb) in zip(a, b):
        assert ra == rb and ta == tb
        assert np.allclose(HM.mirror_raw(torch.tensor(rawa)).numpy(), rawb, atol=1e-6)
        assert np.allclose(HM.mirror_token(torch.tensor(toka)).numpy(), tokb, atol=1e-6)
    resets = [i for i, (r, *_rest) in enumerate(a) if r]
    assert resets == [0, 6, 36, 46], resets
    for i in resets:
        assert a[i][1] == [0.0] * 5 and a[i][2] == 0.0
    assert a[7][2] == 0.5 and a[35][2] == 14.5
    print("  memory mirror-consistent over a 51-call sequence with 3 command changes; resets exactly at the changes")


def test_bounded_prior_constant_right():
    m = HM.HeadingMemory()
    priors, intended_straight_drive = [], []
    for k in range(1200):  # 600 s of constant RIGHT, rover driving straight (yaw rate 0)
        m.update(R, 0.0, 1.2)
        st = m.state(1.2)
        priors.append(st["open_loop_prior_deg"])
        intended_straight_drive.append(st["intended_heading_deg"])
    assert min(priors) >= -45.0 - 1e-9 and abs(priors[-1] + 45.0) < 1e-9
    assert abs(intended_straight_drive[-1] + 22.5) < 1e-6, intended_straight_drive[-1]  # follow blend: half of the capped prior
    assert all(abs(x) <= 45.0 + 1e-9 for x in intended_straight_drive)
    # rover that keeps turning right at 3 deg/s for 600 s: the intended heading follows, bounded relative to the measured heading
    m = HM.HeadingMemory()
    for k in range(1200):
        m.update(R, -math.radians(3.0), 1.2)
    st = m.state(1.2)
    assert abs(st["open_loop_prior_deg"] + 45.0) < 1e-9
    assert abs(st["intended_heading_deg"] - (st["heading_change_deg"] - 0.5 * (st["heading_change_deg"] + 45.0))) < 1e-6
    # STRAIGHT: intended heading = onset heading, always
    m = HM.HeadingMemory()
    for k in range(100):
        m.update(S, 0.02, 1.2)
    assert m.state(1.2)["intended_heading_deg"] == 0.0
    print(f"  constant RIGHT for 600 s: open-loop prior saturates at {priors[-1]:.1f} deg; intended heading on a straight drive "
          f"{intended_straight_drive[-1]:.1f} deg (bounded)")


def test_perturb_memory():
    raw = torch.tensor([[0.2, 3.0, 0.4, 3.0, 0.1]])
    assert torch.allclose(HM.perturb_raw(raw, torch.zeros(1), torch.zeros(1)), raw)
    p = HM.perturb_raw(raw, torch.tensor([0.1]), torch.tensor([1.0]))
    assert abs(float(p[0, 0]) - 0.3) < 1e-6
    pm = HM.perturb_raw(HM.mirror_raw(raw), torch.tensor([-0.1]), torch.tensor([-1.0]))
    assert torch.allclose(pm, HM.mirror_raw(p), atol=1e-6)
    # lateral shift left by d moves the dead-reckoned offset left: token lateral offset increases
    t, sp, cmd = torch.tensor([5.0]), torch.tensor([2.0]), torch.tensor([S])
    base = HM.memory_token(raw, t, sp, cmd)
    left = HM.memory_token(HM.perturb_raw(raw, torch.zeros(1), torch.tensor([1.0])), t, sp, cmd)
    assert float(left[0, 1] - base[0, 1]) > 0.9
    yaw = HM.memory_token(HM.perturb_raw(raw, torch.tensor([0.1]), torch.zeros(1)), t, sp, cmd)
    assert float(yaw[0, 0]) < float(base[0, 0])  # yawed left: intended heading is more to the right -> heading error decreases
    print("  perturbation: memory shifted with the view, mirror-consistent, signs as expected")


def test_model_oddness_with_memory():
    torch.manual_seed(0)
    m = HM.HeadingMemTied(FakeTrunk(), HM.HMHead()).eval()
    x = torch.rand(6, 3, 252, 1008)
    cmd = torch.eye(4)[torch.tensor([0, 1, 2, 2, 0, 1])]
    u = torch.cat([cmd, torch.rand(6, 4) * torch.tensor([8.0, 1.0, 1.0, 1.0])], -1)
    raw = torch.randn(6, 5)
    t, sp = torch.rand(6) * 20, torch.rand(6) * 5
    with torch.no_grad():
        p = m(x, u, raw, t, sp)
        pm = m(torch.flip(x, [-1]), MT.mirror_status(u), HM.mirror_raw(raw), t, sp)
        err = (pm - MT.mirror_plan(p)).abs().max().item()
        # memory matters: changing it changes the plan
        p2 = m(x, u, raw + 1.0, t, sp)
        xs = 0.5 * (x + torch.flip(x, [-1]))
        us = torch.tensor([[0, 1.0, 0, 0, 5.0, 0, 0.2, 0]]).repeat(6, 1)
        ps = m(xs, us, torch.zeros(6, 5), t, sp)
    assert err < 1e-5, err
    assert (p2 - p).abs().max() > 1e-4
    assert ps[..., 1].abs().max() < 1e-5 and ps[..., 2].abs().max() < 1e-5
    print(f"  oddness with heading memory {err:.1e}; symmetric scene + STRAIGHT + zero memory -> lateral output 0")


def test_hinge_and_pairwise():
    yl, ys, yr = torch.tensor([2.0, 1.5]), torch.tensor([0.0, 0.0]), torch.tensor([-2.0, -1.5])
    assert float(HM.command_order_hinge(yl, ys, yr)) == 0.0
    assert float(HM.command_order_hinge(yr, ys, yl)) > 3.0
    assert float(HM.command_order_hinge(ys, ys, ys)) == 3.0
    # mirror: swapping L/R and negating y keeps the hinge value
    a = float(HM.command_order_hinge(torch.tensor([1.0]), torch.tensor([0.2]), torch.tensor([-0.3])))
    b = float(HM.command_order_hinge(torch.tensor([0.3]), torch.tensor([-0.2]), torch.tensor([-1.0])))
    assert abs(a - b) < 1e-6
    po = torch.zeros(2, 8, 3)
    pp = po.clone()
    pp[:, 1, 1] = -1.0
    assert float(HM.pairwise_gain_loss(pp, po, pp, po)) == 0.0 and float(HM.pairwise_gain_loss(po, po, pp, po)) > 0.4
    print("  hinge zero when ordered by 1.5 m, positive otherwise, mirror-invariant; pairwise loss zero at the expert recovery")


def test_ground_degrade():
    try:
        import cv2  # noqa: F401
    except ImportError:
        print("  SKIP ground_degrade (cv2 absent)")
        return
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (256, 1024, 3), dtype=np.uint8)
    for k in HM.DROPOUTS:
        d = HM.ground_degrade(img, rng, k, 0.5)
        assert d.shape == img.shape and d.dtype == np.uint8 and np.array_equal(d[:128], img[:128]) and not np.array_equal(d[128:], img[128:])
    print("  road-cue dropout: 4 degradations change only the ground band")


def test_adapter_random_head():
    if not TRUNK.is_file():
        print("  SKIP adapter (trunk file absent)")
        return
    try:
        import timm  # noqa: F401
    except ImportError:
        print("  SKIP adapter (timm absent)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp)
        (cache / "weights" / "mirror_tied").mkdir(parents=True)
        (cache / "weights" / "heading_mem_d1").mkdir(parents=True)
        os.symlink(TRUNK, cache / "weights" / "mirror_tied" / "vit_small_patch14_dinov2.lvd142m.safetensors")
        torch.manual_seed(1)
        head = HM.HMHead()
        torch.save({"format": "heading_mem_d1-v1", "state_dict": head.state_dict(), "symmetric": True, "arm": "test",
                    "trunk": {"sha256": TRUNK_SHA256()}, "train": {"data": "random"},
                    "memory": {"prior_rate_rad_s": HM.PRIOR_RATE, "prior_cap_rad": HM.PRIOR_CAP, "prior_follow": HM.PRIOR_FOLLOW}},
                   cache / "weights" / "heading_mem_d1" / "head.pt")
        a = make_adapter("heading_mem_d1", cache)
        a.setup()
        a.load()
        rng = np.random.default_rng(0)
        fr = {c.name: rng.integers(0, 256, (c.height, c.width, 3), dtype=np.uint8) for c in a.spec.cams}
        fm = {k: np.ascontiguousarray(v) for k, v in {"cam_l0": fr["cam_r0"][:, ::-1], "cam_f0": fr["cam_f0"][:, ::-1],
                                                     "cam_r0": fr["cam_l0"][:, ::-1]}.items()}

        def ego(cmd, w, v=1.2):
            # history[-2][2] = remainder(yaw_prev - yaw_now) = -w * 0.5 s; the instantaneous can_bus rate is a decoy (ignored)
            return {"command": cmd, "velocity": [v, 0.0], "acceleration": [0.0, 0.0],
                    "history": [[0, 0, 0], [0, 0, 0], [0, 0, -w * HM.DT_CALL], [0, 0, 0]],
                    "can_bus_frames": [{"yaw_rate": 7.0}] * 4, "gravity": 3.71}

        worst = 0.0
        seq = [(S, 0.0)] * 3 + [(R, -0.03)] * 12 + [(S, 0.01)] * 4
        a2 = make_adapter("heading_mem_d1", cache)  # mirrored twin sequence on a fresh adapter
        a2.setup()
        a2.load()
        mc = {tuple(S): S, tuple(R): L, tuple(L): R}
        plans, plans_m = [], []
        for cmd, w in seq:
            plans.append(a.step([fr], ego(cmd, w)))
        for cmd, w in seq:
            plans_m.append(a2.step([fm], ego(mc[tuple(cmd)], -w)))
        for (p, e, _), (pm, em, _) in zip(plans, plans_m):
            worst = max(worst, (pm.trajectory - MT.mirror_plan(p.trajectory)).abs().max().item() / max(1.0, p.trajectory.abs().max().item()))
            assert e["heading_mem"]["yaw_rate_source"] == "history_dyaw"
        resets = [i for i, (p, e, _) in enumerate(plans) if e["heading_mem"]["reset"]]
        assert resets == [0, 3, 15], resets
        assert plans[0][0].trajectory.shape == (1, 8, 3)
        assert worst < 5e-4, worst  # B1 shows the same ~1.5e-4 residual: the bilinear 256x1024 -> 252x1008 resize is not exactly flip-commuting
        info = a.single()
        assert info["state"] == "loaded" and "heading_mem" in info
    print(f"  adapter (random head, real trunk): sequence oddness through camera mirroring {worst:.1e}; resets at calls {resets}; "
          "heading_mem logged per call")


def TRUNK_SHA256():
    return dict(registry.get("mirror_tied").weights[0].known_sha256)["vit_small_patch14_dinov2.lvd142m.safetensors"]


def main():
    tests = [test_registry_entry, test_memory_mirror_and_reset, test_bounded_prior_constant_right, test_perturb_memory,
             test_model_oddness_with_memory, test_hinge_and_pairwise, test_ground_degrade, test_adapter_random_head]
    for t in tests:
        t()
        print("OK", t.__name__)
    print(f"OK {len(tests)} tests")


if __name__ == "__main__":
    main()
