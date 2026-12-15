#!/usr/bin/env python3
"""CPU checks for B1 (mirror_tied_model.py, adapters/mirror_tied.py, probe_grid.py ROVER=...).

  PYTHONPATH=<timm safetensors> python gpu_jobs/mars-three/test_mirror_tied.py
  (the real trunk file cache/weights/mirror_tied/vit_small_patch14_dinov2.lvd142m.safetensors, 88 MB, enables the real-trunk tests)

Always: registry entry (ltfv7's cameras, 8 x 0.5 s, pinned trunk), the oddness property P(F S, M u) = M P(S, u) with a trunk that has a
built-in side bias (so the construction, not the trunk, does the work), exactly zero lateral / heading output for a left-right symmetric
scene with STRAIGHT and zero lateral state, the recovery-label construction, probe_grid.py's ROVER default. With the trunk: the real
DINOv2 trunk on the real stitch layout, the adapter end to end with a random head (oddness through camera mirroring l0 <-> r0), the
control arm is NOT odd, inputs are the stitch and the status only.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import mirror_tied_model as MT  # noqa: E402
import registry  # noqa: E402
from adapters.base import make_adapter  # noqa: E402

CACHE = JOB / "cache"
TRUNK = CACHE / "weights" / "mirror_tied" / "vit_small_patch14_dinov2.lvd142m.safetensors"


class FakeTrunk(torch.nn.Module):  # deliberately NOT flip-equivariant, with a built-in right bias
    def __init__(self):
        super().__init__()
        self.c = torch.nn.Conv2d(3, 384, 14, stride=14)
        self.bias = torch.nn.Parameter(torch.randn(384))

    def forward(self, x):
        z = torch.nn.functional.avg_pool2d(self.c(x), 2)
        return (z + self.bias[None, :, None, None]).flatten(2).transpose(1, 2)


def test_registry_entry():
    s, l = registry.get("mirror_tied"), registry.get("ltfv7")
    assert s.cams == l.cams and s.plan == l.plan and s.history_frames == 1 and s.route == "navsim4"
    assert not s.lidar and not s.route_target and not s.ego_can_bus and s.sub_hz == 0
    w = s.weights[0]
    assert w.kind == "url_file" and dict(w.known_sha256)[w.files[0]].startswith("04d27f34") and "4610ca14" in w.url


def test_oddness_by_construction():
    torch.manual_seed(0)
    m = MT.MirrorTied(FakeTrunk(), MT.Head()).eval()
    x = torch.rand(4, 3, 252, 1008)
    cmd = torch.eye(4)[torch.tensor([0, 1, 2, 2])]
    u = torch.cat([cmd, torch.rand(4, 4) * torch.tensor([8.0, 1.0, 1.0, 1.0])], -1)
    with torch.no_grad():
        p = m(x, u)
        pm = m(torch.flip(x, dims=[-1]), MT.mirror_status(u))
        err = (pm - MT.mirror_plan(p)).abs().max().item()
        g = m.head(m.trunk(x), u)
        gm = m.head(m.trunk(torch.flip(x, dims=[-1])), MT.mirror_status(u))
        raw_gap = (MT.mirror_plan(gm) - g).abs().max().item()
        xs = 0.5 * (x + torch.flip(x, dims=[-1]))
        us = torch.tensor([[0, 1, 0, 0, 5.0, 0, 0.2, 0]]).float().repeat(4, 1)
        ps = m(xs, us)
        ctl = MT.MirrorTied(m.trunk, m.head, symmetric=False).eval()
        ctl_err = (ctl(torch.flip(x, dims=[-1]), MT.mirror_status(u)) - MT.mirror_plan(ctl(x, u))).abs().max().item()
    assert err < 1e-5 and raw_gap > 1e-3 and ps[..., 1].abs().max() < 1e-5 and ps[..., 2].abs().max() < 1e-5 and ctl_err > 1e-3
    print(f"  oddness error {err:.1e}; unsymmetrised branch gap {raw_gap:.1e}; control arm gap {ctl_err:.1e}; symmetric STRAIGHT max |y| {ps[..., 1].abs().max():.1e}")


def test_mirror_helpers():
    u = torch.tensor([[1.0, 0, 0, 0, 5.0, 0.3, 1.0, -0.4]])
    assert torch.allclose(MT.mirror_status(u), torch.tensor([[0.0, 0.0, 1.0, 0.0, 5.0, -0.3, 1.0, 0.4]]))
    assert torch.equal(MT.mirror_status(MT.mirror_status(u)), u)
    p = torch.rand(2, 8, 3)
    assert torch.equal(MT.mirror_plan(MT.mirror_plan(p)), p)
    # the same helpers as the repo's mirror_avg.py (command order L S R U, vy / ay negated, y / heading negated)
    import mirror_avg

    ego = {"command": [1.0, 0.0, 0.0, 0.0], "velocity": [5.0, 0.3], "acceleration": [1.0, -0.4]}
    me = mirror_avg.mirror_ego(ego)
    assert list(me["command"]) == [0.0, 0.0, 1.0, 0.0] and me["velocity"][1] == -0.3 and me["acceleration"][1] == 0.4
    traj = torch.rand(1, 8, 3)
    assert torch.equal(mirror_avg.mirror_plan(traj), MT.mirror_plan(traj))


def test_recovery_target():
    pl = torch.tensor([[2.5 * (k + 1), 0.05 * (k + 1) ** 2, 0.04 * (k + 1)] for k in range(8)])
    assert (MT.perturb_target(pl, 0.5, 0.0, 0.0) - pl).abs().max() < 1e-6
    a = MT.perturb_target(pl, 0.5, 0.03, 0.8)
    b = MT.perturb_target(MT.mirror_plan(pl), 0.5, -0.03, -0.8)
    assert (b - MT.mirror_plan(a)).abs().max() < 1e-6
    far = MT.perturb_target(torch.stack([torch.arange(1, 9) * 2.5, torch.zeros(8), torch.zeros(8)], -1), 0.5, 0.0, 1.0)
    assert far[0, 1] > -0.1 and abs(far[-1, 1] + 1.0) < 1e-6  # 1 m left of a straight road: steer right, converge to -1


def test_probe_grid_rover_env():
    code = "import sys; sys.path.insert(0, %r); import probe_grid as p; print(p.ROVER, p.HYDRA_DEFAULT)" % str(JOB)
    env = {k: v for k, v in os.environ.items() if k != "ROVER"}
    assert subprocess.check_output([sys.executable, "-c", code], env=env, text=True).split()[-2:] == ["hydra_mdp", "True"]
    env["ROVER"] = "mirror_tied"
    assert subprocess.check_output([sys.executable, "-c", code], env=env, text=True).split()[-2:] == ["mirror_tied", "False"]


def _write_head(cache: Path, symmetric: bool, name: str = "head.pt"):
    torch.manual_seed(1)
    head = MT.Head()
    (cache / "weights" / "mirror_tied").mkdir(parents=True, exist_ok=True)
    torch.save({"format": "mirror_tied-v1", "state_dict": head.state_dict(), "symmetric": symmetric, "arm": "test",
                "trunk": {"sha256": registry_trunk_sha()}, "train": {"data": "random"}}, cache / "weights" / "mirror_tied" / name)


def registry_trunk_sha() -> str:
    return dict(registry.get("mirror_tied").weights[0].known_sha256)["vit_small_patch14_dinov2.lvd142m.safetensors"]


def test_real_trunk_and_adapter():
    if not TRUNK.is_file():
        print("  SKIP real trunk (cache/weights/mirror_tied/vit_small_patch14_dinov2.lvd142m.safetensors)")
        return
    trunk = MT.Dinov2Trunk(str(TRUNK))
    x = torch.rand(1, 3, 252, 1008)
    with torch.no_grad():
        t = trunk(x)
    assert t.shape == (1, 324, 384) and torch.isfinite(t).all()
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp)
        (cache / "weights" / "mirror_tied").mkdir(parents=True)
        os.symlink(TRUNK, cache / "weights" / "mirror_tied" / TRUNK.name)
        _write_head(cache, True)
        _write_head(cache, False, "head_control.pt")
        a = make_adapter("mirror_tied", cache)
        a.setup()
        a.load()
        rng = np.random.default_rng(0)
        fr = {c.name: rng.integers(0, 256, (c.height, c.width, 3), dtype=np.uint8) for c in a.spec.cams}
        ego = {"command": [0.0, 0.0, 1.0, 0.0], "velocity": [4.0, 0.2], "acceleration": [0.5, -0.1]}
        inputs = a.preprocess([fr], ego)
        assert set(inputs) == {"stitch", "status"} and inputs["stitch"].shape == (1, 3, 256, 1024) and inputs["status"].shape == (1, 8)
        import adapters.ltfv7 as L7
        l7 = make_adapter("ltfv7", cache).preprocess([fr], ego)
        assert torch.equal(inputs["stitch"], l7["camera_feature"]) and torch.equal(inputs["status"], l7["status_feature"])  # ltfv7's inputs
        plan, extra, rec = a.step([fr], ego)
        assert plan.trajectory.shape == (1, 8, 3) and plan.dt == 0.5 and extra["mirror_tied"] is True
        # mirror the rendered scene: flip every camera and swap l0 / r0 (the crops are symmetric), mirror the status
        fm = {"cam_l0": fr["cam_r0"][:, ::-1], "cam_f0": fr["cam_f0"][:, ::-1], "cam_r0": fr["cam_l0"][:, ::-1]}
        egm = {"command": [1.0, 0.0, 0.0, 0.0], "velocity": [4.0, -0.2], "acceleration": [0.5, 0.1]}
        plan_m, _e, _r = a.step([{k: np.ascontiguousarray(v) for k, v in fm.items()}], egm)
        err = (plan_m.trajectory - MT.mirror_plan(plan.trajectory)).abs().max().item()
        scale = plan.trajectory.abs().max().item()
        assert err < 1e-4 * max(scale, 1.0), (err, scale)
        os.environ["MIRROR_TIED_HEAD"] = "head_control.pt"
        try:
            c = make_adapter("mirror_tied", cache)
            c.setup()
            c.load()
            assert c.info["symmetric"] is False
            p1, _, _ = c.step([fr], ego)
            p2, _, _ = c.step([{k: np.ascontiguousarray(v) for k, v in fm.items()}], egm)
            assert (p2.trajectory - MT.mirror_plan(p1.trajectory)).abs().max().item() > 1e-4  # the control is not odd
        finally:
            os.environ.pop("MIRROR_TIED_HEAD")
    print(f"  real DINOv2 trunk: 324 x 384 tokens; adapter oddness through camera mirroring {err:.1e}; the control arm is not odd")


def main():
    for t in [test_registry_entry, test_oddness_by_construction, test_mirror_helpers, test_recovery_target, test_probe_grid_rover_env,
              test_real_trunk_and_adapter]:
        t()
        print("OK", t.__name__)
    print("OK 6 tests")


if __name__ == "__main__":
    main()
