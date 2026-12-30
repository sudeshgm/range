"""Gate 0 CPU tests for ELR v1 (r23_ego_lifted_resnet_planner_v1_20261230.md)."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

JOB = Path(__file__).resolve().parent
KDIR = JOB / "kaggle_b2_v6" / "kernel_elr_v1"
for _p in (JOB, JOB / "adapters", KDIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mirror_tied_model as MT
import registry
import visual_elr_model as ELR
from adapters.visual_elr import VisualElrAdapter


def test_grid_and_param_counts():
    assert tuple(ELR.SAMPLE_GRID.shape) == (1, 33, 25, 2)
    assert tuple(ELR.VIS_MASK.shape) == (1, 1, 33, 25)
    assert round(ELR.GRID_VISIBLE_FRAC, 4) == 0.7842

    # Sampling-grid mirror symmetry: flipping lateral index negates gx and preserves gy
    m = ELR.SAMPLE_GRID[0]
    flip_cols = torch.flip(m, dims=[1])
    gx_res = float((m[..., 0] + flip_cols[..., 0]).abs().max())
    gy_res = float((m[..., 1] - flip_cols[..., 1]).abs().max())
    assert gx_res == 0.0
    assert gy_res == 0.0

    model = ELR.VisualElr(pretrained=False)
    total = sum(p.numel() for p in model.parameters())
    enc = sum(p.numel() for p in model.enc.parameters())
    rest = total - enc
    assert total == 1_473_899
    assert enc == 1_347_904
    assert rest == 125_995


def test_forward_oddness_and_zero_init_cmd_bias():
    torch.manual_seed(0)
    model = ELR.VisualElr(pretrained=False).eval()
    x = torch.randn(2, 3, 256, 1024)
    u_s = torch.tensor([
        [0.0, 1.0, 0.0, 0.0, 4.0, 0.2, 0.5, -0.3],
        [0.0, 1.0, 0.0, 0.0, 6.0, -0.1, -0.4, 0.2],
    ])
    u_r = u_s.clone(); u_r[:, :4] = torch.tensor([0.0, 0.0, 1.0, 0.0])
    u_l = u_s.clone(); u_l[:, :4] = torch.tensor([1.0, 0.0, 0.0, 0.0])

    with torch.no_grad():
        p_s = model(x, u_s)
        p_r = model(x, u_r)
        p_l = model(x, u_l)
    assert tuple(p_s.shape) == (2, 8, 3)
    assert torch.isfinite(p_s).all()
    assert float((p_r - p_s).abs().max()) == 0.0
    assert float((p_l - p_s).abs().max()) == 0.0

    # Randomize curv and cmd_bias weights to verify mirror oddness holds for arbitrary weights
    with torch.no_grad():
        model.curv.weight.normal_(0.0, 0.1)
        model.curv.bias.normal_(0.0, 0.05)
        model.cmd_bias[-1].weight.normal_(0.0, 0.2)
        model.cmd_bias[-1].bias.normal_(0.0, 0.1)
        pa = model(x, u_l)
        pb = model(torch.flip(x, dims=[-1]), MT.mirror_status(u_l))
    odd = float((pb - MT.mirror_plan(pa)).abs().max())
    assert odd == 0.0, f"expected exact 0.0 oddness, got {odd}"

    # Verify use_bias=False removes command effect completely
    with torch.no_grad():
        p_r_nb = model(x, u_r, use_bias=False)
        p_s_nb = model(x, u_s, use_bias=False)
    assert float((p_r_nb - p_s_nb).abs().max()) == 0.0


def test_prototype_parity():
    proto_path = Path("/workspace/idea_creator/research/range_iter/audit_r23/elr_proto.py")
    if not proto_path.is_file():
        pytest.skip("prototype file not present")
    spec = importlib.util.spec_from_file_location("elr_proto_ref", proto_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    torch.manual_seed(7)
    proto = mod.ELR(pretrained=False).eval()
    prod = ELR.VisualElr(pretrained=False).eval()
    prod.load_state_dict(proto.state_dict(), strict=True)

    x = torch.randn(2, 3, 256, 1024)
    u = torch.tensor([
        [1.0, 0.0, 0.0, 0.0, 4.5, 0.2, 0.3, -0.2],
        [0.0, 0.0, 1.0, 0.0, 3.0, -0.1, 0.0, 0.4],
    ])
    with torch.no_grad():
        proto.curv.weight.normal_(0.0, 0.05)
        proto.cmd_bias[-1].weight.normal_(0.0, 0.1)
        prod.load_state_dict(proto.state_dict(), strict=True)
        p_proto, ds_p, kap_p, ramp_p = proto(x, u)
        p_prod, ds_d, kap_d, ramp_d = prod.forward_with_parts(x, u)
    assert float((p_proto - p_prod).abs().max()) < 1e-6
    assert float((ds_p - ds_d).abs().max()) < 1e-6
    assert float((kap_p - kap_d).abs().max()) < 1e-6
    assert float((ramp_p - ramp_d).abs().max()) < 1e-6


def test_pretrained_load_and_finite_gradients():
    model = ELR.VisualElr(pretrained=True).train()
    x = torch.randn(2, 3, 256, 1024)
    u = torch.tensor([
        [1.0, 0.0, 0.0, 0.0, 4.0, 0.1, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 5.0, -0.1, 0.0, 0.0],
    ])
    p, ds, kap, ramp = model.forward_with_parts(x, u)
    loss = p.pow(2).mean() + kap.pow(2).mean() + ramp.pow(2).mean() + ds.pow(2).mean()
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"missing grad on {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite grad on {name}"


def test_adapter_and_infer_path(tmp_path: Path):
    assert "visual_elr" in registry.ROVERS
    import infer
    assert "visual_elr" in infer.DEFAULT_ROVERS

    model = ELR.VisualElr(pretrained=False).eval()
    ckpt_path = tmp_path / "head_ELRv1.pt"
    torch.save({
        "format": ELR.HEAD_FORMAT,
        "arm": ELR.ARM,
        "symmetric": True,
        "encoder_model": ELR.ENCODER_MODEL,
        "input_zoom": 1.00,
        "train_zoom": 1.00,
        "mask_accel": True,
        "teacher": None,
        "distillation": False,
        "torch_version": str(torch.__version__),
        "state_dict": model.state_dict(),
    }, ckpt_path)

    old_env = os.environ.get("VISUAL_ELR_HEAD")
    os.environ["VISUAL_ELR_HEAD"] = str(ckpt_path)
    try:
        ad = VisualElrAdapter(registry.get("visual_elr"), tmp_path)
        res = ad.single()
        assert res["state"] == "loaded"
        assert res["poses"] == 8
        assert res["param_count"] == 1_473_899
        assert res["format"] == "visual_elr-v1"
        assert len(res["command"]) == 3
        assert all(np.isfinite(res["first_pose"]))
    finally:
        if old_env is None:
            os.environ.pop("VISUAL_ELR_HEAD", None)
        else:
            os.environ["VISUAL_ELR_HEAD"] = old_env


def test_fake_training_smoke_and_epoch_autodrop(tmp_path: Path):
    import train_elr_v1 as TE

    class DummyLoader:
        def __init__(self):
            rng = np.random.default_rng(123)
            self.imgs = {i: rng.integers(0, 255, (256, 1024, 3), dtype=np.uint8) for i in range(20)}

        def batch(self, fids, view_lists):
            return [[self.imgs[int(f)] for _ in vl] for f, vl in zip(fids, view_lists)]

    # Build a small synthetic ViewTable: 8 train rows (4 clean + 4 dyaw) and 4 moving held rows (2 clean + 2 dyaw)
    vt = TE.ViewTable(12)
    y_straight = np.stack([np.linspace(2.0, 16.0, 8), np.zeros(8), np.zeros(8)], -1).astype(np.float32)
    y_right = np.stack([np.linspace(2.0, 16.0, 8), -np.linspace(0.1, 3.0, 8), -np.linspace(0.02, 0.25, 8)], -1).astype(np.float32)
    u_s = np.array([0.0, 1.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0], dtype=np.float32)
    u_r = np.array([0.0, 0.0, 1.0, 0.0, 4.0, 0.0, 0.0, 0.0], dtype=np.float32)
    for fid in range(4):
        u_row = u_s if fid < 2 else u_r
        y_row = y_straight if fid < 2 else y_right
        vt.add(u_row, y_row, 0, 0, fid, 1, 1, 0.0, 0.0)
        vt.add(u_row, y_row, 1, 0, fid, 1, 1, float(np.radians(5.0 if fid % 2 == 0 else -10.0)), 0.0)
    for fid in (10, 11):
        vt.add(u_s, y_straight, 0, 1, fid, 1, 1, 0.0, 0.0)
        vt.add(u_s, y_straight, 1, 1, fid, 1, 1, float(np.radians(5.0)), 0.0)

    d = vt.tensors()
    d, drop_info = TE.drop_pure_dlat_rows(d)
    assert drop_info["remaining_dlat_rows"] == 0
    d["_loader"] = DummyLoader()

    old_work, old_micro, old_tsteps, old_cap = TE.WORK, TE.MICRO, TE.TIMING_STEPS, TE.HARD_CAP_MIN
    TE.WORK = tmp_path / "out"
    TE.WORK.mkdir(parents=True, exist_ok=True)
    TE.MICRO = 4
    TE.TIMING_STEPS = 2
    TE.HARD_CAP_MIN = 0.01  # small enough that 6 epochs projects > cap, forcing auto-drop 6 -> 4!
    # Keep check_budget from aborting at epoch 0 by setting T0 = now
    TE.T0 = __import__("time").time()
    try:
        model = ELR.VisualElr(pretrained=False)
        # Verify auto-drop triggers when projected_total > HARD_CAP_MIN (use stop_after=1 so test is fast!)
        saved_eps = []
        hist, info, best = TE.train(
            model, d, d["_loader"], "cpu", epochs=6, seed=623,
            on_epoch_end=lambda st: saved_eps.append(st["epoch"]),
            stop_after=1,
        )
        assert len(hist) == 1
        assert saved_eps == [1]
        assert info["timing"]["measured_s_per_step"] > 0
        assert info["timing"]["dropped_to_fallback_epochs"] is True
        assert info["epochs"] == 4
        assert hist[0]["held_report"]["b1_loss_final"] is not None
        assert hist[0]["held_report"]["held_recovery_heading_per_deg_1s"] is not None

        # Verify checkpoint save + weights_only=True load + precheck --skip-renders
        ckpt_path = TE.WORK / "head_ELRv1.pt"
        TE.save_checkpoint(
            ckpt_path, model, {"encoder_model": ELR.ENCODER_MODEL},
            {"shards": [146]},
            {**info, "epochs": 4, "selected_epoch": 1, "pure_dlat_drop": drop_info,
             "held_report_selected": {**hist[0]["held_report"], "held_recovery_heading_per_deg_1s": 0.50}},
        )
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        assert ck["format"] == "visual_elr-v1"
        assert ck["torch_version"] == str(torch.__version__)
        assert ck["param_count"] == 1_473_899

        r = subprocess.run(
            [sys.executable, str(KDIR / "cpu_precheck_elr_v1.py"), "--head", str(ckpt_path), "--skip-renders"],
            capture_output=True, text=True, check=False,
        )
        assert r.returncode == 0, f"precheck failed rc={r.returncode}\n{r.stdout}\n{r.stderr}"
        rep = json.loads(r.stdout)
        assert rep["verdict"] == "PASS"
    finally:
        TE.WORK, TE.MICRO, TE.TIMING_STEPS, TE.HARD_CAP_MIN = old_work, old_micro, old_tsteps, old_cap


def test_launch_rule(tmp_path: Path):
    import launch_rule_elr_v1 as LR

    g = tmp_path / "gates.json"
    p = tmp_path / "precheck.json"
    p.write_text(json.dumps({"verdict": "PASS"}))
    g.write_text(json.dumps({
        "any_kill": False, "n_pass": 5, "failed_gates": ["g2_lat+", "g6_speed"],
        "gates": {"g4_straight": {"pass": True}, "g5_right": {"pass": True}, "g7_kink": {"pass": True}},
    }))
    assert LR.evaluate_launch(g, p)["launch_ok"] is True

    g.write_text(json.dumps({
        "any_kill": False, "n_pass": 6, "failed_gates": ["g4_straight"],
        "gates": {"g4_straight": {"pass": False}, "g5_right": {"pass": True}, "g7_kink": {"pass": True}},
    }))
    assert LR.evaluate_launch(g, p)["launch_ok"] is False
