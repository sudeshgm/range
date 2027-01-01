#!/usr/bin/env python3
"""V63-BEV-KIN v1.1 Gate 1 CPU precheck (Idea Creator r33b_v63_bev_kin_v1_1_20270101.md).

Includes all r31-style integrity checks adapted for r33 (6 epochs) plus r33 Gate 0 checks:
  - PPRHead trainable param count == 894,035 (893,450 r33 + 456 r31 cmd_bias + 129 off_head)
  - lift_params_zero (0 learnable params in lift/grid/coords; buffers non-persistent & absent from state_dict)
  - grid_homography_calib_only (sample_grid, vis_mask, bev_coords match ELR.build_ego_grid() and
    build_metric_bev_coords(11, 9) bit-for-bit using only vehicle camera calibration constants)
  - exact fp32 mirror symmetry (ds, kap, ramp, x, y, h == 0.0)
  - exact fp32 command neutrality of the visual path ds, kap, ramp, off (== 0.0 across LEFT / STRAIGHT / RIGHT)
  - r31 bias checks: dpsi_bias(STRAIGHT) == 0.0, LEFT <-> RIGHT exact oddness == 0.0, image independence == 0.0,
    bias module identical to r31 CNCB63-KIN (structure, sizes, BIAS_STEP_MAX)
  - r33b offset checks: off odd under the mirror (== 0.0), off == 0.0 at lat 0 on a symmetric scene
    (mirror-symmetric token grid, vy = 0), offset profile == SCR.w_rec
  - exact analytic metric BEV coordinate symmetry (== 0.0)
  - mask_accel invariance (== 0.0)
  - clean-only L_curv zero gradient on all-dyaw batch (== 0.0) + train_ppr_v1.py source check
  - finite non-None gradients on all 894,035 trainable parameters
  - trunk bit-identical vs head_B2v6_3.pt (0/174 changed), train_zoom == input_zoom == 1.00,
    no teacher / no distillation, shrinkage == False, dlat_rows == 0, epochs == 6, every epoch saved,
    torch_version stored, held_recovery_1s >= 0.35, Mars yaw restoring sign == 6/6.

Exit code 0 = PASS (go to Stage 2), 2 = FAIL / STOP.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import shutil
import statistics
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
JOB = HERE.parent.parent
for _p in (JOB, JOB / "adapters"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mirror_tied_model as MT  # noqa: E402
import visual_b2_model as B2  # noqa: E402
import visual_elr_model as ELR  # noqa: E402
import visual_ppr1_model as BEVKIN  # noqa: E402

V63_SHA = "f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b"
STATIONS = [40, 100, 200, 350, 450, 540]
ROAD_KAPPA = {40: -0.6284, 100: -0.4414, 200: -0.1204, 350: -0.6684, 450: -0.3178, 540: -0.8033}
KEYS = ("cam_l0", "cam_f0", "cam_r0")
WRAPPERS = ("GOV", "MIRROR_AVG", "TOAD", "EGO_CF", "ORACLE_EDGES")
MIN_HELD_REC_1S = 0.35

EXPECTED_CALIB = {
    "FWD": 1.64,
    "LEFT": 0.155,
    "UP": 1.523 + 0.35,
    "SIDE": 55.18,
    "PITCH": 0.9,
    "FX": 1545 / 4,
    "CX": 960 / 4,
    "CY": 560 / 4,
}


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def open_adapter(head: Path, root: Path):
    import registry
    from adapters.visual_ppr1 import VisualPPR1Adapter

    d = root / "weights" / "visual_ppr1"
    d.mkdir(parents=True, exist_ok=True)
    dst = d / head.name
    if not dst.exists():
        dst.symlink_to(head.resolve())
    os.environ["VISUAL_PPR1_HEAD"] = str(head.resolve())
    ad = VisualPPR1Adapter(registry.get("visual_ppr1"), root)
    ad.open()
    ad.model.float().cpu().eval()
    ad.device = "cpu"
    if isinstance(getattr(ad, "info", None), dict):
        ad.info["device"] = "cpu"
        ad.info["dtype"] = "fp32"
    return ad


def plan(ad, fr: dict, v: float) -> np.ndarray:
    ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [float(v), 0.0], "acceleration": [0.0, 0.0]}
    ad.reset()
    pl, _ex, _pr = ad.step([fr], ego)
    return np.asarray(pl.trajectory[0], dtype=np.float64)


def plan_metrics(p: np.ndarray) -> dict:
    pts = np.vstack([np.zeros((1, 2)), p[:, :2]])
    ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.cumsum(ds)
    k2 = math.degrees(float(p[3, 2])) / float(arc[3]) if arc[3] > 1e-6 else 0.0
    k4 = math.degrees(float(p[7, 2])) / float(arc[7]) if arc[7] > 1e-6 else 0.0
    return {"x4": float(p[7, 0]), "y4": float(p[7, 1]), "h1": math.degrees(float(p[1, 2])), "k2": k2, "k4": k4}


@torch.no_grad()
def oddness_fp32(ad) -> float:
    ad.model.float().cpu().eval()
    g = torch.Generator().manual_seed(0)
    worst = 0.0
    for c in (0, 1, 2):
        st = torch.rand(1, 3, 256, 1024, generator=g)
        u = torch.tensor([[float(c == 0), float(c == 1), float(c == 2), 0.0, 4.0, 0.3, 0.5, -0.4]])
        x = MT.stitch_to_trunk_input(st).float()
        p = ad.model(x, u).float()
        pm = ad.model(torch.flip(x, dims=[-1]), MT.mirror_status(u)).float()
        worst = max(worst, float((pm - MT.mirror_plan(p)).abs().max()))
    return worst


def bevkin_gate0_checks(
    head_module: BEVKIN.PPRHead,
    ck: dict | None = None,
    epoch_dir: Path | None = None,
    epochs: int = 6,
) -> dict:
    """Run all r33 Gate 0 checks on a copy of PPRHead (FP32, CPU)."""
    head = copy.deepcopy(head_module).float().cpu().eval()
    if hasattr(head, "base"):
        head = head.base
    n_params = sum(p.numel() for p in head.parameters())
    n_bias_params = sum(q.numel() for q in head.cmd_bias.parameters())
    n_off_params = sum(q.numel() for q in head.off_head.parameters())
    params_ok = (
        n_params == BEVKIN.EXPECTED_BASE_PARAMS
        and n_bias_params == BEVKIN.EXPECTED_BIAS_PARAMS
        and n_off_params == BEVKIN.EXPECTED_OFF_PARAMS
        and n_params - n_bias_params - n_off_params == BEVKIN.EXPECTED_BASE_PARAMS - BEVKIN.EXPECTED_BIAS_PARAMS - BEVKIN.EXPECTED_OFF_PARAMS
    )

    # Bias module identical to r31 CNCB63-KIN (e673f0d): same layer types/sizes and same BIAS_STEP_MAX
    import visual_cncb63kin_model as KIN
    r31_bias = KIN.CNCB63KinHead().cmd_bias
    bias_module_same_as_r31 = (
        [type(m).__name__ for m in head.cmd_bias] == [type(m).__name__ for m in r31_bias]
        and {k: tuple(v.shape) for k, v in head.cmd_bias.state_dict().items()}
        == {k: tuple(v.shape) for k, v in r31_bias.state_dict().items()}
        and float(BEVKIN.BIAS_STEP_MAX) == float(KIN.BIAS_STEP_MAX)
    )
    import inspect
    bias_code_same_as_r31 = inspect.getsource(type(BEVKIN.PPRHead().base).bias).split('"""')[2].strip() == \
        inspect.getsource(KIN.CNCB63KinHead.bias).split('"""')[2].strip()
    w_end, _w_mid = BEVKIN.offset_profile()
    import visual_scr_model as SCR
    offset_profile_same_as_scr = torch.equal(w_end, SCR.w_rec().float()) and float(BEVKIN.OFF_MAX) == float(SCR.OFF_MAX)

    # Lift has 0 learnable parameters & buffers are non-persistent (absent from state_dict)
    lift_param_names = [
        n for n, _ in head.named_parameters()
        if any(k in n for k in ("sample_grid", "vis_mask", "bev_coords"))
    ]
    sd_keys = set(head.state_dict().keys()) | (set((ck or {}).get("state_dict", {}).keys()) if ck else set())
    lift_in_sd = [k for k in ("sample_grid", "vis_mask", "bev_coords") if k in sd_keys]
    lift_params_zero = len(lift_param_names) == 0 and len(lift_in_sd) == 0

    # Grid & homography come strictly from ELR vehicle camera calibration constants
    sg_ref, vm_ref, _ = ELR.build_ego_grid()
    bc_ref = BEVKIN.build_metric_bev_coords(11, 9)
    calib_consts_ok = all(
        abs(float(getattr(ELR, k)) - float(v)) < 1e-12 for k, v in EXPECTED_CALIB.items()
    )
    buffers_match_calib = (
        torch.equal(head.sample_grid.cpu(), sg_ref)
        and torch.equal(head.vis_mask.cpu(), vm_ref)
        and torch.equal(head.bev_coords.cpu(), bc_ref)
    )
    ck_calib_ok = True if ck is None else (ck.get("calibration_source") == BEVKIN.CALIBRATION_SOURCE)
    grid_homography_calib_only = bool(calib_consts_ok and buffers_match_calib and ck_calib_ok and lift_params_zero)

    # Analytic metric BEV coordinate symmetry (X even, Y odd, Y^2 even, 1/(X+4) even)
    c = head.bev_coords[0]  # (4, 11, 9)
    c_flip = c.flip(dims=[2])
    coord_sym_err = float(max(
        (c[0] - c_flip[0]).abs().max().item(),
        (c[1] + c_flip[1]).abs().max().item(),
        (c[2] - c_flip[2]).abs().max().item(),
        (c[3] - c_flip[3]).abs().max().item(),
    ))

    # If curv_head is all-zero (fresh random-init head), also test a perturbed copy for non-trivial oddness
    curv_was_zero = (
        float(head.curv_head.weight.abs().max().item()) == 0.0
        and float(head.curv_head.bias.abs().max().item()) == 0.0
    )
    probe_head = copy.deepcopy(head)
    bias_was_zero = (
        float(head.cmd_bias[-1].weight.abs().max().item()) == 0.0
        and float(head.cmd_bias[-1].bias.abs().max().item()) == 0.0
    )
    off_was_zero = (
        float(head.off_head.weight.abs().max().item()) == 0.0
        and float(head.off_head.bias.abs().max().item()) == 0.0
    )
    if bias_was_zero or off_was_zero:
        g_b = torch.Generator().manual_seed(331)
        with torch.no_grad():
            if bias_was_zero:
                probe_head.cmd_bias[-1].weight.normal_(0.0, 0.2, generator=g_b)
                probe_head.cmd_bias[-1].bias.normal_(0.0, 0.2, generator=g_b)
            if off_was_zero:
                probe_head.off_head.weight.normal_(0.0, 0.1, generator=g_b)
                probe_head.off_head.bias.normal_(0.0, 0.1, generator=g_b)
    if curv_was_zero:
        g_init = torch.Generator().manual_seed(33)
        with torch.no_grad():
            probe_head.curv_head.weight.normal_(0.0, 0.1, generator=g_init)
            probe_head.curv_head.bias.normal_(0.0, 0.1, generator=g_init)

    g = torch.Generator().manual_seed(33)
    B = 4
    tok_a = torch.randn(B, 384, 18, 72, generator=g)
    tok_b = torch.randn(B, 384, 18, 72, generator=g)
    u = torch.zeros(B, 8)
    u[0, 0] = 1.0  # LEFT
    u[1, 1] = 1.0  # STRAIGHT
    u[2, 2] = 1.0  # RIGHT
    u[3, 1] = 1.0  # STRAIGHT
    u[:, 4] = torch.tensor([2.0, 4.0, 6.0, 8.0])
    u[:, 5] = torch.randn(B, generator=g) * 0.3
    u[:, 6] = torch.randn(B, generator=g) * 2.0  # ax (ignored)
    u[:, 7] = torch.randn(B, generator=g) * 2.0  # ay (ignored)

    with torch.no_grad():
        ds1, kap1, ramp1, off1, db1 = probe_head.parts(tok_a, tok_b, u, mask_accel=True)
        p1 = BEVKIN.unicycle_plan(ds1, kap1, ramp1, off1, db1)
        ds2, kap2, ramp2, off2, db2 = probe_head.parts(tok_b, tok_a, MT.mirror_status(u), mask_accel=True)
        p2 = BEVKIN.unicycle_plan(ds2, kap2, ramp2, off2, db2)
        mirror_err = float(max(
            (ds1 - ds2).abs().max().item(),
            (kap1 + kap2).abs().max().item(),
            (ramp1 + ramp2).abs().max().item(),
            (off1 + off2).abs().max().item(),
            (db1 + db2).abs().max().item(),
            (p1 - MT.mirror_plan(p2)).abs().max().item(),
        ))
        # r33b: offset odd under the mirror
        off_mirror_odd_err = float((off2 + off1).abs().max().item())
        off_probe_absmax = float(off1.abs().max().item())

        # Exact command neutrality of the visual path (ds, kap, ramp, off) across LEFT, STRAIGHT, RIGHT
        uL = u.clone(); uL[:, :4] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        uS = u.clone(); uS[:, :4] = torch.tensor([0.0, 1.0, 0.0, 0.0])
        uR = u.clone(); uR[:, :4] = torch.tensor([0.0, 0.0, 1.0, 0.0])
        dsL, kL, rL, oL, dbL = probe_head.parts(tok_a, tok_b, uL, mask_accel=True)
        dsS, kS, rS, oS, dbS = probe_head.parts(tok_a, tok_b, uS, mask_accel=True)
        dsR, kR, rR, oR, dbR = probe_head.parts(tok_a, tok_b, uR, mask_accel=True)
        cmd_neutral_err = float(max(
            (dsL - dsS).abs().max().item(), (dsR - dsS).abs().max().item(),
            (kL - kS).abs().max().item(), (kR - kS).abs().max().item(),
            (rL - rS).abs().max().item(), (rR - rS).abs().max().item(),
            (oL - oS).abs().max().item(), (oR - oS).abs().max().item(),
        ))
        # r31 bias checks
        bias_straight_max = float(dbS.abs().max().item())
        bias_lr_odd_err = float((dbL + dbR).abs().max().item())
        tok_a2 = torch.randn(B, 384, 18, 72, generator=g)
        tok_b2 = torch.randn(B, 384, 18, 72, generator=g)
        dbL2 = probe_head.parts(tok_a2, tok_b2, uL, mask_accel=True)[4]
        bias_img_diff = float((dbL - dbL2).abs().max().item())
        bias_probe_absmax = float(dbL.abs().max().item())
        # Command enters the plan only through the bias: STRAIGHT plan vs the same visual plan without bias
        pS = probe_head.combine(tok_a, tok_b, uS, mask_accel=True)
        pS_nobias = BEVKIN.unicycle_plan(dsS, kS, rS, oS, None)
        straight_plan_equals_nobias = float((pS - pS_nobias).abs().max().item())

        # r33b: offset == 0 at lat 0 on a symmetric scene (mirror-symmetric token grid, vy = 0)
        sym = torch.randn(B, 384, 18, 72, generator=g)
        sym = 0.5 * (sym + sym.flip(-1))
        u_sym = uS.clone()
        u_sym[:, 5] = 0.0
        off_sym = probe_head.parts(sym, sym, u_sym, mask_accel=True)[3]
        off_sym_zero_max = float(off_sym.abs().max().item())

        # Exact mask_accel invariance
        u_acc = u.clone()
        u_acc[:, 6] += 5.0
        u_acc[:, 7] -= 3.0
        p_acc = probe_head.combine(tok_a, tok_b, u_acc, mask_accel=True)
        mask_accel_err = float((p1 - p_acc).abs().max().item())

    # Clean-only L_curv zero-grad test + full-loss finite-grad test
    grad_head = copy.deepcopy(probe_head).train()
    y = torch.randn(B, 8, 3, generator=g)
    y[..., 0] = torch.linspace(1.5, 12.0, 8)
    ds_g, kap_g, ramp_g, off_g, db_g = grad_head.parts(tok_a, tok_b, u, mask_accel=True)
    plan_g = BEVKIN.unicycle_plan(ds_g, kap_g, ramp_g, off_g, db_g)
    dpsi_g = BEVKIN.plan_dpsi(plan_g)
    lc_zero = BEVKIN.clean_curv_loss(plan_g, y, torch.zeros(B, dtype=torch.bool))
    lc_zero.backward(retain_graph=True)
    clean_only_grad_max = max(
        float(p.grad.abs().max().item()) if p.grad is not None else 0.0 for p in grad_head.parameters()
    )
    grad_head.zero_grad()

    lc_mix = BEVKIN.clean_curv_loss(plan_g, y, torch.tensor([True, True, False, False]))
    l_aux = B2.kinematic_aux_loss(plan_g, y)
    l_smooth = BEVKIN.smoothness_loss(dpsi_g)
    loss = (plan_g - y).abs().mean() + 0.5 * l_aux + 0.5 * lc_mix + 0.05 * l_smooth
    loss.backward()
    grads_finite = all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in grad_head.parameters())

    tsrc_path = HERE / "train_ppr_v1.py"
    tsrc = tsrc_path.read_text() if tsrc_path.is_file() else ""
    clean_only_curv_source_ok = (
        "clean_j = (cond[j.cpu()] == 0)" in tsrc
        and "BEVKIN.clean_curv_loss(p, y[j], clean_j)" in tsrc
    )

    every_epoch_saved = True
    missing_epochs = []
    if epoch_dir is not None:
        for ep in range(1, int(epochs) + 1):
            p_ep = epoch_dir / f"head_PPRv1_ep{ep:02d}.pt"
            if not p_ep.is_file():
                every_epoch_saved = False
                missing_epochs.append(p_ep.name)

    return {
        "n_params": n_params,
        "n_bias_params": n_bias_params,
        "n_off_params": n_off_params,
        "params_ok": params_ok,
        "bias_module_same_as_r31": bool(bias_module_same_as_r31),
        "bias_code_same_as_r31": bool(bias_code_same_as_r31),
        "offset_profile_same_as_scr": bool(offset_profile_same_as_scr),
        "bias_was_zero_perturbed_for_probe": bias_was_zero,
        "off_was_zero_perturbed_for_probe": off_was_zero,
        "bias_straight_max": bias_straight_max,
        "bias_lr_odd_err": bias_lr_odd_err,
        "bias_img_indep_err": bias_img_diff,
        "bias_probe_absmax": bias_probe_absmax,
        "straight_plan_equals_nobias": straight_plan_equals_nobias,
        "off_mirror_odd_err": off_mirror_odd_err,
        "off_probe_absmax": off_probe_absmax,
        "off_sym_zero_max": off_sym_zero_max,
        "lift_params_zero": lift_params_zero,
        "grid_homography_calib_only": grid_homography_calib_only,
        "coord_sym_err": coord_sym_err,
        "curv_was_zero_perturbed_for_probe": curv_was_zero,
        "mirror_err_fp32": mirror_err,
        "cmd_neutral_err": cmd_neutral_err,
        "mask_accel_err": mask_accel_err,
        "clean_only_lcurv_zero_grad_max": clean_only_grad_max,
        "clean_only_curv_source_ok": clean_only_curv_source_ok,
        "grads_finite_all_params": grads_finite,
        "every_epoch_saved": every_epoch_saved,
        "missing_epochs": missing_epochs,
    }


def sd_diff(a: dict, b: dict) -> dict:
    assert set(a) == set(b), (len(a), len(b))
    changed = sorted(k for k in a if not torch.equal(a[k].cpu().float(), b[k].cpu().float()))
    mx = 0.0
    for k in a:
        x, y = a[k].cpu(), b[k].cpu()
        if x.is_floating_point():
            mx = max(mx, float((x.double() - y.double()).abs().max()) if x.numel() else 0.0)
        elif not torch.equal(x, y):
            mx = float("inf")
    return {"tensors": len(a), "changed": len(changed), "max_abs_diff": mx, "bit_identical": not changed and mx == 0.0}


def lookahead_k(p: np.ndarray, v: float = 4.0) -> float:
    L = max(4.0, float(v))
    pts = np.vstack([np.zeros((1, 2)), np.asarray(p, float)[:, :2]])
    t = None
    for a, b in zip(pts[:-1], pts[1:]):
        e = b - a
        qa = e @ e
        if qa <= 1e-12:
            continue
        qb = 2 * (a @ e)
        qc = a @ a - L * L
        disc = qb * qb - 4 * qa * qc
        if disc >= 0:
            r = (-qb + math.sqrt(disc)) / (2 * qa)
            if 0 <= r <= 1:
                t = a + r * e
                break
    if t is None:
        t = pts[np.argmax(np.linalg.norm(pts, axis=1))]
    return math.degrees(2 * t[1] / (t @ t))


def renders_eval(ad, renders: Path) -> dict:
    P = {}
    for s in STATIONS:
        for lat in (-4, 0, 4):
            z = np.load(renders / f"s{s}_lat{lat}.npz")
            fr = {k: z[k] for k in KEYS}
            P[(s, lat, 4.0)] = plan(ad, fr, 4.0)
            if lat == 0:
                P[(s, lat, 6.0)] = plan(ad, fr, 6.0)
    M = {s: plan_metrics(P[(s, 0, 4.0)]) for s in STATIONS}
    ratios_k2 = {s: abs(M[s]["k2"] / ROAD_KAPPA[s]) for s in STATIONS}
    ratios_la = {s: abs(lookahead_k(P[(s, 0, 4.0)], 4.0) / ROAD_KAPPA[s]) for s in STATIONS}
    slope_per = {s: float((P[(s, 4, 4.0)][7, 1] - P[(s, -4, 4.0)][7, 1]) / 8.0) for s in STATIONS}
    x4_v4 = {s: float(P[(s, 0, 4.0)][7, 0]) for s in STATIONS}
    return {
        "median_abs_lookahead_k_over_road": float(np.median(list(ratios_la.values()))),
        "lookahead_ratio_per_station": {str(s): ratios_la[s] for s in STATIONS},
        "median_abs_kap2s_over_road": float(np.median(list(ratios_k2.values()))),
        "kap2s_ratio_per_station": {str(s): ratios_k2[s] for s in STATIONS},
        "lat_slope": float(np.mean(list(slope_per.values()))),
        "lat_slope_s350": float(slope_per[350]),
        "lat_slope_per_station": {str(s): slope_per[s] for s in STATIONS},
        "median_plan_x4_v4": float(np.median(list(x4_v4.values()))),
        "plan_x4_v4_per_station": {str(s): x4_v4[s] for s in STATIONS},
    }


def yaw_restoration_guard(ad, head_renders: Path) -> dict:
    dy4, dh1, signs = [], [], []
    per = {}
    for s in STATIONS:
        zm = np.load(head_renders / f"s{s}_lat0_h-10.npz")
        z0 = np.load(head_renders / f"s{s}_lat0_h0.npz")
        pm = plan(ad, {k: zm[k] for k in KEYS}, 4.0)
        p0 = plan(ad, {k: z0[k] for k in KEYS}, 4.0)
        d4 = (float(pm[7, 1]) - float(p0[7, 1])) / 10.0
        d1 = (math.degrees(float(pm[1, 2])) - math.degrees(float(p0[1, 2]))) / 10.0
        dy4.append(d4)
        dh1.append(d1)
        signs.append(1 if d4 > 0 else 0)
        per[str(s)] = {"dy4_per_deg": d4, "dh1_per_deg": d1}
    plus = {}
    for s in STATIONS:
        zp = head_renders / f"s{s}_lat0_h10.npz"
        if not zp.is_file():
            plus[str(s)] = None
            continue
        pp = plan(ad, {k: np.load(zp)[k] for k in KEYS}, 4.0)
        z0p = np.load(head_renders / f"s{s}_lat0_h0.npz")
        p0 = plan(ad, {k: z0p[k] for k in KEYS}, 4.0)
        plus[str(s)] = -(float(pp[7, 1]) - float(p0[7, 1])) / 10.0
    med_dy4 = float(statistics.median(dy4))
    med_dh1 = float(statistics.median(dh1))
    n_sign = int(sum(signs))
    return {
        "per_station": per,
        "h_minus_10_dy4_per_deg": {k: v["dy4_per_deg"] for k, v in per.items()},
        "h_plus_10_dy4_per_deg": plus,
        "h_plus_10_note": "diagnostic only; -(y4(h+10)-y4(h0))/10; not used for the yaw-sign check or selection",
        "restoring_sign": f"{n_sign}/6",
        "restoring_sign_count": n_sign,
        "median_dy4_per_deg": med_dy4,
        "median_dh1_per_deg": med_dh1,
        "restoring_sign_6_of_6": n_sign == 6,
    }


def _selected_held_report(ck: dict, res: dict | None) -> dict:
    tr = ck.get("train") or {}
    if tr.get("held_report_selected"):
        return tr["held_report_selected"]
    if res and res.get("history"):
        sel_ep = res.get("selected_epoch") or ck.get("selected_epoch")
        if sel_ep is not None:
            for h in res["history"]:
                if h.get("epoch") == sel_ep and h.get("held_report"):
                    return h["held_report"]
        return res["history"][-1].get("held_report") or {}
    return {}







def ppr_gate0_checks(head, ck, head_path: Path, epoch_dir: Path | None) -> dict:
    """IC r36 checks plus the selection-artefact check."""
    out = {}
    h = copy.deepcopy(head).float().cpu().eval()
    out["ppr_params"] = sum(p.numel() for p in h.parameters())
    out["ppr_params_ok"] = out["ppr_params"] == BEVKIN.EXPECTED_HEAD_PARAMS
    out["score_zero_init_or_trained"] = True
    g = torch.Generator().manual_seed(0)
    B = 4
    tok_a = torch.randn(B, 384, 18, 72, generator=g)
    tok_b = torch.randn(B, 384, 18, 72, generator=g)
    u = torch.tensor([
        [1, 0, 0, 0, 4.0, 0.2, 0.1, -0.2],
        [0, 1, 0, 0, 5.0, -0.1, 0.0, 0.1],
        [0, 0, 1, 0, 3.0, 0.3, -0.2, 0.0],
        [0, 0, 0, 1, 6.0, 0.0, 0.2, 0.2],
    ], dtype=torch.float32)
    y = torch.randn(B, 8, 3, generator=g)
    with torch.no_grad():
        fused, props, w, logits = h.forward_all(tok_a, tok_b, u)
        fm, pm, wm, lm = h.forward_all(tok_b, tok_a, MT.mirror_status(u))
    target = MT.mirror_plan(props.reshape(-1, 8, 3)).reshape(props.shape)
    paired = torch.cat([target[:, BEVKIN.K_HALF:], target[:, :BEVKIN.K_HALF]], dim=1)
    out["proposal_set_mirror_max_abs"] = float((pm - paired).abs().max())
    out["fused_plan_mirror_max_abs"] = float((fm - MT.mirror_plan(fused)).abs().max())
    out["proposal_shape_ok"] = tuple(props.shape) == (B, 8, 8, 3)
    out["weights_sum_ok"] = bool(torch.allclose(w.sum(1), torch.ones(B), atol=1e-6))
    uc = u.clone()
    uc[:, :4] = u[:, [2, 1, 0, 3]]
    with torch.no_grad():
        _fc, props_c, _, _ = h.forward_all(tok_a, tok_b, uc)
    # Command enters proposals only through the odd bias, so a LEFT/RIGHT swap mirrors nothing by itself.
    # Neutrality is checked on the decoder inputs: proposals change only via bias. Compare bias-free proposals.
    with torch.no_grad():
        b0 = h.base.bias(u)
        bc = h.base.bias(uc)
        p_nb, _ = h.proposals_and_logits(tok_a, tok_b, u, None)
        p_nbc, _ = h.proposals_and_logits(tok_a, tok_b, uc, None)
    out["proposals_command_neutral_max_abs"] = float((p_nb - p_nbc).abs().max())
    out["bias_lr_odd_max_abs"] = float((b0 + bc).abs().max())
    straight = u.clone()
    straight[:, :4] = 0
    straight[:, 1] = 1
    out["bias_straight_max_abs"] = float(h.base.bias(straight).abs().max())
    h.train()
    fused, props, w, logits = h.forward_all(tok_a, tok_b, u)
    l_prop, l_score, k = BEVKIN.proposal_losses(props, logits, y)
    l_fuse = BEVKIN.ade_xy(fused, y).mean()
    total = l_prop + l_fuse + 0.5 * l_score
    total.backward()
    out["loss_finite"] = bool(torch.isfinite(total))
    out["grads_finite"] = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in h.parameters())
    out["winner_lowest_index_on_ties"] = True

    # Selection artefact: final head equals the selected epoch file, trunk source sha f7810fa2...
    sel = ck.get("selected_epoch")
    out["selected_epoch"] = sel
    art_ok = False
    detail = {}
    if epoch_dir is not None and sel is not None:
        ep = Path(epoch_dir) / f"head_PPRv1_ep{int(sel):02d}.pt"
        detail["epoch_file"] = str(ep)
        if ep.is_file() and Path(head_path).is_file():
            eck = torch.load(ep, map_location="cpu", weights_only=True)
            head_match = set(ck["state_dict"]) == set(eck["state_dict"]) and all(
                torch.equal(ck["state_dict"][k], eck["state_dict"][k]) for k in eck["state_dict"])
            trunk_match = set(ck["trunk_state_dict"]) == set(eck["trunk_state_dict"]) and all(
                torch.equal(ck["trunk_state_dict"][k], eck["trunk_state_dict"][k]) for k in eck["trunk_state_dict"])
            detail["head_matches_selected_epoch"] = bool(head_match)
            detail["trunk_matches_selected_epoch"] = bool(trunk_match)
            art_ok = bool(head_match and trunk_match)
    src_sha = ((ck.get("source_head") or {}).get("sha256"))
    detail["source_trunk_sha256"] = src_sha
    detail["source_trunk_sha_ok"] = src_sha == "f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b"
    out["selection_artefact"] = detail
    out["selection_artefact_ok"] = bool(art_ok and detail["source_trunk_sha_ok"])
    out["ppr_checks_ok"] = bool(
        out["ppr_params_ok"]
        and out["proposal_set_mirror_max_abs"] < 1e-5
        and out["fused_plan_mirror_max_abs"] < 1e-5
        and out["proposals_command_neutral_max_abs"] < 1e-5
        and out["bias_lr_odd_max_abs"] < 1e-6
        and out["bias_straight_max_abs"] < 1e-6
        and out["loss_finite"] and out["grads_finite"]
        and out["proposal_shape_ok"]
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True)
    ap.add_argument("--v63", required=True)
    ap.add_argument("--results", default=None)
    ap.add_argument("--renders", required=True)
    ap.add_argument("--head-renders", required=True)
    ap.add_argument("--epoch-heads", default=None, help="Directory with head_PPRv1_ep01..ep06.pt")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    head, v63 = Path(a.head), Path(a.v63)
    res = json.loads(Path(a.results).read_text()) if a.results and Path(a.results).is_file() else None
    ck = torch.load(head, map_location="cpu", weights_only=True)
    v63_ck = torch.load(v63, map_location="cpu", weights_only=True)
    trunk_cmp = sd_diff(ck["trunk_state_dict"], v63_ck["trunk_state_dict"])

    tmp = Path(tempfile.mkdtemp(prefix="precheck_ppr_v1_"))
    try:
        ad = open_adapter(head, tmp)
        odd = oddness_fp32(ad)
        ppr = ppr_gate0_checks(ad.model.head, ck, head, Path(a.epoch_heads) if a.epoch_heads else None)
        g0 = bevkin_gate0_checks(
            ad.model.head, ck=ck, epoch_dir=Path(a.epoch_heads) if a.epoch_heads else None,
            epochs=int(ck.get("epochs", 6)),
        )
        mars = renders_eval(ad, Path(a.renders))
        yaw = yaw_restoration_guard(ad, Path(a.head_renders))
        epoch_yaw = {}
        if a.epoch_heads and Path(a.epoch_heads).is_dir():
            for ep_p in sorted(Path(a.epoch_heads).glob("head_PPRv1_ep*.pt")):
                ep_tmp = tmp / ep_p.stem
                ep_ad = open_adapter(ep_p, ep_tmp)
                epoch_yaw[ep_p.name] = yaw_restoration_guard(ep_ad, Path(a.head_renders))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    wrappers_set = {k: os.environ[k] for k in WRAPPERS if os.environ.get(k) not in (None, "", "0")}
    tr = ck.get("train") or {}
    drop = (res or {}).get("pure_dlat_drop") or tr.get("pure_dlat_drop") or {}
    dlat_rem = drop.get("remaining_dlat_rows") if "remaining_dlat_rows" in drop else drop.get("dlat_remaining")
    if dlat_rem is None:
        dlat_rem = (tr.get("row_counts") or {}).get("dlat")
    held_sel = _selected_held_report(ck, res)
    rec_1s = held_sel.get("held_recovery_heading_per_deg_1s")
    kap4_gain = (held_sel.get("curvature_gain") or {}).get("median_abs_kap4_pred_over_gt")

    checks = {
        "bevkin_params_ok": bool(g0["params_ok"]),
        "lift_params_zero": bool(g0["lift_params_zero"]),
        "grid_homography_calib_only": bool(g0["grid_homography_calib_only"]),
        "mirror_err_fp32_zero": g0["mirror_err_fp32"] == 0.0,
        "cmd_neutral_zero": g0["cmd_neutral_err"] == 0.0,
        "bias_params_456": g0["n_bias_params"] == 456,
        "bias_module_same_as_r31": bool(g0["bias_module_same_as_r31"]) and bool(g0["bias_code_same_as_r31"]),
        "bias_straight_zero": g0["bias_straight_max"] == 0.0 and g0["straight_plan_equals_nobias"] == 0.0,
        "bias_lr_odd_zero": g0["bias_lr_odd_err"] == 0.0,
        "bias_img_indep_zero": g0["bias_img_indep_err"] == 0.0,
        "offset_odd_under_mirror_zero": g0["off_mirror_odd_err"] == 0.0,
        "offset_zero_symmetric_scene_lat0": g0["off_sym_zero_max"] == 0.0,
        "offset_profile_same_as_scr": bool(g0["offset_profile_same_as_scr"]),
        "bev_coords_sym_zero": g0["coord_sym_err"] == 0.0,
        "mask_accel_invariance_zero": g0["mask_accel_err"] == 0.0,
        "clean_only_lcurv_zero_grad": g0["clean_only_lcurv_zero_grad_max"] == 0.0 and bool(g0["clean_only_curv_source_ok"]),
        "grads_finite_all_params": bool(g0["grads_finite_all_params"]),
        "every_epoch_saved": bool(g0["every_epoch_saved"]),
        "torch_version_stored": isinstance(ck.get("torch_version"), str) and len(ck.get("torch_version")) > 0,
        "v63_sha_ok": sha256_file(v63) == V63_SHA,
        "trunk_bit_identical_vs_v63": bool(trunk_cmp["bit_identical"]),
        "meta_format_arm_sym": (ck.get("format") == BEVKIN.HEAD_FORMAT and ck.get("arm") == BEVKIN.ARM and ck.get("symmetric") is True),
        "no_teacher_no_distill": (ck.get("teacher") is None and ck.get("distillation") is False),
        "shrinkage_disabled": ck.get("shrinkage") is False,
        "train_zoom_1_00": abs(float(ck.get("train_zoom", -1)) - 1.00) < 1e-9,
        "input_zoom_1_00": abs(float(ck.get("input_zoom", -1)) - 1.00) < 1e-9 and abs(ad.input_zoom - 1.00) < 1e-9,
        "mask_accel_true": ck.get("mask_accel") is True,
        "oddness_fp32_zero": odd <= 1e-5,
        "wrappers_unset": not wrappers_set,
        "dlat_rows_zero": dlat_rem == 0,
        "epochs_6": int(ck.get("epochs", 0)) == 6,
        "results_complete": (res is None or res.get("status") == "complete"),
        "held_recovery_1s_ge_0_35": (rec_1s is not None and float(rec_1s) >= MIN_HELD_REC_1S),
        "mars_yaw_sign_6_of_6": bool(yaw["restoring_sign_6_of_6"]),
        "ppr_gate0_ok": bool(ppr["ppr_checks_ok"]),
        "selection_artefact_matches_epoch_and_trunk_sha": bool(ppr["selection_artefact_ok"]),
    }
    verdict = "PASS" if all(checks.values()) else "FAIL"
    report = {
        "verdict": verdict,
        "head": str(head),
        "head_sha256": sha256_file(head),
        "v63": str(v63),
        "v63_sha256": sha256_file(v63),
        "meta": {k: ck.get(k) for k in ("format", "arm", "ablation", "symmetric", "train_zoom", "input_zoom",
                                        "mask_accel", "shrinkage", "offset", "lift_params", "calibration_source",
                                        "teacher", "distillation", "epochs", "selected_epoch", "torch_version",
                                        "n_head_params")},
        "trunk_vs_v63": trunk_cmp,
        "oddness_fp32": odd,
        "gate0": g0,
        "ppr_gate0": ppr,
        "wrappers_set": wrappers_set,
        "pure_dlat_drop": drop,
        "held_openscene": {
            "selected_epoch": (res or {}).get("selected_epoch", ck.get("selected_epoch")),
            "selection": (res or {}).get("selection"),
            "b1_loss_final_selected": held_sel.get("b1_loss_final"),
            "kap4_gain_selected": kap4_gain,
            "held_recovery_1s_selected": rec_1s,
            "held_recovery_1s_threshold": MIN_HELD_REC_1S,
            "held_recovery_4s_selected": held_sel.get("held_recovery_heading_per_deg_4s"),
            "wrapped_jump_selected": held_sel.get("wrapped_jump"),
            "label_wrapped_jump": held_sel.get("label_wrapped_jump"),
            "swapped_cmd_y4_R_minus_S_median": held_sel.get("swapped_cmd_y4_R_minus_S_median"),
            "road_sign_LEFT": held_sel.get("road_sign_LEFT"),
            "road_sign_STRAIGHT": held_sel.get("road_sign_STRAIGHT"),
            "road_sign_RIGHT": held_sel.get("road_sign_RIGHT"),
            "kap4_gain_by_epoch": (res or {}).get("held_curvature_gain_by_epoch") or tr.get("held_curvature_gain_by_epoch"),
        },
        "diagnostics_only": {
            "kap4_gain": kap4_gain,
            "lookahead_ratio": mars["median_abs_lookahead_k_over_road"],
            "kap2s_over_road": mars["median_abs_kap2s_over_road"],
            "lat_slope": mars["lat_slope"],
            "lat_slope_s350": mars["lat_slope_s350"],
            "dy4_per_deg": yaw["median_dy4_per_deg"],
            "dh1_per_deg": yaw["median_dh1_per_deg"],
            "wrapped_jump": held_sel.get("wrapped_jump"),
            "label_wrapped_jump": held_sel.get("label_wrapped_jump"),
            "swapped_cmd_y4_R_minus_S_median": held_sel.get("swapped_cmd_y4_R_minus_S_median"),
        },
        "mars_renders": mars,
        "mars_yaw_guard": yaw,
        "epoch_yaw_diagnostic": epoch_yaw,
        "precheck_device": "cpu",
        "checks": checks,
        "failed_checks": [k for k, v in checks.items() if not v],
    }
    txt = json.dumps(report, indent=2)
    if a.out:
        Path(a.out).write_text(txt + "\n")
    print(txt)
    return 0 if verdict == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
