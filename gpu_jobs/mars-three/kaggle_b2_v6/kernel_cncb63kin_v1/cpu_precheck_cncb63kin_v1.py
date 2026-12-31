#!/usr/bin/env python3
"""CNCB63-KIN v1 Gate 1 CPU precheck (Idea Creator r31_cncb63_kin_20261231.md,
amended 31 Dec 2026 19:05 IST: train_zoom = input_zoom = 1.00).

Includes all r29b-style integrity checks (HET checks dropped) plus all r31 Gate 0 checks:
  - CNCB63KinHead param counts (2,359,498 total: 2,359,042 visual decoder + 456 cmd_bias)
  - exact fp32 mirror symmetry (mirror_err_fp32 == 0.0)
  - ds and dpsi_vis command neutrality (== 0.0 across LEFT / STRAIGHT / RIGHT)
  - dpsi_bias(STRAIGHT) == 0.0, LEFT <-> RIGHT exact oddness (== 0.0), image independence (== 0.0)
  - mask_accel invariance (== 0.0)
  - clean-only L_curv zero gradient on all-dyaw batch (== 0.0) + train_cncb63kin_v1.py source check
  - finite non-None gradients on all 2,359,498 parameters under full loss
  - trunk bit-identical vs head_B2v6_3.pt (0/174 changed), train_zoom == input_zoom == 1.00,
    no teacher / no distillation, shrinkage == False, dlat_rows == 0, epochs == 8, every epoch saved,
    torch_version stored, held_recovery_1s >= 0.35, Mars yaw restoring sign == 6/6.

Usage:
  CUDA_VISIBLE_DEVICES= python3 gpu_jobs/mars-three/kaggle_b2_v6/kernel_cncb63kin_v1/cpu_precheck_cncb63kin_v1.py \
      --head <path>/head_CNCB63KINv1.pt \
      --v63 <path>/head_B2v6_3.pt \
      --results <path>/results.json \
      --renders <path>/renders \
      --head-renders <path>/head_renders \
      --epoch-heads <dir> \
      --out precheck_cncb63kin_v1.json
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
import visual_cncb63kin_model as KIN  # noqa: E402

V63_SHA = "f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b"
STATIONS = [40, 100, 200, 350, 450, 540]
ROAD_KAPPA = {40: -0.6284, 100: -0.4414, 200: -0.1204, 350: -0.6684, 450: -0.3178, 540: -0.8033}
KEYS = ("cam_l0", "cam_f0", "cam_r0")
WRAPPERS = ("GOV", "MIRROR_AVG", "TOAD", "EGO_CF", "ORACLE_EDGES")
MIN_HELD_REC_1S = 0.35


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def open_adapter(head: Path, root: Path):
    import registry

    d = root / "weights" / "visual_cncb63kin"
    d.mkdir(parents=True, exist_ok=True)
    dst = d / head.name
    if not dst.exists():
        dst.symlink_to(head.resolve())
    from adapters.visual_scr_cncb import VisualCncb63kinAdapter
    os.environ["VISUAL_CNCB63KIN_HEAD"] = str(head.resolve())
    ad = VisualCncb63kinAdapter(registry.get("visual_cncb63kin"), root)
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


def kin_gate0_checks(head_module: KIN.CNCB63KinHead, epoch_dir: Path | None = None, epochs: int = 8) -> dict:
    """Run all r31 Gate 0 checks on a copy of the loaded CNCB63KinHead (FP32, CPU)."""
    head = copy.deepcopy(head_module).float().cpu().eval()
    n_params = sum(p.numel() for p in head.parameters())
    n_bias_params = sum(p.numel() for p in head.cmd_bias.parameters())
    n_vis_params = n_params - n_bias_params
    params_ok = (
        n_params == KIN.EXPECTED_HEAD_PARAMS
        and n_bias_params == KIN.EXPECTED_BIAS_PARAMS
        and n_vis_params == KIN.EXPECTED_VIS_PARAMS
    )

    # If cmd_bias last layer is still all-zero (e.g. fresh random-init head), also test a perturbed copy
    # so LR oddness and image-independence are always non-trivially exercised.
    bias_was_zero = float(head.cmd_bias[-1].weight.abs().max().item()) == 0.0 and float(head.cmd_bias[-1].bias.abs().max().item()) == 0.0
    probe_head = copy.deepcopy(head)
    if bias_was_zero:
        g_init = torch.Generator().manual_seed(31)
        with torch.no_grad():
            probe_head.cmd_bias[-1].weight.normal_(0.0, 0.2, generator=g_init)
            probe_head.cmd_bias[-1].bias.normal_(0.0, 0.2, generator=g_init)

    g = torch.Generator().manual_seed(31)
    B = 6
    a = torch.randn(B, 324, 384, generator=g)
    b = torch.randn(B, 324, 384, generator=g)
    a2 = torch.randn(B, 324, 384, generator=g)
    b2 = torch.randn(B, 324, 384, generator=g)
    u = torch.zeros(B, 8)
    u[0:2, 0] = 1.0  # LEFT
    u[2:4, 1] = 1.0  # STRAIGHT
    u[4:6, 2] = 1.0  # RIGHT
    u[:, 4] = torch.tensor([2.0, 6.0, 4.0, 8.0, 2.0, 6.0])
    u[:, 5] = torch.randn(B, generator=g) * 0.3
    u[:, 6] = torch.randn(B, generator=g) * 2.0  # ax (must be masked)
    u[:, 7] = torch.randn(B, generator=g) * 2.0  # ay (must be masked)

    with torch.no_grad():
        p1 = probe_head.combine(a, b, u, mask_accel=True)
        p2 = MT.mirror_plan(probe_head.combine(b, a, MT.mirror_status(u), mask_accel=True))
        mirror_err = float((p1 - p2).abs().max().item())

        uL = u.clone(); uL[:, :3] = torch.tensor([1.0, 0.0, 0.0])
        uS = u.clone(); uS[:, :3] = torch.tensor([0.0, 1.0, 0.0])
        uR = u.clone(); uR[:, :3] = torch.tensor([0.0, 0.0, 1.0])
        dsL, dvL, dbL, _ = probe_head.parts(a, b, uL, mask_accel=True)
        dsS, dvS, dbS, _ = probe_head.parts(a, b, uS, mask_accel=True)
        dsR, dvR, dbR, _ = probe_head.parts(a, b, uR, mask_accel=True)
        ds_cmd_diff = float(max((dsL - dsS).abs().max(), (dsR - dsS).abs().max()).item())
        dpsi_vis_cmd_diff = float(max((dvL - dvS).abs().max(), (dvR - dvS).abs().max()).item())
        bias_straight_max = float(dbS.abs().max().item())
        bias_lr_odd_err = float((dbL + dbR).abs().max().item())
        _, _, dbL2, _ = probe_head.parts(a2, b2, uL, mask_accel=True)
        bias_img_diff = float((dbL - dbL2).abs().max().item())

        u_acc = u.clone(); u_acc[:, 6] += 5.0; u_acc[:, 7] -= 3.0
        accel_err = float(
            (probe_head.combine(a, b, u, mask_accel=True) - probe_head.combine(a, b, u_acc, mask_accel=True)).abs().max().item()
        )

    # Clean-only L_curv zero-grad test + full-loss finite-grad test on a fresh training copy
    grad_head = copy.deepcopy(probe_head).train()
    y = torch.randn(B, 8, 3, generator=g)
    y[..., 0] = torch.linspace(1.5, 12.0, 8)
    ds, _dv, _db, dpsi = grad_head.parts(a, b, u, mask_accel=True)
    plan_t = B2.unicycle_integrate(ds, dpsi)
    lc_zero = KIN.clean_curv_loss(plan_t, y, torch.zeros(B, dtype=torch.bool))
    lc_zero.backward(retain_graph=True)
    clean_only_grad_max = max(
        float(p.grad.abs().max().item()) if p.grad is not None else 0.0 for p in grad_head.parameters()
    )
    grad_head.zero_grad()

    lc_mix = KIN.clean_curv_loss(plan_t, y, torch.tensor([True, True, False, False, True, False]))
    l_aux = B2.kinematic_aux_loss(plan_t, y)
    l_smooth = KIN.smoothness_loss(dpsi)
    loss = (plan_t - y).abs().mean() + 0.5 * l_aux + 0.5 * lc_mix + 0.05 * l_smooth
    loss.backward()
    grads_finite = all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in grad_head.parameters())

    # Source check for clean-only L_curv mask in train_cncb63kin_v1.py (in HERE)
    tsrc_path = HERE / "train_cncb63kin_v1.py"
    tsrc = tsrc_path.read_text() if tsrc_path.is_file() else ""
    clean_only_curv_source_ok = (
        "clean_j = (cond[j.cpu()] == 0)" in tsrc
        and "KIN.clean_curv_loss(p, y[j], clean_j)" in tsrc
    )

    # Every epoch saved check
    every_epoch_saved = True
    missing_epochs = []
    if epoch_dir is not None:
        for ep in range(1, int(epochs) + 1):
            p_ep = epoch_dir / f"head_CNCB63KINv1_ep{ep:02d}.pt"
            if not p_ep.is_file():
                every_epoch_saved = False
                missing_epochs.append(p_ep.name)

    return {
        "n_params": n_params,
        "n_vis_params": n_vis_params,
        "n_bias_params": n_bias_params,
        "params_ok": params_ok,
        "bias_was_zero_perturbed_for_probe": bias_was_zero,
        "mirror_err_fp32": mirror_err,
        "ds_cmd_neutral_err": ds_cmd_diff,
        "dpsi_vis_cmd_neutral_err": dpsi_vis_cmd_diff,
        "bias_straight_max": bias_straight_max,
        "bias_lr_odd_err": bias_lr_odd_err,
        "bias_img_indep_err": bias_img_diff,
        "mask_accel_err": accel_err,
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



def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True)
    ap.add_argument("--v63", required=True)
    ap.add_argument("--results", default=None)
    ap.add_argument("--renders", required=True)
    ap.add_argument("--head-renders", required=True)
    ap.add_argument("--epoch-heads", default=None, help="Directory with head_CNCB63KINv1_ep01..ep08.pt")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    head, v63 = Path(a.head), Path(a.v63)
    res = json.loads(Path(a.results).read_text()) if a.results and Path(a.results).is_file() else None
    ck = torch.load(head, map_location="cpu", weights_only=True)
    v63_ck = torch.load(v63, map_location="cpu", weights_only=True)
    trunk_cmp = sd_diff(ck["trunk_state_dict"], v63_ck["trunk_state_dict"])

    tmp = Path(tempfile.mkdtemp(prefix="precheck_cncb63kin_v1_"))
    try:
        ad = open_adapter(head, tmp)
        odd = oddness_fp32(ad)
        g0 = kin_gate0_checks(ad.model.head, Path(a.epoch_heads) if a.epoch_heads else None, epochs=int(ck.get("epochs", 8)))
        mars = renders_eval(ad, Path(a.renders))
        yaw = yaw_restoration_guard(ad, Path(a.head_renders))
        epoch_yaw = {}
        if a.epoch_heads and Path(a.epoch_heads).is_dir():
            for ep_p in sorted(Path(a.epoch_heads).glob("head_CNCB63KINv1_ep*.pt")):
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
        "kin_params_ok": bool(g0["params_ok"]),
        "mirror_err_fp32_zero": g0["mirror_err_fp32"] == 0.0,
        "ds_cmd_neutral_zero": g0["ds_cmd_neutral_err"] == 0.0,
        "dpsi_vis_cmd_neutral_zero": g0["dpsi_vis_cmd_neutral_err"] == 0.0,
        "bias_straight_zero": g0["bias_straight_max"] == 0.0,
        "bias_lr_odd_zero": g0["bias_lr_odd_err"] == 0.0,
        "bias_img_indep_zero": g0["bias_img_indep_err"] == 0.0,
        "mask_accel_invariance_zero": g0["mask_accel_err"] == 0.0,
        "clean_only_lcurv_zero_grad": g0["clean_only_lcurv_zero_grad_max"] == 0.0 and bool(g0["clean_only_curv_source_ok"]),
        "grads_finite_all_params": bool(g0["grads_finite_all_params"]),
        "every_epoch_saved": bool(g0["every_epoch_saved"]),
        "torch_version_stored": isinstance(ck.get("torch_version"), str) and len(ck.get("torch_version")) > 0,
        "v63_sha_ok": sha256_file(v63) == V63_SHA,
        "trunk_bit_identical_vs_v63": bool(trunk_cmp["bit_identical"]),
        "meta_format_arm_sym": (ck.get("format") == KIN.HEAD_FORMAT and ck.get("arm") == KIN.ARM and ck.get("symmetric") is True),
        "no_teacher_no_distill": (ck.get("teacher") is None and ck.get("distillation") is False),
        "shrinkage_disabled": ck.get("shrinkage") is False,
        "train_zoom_1_00": abs(float(ck.get("train_zoom", -1)) - 1.00) < 1e-9,
        "input_zoom_1_00": abs(float(ck.get("input_zoom", -1)) - 1.00) < 1e-9 and abs(ad.input_zoom - 1.00) < 1e-9,
        "mask_accel_true": ck.get("mask_accel") is True,
        "oddness_fp32_zero": odd <= 1e-5,
        "wrappers_unset": not wrappers_set,
        "dlat_rows_zero": dlat_rem == 0,
        "epochs_8": int(ck.get("epochs", 0)) == 8,
        "results_complete": (res is None or res.get("status") == "complete"),
        "held_recovery_1s_ge_0_35": (rec_1s is not None and float(rec_1s) >= MIN_HELD_REC_1S),
        "mars_yaw_sign_6_of_6": bool(yaw["restoring_sign_6_of_6"]),
    }
    verdict = "PASS" if all(checks.values()) else "FAIL"
    report = {
        "verdict": verdict,
        "head": str(head),
        "head_sha256": sha256_file(head),
        "v63": str(v63),
        "v63_sha256": sha256_file(v63),
        "meta": {k: ck.get(k) for k in ("format", "arm", "ablation", "symmetric", "train_zoom", "input_zoom",
                                        "mask_accel", "shrinkage", "teacher", "distillation", "epochs",
                                        "selected_epoch", "torch_version", "n_head_params", "n_bias_params")},
        "trunk_vs_v63": trunk_cmp,
        "oddness_fp32": odd,
        "gate0": g0,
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
            "cmd_bias_right": held_sel.get("cmd_bias_right"),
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
