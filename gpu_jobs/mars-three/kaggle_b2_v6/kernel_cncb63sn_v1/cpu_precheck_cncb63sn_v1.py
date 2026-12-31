#!/usr/bin/env python3
"""CNCB63-SN v1 Gate 1 CPU precheck (Idea Creator r28b_cncb63_speed_neutral_kap_20261231.md).

Adds the r28b Gate 0 checks to the CNCB63 v1 checks: curve vx constant logged with its public train-split source and
frozen before epoch 1; curve branch (kap, ramp, offset) sees the constant while ds sees the true vx; head params
1,007,468 and state_dict keys identical to CNCB63 v1; clean-only curve-loss mask unchanged; torch version stored.
No GPU. Mars renders are diagnostic only (except yaw restoring sign 6/6).

Gate 1 HARD checks (ANY FAIL -> exit 2, STOP before Stage 2):
  1  Integrity: weights_only=True load; format visual_cncb63sn-v1 / arm CNCB63v1 / symmetric True;
     teacher None / distillation False; train_zoom == input_zoom == 1.00; mask_accel True;
     trunk 0/174 changed vs head_B2v6_3.pt (max abs diff 0.0); oddness_fp32 <= 1e-5;
     wrappers unset; dlat_rows == 0; epochs == 8; results status complete.
  2  Moving-held OpenScene: held_recovery_1s >= 0.35.
  3  Mars audit_v66lap renders: yaw restoring sign == 6/6.

Gate 1 DIAGNOSTIC ONLY (reported, never blocks Gate 1):
  kap4_gain, lookahead_ratio, kap2s_over_road, lat_slope, lat_slope_s350, dy4/deg, dh1/deg, median |off| on clean moving-held rows,
  wrapped_jump, swapped_cmd_y4_R_minus_S_median.

Usage:
  python3 gpu_jobs/mars-three/kaggle_b2_v6/kernel_cncb63sn_v1/cpu_precheck_cncb63sn_v1.py \
      --head /workspace/gpubot/cncb63sn-v1/train/kout/head_CNCB63SNv1.pt \
      --v63 /workspace/gpubot/b2-visual-v6-3/kout/head_B2v6_3.pt \
      --results /workspace/gpubot/cncb63sn-v1/train/kout/results.json \
      --renders /workspace/idea_creator/research/range_iter/audit_v71/mars \
      --head-renders /workspace/idea_creator/research/range_iter/audit_v66lap/renders \
      --out /workspace/gpubot/cncb63sn-v1/precheck_cncb63sn_v1.json
Exit code 0 = PASS (go to Stage 2), 2 = FAIL / STOP.
"""
from __future__ import annotations

import argparse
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

    d = root / "weights" / "visual_cncb63sn"
    d.mkdir(parents=True, exist_ok=True)
    dst = d / head.name
    if not dst.exists():
        dst.symlink_to(head.resolve())
    from adapters.visual_scr_cncb import VisualCncb63snAdapter
    os.environ["VISUAL_CNCB63SN_HEAD"] = str(head.resolve())
    ad = VisualCncb63snAdapter(registry.get("visual_cncb63sn"), root)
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
    return {"k2": k2, "k4": k4, "arc2s": float(arc[3]), "arc4s": float(arc[7])}


def oddness_fp32(ad) -> float:
    import mirror_tied_model as MT

    rng = np.random.default_rng(20)
    mx = 0.0
    for cmd in ([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]):
        st = torch.from_numpy(rng.random((1, 3, 256, 1024), dtype=np.float32))
        x = MT.stitch_to_trunk_input(st)
        u = torch.tensor([cmd + [4.0, 0.2, 0.1, -0.3]], dtype=torch.float32)
        with torch.no_grad():
            p1 = ad.model(x, u).float()
            p2 = ad.model(torch.flip(x, dims=[-1]), MT.mirror_status(u)).float()
        mx = max(mx, float((p2 - MT.mirror_plan(p1)).abs().max()))
    return mx


def speed_neutral_checks(ad, ck: dict, res: dict | None) -> dict:
    """r28b Gate 0: constant provenance/freeze, curve branch sees the constant, ds branch sees the true vx."""
    import visual_scr_cncb_model as CN

    head = ad.model.head
    v = ck.get("curve_vx_constant")
    info = ck.get("curve_vx_info") or {}
    res_info = (res or {}).get("curve_vx") or {}
    src = ck.get("curve_vx_source")
    out = {
        "curve_vx_constant": v,
        "curve_vx_source": src,
        "curve_vx_info": info,
        "results_curve_vx": res_info,
        "adapter_curve_vx_constant": getattr(ad, "curve_vx_constant", None),
        "head_curve_vx_constant": getattr(head, "curve_vx_constant", None),
    }
    logged = (
        v is not None
        and isinstance(src, str) and "training split" in src and "public OpenScene" in src
        and info.get("curve_vx_constant") is not None and float(info["curve_vx_constant"]) == float(v)
        and info.get("set_from_mars_or_sim") is False
        and (res is None or (res_info.get("curve_vx_constant") is not None and float(res_info["curve_vx_constant"]) == float(v)
                             and res_info.get("source_split") == src))
    )
    frozen = (
        ck.get("curve_vx_frozen_before_epoch_1") is True
        and getattr(head, "curve_vx_frozen", False) is True
        and getattr(ad, "curve_vx_constant", None) is not None and float(ad.curve_vx_constant) == float(v)
        and (res is None or res_info.get("frozen_before_training_loop") is True)
    )
    out["constant_logged_with_source"] = bool(logged)
    out["constant_frozen_before_epoch_1"] = bool(frozen)

    # Behaviour: ds equals the r27 head with true vx; kap/ramp/off equal the r27 head with vx = constant.
    g = torch.Generator().manual_seed(28)
    a = torch.randn(6, 324, 384, generator=g)
    b = torch.randn(6, 324, 384, generator=g)
    u = torch.zeros(6, 8)
    for i, c in enumerate([0, 1, 2, 0, 1, 2]):
        u[i, c] = 1.0
    u[:, 4] = torch.tensor([0.0, 2.0, 4.0, 6.0, 9.5, 12.0])
    u[:, 5] = torch.tensor([0.0, 0.1, -0.2, 0.3, 0.0, -0.1])
    ref = CN.CNCBHead()
    ref.load_state_dict(head.state_dict(), strict=True)
    ref.eval()
    head.eval()
    with torch.no_grad():
        ds, kap, ramp, off = head.parts(a, b, u)
        ds_true, _, _, _ = ref.parts(a, b, u)
        uc = u.clone()
        uc[:, 4] = float(v) if v is not None else float("nan")
        _, kap_c, ramp_c, off_c = ref.parts(a, b, uc)
        ds_c, _, _, _ = ref.parts(a, b, uc)
        u2 = u.clone()
        u2[:, 4] = u[:, 4] + 3.0
        ds2, kap2, ramp2, off2 = head.parts(a, b, u2)
    same = lambda x, y: bool(torch.equal(x, y))
    out["ds_sees_true_vx"] = same(ds, ds_true)
    out["curve_branch_sees_constant"] = same(kap, kap_c) and same(ramp, ramp_c) and same(off, off_c)
    out["curve_branch_invariant_to_true_vx"] = same(kap, kap2) and same(ramp, ramp2) and same(off, off2)
    out["ds_changes_with_true_vx"] = not same(ds, ds2)
    out["ds_differs_from_constant_vx_ds"] = not same(ds, ds_c)
    out["head_params"] = int(sum(q.numel() for q in head.parameters()))
    out["state_dict_keys_equal_cncb63"] = sorted(head.state_dict()) == sorted(ref.state_dict())
    out["no_added_params"] = out["head_params"] == 1_007_468 and out["state_dict_keys_equal_cncb63"]
    return out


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
    ap.add_argument("--v63", default="/workspace/gpubot/b2-visual-v6-3/kout/head_B2v6_3.pt")
    ap.add_argument("--results", default=None)
    ap.add_argument("--renders", default="/workspace/idea_creator/research/range_iter/audit_v71/mars")
    ap.add_argument("--head-renders", default="/workspace/idea_creator/research/range_iter/audit_v66lap/renders")
    ap.add_argument("--out", default=None)
    ap.add_argument("--epoch-heads", default=None, help="Directory of head_CNCB63SNv1_epXX.pt files; diagnostic yaw report per epoch")
    a = ap.parse_args()

    head = Path(a.head)
    v63 = Path(a.v63)
    ck = torch.load(head, map_location="cpu", weights_only=True)
    ck63 = torch.load(v63, map_location="cpu", weights_only=True)
    res = json.loads(Path(a.results).read_text()) if a.results and Path(a.results).is_file() else None

    wrappers_set = {w: os.environ.get(w) for w in WRAPPERS if os.environ.get(w)}
    trunk_cmp = sd_diff(ck["trunk_state_dict"], ck63["trunk_state_dict"])
    epoch_yaw = None
    tmp = Path(tempfile.mkdtemp(prefix="cncb63sn_v1_precheck_"))
    try:
        ad = open_adapter(head, tmp)
        odd = oddness_fp32(ad)
        mars = renders_eval(ad, Path(a.renders))
        yaw = yaw_restoration_guard(ad, Path(a.head_renders))
        if a.epoch_heads:
            epoch_yaw = {}
            for hp in sorted(Path(a.epoch_heads).glob("head_CNCB63SNv1_ep*.pt")):
                sub = Path(tempfile.mkdtemp(prefix="cncb63_ep_", dir=tmp))
                ead = open_adapter(hp, sub)
                epoch_yaw[hp.name] = yaw_restoration_guard(ead, Path(a.head_renders))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    tr = ck.get("train") or {}
    held_sel = _selected_held_report(ck, res)
    kap4_gain = (held_sel.get("curvature_gain") or {}).get("median_abs_kap4_pred_over_gt")
    rec_1s = held_sel.get("held_recovery_heading_per_deg_1s")
    drop_info = (res or {}).get("pure_dlat_drop") or tr.get("pure_dlat_drop") or {}
    dlat_rem = drop_info.get("remaining_dlat_rows")

    # HARD checks only (r20 Gate 1): integrity + moving-held recovery 1 s >= 0.35 + Mars yaw sign 6/6
    sn = speed_neutral_checks(ad, ck, res)
    train_src = (HERE / "train_cncb63sn_v1.py")
    train_txt = train_src.read_text() if train_src.is_file() else ""
    clean_mask_unchanged = "l_curve = clean_curve_loss(kap_p, ramp_p, kap_t[j], ramp_t[j], (cond[j.cpu()] == 0))" in train_txt

    checks = {
        "sn_constant_logged_with_source": sn["constant_logged_with_source"],
        "sn_constant_frozen_before_epoch_1": sn["constant_frozen_before_epoch_1"],
        "sn_curve_branch_sees_constant": sn["curve_branch_sees_constant"] and sn["curve_branch_invariant_to_true_vx"],
        "sn_ds_sees_true_vx": sn["ds_sees_true_vx"] and sn["ds_changes_with_true_vx"],
        "sn_no_added_params": sn["no_added_params"],
        "clean_only_curve_mask_unchanged": clean_mask_unchanged,
        "torch_version_stored": isinstance(ck.get("torch_version"), str) and len(ck.get("torch_version")) > 0,
        "v63_sha_ok": sha256_file(v63) == V63_SHA,
        "trunk_bit_identical_vs_v63": bool(trunk_cmp["bit_identical"]),
        "meta_format_arm_sym": (ck.get("format") == "visual_cncb63sn-v1" and ck.get("arm") == "CNCB63SNv1" and ck.get("symmetric") is True),
        "no_teacher_no_distill": (ck.get("teacher") is None and ck.get("distillation") is False),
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
        "selected_epoch": ck.get("selected_epoch") or tr.get("selected_epoch"),
        "torch_version": str(torch.__version__),
        "checkpoint_torch_version": ck.get("torch_version"),
        "speed_neutral": sn,
        "trunk_compare_v63": trunk_cmp,
        "oddness_fp32": odd,
        "wrappers_set": wrappers_set,
        "held_openscene_moving": {
            "b1_loss_final": held_sel.get("b1_loss_final"),
            "stages": held_sel.get("stages"),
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
            "clean_median_abs_off_deg": held_sel.get("clean_median_abs_off_deg"),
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
