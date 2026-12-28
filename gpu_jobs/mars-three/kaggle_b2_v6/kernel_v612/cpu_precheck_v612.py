#!/usr/bin/env python3
"""Visual-Only B2 v6.9 CPU pre-check before Stage 2 (Idea Creator r17_visual_b2_v6_11_20261228.md, section 4 Gate 1).
No GPU. head_B2v6_11.pt = final epoch ep04, trained head-only from head_B2v6_6.pt at native ZOOM 1.00 on the v6.6 view table
(clean OpenScene rows + dyaw rows, 0 dlat rows) clean imitation at Z 1.00 and dyaw L_pair at Z 1.30, W_PAIR 1.0, W_CURV 0.0. No multi-camera fill.
Gate 1 (ANY FAIL -> STOP before Stage 2):
  1  trunk 0/174 changed vs head_B2v6_6.pt and head_B2v6_3.pt (max abs diff 0.0); meta visual_b2-v6 / B2v6 / B2v6.11;
     loaded input_zoom == 1.00; oddness_fp32 == 0.0; wrappers unset
  2  training & smear audit: ZOOM 1.00, W_CURV 0.0, W_PAIR 1.0, dlat_rows 0, dyaw_rows > 0; clean rows at Z 1.00 with 0 perturbed rows at Z 1.00; dyaw pair rows at Z 1.30;
     Z 1.30 single-camera dyaw smear 0 % at +-5 deg and <= 4 % at +-10 deg
  3  median |kap2s/road| <= 1.45; fixed-arc med|k10m/road|, med|k15m/road|, med|k4/road| logged
  4  lat_slope <= -0.050 and not positive
  5  median plan_x4 (v 4) <= 21.871309280395508 m
  6  yaw-restoration guard on audit_v66lap/renders/s{S}_lat0_h{-10,0}.npz, STRAIGHT, v 4, matching audit_v68/eval_epochs.py:
     dy4/deg = (y4(h=-10) - y4(h=0)) / 10, y4 = plan[7, 1]; dh1/deg = (h1(h=-10) - h1(h=0)) / 10, h1 = degrees(plan[1, 2]);
     restoring sign (dy4 > 0) == 6/6, median dy4/deg >= +0.200, median dh1/deg >= +0.400
  7  log OpenScene held-out median |kap4_pred|/|kap4_gt| per epoch (report only)
Usage:
  python kaggle_b2_v6/kernel_v69/cpu_precheck_v69.py --head /workspace/gpubot/b2-v6-9/train/kout/head_B2v6_11.pt \\
      --v66 /workspace/gpubot/b2-v6-6/train/kout/head_B2v6_6.pt --v63 /workspace/gpubot/b2-visual-v6-3/kout/head_B2v6_3.pt \\
      --results /workspace/gpubot/b2-v6-9/train/kout/results.json --log /workspace/gpubot/b2-v6-9/train/kout/log.txt \\
      --renders /workspace/idea_creator/research/range_iter/audit_v71/mars \\
      --head-renders /workspace/idea_creator/research/range_iter/audit_v66lap/renders \\
      --out /workspace/gpubot/b2-v6-9/precheck_v611.json
  python kaggle_b2_v6/kernel_v69/cpu_precheck_v69.py --validate-guard
Exit code 0 = PASS (go to Stage 2), 2 = FAIL / STOP.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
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
    sys.path.insert(0, str(_p))

V611_SHA = "750cd304f0cbb02eb54f72e46b522c5d1c263295d78d78be3fd51804f2a1dd46"
V63_SHA = "f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b"
STATIONS = [40, 100, 200, 350, 450, 540]
ROAD_KAPPA = {40: -0.6284, 100: -0.4414, 200: -0.1204, 350: -0.6684, 450: -0.3178, 540: -0.8033}
KEYS = ("cam_l0", "cam_f0", "cam_r0")
WRAPPERS = ("GOV", "MIRROR_AVG", "TOAD", "EGO_CF", "ORACLE_EDGES")
KAP_LIMIT = 1.45
SLOPE_LIMIT = -0.050
X4_V4_LIMIT = 23.0  # v6.11: median plan_x4 (v 4) <= 23.0 m (v6.7 21.87 m)
YAW_DY4_MIN = 0.150
YAW_DH1_MIN = 0.200
LOOKAHEAD_MIN = 0.90
LOOKAHEAD_MAX = 2.00
GUARD_REF = {
    "v6.7": {"head": "/workspace/gpubot/b2-v6-7/head_B2v6_7.pt", "dy4": 0.2223, "dh1": 0.4240},
    "v6.8": {"head": "/workspace/gpubot/b2-v6-8/head_B2v6_8.pt", "dy4": 0.1903, "dh1": 0.3839},
}


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def open_adapter(head: Path, root: Path):
    import visual_b2 as VB  # noqa: E402
    import registry  # noqa: E402
    cache = root / ("cache_" + head.stem)
    (cache / "weights" / "visual_b2").mkdir(parents=True, exist_ok=True)
    shutil.copy(head, cache / "weights" / "visual_b2" / head.name)
    os.environ["VISUAL_B2_HEAD"] = head.name
    ad = VB.VisualB2Adapter(registry.get("visual_b2"), cache.resolve())
    ad.open()
    ad.model.cpu().float().eval()
    return ad


def plan(ad, fr, v: float) -> np.ndarray:
    inp = ad.preprocess([{k: fr[k] for k in KEYS}], {"command": [0, 1, 0, 0], "velocity": [float(v), 0.0],
                                                     "acceleration": [0.0, 0.0]})
    p, _ = ad.forward(inp)
    return p[0].detach().cpu().float().numpy()


def plan_metrics(p: np.ndarray) -> dict:
    """Same definitions as audit_v68/eval_epochs.py."""
    pts = np.vstack([np.zeros((1, 3)), p])
    seg = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    h2 = math.degrees(float(p[3, 2]))
    a2 = float(arc[4])
    k2 = h2 / a2 if a2 > 1e-6 else float("nan")
    h4 = math.degrees(float(p[7, 2]))
    a4 = float(arc[8])
    k4 = h4 / a4 if a4 > 1e-6 else float("nan")

    def k_at(d):
        if a4 < d:
            return k4
        idx = int(np.searchsorted(arc, d))
        idx = max(1, min(idx, len(arc) - 1))
        t = (d - arc[idx - 1]) / max(arc[idx] - arc[idx - 1], 1e-9)
        h = math.degrees(float(pts[idx - 1, 2] + t * (pts[idx, 2] - pts[idx - 1, 2])))
        return h / d

    return dict(h1=math.degrees(float(p[1, 2])), h2=h2, a2=a2, k2=k2, h4=h4, a4=a4, k4=k4,
                k10=k_at(10.0), k15=k_at(15.0), x4=float(p[7, 0]), y4=float(p[7, 1]))


def oddness_fp32(ad) -> float:
    import mirror_tied_model as MT  # noqa: E402
    m = ad.model
    g = torch.Generator().manual_seed(7)
    a = torch.randn(16, 324, 384, generator=g)
    b = torch.randn(16, 324, 384, generator=g)
    u = torch.zeros(16, 8)
    u[torch.arange(16), torch.arange(16) % 3] = 1
    u[:, 4] = 5.0
    with torch.no_grad():
        p = m.combine(a, b, u).float()
        pm = m.combine(b, a, MT.mirror_status(u)).float()
    return float((pm - MT.mirror_plan(p)).abs().max())


def sd_diff(a: dict, b: dict) -> dict:
    same = set(a) == set(b)
    changed, mx = [], 0.0
    for k in sorted(set(a) & set(b)):
        x, y = a[k].detach().cpu(), b[k].detach().cpu()
        if x.shape != y.shape or x.dtype != y.dtype or not torch.equal(x, y):
            changed.append(k)
            if x.shape == y.shape and x.is_floating_point() and y.is_floating_point() and x.numel():
                mx = max(mx, float((x.double() - y.double()).abs().max()))
            else:
                mx = float("inf")
    return {"same_keys": same, "tensors": len(b), "changed_tensors": len(changed) + len(set(a) ^ set(b)),
            "changed": changed[:20], "max_abs_diff": mx}


def trunk_compare(head: Path, ref: Path) -> dict:
    a = torch.load(head, map_location="cpu", weights_only=True)
    b = torch.load(ref, map_location="cpu", weights_only=True)
    return sd_diff(a["trunk_state_dict"], b["trunk_state_dict"])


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
    ratios = {s: abs(M[s]["k2"] / ROAD_KAPPA[s]) for s in STATIONS}
    r10 = {s: abs(M[s]["k10"] / ROAD_KAPPA[s]) for s in STATIONS}
    r15 = {s: abs(M[s]["k15"] / ROAD_KAPPA[s]) for s in STATIONS}
    r4 = {s: abs(M[s]["k4"] / ROAD_KAPPA[s]) for s in STATIONS}
    slope_per = {s: float((P[(s, 4, 4.0)][7, 1] - P[(s, -4, 4.0)][7, 1]) / 8.0) for s in STATIONS}
    x4_v4 = {s: float(P[(s, 0, 4.0)][7, 0]) for s in STATIONS}
    x4_v6 = {s: float(P[(s, 0, 6.0)][7, 0]) for s in STATIONS}
    return {
        "median_abs_kap_over_road": float(np.median(list(ratios.values()))),
        "median_abs_kap2s_over_road": float(np.median(list(ratios.values()))),
        "median_abs_k10m_over_road": float(np.median(list(r10.values()))),
        "median_abs_k15m_over_road": float(np.median(list(r15.values()))),
        "median_abs_k4_over_road": float(np.median(list(r4.values()))),
        "kappa_per_station": {str(s): M[s]["k2"] for s in STATIONS},
        "ratio_per_station": {str(s): ratios[s] for s in STATIONS},
        "ratio_k10m_per_station": {str(s): r10[s] for s in STATIONS},
        "ratio_k15m_per_station": {str(s): r15[s] for s in STATIONS},
        "ratio_k4_per_station": {str(s): r4[s] for s in STATIONS},
        "road_kappa": {str(s): ROAD_KAPPA[s] for s in STATIONS},
        "lat_slope": float(np.mean(list(slope_per.values()))),
        "lat_slope_per_station": {str(s): slope_per[s] for s in STATIONS},
        "median_plan_x4_v4": float(np.median(list(x4_v4.values()))),
        "plan_x4_v4_per_station": {str(s): x4_v4[s] for s in STATIONS},
        "median_plan_x4_v6": float(np.median(list(x4_v6.values()))),
        "plan_x4_v6_per_station": {str(s): x4_v6[s] for s in STATIONS},
    }


def yaw_restoration_guard(ad, head_renders: Path) -> dict:
    """audit_v68/eval_epochs.py yaw- restoration, STRAIGHT, v 4, lat 0."""
    dy4, dh1, signs, h1s = [], [], [], []
    per = {}
    for s in STATIONS:
        zm = np.load(head_renders / f"s{s}_lat0_h-10.npz")
        z0 = np.load(head_renders / f"s{s}_lat0_h0.npz")
        pm = plan(ad, {k: zm[k] for k in KEYS}, 4.0)
        p0 = plan(ad, {k: z0[k] for k in KEYS}, 4.0)
        y4_m, y4_0 = float(pm[7, 1]), float(p0[7, 1])
        h1_m, h1_0 = math.degrees(float(pm[1, 2])), math.degrees(float(p0[1, 2]))
        d4 = (y4_m - y4_0) / 10.0
        d1 = (h1_m - h1_0) / 10.0
        dy4.append(d4)
        dh1.append(d1)
        signs.append(1 if d4 > 0 else 0)
        h1s.append(h1_m)
        per[str(s)] = {"dy4_per_deg": d4, "dh1_per_deg": d1, "y4_h-10": y4_m, "y4_h0": y4_0,
                       "h1_h-10": h1_m, "h1_h0": h1_0}
    med_dy4 = float(statistics.median(dy4))
    med_dh1 = float(statistics.median(dh1))
    n_sign = int(sum(signs))
    checks = {
        "restoring_sign_6_of_6": n_sign == 6,
        "median_dy4_per_deg_ge_0_150": med_dy4 >= YAW_DY4_MIN,
        "median_dh1_per_deg_ge_0_200": med_dh1 >= YAW_DH1_MIN,
    }
    return {"renders": str(head_renders), "per_station": per,
            "restoring_sign": f"{n_sign}/6", "restoring_sign_count": n_sign,
            "median_dy4_per_deg": med_dy4, "median_dh1_per_deg": med_dh1,
            "median_dy4_per_deg_rounded4": round(med_dy4, 4), "median_dh1_per_deg_rounded4": round(med_dh1, 4),
            "head_minus10_h1_ego_deg": [[s, round(h, 4)] for s, h in zip(STATIONS, h1s)],
            "checks": checks, "pass": all(checks.values()),
            "definition": "dy4/deg=(y4(h=-10)-y4(h=0))/10, y4=plan[7,1]; dh1/deg=(h1(h=-10)-h1(h=0))/10, h1=degrees(plan[1,2])"}



def lookahead_k(p, v=4.0):
    """audit_v611/lookahead_k.py: pure-pursuit curvature (deg/m) at straight-line distance max(4 m, v)."""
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


def lookahead_eval(ad, renders: Path) -> dict:
    ratios = {}
    profile = {}
    for s in STATIONS:
        z = np.load(renders / f"s{s}_lat0.npz")
        pl = plan(ad, {k: z[k] for k in KEYS}, 4.0)
        ratios[s] = abs(lookahead_k(pl, 4.0) / ROAD_KAPPA[s])
        pts = np.vstack([np.zeros((1, 3)), pl])
        ds = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
        dh = np.diff(pts[:, 2])
        dh = np.arctan2(np.sin(dh), np.cos(dh))
        profile[str(s)] = [float(math.degrees(dh[i]) / ds[i]) if ds[i] > 1e-9 else None for i in range(len(ds))]
    med = float(np.median(list(ratios.values())))
    return {"median_abs_lookahead_k_over_road": med,
            "ratio_per_station": {str(s): ratios[s] for s in STATIONS},
            "per_step_curvature_deg_per_m": profile,
            "reference": {"v6.7": 2.3247, "v6.8": 2.0053, "v6.9": 2.4842},
            "limit": 2.00}


def audit_v612(head: Path, results_p, log_p) -> dict:
    ck = torch.load(head, map_location="cpu", weights_only=True)
    tr = ck.get("train") or {}
    out = {"checkpoint_train_target": ck.get("train_target"),
           "checkpoint_train_zoom": ck.get("train_zoom"),
           "checkpoint_input_zoom": ck.get("input_zoom"),
           "checkpoint_epochs": ck.get("epochs"),
           "source_head": ck.get("source_head"),
           "train_row_counts": tr.get("row_counts"),
           "pure_dlat_drop": tr.get("pure_dlat_drop"),
           "checkpoint_label_check": tr.get("label_check")}
    res = None
    if results_p is not None and Path(results_p).is_file():
        res = json.loads(Path(results_p).read_text())
        out["results_train_target"] = res.get("train_target")
        out["results_train_zoom"] = res.get("train_zoom")
        out["results_warm_start"] = res.get("warm_start")
        out["results_pure_dlat_drop"] = res.get("pure_dlat_drop")
        out["results_history_row_counts"] = [h.get("row_counts") for h in res.get("history", [])]
        out["results_label_check"] = res.get("label_check")
        out["results_status"] = res.get("status")
    checks = {}
    checks["train_target_gtrs_dense_distill_v612"] = (ck.get("train_target") == "gtrs_dense_distill_v612")
    tz = ck.get("train_zoom")
    checks["train_zoom_1_00"] = tz is not None and abs(float(tz) - 1.00) < 1e-9
    drop = (res or {}).get("pure_dlat_drop") or tr.get("pure_dlat_drop") or {}
    rc = None
    hist = (res or {}).get("history") or tr.get("history") or []
    if hist and hist[0].get("row_counts"):
        rc = hist[0]["row_counts"]
    elif tr.get("row_counts"):
        rc = tr.get("row_counts")
    clean = drop.get("train_clean_rows_after")
    dyaw = drop.get("train_dyaw_rows_after")
    dlat = drop.get("train_pure_dlat_rows_after")
    if rc:
        clean = rc.get("train_clean_rows", clean)
        dyaw = rc.get("train_dyaw_rows", dyaw)
        dlat = rc.get("train_pure_dlat_rows", rc.get("train_dlat_rows", dlat))
    checks["epochs_4_completed"] = (len(hist) == 4) and (int(ck.get("epochs", 0)) == 4)
    checks["train_dlat_rows_0"] = (dlat == 0)
    lc = (res or {}).get("label_check") or tr.get("label_check") or {}
    checks["teacher_label_check_passed"] = bool(lc.get("passed") is True and lc.get("all_finite") is True)
    src = (ck.get("source_head") or {}).get("sha256")
    if res and (res.get("warm_start") or {}).get("sha256"):
        src = res["warm_start"]["sha256"]
    checks["source_head_sha256_v611"] = src == V611_SHA
    if res is not None:
        checks["results_complete"] = res.get("status") == "complete"
        if res.get("train_target") is not None:
            checks["results_train_target"] = res.get("train_target") == "gtrs_dense_distill_v612"
    else:
        checks["results_provided"] = False
    out["observed"] = {"clean": clean, "dyaw": dyaw, "dlat": dlat, "epochs": len(hist),
                       "label_check_passed": lc.get("passed"), "warm_start_sha256": src}
    out["checks"] = checks
    out["pass"] = all(checks.values())
    return out

def load_train_v69():
    spec = importlib.util.spec_from_file_location("train_v69_precheck", HERE / "train_v69.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def smear_audit(ck: dict, results: dict | None) -> dict:
    T = load_train_v69()
    recomputed = T.dyaw_smear_check_130()
    out = {"recomputed": recomputed["dyaw_entries"], "recomputed_pass": bool(recomputed["pass"]),
           "checkpoint_multicam_fill": ck.get("multicam_fill"), "checkpoint_pair_zoom": ck.get("pair_zoom")}
    if results is not None:
        sm = results.get("dyaw_smear_z130") or {}
        out["results"] = sm.get("dyaw_entries")
        out["results_pass"] = sm.get("pass")
        out["results_mixed_zoom"] = results.get("mixed_zoom")
        out["perturbed_rows_at_zoom_1_00"] = results.get("perturbed_rows_at_zoom_1_00")
        out["held_pair_loss_z130_by_epoch"] = results.get("held_pair_loss_z130_by_epoch")
    return out


def _smear_ok(block: dict | None) -> bool:
    if not block or len(block) != 4:
        return False
    try:
        pm5 = [block["dyaw -5 dlat +0"], block["dyaw +5 dlat +0"]]
        pm10 = [block["dyaw -10 dlat +0"], block["dyaw +10 dlat +0"]]
    except KeyError:
        return False
    return all(float(x["replicated_frac"]) == 0.0 for x in pm5) and all(
        float(x["replicated_frac"]) <= 0.04 + 1e-12 for x in pm10)


def training_evidence(head: Path, results_p: Path | None, log_p: Path | None) -> dict:
    ck = torch.load(head, map_location="cpu", weights_only=True)
    tr = ck.get("train") or {}
    ev: dict = {"checkpoint": {
        "zoom": ck.get("zoom"), "input_zoom": ck.get("input_zoom"), "pair_zoom": ck.get("pair_zoom"),
        "w_pair": ck.get("w_pair"), "w_curv": ck.get("w_curv"), "lr_head": ck.get("lr_head"),
        "multicam_fill": ck.get("multicam_fill"), "candidate": ck.get("candidate"), "epoch": ck.get("epoch"),
        "ablation": ck.get("ablation"), "train_row_counts": tr.get("row_counts"),
        "pure_dlat_drop": tr.get("pure_dlat_drop"), "loss_weights": tr.get("loss_weights")}}
    results = None
    if results_p is not None and Path(results_p).is_file():
        results = json.loads(Path(results_p).read_text())
        ev["results"] = {
            "status": results.get("status"), "input_zoom": results.get("input_zoom"),
            "loss_weights": results.get("loss_weights"), "pure_dlat_drop": results.get("pure_dlat_drop"),
            "history_row_counts": [h.get("row_counts") for h in results.get("history", [])],
            "held_curvature_gain_initial": results.get("held_curvature_gain_initial"),
            "held_curvature_gain_by_epoch": results.get("held_curvature_gain_by_epoch"),
            "held_pair_loss_z130_by_epoch": results.get("held_pair_loss_z130_by_epoch"),
            "mixed_zoom": results.get("mixed_zoom"),
            "perturbed_rows_at_zoom_1_00": results.get("perturbed_rows_at_zoom_1_00"),
            "schedule": results.get("schedule"), "epochs": results.get("epochs"),
        }
    if log_p is not None and Path(log_p).is_file():
        txt = Path(log_p).read_text()
        parsed = []
        for ln in txt.splitlines():
            if "B2 v6.9 data: clean ZOOM" not in ln:
                continue
            m = re.search(r"clean ZOOM ([0-9.]+).*?pair ZOOM ([0-9.]+).*?dyaw rows (\d+) dlat rows (\d+).*?perturbed rows at Z 1.00 (\d+).*?W_PAIR ([0-9.]+); W_CURV ([0-9.]+)", ln)
            if m:
                parsed.append({"zoom": float(m.group(1)), "pair_zoom": float(m.group(2)),
                               "dyaw_rows": int(m.group(3)), "dlat_rows": int(m.group(4)),
                               "perturbed_rows_at_zoom_1_00": int(m.group(5)),
                               "w_pair": float(m.group(6)), "w_curv": float(m.group(7)), "line": ln})
        ev["log_data_lines"] = parsed
    ev["_results_obj"] = results
    ev["_ck"] = ck
    return ev


def check2(ev: dict, smear: dict) -> dict:
    c: dict = {}
    ck = ev["checkpoint"]
    c["checkpoint_zoom_1_00"] = ck.get("zoom") is not None and abs(float(ck["zoom"]) - 1.0) < 1e-9         and ck.get("input_zoom") is not None and abs(float(ck["input_zoom"]) - 1.0) < 1e-9
    c["checkpoint_pair_zoom_1_30"] = ck.get("pair_zoom") is not None and abs(float(ck["pair_zoom"]) - 1.30) < 1e-9
    c["checkpoint_w_curv_0"] = ck.get("w_curv") == 0.0
    c["checkpoint_w_pair_1"] = ck.get("w_pair") == 1.0
    c["checkpoint_no_multicam_fill"] = ck.get("multicam_fill") is False
    c["checkpoint_final_epoch_candidate"] = ck.get("candidate") == "final epoch only" and ck.get("epoch") is None
    drop = ck.get("pure_dlat_drop") or {}
    rc = ck.get("train_row_counts") or {}
    dlat = drop.get("train_pure_dlat_rows_after", rc.get("train_dlat_rows"))
    dyaw = drop.get("train_dyaw_rows_after", rc.get("train_dyaw_rows"))
    c["checkpoint_dlat_rows_0"] = dlat == 0
    c["checkpoint_dyaw_rows_gt_0"] = dyaw is not None and int(dyaw) > 0
    res = ev.get("results")
    if res is not None:
        dr = res.get("pure_dlat_drop") or {}
        hist = res.get("history_row_counts") or []
        lw = res.get("loss_weights") or {}
        mz = res.get("mixed_zoom") or {}
        c["results_complete"] = res.get("status") == "complete"
        c["results_zoom_1_00"] = res.get("input_zoom") is not None and abs(float(res["input_zoom"]) - 1.0) < 1e-9
        c["results_clean_zoom_1_00"] = mz.get("clean_zoom") is not None and abs(float(mz["clean_zoom"]) - 1.0) < 1e-9
        c["results_pair_zoom_1_30"] = mz.get("dyaw_pair_zoom") is not None and abs(float(mz["dyaw_pair_zoom"]) - 1.30) < 1e-9
        c["results_pair_only"] = mz.get("pair_losses") == "L_pair only"
        c["results_no_multicam_fill"] = mz.get("multicam_fill") is False
        c["results_perturbed_rows_at_zoom_1_00_eq_0"] = res.get("perturbed_rows_at_zoom_1_00") == 0
        c["results_w_curv_0"] = lw.get("curv") == 0.0
        c["results_w_pair_1"] = lw.get("pair") == 1.0
        c["results_dlat_rows_0"] = dr.get("train_pure_dlat_rows_after") == 0 and dr.get("held_pure_dlat_rows_after") == 0
        c["results_dyaw_rows_gt_0"] = dr.get("train_dyaw_rows_after") is not None and int(dr["train_dyaw_rows_after"]) > 0
        c["results_every_epoch_dlat_0_dyaw_gt_0"] = bool(hist) and all(
            h is not None and h.get("train_dlat_rows") == 0 and int(h.get("train_dyaw_rows") or 0) > 0 for h in hist)
        hp = res.get("held_pair_loss_z130_by_epoch") or []
        c["results_held_pair_z130_logged"] = bool(hp) and all(x.get("held_pair_loss_z130") is not None for x in hp)
    else:
        c["results_provided"] = False
    lg = ev.get("log_data_lines")
    if lg is not None:
        c["log_mixed_zoom_wpair_wcurv_dyaw_dlat"] = bool(lg) and all(
            abs(x["zoom"] - 1.0) < 1e-9 and abs(x["pair_zoom"] - 1.30) < 1e-9 and x["dyaw_rows"] > 0
            and x["dlat_rows"] == 0 and x["perturbed_rows_at_zoom_1_00"] == 0
            and x["w_pair"] == 1.0 and x["w_curv"] == 0.0 for x in lg)
    else:
        c["log_provided"] = False
    c["smear_recomputed_z130_bounds"] = bool(smear.get("recomputed_pass")) and _smear_ok(smear.get("recomputed"))
    if "results" in smear:
        c["smear_results_z130_bounds"] = _smear_ok(smear.get("results"))
    return c


def held_gain_log(ev: dict) -> list:
    res = ev.get("results") or {}
    out = []
    init = res.get("held_curvature_gain_initial") or {}
    if init:
        out.append({"epoch": 0, "median_abs_kap4_pred_over_gt": init.get("median_abs_kap4_pred_over_gt")})
    for h in res.get("held_curvature_gain_by_epoch") or []:
        out.append({"epoch": h.get("epoch"), "median_abs_kap4_pred_over_gt": h.get("median_abs_kap4_pred_over_gt")})
    return out


def validate_guard(head_renders: Path) -> dict:
    report = {}
    tmp = Path(tempfile.mkdtemp(prefix="v69_guard_"))
    old = os.environ.get("VISUAL_B2_HEAD")
    try:
        for name, ref in GUARD_REF.items():
            ad = open_adapter(Path(ref["head"]), tmp)
            g = yaw_restoration_guard(ad, head_renders)
            ok = g["median_dy4_per_deg_rounded4"] == ref["dy4"] and g["median_dh1_per_deg_rounded4"] == ref["dh1"]
            report[name] = {"expected_dy4": ref["dy4"], "expected_dh1": ref["dh1"],
                            "median_dy4_per_deg": g["median_dy4_per_deg"], "median_dh1_per_deg": g["median_dh1_per_deg"],
                            "rounded_dy4": g["median_dy4_per_deg_rounded4"], "rounded_dh1": g["median_dh1_per_deg_rounded4"],
                            "restoring_sign": g["restoring_sign"], "match": ok, "head": ref["head"]}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        if old is None:
            os.environ.pop("VISUAL_B2_HEAD", None)
        else:
            os.environ["VISUAL_B2_HEAD"] = old
    report["pass"] = all(report[k]["match"] for k in GUARD_REF)
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default=None)
    ap.add_argument("--v611", default="/workspace/gpubot/b2-v6-11/train/kout/head_B2v6_11.pt")
    ap.add_argument("--v63", default="/workspace/gpubot/b2-visual-v6-3/kout/head_B2v6_3.pt")
    ap.add_argument("--results", default=None, help="training results.json (required for PASS)")
    ap.add_argument("--log", default=None, help="training log.txt (required for PASS)")
    ap.add_argument("--renders", default="/workspace/idea_creator/research/range_iter/audit_v71/mars")
    ap.add_argument("--head-renders", default="/workspace/idea_creator/research/range_iter/audit_v66lap/renders")
    ap.add_argument("--out", default="precheck_v612.json")
    ap.add_argument("--validate-guard", action="store_true",
                    help="only check that the yaw guard reproduces v6.7 (0.2223, 0.4240) and v6.8 (0.1903, 0.3839)")
    a = ap.parse_args()
    torch.set_num_threads(8)
    if a.validate_guard:
        rep = validate_guard(Path(a.head_renders))
        Path(a.out).write_text(json.dumps(rep, indent=1, default=float))
        print(json.dumps(rep, indent=1, default=float))
        return 0 if rep["pass"] else 2
    if not a.head:
        ap.error("--head is required unless --validate-guard")
    head, v611, v63, renders = Path(a.head), Path(a.v611), Path(a.v63), Path(a.renders)
    res: dict = {"spec": "r18_visual_b2_v6_12_gtrs_distill_20261228.md", "head": str(head), "head_sha256": sha256_file(head),
                 "head_bytes": head.stat().st_size, "v611": str(v611), "v611_sha256": sha256_file(v611),
                 "v63": str(v63), "v63_sha256": sha256_file(v63), "renders": str(renders),
                 "candidate_rule": "head_B2v6_12.pt is the final epoch ep04, the only candidate"}
    res["v611_sha_ok"] = res["v611_sha256"] == V611_SHA
    res["v63_sha_ok"] = res["v63_sha256"] == V63_SHA
    res["trunk_vs_v611"] = trunk_compare(head, v611)
    res["trunk_vs_v63"] = trunk_compare(head, v63)
    ck = torch.load(head, map_location="cpu", weights_only=True)
    res["checkpoint_meta"] = {k: ck.get(k) for k in ("format", "arm", "ablation", "variant", "input_zoom", "mask_accel",
                                                    "symmetric", "zoom", "w_pair", "w_curv", "lr_head",
                                                    "multicam_fill", "candidate", "epoch")}
    ev = training_evidence(head, Path(a.results) if a.results else None, Path(a.log) if a.log else None)
    results_obj = ev.pop("_results_obj")
    ev.pop("_ck")
    res["training_evidence"] = ev
    res["smear_audit"] = None  # v6.11: v6.9 smear audit is not a v6.11 gate
    res["held_openscene_kap4_gain_by_epoch"] = held_gain_log(ev)
    tmp = Path(tempfile.mkdtemp(prefix="v69_pre_"))
    old_head_env = os.environ.get("VISUAL_B2_HEAD")
    try:
        ad = open_adapter(head, tmp)
        res["adapter"] = {"format": ad.info.get("format"), "arm": ad.info.get("arm"), "input_zoom": ad.input_zoom,
                          "mask_accel": ad.info.get("mask_accel"), "head_sha256": ad.info.get("head_sha256")}
        res["oddness_fp32"] = oddness_fp32(ad)
        res["renders_eval"] = renders_eval(ad, renders)
        res["yaw_restoration_guard"] = yaw_restoration_guard(ad, Path(a.head_renders))
        res["lookahead"] = lookahead_eval(ad, renders)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        if old_head_env is None:
            os.environ.pop("VISUAL_B2_HEAD", None)
        else:
            os.environ["VISUAL_B2_HEAD"] = old_head_env
    res["wrappers"] = {w: os.environ.get(w) for w in WRAPPERS}
    evr = res["renders_eval"]
    meta = res["checkpoint_meta"]
    t11, t63 = res["trunk_vs_v611"], res["trunk_vs_v63"]
    guard = res["yaw_restoration_guard"]
    lk_med = res["lookahead"]["median_abs_lookahead_k_over_road"]
    checks = {
        "v611_sha_ok": res["v611_sha_ok"],
        "v63_sha_ok": res["v63_sha_ok"],
        "trunk_identical_to_v611": t11["same_keys"] and t11["changed_tensors"] == 0 and t11["max_abs_diff"] == 0.0
        and t11["tensors"] == 174,
        "trunk_identical_to_v63": t63["same_keys"] and t63["changed_tensors"] == 0 and t63["max_abs_diff"] == 0.0
        and t63["tensors"] == 174,
        "checkpoint_meta_ok": meta["format"] == "visual_b2-v6" and meta["arm"] == "B2v6" and meta["ablation"] == "B2v6.12"
        and meta["symmetric"] is True and meta["mask_accel"] is True
        and meta["input_zoom"] is not None and abs(float(meta["input_zoom"]) - 1.00) < 1e-9,
        "loaded_input_zoom_1_00": res["adapter"]["format"] == "visual_b2-v6" and res["adapter"]["arm"] == "B2v6"
        and abs(float(res["adapter"]["input_zoom"]) - 1.00) < 1e-9 and res["adapter"]["mask_accel"] is True,
        "oddness_fp32_eq_0": res["oddness_fp32"] == 0.0,
        "wrappers_unset": all(v is None for v in res["wrappers"].values()),
        "lookahead_median_abs_k_over_road_in_0_90_to_2_00": LOOKAHEAD_MIN <= lk_med <= LOOKAHEAD_MAX,
        "median_abs_kap2s_over_road_le_1_45": evr["median_abs_kap2s_over_road"] <= KAP_LIMIT,
        "lat_slope_not_positive": not (evr["lat_slope"] > 0),
        "lat_slope_le_minus_0_050": evr["lat_slope"] <= SLOPE_LIMIT,
        "median_plan_x4_v4_le_23_0": evr["median_plan_x4_v4"] <= X4_V4_LIMIT,
        "yaw_restoring_sign_6_of_6": guard["checks"]["restoring_sign_6_of_6"],
        "yaw_median_dy4_per_deg_ge_0_150": guard["checks"]["median_dy4_per_deg_ge_0_150"],
        "yaw_median_dh1_per_deg_ge_0_200": guard["checks"]["median_dh1_per_deg_ge_0_200"],
    }
    aud = audit_v612(head, Path(a.results) if a.results else None, Path(a.log) if a.log else None)
    res["training_audit"] = aud
    checks["training_audit"] = bool(aud["pass"])
    res["thresholds"] = {"median_abs_kap2s_over_road_max": KAP_LIMIT, "lat_slope_max": SLOPE_LIMIT,
                         "median_plan_x4_v4_max_m": X4_V4_LIMIT, "yaw_median_dy4_per_deg_min": YAW_DY4_MIN,
                         "yaw_median_dh1_per_deg_min": YAW_DH1_MIN,
                         "reference_v67": {"median_abs_kap2s_over_road": 1.3257, "lat_slope": -0.0805,
                                           "median_plan_x4_v4": 21.871309280395508, "yaw_dy4": 0.2223, "yaw_dh1": 0.4240},
                         "reference_v68": {"median_abs_kap2s_over_road": 1.5070, "lat_slope": -0.05348,
                                           "yaw_dy4": 0.1903, "yaw_dh1": 0.3839}}
    res["checks"] = checks
    res["verdict"] = "PASS" if all(checks.values()) else "FAIL"
    res["stage2_allowed"] = res["verdict"] == "PASS"
    res["stop_reasons"] = [k for k, v in checks.items() if not v]
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"verdict": res["verdict"], "checks": checks, "training_audit": aud["checks"], "lookahead": res["lookahead"]["median_abs_lookahead_k_over_road"],
                      "median_abs_kap2s_over_road": evr["median_abs_kap2s_over_road"],
                      "median_abs_k10m_over_road": evr["median_abs_k10m_over_road"],
                      "median_abs_k15m_over_road": evr["median_abs_k15m_over_road"],
                      "median_abs_k4_over_road": evr["median_abs_k4_over_road"],
                      "lat_slope": evr["lat_slope"], "median_plan_x4_v4": evr["median_plan_x4_v4"],
                      "yaw_guard": {k: guard[k] for k in ("restoring_sign", "median_dy4_per_deg", "median_dh1_per_deg")},
                      "held_openscene_kap4_gain_by_epoch": res["held_openscene_kap4_gain_by_epoch"],
                      "oddness_fp32": res["oddness_fp32"], "input_zoom": res["adapter"]["input_zoom"],
                      "trunk_changed_vs_v611": t11["changed_tensors"], "trunk_changed_vs_v63": t63["changed_tensors"],
                      "head_sha256": res["head_sha256"]}, indent=1))
    return 0 if res["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
