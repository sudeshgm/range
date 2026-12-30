#!/usr/bin/env python3
"""DEL-S v1.1 Gate 1 CPU precheck (Idea Creator r24_elr_turn_weighted_curve_20261230.md).
No GPU. No B2 v6.3 head required (DEL-S v1.1 has its own end-to-end ResNet-34 encoder).
Renders are the same npz files as CNCB: s{s}_lat{0,-4,4}.npz and s{s}_lat0_h{0,-10}.npz.
Mars renders are diagnostic only (except yaw restoring sign 6/6 when renders are provided).

Gate 1 HARD checks (ANY FAIL -> exit 2, STOP before Stage 2):
  1  Integrity: weights_only=True load; format visual_dels11-v1 / arm DELSv1_1 / symmetric True;
     encoder_model vit_small_patch14_dinov2.lvd142m; teacher None / distillation False; train_zoom == input_zoom == 1.00;
     mask_accel True; param_count == 22,298,091; torch_version non-empty str; oddness_fp32 <= 1e-5;
     wrappers unset; dlat_rows == 0; epochs in (4, 6); results status complete.
  2  Moving-held OpenScene: held_recovery_1s >= 0.35.
  3  Mars audit_v66lap renders: yaw restoring sign == 6/6 (unless --skip-renders is explicitly passed).

Gate 1 DIAGNOSTIC ONLY (reported, never blocks Gate 1):
  kap4_gain, lookahead_ratio, kap2s_over_road, lat_slope, lat_slope_s350, dy4/deg, dh1/deg,
  wrapped_jump, swapped_cmd_y4_R_minus_S_median, cmd_bias_right,
  and bias-removed Mars render plans (STRAIGHT and RIGHT, to see whether any RIGHT curvature comes from the bias).

Usage:
  python3 gpu_jobs/mars-three/kaggle_b2_v6/kernel_dels_v1_1/cpu_precheck_dels_v1_1.py \
      --head /path/to/head_DELSv1_1.pt \
      --results /path/to/results.json \
      --renders <dir with s{s}_lat{0,-4,4}.npz> \
      --head-renders <dir with s{s}_lat0_h{0,-10}.npz> \
      --out /path/to/precheck_dels_v1_1.json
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

STATIONS = [40, 100, 200, 350, 450, 540]
ROAD_KAPPA = {40: -0.6284, 100: -0.4414, 200: -0.1204, 350: -0.6684, 450: -0.3178, 540: -0.8033}
KEYS = ("cam_l0", "cam_f0", "cam_r0")
WRAPPERS = ("GOV", "MIRROR_AVG", "TOAD", "EGO_CF", "ORACLE_EDGES")
MIN_HELD_REC_1S = 0.35
EXPECTED_PARAMS = 22_298_091
ALLOWED_EPOCHS = (4, 6)


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def open_adapter(head: Path, root: Path):
    import registry
    from adapters.visual_elr import VisualDels11Adapter as VisualElrAdapter

    d = root / "weights" / "visual_dels11"
    d.mkdir(parents=True, exist_ok=True)
    dst = d / head.name
    if not dst.exists():
        dst.symlink_to(head.resolve())
    os.environ["VISUAL_DELS11_HEAD"] = head.name
    ad = VisualElrAdapter(registry.get("visual_dels11"), root)
    ad.open()
    # CPU precheck: keep the whole evaluation on CPU FP32 even when a CUDA GPU is present.
    ad.model.float().cpu().eval()
    ad.device = "cpu"
    if isinstance(getattr(ad, "info", None), dict):
        ad.info["device"] = "cpu"
        ad.info["dtype"] = "fp32"
    return ad


def plan(ad, fr: dict, v: float, cmd: list[float] | None = None, use_bias: bool = True) -> np.ndarray:
    c = cmd if cmd is not None else [0.0, 1.0, 0.0, 0.0]
    ego = {"command": c, "velocity": [float(v), 0.0], "acceleration": [0.0, 0.0]}
    if use_bias:
        ad.reset()
        pl, _ex, _pr = ad.step([fr], ego)
        return np.asarray(pl.trajectory[0], dtype=np.float64)
    import visual_elr_model as ELR
    inp = ad.preprocess([fr], ego)
    st = inp["stitch"].to(ad.device)
    u = inp["status"].to(ad.device)
    x = st
    with torch.no_grad():
        pl = ad.model(x, u, use_bias=False).float().cpu().numpy()[0]
    return np.asarray(pl, dtype=np.float64)


def plan_metrics(p: np.ndarray) -> dict:
    pts = np.vstack([np.zeros((1, 2)), p[:, :2]])
    ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.cumsum(ds)
    k2 = math.degrees(float(p[3, 2])) / float(arc[3]) if arc[3] > 1e-6 else 0.0
    k4 = math.degrees(float(p[7, 2])) / float(arc[7]) if arc[7] > 1e-6 else 0.0
    return {"k2": k2, "k4": k4, "arc2s": float(arc[3]), "arc4s": float(arc[7])}


def load_frame(path: Path) -> dict[str, np.ndarray]:
    """Stored render: an npz with cam_l0, cam_f0 and cam_r0."""
    with np.load(path) as z:
        return {k: np.asarray(z[k]) for k in KEYS}


def oddness_fp32(ad) -> float:
    import mirror_tied_model as MT
    import visual_elr_model as ELR

    rng = np.random.default_rng(0)
    x = torch.from_numpy(rng.random((2, 3, 256, 1024), dtype=np.float32))
    u = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0, 4.0, 0.3, 0.2, -0.1], [0.0, 1.0, 0.0, 0.0, 5.5, -0.2, 0.0, 0.4]],
        dtype=torch.float32,
    )
    ad.device = "cpu"
    m = ad.model.float().cpu().eval()
    with torch.no_grad():
        pa = m(x, u)
        pb = m(torch.flip(x, dims=[-1]), MT.mirror_status(u))
    return float((pb - MT.mirror_plan(pa)).abs().max())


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
    bias_removed = {}
    for s in STATIONS:
        fr = load_frame(renders / f"s{s}_lat0.npz")
        k4 = {}
        for nm, cmd, use_bias in (
            ("right_with_bias", [0.0, 0.0, 1.0, 0.0], True),
            ("right_no_bias", [0.0, 0.0, 1.0, 0.0], False),
        ):
            q = plan(ad, fr, 4.0, cmd=cmd, use_bias=use_bias)
            k4[nm + "_kap2s"] = plan_metrics(q)["k2"]
            k4[nm + "_y4"] = float(q[7, 1])
        k4["straight_no_bias_kap2s"] = M[s]["k2"]  # STRAIGHT command bias is zero by symmetry
        bias_removed[f"s{s}"] = k4

    return {
        "median_abs_lookahead_k_over_road": float(np.median(list(ratios_la.values()))),
        "lookahead_ratio_per_station": {str(s): ratios_la[s] for s in STATIONS},
        "median_abs_kap2s_over_road": float(np.median(list(ratios_k2.values()))),
        "kap2s_ratio_per_station": {str(s): ratios_k2[s] for s in STATIONS},
        "lat_slope": float(np.mean(list(slope_per.values()))),
        "lat_slope_s350": float(slope_per[350]),
        "lat_slope_per_station": {str(s): slope_per[s] for s in STATIONS},
        "bias_removed_diagnostic": bias_removed,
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
        z0 = np.load(head_renders / f"s{s}_lat0_h0.npz")
        if not zp.is_file():
            plus[str(s)] = None
            continue
        pp = plan(ad, {k: np.load(zp)[k] for k in KEYS}, 4.0)
        p0 = plan(ad, {k: z0[k] for k in KEYS}, 4.0)
        # Spec diagnostic: -(y4(h+10) - y4(h0)) / 10. Positive is restoring.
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
    ap.add_argument("--results", default=None)
    ap.add_argument("--renders", default=os.environ.get("ELR_RENDERS"))
    ap.add_argument("--head-renders", default=os.environ.get("ELR_HEAD_RENDERS"))
    ap.add_argument("--skip-renders", action="store_true", help="Integrity-only check; never returns PASS, cannot launch")
    ap.add_argument("--out", default=None)
    ap.add_argument("--epoch-heads", default=None, help="Directory of head_DELSv1_1_epXX.pt files; diagnostic yaw report per epoch")
    a = ap.parse_args()

    head = Path(a.head)
    ck = torch.load(head, map_location="cpu", weights_only=True)
    res = json.loads(Path(a.results).read_text()) if a.results and Path(a.results).is_file() else None

    wrappers_set = {w: os.environ.get(w) for w in WRAPPERS if os.environ.get(w)}
    renders_dir = Path(a.renders) if a.renders else None
    head_renders_dir = Path(a.head_renders) if a.head_renders else None
    run_renders = (not a.skip_renders) and renders_dir is not None and renders_dir.is_dir() and head_renders_dir is not None and head_renders_dir.is_dir()
    if (not a.skip_renders) and not run_renders:
        raise SystemExit(
            f"Mars render directories not found (--renders {a.renders!r}, --head-renders {a.head_renders!r}). "
            "Run on the box CPU with the render dirs, or pass --skip-renders for integrity-only check."
        )

    epoch_yaw = None
    tmp = Path(tempfile.mkdtemp(prefix="dels_v1_1_precheck_"))
    try:
        ad = open_adapter(head, tmp)
        param_count = sum(p.numel() for p in ad.model.parameters())
        odd = oddness_fp32(ad)
        mars = renders_eval(ad, renders_dir) if run_renders else None
        yaw = yaw_restoration_guard(ad, head_renders_dir) if run_renders else None
        if run_renders and a.epoch_heads:
            epoch_yaw = {}
            for hp in sorted(Path(a.epoch_heads).glob("head_DELSv1_1_ep*.pt")):
                sub = Path(tempfile.mkdtemp(prefix="dels_v1_1_ep_", dir=tmp))
                ead = open_adapter(hp, sub)
                epoch_yaw[hp.name] = yaw_restoration_guard(ead, head_renders_dir)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    tr = ck.get("train") or {}
    held_sel = _selected_held_report(ck, res)
    kap4_gain = (held_sel.get("curvature_gain") or {}).get("median_abs_kap4_pred_over_gt")
    rec_1s = held_sel.get("held_recovery_heading_per_deg_1s")
    drop_info = (res or {}).get("pure_dlat_drop") or tr.get("pure_dlat_drop") or {}
    dlat_rem = drop_info.get("remaining_dlat_rows")
    ep_count = int(ck.get("epochs", 0))

    checks = {
        "meta_format_arm_sym": (ck.get("format") == "visual_dels11-v1" and ck.get("arm") == "DELSv1_1" and ck.get("symmetric") is True),
        "encoder_dinov2_vits14": ck.get("encoder_model") == "vit_small_patch14_dinov2.lvd142m",
        "no_teacher_no_distill": (ck.get("teacher") is None and ck.get("distillation") is False),
        "train_zoom_1_00": abs(float(ck.get("train_zoom", -1)) - 1.00) < 1e-9,
        "input_zoom_1_00": abs(float(ck.get("input_zoom", -1)) - 1.00) < 1e-9 and abs(ad.input_zoom - 1.00) < 1e-9,
        "mask_accel_true": ck.get("mask_accel") is True,
        "torch_version_recorded": isinstance(ck.get("torch_version"), str) and len(ck.get("torch_version", "")) > 0,
        "param_count_22298091": param_count == EXPECTED_PARAMS,
        "oddness_fp32_zero": odd <= 1e-5,
        "wrappers_unset": not wrappers_set,
        "dlat_rows_zero": dlat_rem == 0,
        "epochs_4_or_6": ep_count in ALLOWED_EPOCHS,
        "results_complete": (res is None or res.get("status") == "complete"),
        "held_recovery_1s_ge_0_35": (rec_1s is not None and float(rec_1s) >= MIN_HELD_REC_1S),
    }
    if run_renders:
        checks["mars_yaw_sign_6_of_6"] = bool(yaw["restoring_sign_6_of_6"])

    verdict = "PASS" if all(checks.values()) else "FAIL"
    if verdict == "PASS" and not run_renders:
        verdict = "SKIPPED_RENDERS"
    report = {
        "verdict": verdict,
        "precheck_device": "cpu",
        "selection": tr.get("selection") or (res or {}).get("selection"),
        "selection_fallback": tr.get("selection_fallback", (res or {}).get("selection_fallback")),
        "head": str(head),
        "head_sha256": sha256_file(head),
        "selected_epoch": ck.get("selected_epoch") or tr.get("selected_epoch"),
        "epochs": ep_count,
        "param_count": param_count,
        "torch_version_ckpt": ck.get("torch_version"),
        "torch_version_precheck": str(torch.__version__),
        "oddness_fp32": odd,
        "wrappers_set": wrappers_set,
        "renders_checked": run_renders,
        "held_openscene_moving": {
            "b1_loss_final": held_sel.get("b1_loss_final"),
            "kap4_gain_selected": kap4_gain,
            "held_recovery_1s_selected": rec_1s,
            "held_recovery_1s_threshold": MIN_HELD_REC_1S,
            "held_recovery_4s_selected": held_sel.get("held_recovery_heading_per_deg_4s"),
            "wrapped_jump_selected": held_sel.get("wrapped_jump"),
            "label_wrapped_jump": held_sel.get("label_wrapped_jump"),
            "swapped_cmd_y4_R_minus_S_median": held_sel.get("swapped_cmd_y4_R_minus_S_median"),
            "cmd_bias_right": held_sel.get("cmd_bias_right"),
            "road_sign_LEFT": held_sel.get("road_sign_LEFT"),
            "road_sign_STRAIGHT": held_sel.get("road_sign_STRAIGHT"),
            "road_sign_RIGHT": held_sel.get("road_sign_RIGHT"),
            "kap4_gain_by_epoch": (res or {}).get("held_curvature_gain_by_epoch") or tr.get("held_curvature_gain_by_epoch"),
            "held_recovery_by_epoch": (res or {}).get("held_recovery_by_epoch") or tr.get("held_recovery_by_epoch"),
        },
        "diagnostics_only": {
            "kap4_gain": kap4_gain,
            "lookahead_ratio": mars["median_abs_lookahead_k_over_road"] if mars else None,
            "kap2s_over_road": mars["median_abs_kap2s_over_road"] if mars else None,
            "lat_slope": mars["lat_slope"] if mars else None,
            "lat_slope_s350": mars["lat_slope_s350"] if mars else None,
            "dy4_per_deg": yaw["median_dy4_per_deg"] if yaw else None,
            "dh1_per_deg": yaw["median_dh1_per_deg"] if yaw else None,
            "wrapped_jump": held_sel.get("wrapped_jump"),
            "label_wrapped_jump": held_sel.get("label_wrapped_jump"),
            "swapped_cmd_y4_R_minus_S_median": held_sel.get("swapped_cmd_y4_R_minus_S_median"),
            "cmd_bias_right": held_sel.get("cmd_bias_right"),
        },
        "mars_renders": mars,
        "mars_yaw_guard": yaw,
        "epoch_yaw_diagnostic": epoch_yaw,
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
