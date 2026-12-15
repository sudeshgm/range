#!/usr/bin/env python3
"""Step 4: run the edge -> (lat, heading) estimator on the held-out test frames and report errors.

  python3 tools/cam_lat/evaluate.py [--far 15] [--near 5.4] [--tag base] [--methods a,b] [--calib] [--overlays N]

Per method: edge pixels from the segmentation (or the painted-line colour threshold) -> ground points -> centre-curve fit -> lat, heading.
Writes results/per_frame_<tag>.csv, results/metrics_<tag>.json and results/metrics_<tag>.md (overall and per part of the loop,
per road curvature, per visible edges, per |lat|). 'oracle_mask' feeds the TRUE road labels to the same geometry: a diagnostic
upper bound for the geometry, it is not a camera-only method.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time

import cv2
import numpy as np

from common import DATA, OUT, load_sim, project_ground, rig_numbers
from estimate import edges_from_lines, edges_from_mask, estimate, line_mask
import segment

SEG_METHODS = {"A_threshold": "threshold", "B_logreg": "logreg", "C_mlp": "mlp", "D_cnn": "cnn"}
ALL = list(SEG_METHODS) + ["E_paint_line", "diag_oracle_mask"]
SECTORS = 6


def summarise(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["ok"]]
    out = {"n": len(rows), "n_est": len(ok), "coverage": len(ok) / max(len(rows), 1)}
    if not ok:
        return out
    el = np.array([abs(r["lat_err"]) for r in ok]); eh = np.array([abs(r["head_err"]) for r in ok])
    out.update(lat_mae=float(el.mean()), lat_p50=float(np.median(el)), lat_p90=float(np.percentile(el, 90)),
               lat_bias=float(np.mean([r["lat_err"] for r in ok])), head_mae=float(eh.mean()), head_p50=float(np.median(eh)),
               head_p90=float(np.percentile(eh, 90)), head_bias=float(np.mean([r["head_err"] for r in ok])),
               lat_frac_under_1m=float((el < 1.0).mean()))
    # all frames, a missing estimate counts as predicting lat = 0, heading = 0 (the road-centred, road-parallel prior)
    fl = np.array([abs(r["lat_err"]) if r["ok"] else abs(r["lat_true"]) for r in rows])
    fh = np.array([abs(r["head_err"]) if r["ok"] else abs(r["head_true"]) for r in rows])
    out.update(all_lat_mae=float(fl.mean()), all_lat_p90=float(np.percentile(fl, 90)), all_head_mae=float(fh.mean()),
               all_head_p90=float(np.percentile(fh, 90)))
    return out


def groups(rows: list[dict], length: float) -> dict[str, list[dict]]:
    g: dict[str, list[dict]] = {}
    sec = length / SECTORS
    for r in rows:
        k = int(r["s"] // sec)
        g.setdefault(f"sector {k + 1} (s {k * sec:.0f}-{(k + 1) * sec:.0f} m)", []).append(r)
        kap = r["kappa_deg_per_m"]
        g.setdefault("curve: straight (|k|<0.1 deg/m)" if abs(kap) < 0.1 else "curve: left (k>=0.1)" if kap > 0 else "curve: right (k<=-0.1)", []).append(r)
        e = "both edges" if r["n_left"] and r["n_right"] else "left edge only" if r["n_left"] else "right edge only" if r["n_right"] else "no edge"
        g.setdefault("seen: " + e, []).append(r)
        pa = abs(r["pitch_deg"])
        g.setdefault("car pitch: " + ("|pitch|<5 deg" if pa < 5 else "5-10 deg" if pa < 10 else ">=10 deg"), []).append(r)
        g.setdefault("lat bin: " + ("|lat|<2.5" if abs(r["lat_true"]) < 2.5 else "|lat|>=2.5"), []).append(r)
        g.setdefault("heading bin: " + ("|head|<5" if abs(r["head_true"]) < 5 else "|head|>=5"), []).append(r)
    return dict(sorted(g.items()))


def row_md(name, s):
    if "lat_mae" not in s:
        return f"| {name} | {s['n']} | {s['n_est']} | - | - | - | - | - | - |"
    return (f"| {name} | {s['n']} | {s['n_est']} | {s['lat_mae']:.2f} | {s['lat_p90']:.2f} | {s['lat_bias']:+.2f} | "
            f"{s['head_mae']:.2f} | {s['head_p90']:.2f} | {s['head_bias']:+.2f} |")


HEAD = ("| group | n | with estimate | lat MAE m | lat p90 m | lat bias m | head MAE deg | head p90 deg | head bias deg |\n"
        "|---|---|---|---|---|---|---|---|---|")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--near", type=float, default=5.4)
    ap.add_argument("--far", type=float, default=15.0)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--methods", default=",".join(ALL))
    ap.add_argument("--calib", action="store_true", help="also fit a body pitch / roll tilt (weak priors) with the edges")
    ap.add_argument("--csigma", type=float, default=0.01)
    ap.add_argument("--side-check", action="store_true", help="single visible edge: try both sides, keep the one nearer the road centre")
    ap.add_argument("--wsigma", type=float, default=0.0, help="relative prior sigma for fitting the road width when both edges are seen (0 = fixed)")
    ap.add_argument("--overlays", type=int, default=0)
    ap.add_argument("--which", default="", help="comma list of frame ids to draw (default: the worst --overlays frames by lat error)")
    ap.add_argument("--overlay-method", default="E_paint_line")
    ap.add_argument("--split", default="test", help="test (held-out, reported) or train (only for choosing hyper-parameters)")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(4)
    t_cpu0 = time.process_time()
    ms, world, renderer, cam, pg = load_sim()
    rig = rig_numbers(cam)
    rows = segment.load_split(a.split)
    methods = a.methods.split(",")
    models = segment.load_models() if any(m in SEG_METHODS for m in methods) else {}
    line_cfg = json.loads((OUT / "models" / "line.json").read_text()) if "E_paint_line" in methods else None
    probs_dir = DATA / "probs"
    per_frame: list[dict] = []
    keep: dict[tuple, tuple] = {}
    for r in rows:
        k = r["k"]
        img = cv2.imread(str(DATA / a.split / f"f{k:03d}.png"))
        lab = cv2.imread(str(DATA / a.split / f"l{k:03d}.png"), 0)
        for m in methods:
            if m in SEG_METHODS:
                pth = probs_dir / f"{SEG_METHODS[m]}_{k:03d}.npy"
                p = np.load(pth).astype(np.float32) if pth.exists() and a.split == "test" else models[SEG_METHODS[m]].prob(img)
                L, R = edges_from_mask(p, rig, a.near, a.far)
                w = world.half
            elif m == "diag_oracle_mask":
                p = ((lab == 1) | (lab == 2)).astype(np.float32)
                L, R = edges_from_mask(p, rig, a.near, a.far)
                w = world.half
            else:
                mk = line_mask(img, line_cfg["thr_white"], line_cfg["thr_tophat"])
                L, R = edges_from_lines(mk, rig, a.near, a.far)
                w = world.half - 0.55
            e = estimate(L, R, rig, w, a.csigma, calib=a.calib, width_sigma=a.wsigma, side_check=a.side_check)
            row = dict(method=m, k=k, s=r["s"], lat_true=r["lat"], head_true=r["head"], kappa_deg_per_m=r["kappa_deg_per_m"],
                       pitch_deg=r["pitch_deg"], roll_deg=r["roll_deg"], ok=e["ok"], n_left=e["n_left"], n_right=e["n_right"])
            if e["ok"]:
                row.update(lat_est=e["lat"], head_est=e["head"], lat_err=e["lat"] - r["lat"], head_err=e["head"] - r["head"],
                           a=e["a"], b=e["b"], c=e["c"], dpitch=e.get("dpitch", 0.0), droll=e.get("droll", 0.0))
            per_frame.append(row)
            keep[(m, k)] = (L, R, e, w)
    cpu = time.process_time() - t_cpu0
    OUT.mkdir(exist_ok=True)
    cols = ["method", "k", "s", "lat_true", "head_true", "kappa_deg_per_m", "pitch_deg", "roll_deg", "ok", "n_left", "n_right",
            "lat_est", "head_est", "lat_err", "head_err", "a", "b", "c", "dpitch", "droll"]
    with open(OUT / f"per_frame_{a.tag}.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in per_frame:
            wr.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    metrics, md = {}, [f"# R3.3 camera-only lat / heading, {a.split} frames (n={len(rows)}), tag {a.tag}, band {a.near}-{a.far} m from the camera, calib={a.calib}\n"]
    for m in methods:
        mr = [r for r in per_frame if r["method"] == m]
        metrics[m] = {"overall": summarise(mr), "groups": {g: summarise(v) for g, v in groups(mr, world.length).items()}}
        md += [f"\n## {m}\n", HEAD, row_md("ALL", metrics[m]["overall"])]
        md += [row_md(g, s) for g, s in metrics[m]["groups"].items()]
        s = metrics[m]["overall"]
        if "all_lat_p90" in s:
            md.append(f"\nAll frames (no estimate = predict lat 0, heading 0): lat MAE {s['all_lat_mae']:.2f} m, p90 {s['all_lat_p90']:.2f} m; "
                      f"heading MAE {s['all_head_mae']:.2f} deg, p90 {s['all_head_p90']:.2f} deg. Frames with lat error < 1 m: {100 * s['lat_frac_under_1m']:.0f}% of those with an estimate.")
    metrics["cpu_s"] = cpu
    (OUT / f"metrics_{a.tag}.json").write_text(json.dumps(metrics, indent=1))
    (OUT / f"metrics_{a.tag}.md").write_text("\n".join(md) + "\n")
    with open(DATA / "cpu_log.txt", "a") as fh:
        fh.write(f"evaluate {a.tag} cpu_s={cpu:.1f}\n")
    print("\n".join(md))
    if a.overlays:
        import overlays
        overlays.make(a.overlays, a.tag, per_frame, keep, rows, world, ms, rig, method=a.overlay_method,
                      which=[int(x) for x in a.which.split(',')] if a.which else None)


if __name__ == "__main__":
    main()
