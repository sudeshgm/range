#!/usr/bin/env python3
"""Visual-Only B2 v6.8 CPU pre-checks before Stage 2 (Idea Creator r14_visual_b2_v6_8_20261227.md, "CPU checks before Stage 2").
No GPU. head_B2v6_8.pt = head trained head-only from head_B2v6_6.pt at native ZOOM 1.00 on clean OpenScene rows only. Checks:
  1  trunk tensors identical to head_B2v6_3.pt (sha256 f7810fa2...) and to head_B2v6_6.pt (sha256 8ae0c9c4...): 0 changed,
     max abs diff exactly 0.0
  2  saved input_zoom is 1.00 (format visual_b2-v6, arm B2v6, ablation B2v6.8, mask_accel True) and the adapter loads it at
     1.00; fp32 oddness residual 0.000
  3  training log / results / checkpoint show ZOOM 1.00 and zero dyaw rows and zero dlat rows (0 perturbation rows, W_PAIR 0)
  4  saved Mars probe renders, STRAIGHT, head 0, v 4, lat 0: median |kap/road| <= 1.45 (v6.7 was 1.326)
  5  lateral slope (mean over s40/100/200/350/450/540 of (y4(+4) - y4(-4)) / 8) <= -0.0345 (v6.7 about -0.080).
     If the slope is positive, stop.
  6  median plan_x4 at v 4 <= 21.871 m (not longer than v6.7). If longer, stop. Median plan_x4 at v 6 reported.
  7  report head -10 deg ego-frame plan h1 at the six stations (lat 0, STRAIGHT, v 4; negative = plan continues right).
     Report only, not a check.
  +  wrappers unset (GOV, MIRROR_AVG, TOAD, EGO_CF, ORACLE_EDGES).
Usage:
  python kaggle_b2_v6/kernel_v68/cpu_precheck_v68.py --head /workspace/gpubot/b2-v6-8/train/kout/head_B2v6_8.pt \\
      --v66 /workspace/gpubot/b2-v6-6/train/kout/head_B2v6_6.pt --v63 /workspace/gpubot/b2-visual-v6-3/kout/head_B2v6_3.pt \\
      --results /workspace/gpubot/b2-v6-8/train/kout/results.json --log /workspace/gpubot/b2-v6-8/train/kout/log.txt \\
      --renders /workspace/idea_creator/research/range_iter/audit_v71/mars \\
      --head-renders /workspace/idea_creator/research/range_iter/audit_v66lap/renders \\
      --out /workspace/gpubot/b2-v6-8/precheck_v68.json
Exit code 0 = PASS (go to Stage 2), 2 = FAIL / STOP.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
JOB = HERE.parent.parent
for _p in (JOB, JOB / "adapters"):
    sys.path.insert(0, str(_p))

V66_SHA = "8ae0c9c4eece73919e6fffd50cc2581506f25e5d47cfe4b96fd94a0aec87132f"
V63_SHA = "f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b"
STATIONS = [40, 100, 200, 350, 450, 540]
# road_kappa_deg_per_m, STRAIGHT, head 0, v 4, lat 0, from the v6.6 Stage 2 probe (full_memzero.csv), as cpu_precheck_v67.py
ROAD_KAPPA = {40: -0.6284, 100: -0.4414, 200: -0.1204, 350: -0.6684, 450: -0.3178, 540: -0.8033}
KEYS = ("cam_l0", "cam_f0", "cam_r0")
WRAPPERS = ("GOV", "MIRROR_AVG", "TOAD", "EGO_CF", "ORACLE_EDGES")
KAP_LIMIT = 1.45
SLOPE_LIMIT = -0.0345
X4_V4_LIMIT = 21.871309280395508  # v6.7 CPU pre-check median plan_x4 at v 4 (reported as 21.871 m); not longer than v6.7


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


def kap2(p: np.ndarray) -> float:
    arc = np.sum(np.linalg.norm(np.diff(np.vstack([np.zeros(2), p[:4, :2]]), axis=0), axis=1))
    return float(np.degrees(p[3, 2]) / arc)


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
    kaps = {s: kap2(P[(s, 0, 4.0)]) for s in STATIONS}
    ratios = {s: abs(kaps[s] / ROAD_KAPPA[s]) for s in STATIONS}
    slope_per = {s: float((P[(s, 4, 4.0)][7, 1] - P[(s, -4, 4.0)][7, 1]) / 8.0) for s in STATIONS}
    x4_v4 = {s: float(P[(s, 0, 4.0)][7, 0]) for s in STATIONS}
    x4_v6 = {s: float(P[(s, 0, 6.0)][7, 0]) for s in STATIONS}
    return {
        "median_abs_kap_over_road": float(np.median(list(ratios.values()))),
        "kappa_per_station": {str(s): kaps[s] for s in STATIONS},
        "ratio_per_station": {str(s): ratios[s] for s in STATIONS},
        "road_kappa": {str(s): ROAD_KAPPA[s] for s in STATIONS},
        "lat_slope": float(np.mean(list(slope_per.values()))),
        "lat_slope_per_station": {str(s): slope_per[s] for s in STATIONS},
        "median_plan_x4_v4": float(np.median(list(x4_v4.values()))),
        "plan_x4_v4_per_station": {str(s): x4_v4[s] for s in STATIONS},
        "median_plan_x4_v6": float(np.median(list(x4_v6.values()))),
        "plan_x4_v6_per_station": {str(s): x4_v6[s] for s in STATIONS},
    }


def head_minus10(ad, head_renders: Path) -> dict:
    """Report only: ego-frame plan heading at plan pose index 1 (0.5 s, the probe plan_h1), STRAIGHT, lat 0, head -10 deg, v 4."""
    out = []
    for s in STATIONS:
        f = head_renders / f"s{s}_lat0_h-10.npz"
        if not f.is_file():
            out.append([s, None])
            continue
        z = np.load(f)
        p = plan(ad, {k: z[k] for k in KEYS}, 4.0)
        out.append([s, round(float(math.degrees(p[1, 2])), 4)])  # plan pose index 1 = probe plan_h1 (0.5 s)
    return {"head_minus10_h1_ego_deg": out, "note": "negative = plan continues right; report only, not a check",
            "renders": str(head_renders)}


def training_evidence(head: Path, results: Path | None, log: Path | None) -> dict:
    """Check 3: ZOOM 1.00 and zero dyaw / dlat rows, from the checkpoint metadata and the training results / log."""
    ck = torch.load(head, map_location="cpu", weights_only=True)
    ev: dict = {"checkpoint": {"zoom": ck.get("zoom"), "input_zoom": ck.get("input_zoom"), "w_pair": ck.get("w_pair"),
                               "perturbations": ck.get("perturbations"), "perturbed_rows": ck.get("perturbed_rows")}}
    tr = ck.get("train") or {}
    rc = tr.get("row_counts") or {}
    ev["checkpoint_train_row_counts"] = rc
    ev["checkpoint_train_zoom"] = tr.get("zoom")
    ev["checkpoint_train_w_pair"] = tr.get("w_pair")
    if results is not None and Path(results).is_file():
        r = json.loads(Path(results).read_text())
        ev["results"] = {"status": r.get("status"), "input_zoom": r.get("input_zoom"), "zoom": r.get("zoom"),
                         "perturbed_drop": r.get("perturbed_drop"),
                         "history_row_counts": [h.get("row_counts") for h in r.get("history", [])],
                         "loss_weights": r.get("loss_weights")}
    if log is not None and Path(log).is_file():
        txt = Path(log).read_text()
        lines = [ln for ln in txt.splitlines() if "B2 v6.8 data: ZOOM" in ln]
        parsed = []
        for ln in lines:
            m = re.search(r"ZOOM ([0-9.]+).*?dyaw rows (\d+) dlat rows (\d+) perturbation rows (\d+)", ln)
            if m:
                parsed.append({"zoom": float(m.group(1)), "dyaw_rows": int(m.group(2)), "dlat_rows": int(m.group(3)),
                               "perturbation_rows": int(m.group(4)), "line": ln})
        ev["log_data_lines"] = parsed
    return ev


def check3(ev: dict) -> dict:
    c: dict = {}
    ck = ev["checkpoint"]
    c["checkpoint_zoom_1_00"] = ck.get("zoom") is not None and abs(float(ck["zoom"]) - 1.0) < 1e-9 \
        and ck.get("input_zoom") is not None and abs(float(ck["input_zoom"]) - 1.0) < 1e-9
    c["checkpoint_no_perturbations_listed"] = ck.get("perturbations") == []
    c["checkpoint_w_pair_0"] = ck.get("w_pair") == 0.0
    rc = ev.get("checkpoint_train_row_counts") or {}
    c["checkpoint_train_zero_dyaw_dlat_rows"] = bool(rc) and rc.get("train_dyaw_rows") == 0 and rc.get("train_dlat_rows") == 0 \
        and rc.get("train_perturbed_rows") == 0 and rc.get("held_dyaw_rows") == 0 and rc.get("held_dlat_rows") == 0
    res = ev.get("results")
    if res is not None:
        dr = res.get("perturbed_drop") or {}
        hist = res.get("history_row_counts") or []
        c["results_complete"] = res.get("status") == "complete"
        c["results_zoom_1_00"] = res.get("input_zoom") is not None and abs(float(res["input_zoom"]) - 1.0) < 1e-9
        c["results_drop_zero_rows_after"] = bool(dr) and dr.get("train_dyaw_rows_after") == 0 \
            and dr.get("train_dlat_rows_after") == 0 and dr.get("train_perturbed_rows_after") == 0 \
            and dr.get("held_dyaw_rows_after") == 0 and dr.get("held_dlat_rows_after") == 0
        c["results_every_epoch_zero_rows"] = bool(hist) and all(
            h is not None and h.get("train_dyaw_rows") == 0 and h.get("train_dlat_rows") == 0
            and h.get("dyaw_rows_seen_this_epoch") == 0 and h.get("dlat_rows_seen_this_epoch") == 0
            and h.get("perturbed_rows_seen_this_epoch") == 0 for h in hist)
        lw = res.get("loss_weights") or {}
        c["results_w_pair_0"] = lw.get("pair") == 0.0
    else:
        c["results_provided"] = False
    lg = ev.get("log_data_lines")
    if lg is not None:
        c["log_zoom_1_00_zero_dyaw_dlat_rows"] = bool(lg) and all(
            abs(x["zoom"] - 1.0) < 1e-9 and x["dyaw_rows"] == 0 and x["dlat_rows"] == 0 and x["perturbation_rows"] == 0
            for x in lg)
    else:
        c["log_provided"] = False
    return c


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True)
    ap.add_argument("--v66", default="/workspace/gpubot/b2-v6-6/train/kout/head_B2v6_6.pt")
    ap.add_argument("--v63", default="/workspace/gpubot/b2-visual-v6-3/kout/head_B2v6_3.pt")
    ap.add_argument("--results", default=None, help="training results.json (required for PASS)")
    ap.add_argument("--log", default=None, help="training log.txt (required for PASS)")
    ap.add_argument("--renders", default="/workspace/idea_creator/research/range_iter/audit_v71/mars")
    ap.add_argument("--head-renders", default="/workspace/idea_creator/research/range_iter/audit_v66lap/renders")
    ap.add_argument("--out", default="precheck_v68.json")
    a = ap.parse_args()
    torch.set_num_threads(8)
    head, v66, v63, renders = Path(a.head), Path(a.v66), Path(a.v63), Path(a.renders)
    res: dict = {"spec": "r14_visual_b2_v6_8_20261227.md", "head": str(head), "head_sha256": sha256_file(head),
                 "head_bytes": head.stat().st_size, "v66": str(v66), "v66_sha256": sha256_file(v66),
                 "v63": str(v63), "v63_sha256": sha256_file(v63), "renders": str(renders)}
    res["v66_sha_ok"] = res["v66_sha256"] == V66_SHA
    res["v63_sha_ok"] = res["v63_sha256"] == V63_SHA
    res["trunk_vs_v66"] = trunk_compare(head, v66)
    res["trunk_vs_v63"] = trunk_compare(head, v63)
    ck = torch.load(head, map_location="cpu", weights_only=True)
    res["checkpoint_meta"] = {k: ck.get(k) for k in ("format", "arm", "ablation", "variant", "input_zoom", "mask_accel",
                                                    "symmetric", "zoom", "w_pair")}
    res["training_evidence"] = training_evidence(head, Path(a.results) if a.results else None, Path(a.log) if a.log else None)
    tmp = Path(tempfile.mkdtemp(prefix="v68_pre_"))
    old_head_env = os.environ.get("VISUAL_B2_HEAD")
    try:
        ad = open_adapter(head, tmp)
        res["adapter"] = {"format": ad.info.get("format"), "arm": ad.info.get("arm"), "input_zoom": ad.input_zoom,
                          "mask_accel": ad.info.get("mask_accel"), "head_sha256": ad.info.get("head_sha256")}
        res["oddness_fp32"] = oddness_fp32(ad)
        res["renders_eval"] = renders_eval(ad, renders)
        res["head_minus10_report"] = head_minus10(ad, Path(a.head_renders))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        if old_head_env is None:
            os.environ.pop("VISUAL_B2_HEAD", None)
        else:
            os.environ["VISUAL_B2_HEAD"] = old_head_env
    res["wrappers"] = {w: os.environ.get(w) for w in WRAPPERS}
    ev = res["renders_eval"]
    meta = res["checkpoint_meta"]
    t66, t63 = res["trunk_vs_v66"], res["trunk_vs_v63"]
    checks = {
        "v66_sha_ok": res["v66_sha_ok"],
        "v63_sha_ok": res["v63_sha_ok"],
        "trunk_identical_to_v66": t66["same_keys"] and t66["changed_tensors"] == 0 and t66["max_abs_diff"] == 0.0,
        "trunk_identical_to_v63": t63["same_keys"] and t63["changed_tensors"] == 0 and t63["max_abs_diff"] == 0.0,
        "checkpoint_meta_ok": meta["format"] == "visual_b2-v6" and meta["arm"] == "B2v6" and meta["ablation"] == "B2v6.8"
        and meta["symmetric"] is True and meta["mask_accel"] is True
        and meta["input_zoom"] is not None and abs(float(meta["input_zoom"]) - 1.00) < 1e-9,
        "loaded_input_zoom_1_00": res["adapter"]["format"] == "visual_b2-v6" and res["adapter"]["arm"] == "B2v6"
        and abs(float(res["adapter"]["input_zoom"]) - 1.00) < 1e-9 and res["adapter"]["mask_accel"] is True,
        "oddness_fp32_eq_0": res["oddness_fp32"] == 0.0,
        "median_abs_kap_over_road_le_1_45": ev["median_abs_kap_over_road"] <= KAP_LIMIT,
        "lat_slope_not_positive": not (ev["lat_slope"] > 0),
        "lat_slope_le_minus_0_0345": ev["lat_slope"] <= SLOPE_LIMIT,
        "median_plan_x4_v4_le_21_871": ev["median_plan_x4_v4"] <= X4_V4_LIMIT,
        "wrappers_unset": all(v is None for v in res["wrappers"].values()),
    }
    c3 = check3(res["training_evidence"])
    res["check3_training_log"] = c3
    checks["training_log_zoom_1_00_zero_dyaw_dlat_rows"] = all(c3.values())
    res["thresholds"] = {"median_abs_kap_over_road_max": KAP_LIMIT, "lat_slope_max": SLOPE_LIMIT,
                         "median_plan_x4_v4_max_m": X4_V4_LIMIT,
                         "reference_v67": {"median_abs_kap_over_road": 1.326, "lat_slope": -0.0805,
                                           "median_plan_x4_v4": 21.871}}
    res["checks"] = checks
    res["verdict"] = "PASS" if all(checks.values()) else "FAIL"
    res["stage2_allowed"] = res["verdict"] == "PASS"
    res["stop_reasons"] = [k for k, v in checks.items() if not v]
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"verdict": res["verdict"], "checks": checks, "check3": c3,
                      "median_abs_kap_over_road": ev["median_abs_kap_over_road"], "lat_slope": ev["lat_slope"],
                      "median_plan_x4_v4": ev["median_plan_x4_v4"], "median_plan_x4_v6": ev["median_plan_x4_v6"],
                      "head_minus10_h1_ego_deg": res["head_minus10_report"]["head_minus10_h1_ego_deg"],
                      "oddness_fp32": res["oddness_fp32"], "input_zoom": res["adapter"]["input_zoom"],
                      "trunk_changed_vs_v66": t66["changed_tensors"], "trunk_changed_vs_v63": t63["changed_tensors"],
                      "head_sha256": res["head_sha256"]}, indent=1))
    return 0 if res["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
