#!/usr/bin/env python3
"""Visual-Only B2 v6.10 CPU pre-check before Stage 2 (Idea Creator r16_visual_b2_v6_10_20261228.md, Gate 1).
Frozen v6.6 head plus learned path-preserving speed retime at Z 1.00.
Usage:
  python kaggle_b2_v6/kernel_v610/cpu_precheck_v610.py --head /workspace/gpubot/b2-v6-10/train/kout/head_B2v6_10.pt \\
      --results /workspace/gpubot/b2-v6-10/train/kout/results.json --log /workspace/gpubot/b2-v6-10/train/kout/log.txt \\
      --out /workspace/gpubot/b2-v6-10/precheck_v610.json
Exit 0 = PASS, 2 = FAIL.
"""
from __future__ import annotations

import argparse
import hashlib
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

V66_SHA = "8ae0c9c4eece73919e6fffd50cc2581506f25e5d47cfe4b96fd94a0aec87132f"
V63_SHA = "f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b"
STATIONS = [40, 100, 200, 350, 450, 540]
ROAD_KAPPA = {40: -0.6284, 100: -0.4414, 200: -0.1204, 350: -0.6684, 450: -0.3178, 540: -0.8033}
KEYS = ("cam_l0", "cam_f0", "cam_r0")
WRAPPERS = ("GOV", "MIRROR_AVG", "TOAD", "EGO_CF", "ORACLE_EDGES")
X4_LIMIT = 21.871309  # spec: median plan_x4 (STRAIGHT, v4, lat 0) < 21.871309 m
SPEED_REF_V67 = {"v4_arc2": 1.401, "v4_x4": 1.359, "v6_arc2": 1.003, "v6_x4": 0.954}


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def open_adapter(head: Path, root: Path):
    import visual_b2 as VB
    import registry
    cache = root / ("cache_" + head.stem)
    (cache / "weights" / "visual_b2").mkdir(parents=True, exist_ok=True)
    shutil.copy(head, cache / "weights" / "visual_b2" / head.name)
    os.environ["VISUAL_B2_HEAD"] = head.name
    ad = VB.VisualB2Adapter(registry.get("visual_b2"), cache.resolve())
    ad.open()
    ad.model.cpu().float().eval()
    return ad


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


def oddness_fp32(ad) -> float:
    import mirror_tied_model as MT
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


def pose_at(p, d=10.0):
    p = np.asarray(p, dtype=np.float64)
    pts = np.vstack([np.zeros((1, 3)), p])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1))])
    i = max(1, min(int(np.searchsorted(arc, d)), 8))
    t = (min(d, float(arc[-1])) - arc[i - 1]) / max(arc[i] - arc[i - 1], 1e-9)
    q = pts[i - 1] + t * (pts[i] - pts[i - 1])
    return float(q[1]), math.degrees(float(q[2]))


def arc2(p) -> float:
    pts = np.vstack([np.zeros((1, 3)), np.asarray(p, dtype=np.float64)])
    return float(np.linalg.norm(np.diff(pts[:5, :2], axis=0), axis=1).sum())


def plan_metrics(p: np.ndarray) -> dict:
    pts = np.vstack([np.zeros((1, 3)), p])
    seg = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    h2 = math.degrees(float(p[3, 2]))
    a2 = float(arc[4])
    k2 = h2 / a2 if a2 > 1e-6 else float("nan")
    return {"k2": k2, "x4": float(p[7, 0]), "y4": float(p[7, 1]), "h1": math.degrees(float(p[1, 2]))}


def tokens_of(ad, path: Path):
    import mirror_tied_model as MT
    z = np.load(path)
    fr = {k: z[k] for k in KEYS}
    inp = ad.preprocess([fr], {"command": [0, 1, 0, 0], "velocity": [4.0, 0.0], "acceleration": [0.0, 0.0]})
    with torch.no_grad():
        return ad.model.tokens(MT.stitch_to_trunk_input(inp["stitch"]))


def plans_from_tokens(ad, a, b, v: float, cmd: int):
    import visual_b2_model as B2
    u = torch.zeros(1, 8)
    u[0, cmd] = 1
    u[0, 4] = float(v)
    with torch.no_grad():
        ds, dpsi, g = ad.model.steps_and_scale(a, b, u)
        cand = ad.model.combine(a, b, u)[0].detach().cpu().float().numpy()
        base = B2.unicycle_integrate(ds, dpsi)[0].detach().cpu().float().numpy()
    return cand, base, float(g.detach().cpu().reshape(-1)[0])


def training_evidence(head: Path, results_p: Path | None, log_p: Path | None) -> dict:
    ck = torch.load(head, map_location="cpu", weights_only=True)
    tr = ck.get("train") or {}
    ev = {"checkpoint": {"zoom": ck.get("zoom"), "input_zoom": ck.get("input_zoom"), "w_pair": ck.get("w_pair"),
                         "perturbations": ck.get("perturbations"), "perturbed_rows": ck.get("perturbed_rows")},
          "checkpoint_train_row_counts": tr.get("row_counts") or {},
          "checkpoint_train_zoom": tr.get("zoom"), "checkpoint_train_w_pair": tr.get("w_pair")}
    if results_p is not None and Path(results_p).is_file():
        r = json.loads(Path(results_p).read_text())
        ev["results"] = {"status": r.get("status"), "input_zoom": r.get("input_zoom"), "zoom": r.get("zoom"),
                         "perturbed_drop": r.get("perturbed_drop"),
                         "history_row_counts": [h.get("row_counts") for h in r.get("history", [])],
                         "loss_weights": r.get("loss_weights"),
                         "held_speed_loss_initial": r.get("held_speed_loss_initial"),
                         "held_speed_loss_by_epoch": r.get("held_speed_loss_by_epoch")}
    if log_p is not None and Path(log_p).is_file():
        txt = Path(log_p).read_text()
        parsed = []
        for ln in txt.splitlines():
            if "B2 v6.10 data: ZOOM" not in ln:
                continue
            m = re.search(r"ZOOM ([0-9.]+).*?dyaw rows (\d+) dlat rows (\d+) perturbation rows (\d+)", ln)
            if m:
                parsed.append({"zoom": float(m.group(1)), "dyaw_rows": int(m.group(2)), "dlat_rows": int(m.group(3)),
                               "perturbation_rows": int(m.group(4)), "line": ln})
        ev["log_data_lines"] = parsed
    return ev


def check_training(ev: dict) -> dict:
    c = {}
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
        c["loss_weights_speed_1"] = lw.get("speed") == 1.0
        c["loss_weights_others_0"] = all(lw.get(k) == 0.0 for k in ("pair", "aux", "consist", "smooth", "curv", "hinge"))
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


def held_speed_check(ev: dict) -> dict:
    res = ev.get("results") or {}
    init = res.get("held_speed_loss_initial")
    by = res.get("held_speed_loss_by_epoch") or []
    final = by[-1].get("held_speed_loss") if by else None
    ok = init is not None and final is not None and float(final) < float(init)
    return {"held_speed_loss_initial": init, "held_speed_loss_final": final, "pass": bool(ok)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True)
    ap.add_argument("--v66", default="/workspace/gpubot/b2-v6-6/train/kout/head_B2v6_6.pt")
    ap.add_argument("--v63", default="/workspace/gpubot/b2-visual-v6-3/kout/head_B2v6_3.pt")
    ap.add_argument("--results", default=None)
    ap.add_argument("--log", default=None)
    ap.add_argument("--renders", default="/workspace/idea_creator/research/range_iter/audit_v71/mars")
    ap.add_argument("--head-renders", default="/workspace/idea_creator/research/range_iter/audit_v66lap/renders")
    ap.add_argument("--out", default="precheck_v610.json")
    a = ap.parse_args()
    torch.set_num_threads(8)
    head, v66, v63 = Path(a.head), Path(a.v66), Path(a.v63)
    renders, head_renders = Path(a.renders), Path(a.head_renders)
    ck = torch.load(head, map_location="cpu", weights_only=True)
    src = torch.load(v66, map_location="cpu", weights_only=True)
    res = {"spec": "r16_visual_b2_v6_10_20261228.md", "head": str(head), "head_sha256": sha256_file(head),
           "v66_sha256": sha256_file(v66), "v63_sha256": sha256_file(v63)}
    res["v66_sha_ok"] = res["v66_sha256"] == V66_SHA
    res["v63_sha_ok"] = res["v63_sha256"] == V63_SHA
    res["trunk_vs_v66"] = trunk_compare(head, v66)
    res["trunk_vs_v63"] = trunk_compare(head, v63)
    base_keys = list(src["state_dict"])
    sd = ck["state_dict"]
    extra = sorted(set(sd) - set(base_keys))
    missing = sorted(set(base_keys) - set(sd))
    base_changed = [k for k in base_keys if k in sd and not torch.equal(sd[k].detach().cpu(), src["state_dict"][k].detach().cpu())]
    res["base_head"] = {"base_tensors": len(base_keys), "changed": base_changed, "extra_keys": extra, "missing_keys": missing,
                        "changed_count": len(base_changed)}
    tmp = Path(tempfile.mkdtemp(prefix="v610_pre_"))
    old = os.environ.get("VISUAL_B2_HEAD")
    try:
        ad = open_adapter(head, tmp)
        import visual_b2_speed_model as SM
        res["adapter"] = {"format": ad.info.get("format"), "arm": ad.info.get("arm"), "input_zoom": ad.input_zoom,
                          "speed_retime": ad.info.get("speed_retime"), "model_class": type(ad.model).__name__,
                          "is_speed_model": isinstance(ad.model, SM.VisualB2Speed)}
        res["oddness_fp32"] = oddness_fp32(ad)
        items = []
        for s in STATIONS:
            for lat in (-4, 0, 4):
                items.append((f"s{s}_lat{lat}", renders / f"s{s}_lat{lat}.npz", 4.0, 1, s, "straight_v4"))
            items.append((f"s{s}_right_v4", renders / f"s{s}_lat0.npz", 4.0, 2, s, "right_v4"))
            items.append((f"s{s}_straight_v6", renders / f"s{s}_lat0.npz", 6.0, 1, s, "straight_v6"))
            items.append((f"s{s}_right_v6", renders / f"s{s}_lat0.npz", 6.0, 2, s, "right_v6"))
            items.append((f"s{s}_h0", head_renders / f"s{s}_lat0_h0.npz", 4.0, 1, s, "yaw0"))
            items.append((f"s{s}_hm10", head_renders / f"s{s}_lat0_h-10.npz", 4.0, 1, s, "yawm10"))
        tok_cache = {}
        evals = []
        for name, path, v, cmd, s, kind in items:
            if str(path) not in tok_cache:
                tok_cache[str(path)] = tokens_of(ad, path)
            aa, bb = tok_cache[str(path)]
            cand, base, g = plans_from_tokens(ad, aa, bb, v, cmd)
            yc, hc = pose_at(cand, 10.0)
            yb, hb = pose_at(base, 10.0)
            evals.append({"name": name, "station": s, "kind": kind, "v": v, "cmd": cmd, "g": g,
                          "dy10": yc - yb, "dh10": hc - hb,
                          "cand": cand, "base": base})
        res["n_path_evals"] = len(evals)
        res["path_preservation"] = {
            "max_abs_dy10_m": max(abs(e["dy10"]) for e in evals),
            "max_abs_dh10_deg": max(abs(e["dh10"]) for e in evals),
            "per_eval": [{"name": e["name"], "g": e["g"], "dy10": e["dy10"], "dh10": e["dh10"]} for e in evals],
        }
        straight = [e for e in evals if e["kind"] == "straight_v4" and e["name"].endswith("_lat0")]
        x4s = [float(e["cand"][7, 0]) for e in straight]
        res["median_plan_x4_v4"] = float(np.median(x4s))
        # speed floor
        def speed_stats(kind_s, kind_r, v, arc_den, x_den):
            ps = [e["cand"] for e in evals if e["kind"] in (kind_s, kind_r)
                  and (e["kind"] != "straight_v4" or e["name"].endswith("_lat0"))]
            return {"arc2": float(np.median([arc2(p) / arc_den for p in ps])),
                    "x4": float(np.median([float(p[7, 0]) / x_den for p in ps])), "n": len(ps)}
        sp4 = speed_stats("straight_v4", "right_v4", 4.0, 8.0, 16.0)
        sp6 = speed_stats("straight_v6", "right_v6", 6.0, 12.0, 24.0)
        res["speed_floor"] = {"v4": sp4, "v6": sp6, "reference_v67": SPEED_REF_V67}
        # logged old metrics
        P = {}
        for e in evals:
            P[e["name"]] = e
        kap, slope, dy4, dh1, k10, laty10, yawh10 = [], [], [], [], [], [], []
        for s in STATIONS:
            p0 = P[f"s{s}_lat0"]["cand"]
            pm = P[f"s{s}_lat-4"]["cand"]
            pp = P[f"s{s}_lat4"]["cand"]
            m0 = plan_metrics(p0)
            kap.append(abs(m0["k2"] / ROAD_KAPPA[s]))
            slope.append((float(pp[7, 1]) - float(pm[7, 1])) / 8.0)
            y_p, h_p = pose_at(pp, 10.0)
            y_m, h_m = pose_at(pm, 10.0)
            laty10.append((y_p - y_m) / 8.0)
            q0 = P[f"s{s}_h0"]["cand"]
            qm = P[f"s{s}_hm10"]["cand"]
            dy4.append((float(qm[7, 1]) - float(q0[7, 1])) / 10.0)
            dh1.append((math.degrees(float(qm[1, 2])) - math.degrees(float(q0[1, 2]))) / 10.0)
            _, h10_m = pose_at(qm, 10.0)
            _, h10_0 = pose_at(q0, 10.0)
            yawh10.append((h10_m - h10_0) / 10.0)
            k10.append(pose_at(p0, 10.0)[1] / 10.0)
        res["logged"] = {
            "g": {e["name"]: e["g"] for e in evals},
            "median_abs_kap2s_over_road": float(np.median(kap)),
            "lat_slope": float(np.mean(slope)),
            "median_dy4_per_deg": float(statistics.median(dy4)),
            "median_dh1_per_deg": float(statistics.median(dh1)),
            "k10_straight_v4": {str(s): k10[i] for i, s in enumerate(STATIONS)},
            "lat_y10": float(np.mean(laty10)),
            "median_yaw_h10": float(statistics.median(yawh10)),
            "reference_v67": {"median_abs_kap2s_over_road": 1.3257, "lat_slope": -0.0805,
                              "dy4_per_deg": 0.2223, "dh1_per_deg": 0.4240,
                              "median_plan_x4_v4": 21.871309280395508},
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        if old is None:
            os.environ.pop("VISUAL_B2_HEAD", None)
        else:
            os.environ["VISUAL_B2_HEAD"] = old
    res["wrappers"] = {w: os.environ.get(w) for w in WRAPPERS}
    ev = training_evidence(head, Path(a.results) if a.results else None, Path(a.log) if a.log else None)
    res["training_evidence"] = ev
    ctrain = check_training(ev)
    hspeed = held_speed_check(ev)
    res["training_audit"] = ctrain
    res["held_speed_fit"] = hspeed
    meta_ok = (ck.get("format") == "visual_b2-v6" and ck.get("arm") == "B2v6" and ck.get("ablation") == "B2v6.10"
               and ck.get("speed_retime") == "path_retime_v1")
    t66, t63 = res["trunk_vs_v66"], res["trunk_vs_v63"]
    checks = {
        "v66_sha_ok": res["v66_sha_ok"],
        "v63_sha_ok": res["v63_sha_ok"],
        "trunk_identical_to_v66": t66["same_keys"] and t66["changed_tensors"] == 0 and t66["max_abs_diff"] == 0.0 and t66["tensors"] == 174,
        "trunk_identical_to_v63": t63["same_keys"] and t63["changed_tensors"] == 0 and t63["max_abs_diff"] == 0.0 and t63["tensors"] == 174,
        "base_head_46_identical": res["base_head"]["base_tensors"] == 46 and res["base_head"]["changed_count"] == 0 and not missing,
        "extra_keys_only_speed": extra == ["speed.bias", "speed.weight"],
        "checkpoint_meta_ok": meta_ok and ck.get("input_zoom") is not None and abs(float(ck["input_zoom"]) - 1.0) < 1e-9,
        "adapter_speed_zoom_1_00": res["adapter"]["is_speed_model"] and res["adapter"]["speed_retime"] == "path_retime_v1"
            and abs(float(res["adapter"]["input_zoom"]) - 1.0) < 1e-9,
        "oddness_fp32_eq_0": res["oddness_fp32"] == 0.0,
        "wrappers_unset": all(v is None for v in res["wrappers"].values()),
        "training_audit": all(ctrain.values()),
        "held_speed_loss_improved": hspeed["pass"],
        "path_evals_48": res["n_path_evals"] == 48,
        "path_max_abs_dy10_le_0_10": res["path_preservation"]["max_abs_dy10_m"] <= 0.10,
        "path_max_abs_dh10_le_0_5": res["path_preservation"]["max_abs_dh10_deg"] <= 0.5,
        "median_plan_x4_v4_lt_21_871309": res["median_plan_x4_v4"] < X4_LIMIT,
        "speed_floor": (res["speed_floor"]["v4"]["arc2"] >= 0.95 and res["speed_floor"]["v4"]["x4"] >= 0.90
                        and res["speed_floor"]["v6"]["arc2"] >= 0.85 and res["speed_floor"]["v6"]["x4"] >= 0.80),
    }
    res["checks"] = checks
    res["verdict"] = "PASS" if all(checks.values()) else "FAIL"
    res["stage2_allowed"] = res["verdict"] == "PASS"
    res["stop_reasons"] = [k for k, v in checks.items() if not v]
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"verdict": res["verdict"], "checks": checks, "stop_reasons": res["stop_reasons"],
                      "median_plan_x4_v4": res["median_plan_x4_v4"],
                      "path_preservation": {k: res["path_preservation"][k] for k in ("max_abs_dy10_m", "max_abs_dh10_deg")},
                      "speed_floor": res["speed_floor"], "logged": {k: res["logged"][k] for k in res["logged"] if k != "g"},
                      "oddness_fp32": res["oddness_fp32"]}, indent=1, default=float))
    return 0 if res["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
