# B2 v6.12: kink post-processing copied from kernel_v69/kink_post_v69.py.
# Copied verbatim from kernel_v67/kink_post_v67.py for B2 v6.9 (r14): same probe_grid Stage 2 kink post-processing.
# GPU Bot post-processing (box, CPU) for B2 v6.5 Stage 2 probe.
# The in-kernel gb_tmp/kink_guard.py ran but recorded plans were 325 vs 324 rows, so alignment failed and stage2_kink_guard was null.
# Same method as b2-v7 kink_post: 325 recorded plans vs 324 rows (auto-preset timing point first). Drop the first record,
# verify alignment of the remaining 324 with the probe rows, then call the UNMODIFIED stage2_kink_guard() from
# kernel_v65/train_b2_v6_5.py (identical to kernel_v7/train_b2_v7.py).
import sys, os, json, importlib.util, math
import numpy as np
RS, K, TAG = sys.argv[1], sys.argv[2], sys.argv[3]
JOBDIR = os.path.join(RS, "gpu_jobs/mars-three")
spec = importlib.util.spec_from_file_location("train_b2_v6_5", os.path.join(JOBDIR, "kaggle_b2_v6", "kernel_v65", "train_b2_v6_5.py"))
T6 = importlib.util.module_from_spec(spec); spec.loader.exec_module(T6)
rows = json.load(open(os.path.join(K, "full_memzero.json")))["rows"]
recs = [json.loads(l) for l in open(os.path.join(K, "raw_plans.jsonl")) if l.strip()]
CMDS = {"STRAIGHT": [0.0, 1.0, 0.0, 0.0], "RIGHT": [0.0, 0.0, 1.0, 0.0]}
out = {"head": TAG, "probe_rows": len(rows), "recorded_plans": len(recs), "recorded_errors": sum(1 for r in recs if "error" in r)}
def align(body, h1idx):
    checks = []
    for r, p in zip(rows, body):
        pl = np.asarray(p["plan"], dtype=np.float64)
        checks.append({"cmd": [round(c, 6) for c in p["cmd"]] == CMDS[r["cmd"]], "v": abs(p["vel"][0] - float(r["v"])) < 1e-6,
            "shape": pl.shape == (8, 3), "h1": math.degrees(pl[h1idx, 2]) - float(r["plan_h1_ego_deg"]),
            "x1": float(pl[h1idx, 0]) - float(r["plan_x1_m"]), "y1": float(pl[h1idx, 1]) - float(r["plan_y1_m"]),
            "x4": float(pl[7, 0]) - float(r["plan_x4_m"]), "y4": float(pl[7, 1]) - float(r["plan_y4_m"]),
            "h4": math.degrees(pl[7, 2]) - float(r["plan_h4_deg"])})
    md = {k: max(abs(c[k]) for c in checks) for k in ("h1", "x1", "y1", "x4", "y4", "h4")}
    a = {"n": len(checks), "h1_index": h1idx, "all_cmd_match": all(c["cmd"] for c in checks), "all_v_match": all(c["v"] for c in checks),
         "all_shape_8x3": all(c["shape"] for c in checks), "max_abs_diff": md}
    a["aligned"] = a["all_cmd_match"] and a["all_v_match"] and a["all_shape_8x3"] and max(md.values()) < 1e-3
    return a
results = {}
for name, body in (("drop_first", recs[1:]), ("drop_last", recs[:-1]), ("no_drop", recs)):
    if len(body) != len(rows): results[name] = None; continue
    results[name] = {str(i): align(body, i) for i in (0, 1)}
out["alignment_options"] = results
body = recs[1:]
best = None
if len(body) == len(rows):
    for i in (0, 1):
        if results["drop_first"][str(i)]["aligned"]: best = i; break
out["aligned"] = best is not None
out["aligned_h1_index"] = best
sel = {"RIGHT": [], "STRAIGHT": []}; selrows = {"RIGHT": [], "STRAIGHT": []}
for i, r in enumerate(rows):
    if float(r["lat_req"]) == 0.0 and float(r["head_deg"]) == 0.0 and float(r["v"]) == 4.0 and r["cmd"] in sel:
        selrows[r["cmd"]].append(r)
        if best is not None: sel[r["cmd"]].append(body[i]["plan"])
out["stations"] = {c: [float(r["s_req"]) for r in selrows[c]] for c in selrows}
if best is not None:
    g = T6.stage2_kink_guard({c: np.asarray(sel[c], dtype=np.float32) for c in sel})
    g["verdict"] = "KILL" if g["kill_right_gt_4"] else ("PASS" if g["pass"] else "FAIL")
    g["input"] = "recorded raw plans (n, 8, 3), dt 0.5 s, at lat 0, head 0, v = 4 from the probe_grid run (records aligned to probe rows after dropping the auto-preset timing point)"
    out["stage2_kink_guard"] = g
else:
    out["stage2_kink_guard"] = None
fb = {}
for c in ("RIGHT", "STRAIGHT"):
    vals, per = [], []
    for r in selrows[c]:
        kap4 = float(r["kappa_mean_deg_per_m"])
        k = T6.kink_from_probe_step1(r["plan_h1_ego_deg"], r["plan_x1_m"], r["plan_y1_m"], kap4)
        per.append({"s": float(r["s_req"]), "kink": round(k, 4), "kap4_probe_kappa_mean": round(kap4, 4)})
        if c == "RIGHT" or abs(kap4) >= T6.KINK_KAPPA_MIN:
            if math.isfinite(k): vals.append(k)
    fb[c] = {"stations": len(selrows[c]), "usable": len(vals), "median": float(np.median(vals)) if vals else None, "per_station": per}
fb["right_pass"] = fb["RIGHT"]["median"] is not None and fb["RIGHT"]["median"] <= 1.8
fb["straight_pass"] = fb["STRAIGHT"]["median"] is not None and fb["STRAIGHT"]["median"] <= 1.8
out["csv_fallback_kink_from_probe_step1"] = fb
out["thresholds"] = {"pass_median_le": 1.8, "kill_right_median_gt": 4.0, "straight_kap4_min_deg_per_m": T6.KINK_KAPPA_MIN}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "kink_guard_%s_post.json" % TAG), "w"), indent=1, default=float)
print(json.dumps({k: out[k] for k in out if k != "csv_fallback_kink_from_probe_step1"}, indent=1, default=float))
print("csv_fallback", json.dumps({c: fb[c]["median"] for c in ("RIGHT", "STRAIGHT")}), fb["right_pass"], fb["straight_pass"])
