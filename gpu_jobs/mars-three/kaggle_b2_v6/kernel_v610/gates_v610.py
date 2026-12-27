# Visual-Only B2 v6.10 Stage 2 gates (Idea Creator r16_visual_b2_v6_10_20261228.md, Gate 2).
# Gates 1-5 use pose_at(p, 10): prepend the origin, cumulative polyline arc, linear interpolation of y and heading at 10 m
# (clamp to the plan end if shorter). Pairs are formed as in gates_v69.py.
#   1 g1_yaw10: yaw +10 and -10, -(h10_r - h10_b)/val in degrees. Sign >= 0.90 both, medians >= 0.445 (yaw+) and >= 0.341 (yaw-).
#   2 g2_lat10+: -(y10_r - y10_b)/4. Sign >= 0.55 and median > 0.
#   3 g3_lat10-: -(y10_r - y10_b)/(-4) and -(h10_r - h10_b)/(-4). Both sign >= 0.90 and median > 0.
#   4 g4_straight10: STRAIGHT v4 lat 0 head 0, k10 = h10/10. Sign 6/6 vs fixed v6.7 road curvature, median |k10/road| in [1.45, 1.66].
#   5 g5_right10: RIGHT v4 median |k10| <= 0.85 and median y10(RIGHT) - y10(STRAIGHT) >= -0.10 m.
#   6 g6_speed: unchanged from gates_v69.py.
#   7 g7_kink: unchanged from gates_v69.py.
# launch_ok iff cpu_precheck_v610 verdict == PASS AND raw-plan alignment OK AND no kill AND all seven gates pass.
# Old v6.9 time-indexed gate values are logged as diagnostics.
# Usage: python gates_v610.py <probe_out_dir> <kink_guard_json> <cpu_precheck_v610.json>
# Reads <probe_out_dir>/full_memzero.json and <probe_out_dir>/raw_plans.jsonl.
# Writes <probe_out_dir>/gates_b2v610_stage2.json.
import json, math, statistics, sys, os
import numpy as np

D = sys.argv[1]
rows = json.load(open(os.path.join(D, "full_memzero.json")))["rows"]
recs = [json.loads(l) for l in open(os.path.join(D, "raw_plans.jsonl")) if l.strip()]
CMDS = {"STRAIGHT": [0.0, 1.0, 0.0, 0.0], "RIGHT": [0.0, 0.0, 1.0, 0.0]}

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

body = recs[1:]
aligned = False
aligned_h1_index = None
align_detail = None
if len(body) == len(rows):
    align_detail = {str(i): align(body, i) for i in (0, 1)}
    for i in (0, 1):
        if align_detail[str(i)]["aligned"]:
            aligned = True
            aligned_h1_index = i
            break

def pose_at(p, d=10.0):
    p = np.asarray(p, dtype=np.float64)
    pts = np.vstack([np.zeros((1, 3)), p])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1))])
    i = max(1, min(int(np.searchsorted(arc, d)), 8))
    t = (min(d, arc[-1]) - arc[i - 1]) / max(arc[i] - arc[i - 1], 1e-9)
    q = pts[i - 1] + t * (pts[i] - pts[i - 1])
    return q  # x, y, heading rad

plans = [np.asarray(p["plan"], dtype=np.float64) for p in body] if aligned else [None] * len(rows)
key = lambda r: (float(r["s_req"]), float(r["lat_req"]), float(r["head_deg"]), r["cmd"], float(r["v"]))
idx = {key(r): n for n, r in enumerate(rows)}
stations = sorted({k[0] for k in idx})
P10 = {k: pose_at(plans[n], 10.0) for k, n in idx.items()} if aligned else {}

def summ(R):
    R = list(R)
    if not R:
        return [None, None, 0]
    return [round(sum(1 for x in R if x > 0) / len(R), 3), round(float(statistics.median(R)), 4), len(R)]

G = {}
if aligned:
    yaw = {}
    for v in (10.0, -10.0):
        R = [-math.degrees(P10[k][2] - P10[(k[0], k[1], 0.0, k[3], k[4])][2]) / v
             for k in idx if k[2] == v and (k[0], k[1], 0.0, k[3], k[4]) in idx]
        yaw[v] = summ(R)
    lat = {}
    for v in (4.0, -4.0):
        R = [-(P10[k][1] - P10[(k[0], 0.0, 0.0, k[3], k[4])][1]) / v
             for k in idx if k[1] == v and k[2] == 0.0 and (k[0], 0.0, 0.0, k[3], k[4]) in idx]
        lat[v] = summ(R)
    lh = summ([-math.degrees(P10[k][2] - P10[(k[0], 0.0, 0.0, k[3], k[4])][2]) / (-4.0)
               for k in idx if k[1] == -4.0 and k[2] == 0.0 and (k[0], 0.0, 0.0, k[3], k[4]) in idx])
    G["g1_yaw10"] = {"values": {"yaw+": yaw[10.0][:2], "yaw-": yaw[-10.0][:2],
                                "reference_v67": {"yaw+": [1.0, 0.5564], "yaw-": [1.0, 0.4262]}}}
    G["g1_yaw10"]["pass"] = (yaw[10.0][0] >= 0.90 and yaw[-10.0][0] >= 0.90
                             and yaw[10.0][1] >= 0.445 and yaw[-10.0][1] >= 0.341)
    G["g2_lat10+"] = {"values": lat[4.0][:2], "reference_v67": [0.667, 0.0208]}
    G["g2_lat10+"]["pass"] = lat[4.0][0] >= 0.55 and lat[4.0][1] > 0
    G["g3_lat10-"] = {"values": {"y10": lat[-4.0][:2], "h10": lh[:2]},
                      "reference_v67": {"y10": [1.0, 0.0567], "h10": [1.0, 0.4963]}}
    G["g3_lat10-"]["pass"] = (lat[-4.0][0] >= 0.90 and lat[-4.0][1] > 0 and lh[0] >= 0.90 and lh[1] > 0)
    RK = {40.0: -0.629906, 100.0: -0.445904, 200.0: -0.112576, 350.0: -0.656818, 450.0: -0.298456, 540.0: -0.706550}
    k10 = {}
    match = 0
    ratios = []
    per = []
    for s_ in stations:
        kk = math.degrees(P10[(s_, 0.0, 0.0, "STRAIGHT", 4.0)][2]) / 10.0
        k10[s_] = kk
        rk = RK[s_]
        ok = kk * rk > 0
        match += int(ok)
        ratio = abs(kk / rk)
        ratios.append(ratio)
        per.append([s_, round(kk, 4), rk, bool(ok), round(ratio, 4)])
    med = statistics.median(ratios)
    G["g4_straight10"] = {"values": {"sign_match": "%d/%d" % (match, len(stations)), "median_abs_k10_over_road": round(med, 4),
                                     "per_station": per, "reference_v67_median": 1.5549}}
    G["g4_straight10"]["pass"] = match == 6 and len(stations) == 6 and 1.45 <= med <= 1.66
    r10 = statistics.median([abs(math.degrees(P10[(s_, 0.0, 0.0, "RIGHT", 4.0)][2]) / 10.0) for s_ in stations])
    off = statistics.median([P10[(s_, 0.0, 0.0, "RIGHT", 4.0)][1] - P10[(s_, 0.0, 0.0, "STRAIGHT", 4.0)][1] for s_ in stations])
    G["g5_right10"] = {"values": {"median_abs_k10": round(float(r10), 4), "offset_y10": round(float(off), 4),
                                  "reference_v67": {"median_abs_k10": 0.7489, "offset_y10": -0.0228}}}
    G["g5_right10"]["pass"] = r10 <= 0.85 and off >= -0.10
else:
    for nm in ("g1_yaw10", "g2_lat10+", "g3_lat10-", "g4_straight10", "g5_right10"):
        G[nm] = {"values": None, "pass": False, "reason": "raw plan alignment failed"}

def at(s_, cmd, v, lat=0.0, head=0.0):
    return rows[idx[(s_, lat, head, cmd, v)]]

sp = {}
for v in (2.0, 4.0, 6.0):
    sp["v%g" % v] = [round(statistics.median([float(at(s_, c, v)["arc2s_m"]) / (2.0 * v) for s_ in stations for c in ("STRAIGHT", "RIGHT")]), 4),
                     round(statistics.median([float(at(s_, c, v)["plan_x4_m"]) / (4.0 * v) for s_ in stations for c in ("STRAIGHT", "RIGHT")]), 4)]
G["g6_speed"] = {"values": sp}
G["g6_speed"]["pass"] = sp["v4"][0] >= 0.95 and sp["v4"][1] >= 0.90 and sp["v6"][0] >= 0.85 and sp["v6"][1] >= 0.80

kj = sys.argv[2]
K = json.load(open(kj))
kg = K.get("stage2_kink_guard")
src = "stage2_kink_guard"
if kg is None and os.path.exists((kj[:-5] + "_post.json")):
    K2 = json.load(open((kj[:-5] + "_post.json"))); kg = K2.get("stage2_kink_guard"); src = "post (drop-first alignment)"
if kg is None:
    kg = K.get("csv_fallback_kink_from_probe_step1") or {}
    src = "csv_fallback"
def gmed(c):
    v = kg.get(c) if isinstance(kg, dict) else None
    if isinstance(v, dict):
        return v.get("median")
    return v
kr, kst = gmed("RIGHT"), gmed("STRAIGHT")
kill = bool(kg.get("kill_right_gt_4")) if isinstance(kg, dict) else False
G["g7_kink"] = {"values": {"RIGHT": kr, "STRAIGHT": kst, "kill": kill, "source": src}}
G["g7_kink"]["pass"] = kr is not None and kst is not None and kr <= 1.80 and kst <= 1.80 and not kill

# old v6.9 time-indexed diagnostics
idxr = {key(r): r for r in rows}
def y4_road(r):
    p = math.radians(float(r["head_deg"]))
    return -float(r["plan_x4_m"]) * math.sin(p) + float(r["plan_y4_m"]) * math.cos(p)
def pairs(kind, val):
    out = []
    for (s_, lat, head, cmd, v), r in idxr.items():
        if kind == "yaw" and head == val:
            b = idxr.get((s_, lat, 0.0, cmd, v))
        elif kind == "lat" and lat == val and head == 0.0:
            b = idxr.get((s_, 0.0, 0.0, cmd, v))
        else:
            continue
        if b is not None:
            out.append((r, b))
    return out
old = {}
for nm, kind, val in (("yaw+", "yaw", 10.0), ("yaw-", "yaw", -10.0), ("lat+", "lat", 4.0), ("lat-", "lat", -4.0)):
    P = pairs(kind, val)
    old[nm] = {"y4_road_frame": summ([-(y4_road(r) - y4_road(b)) / val for r, b in P]),
               "y4_ego_frame_raw": summ([-(float(r["plan_y4_m"]) - float(b["plan_y4_m"])) / val for r, b in P])}

dkm = statistics.median([abs(float(at(s_, "RIGHT", 4.0)["kappa_mean_deg_per_m"])) for s_ in stations])
anykill = dkm > 1.50 or kill
npass = sum(1 for k in G if G[k]["pass"])
all7 = all(G[k]["pass"] for k in G) and len(G) == 7
pre = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else None
pre_ok = pre is not None and pre.get("verdict") == "PASS"
launch = bool(pre_ok and aligned and not anykill and all7)
res = {"dir": D, "n_rows": len(rows), "stations": stations, "gates": G, "n_pass": npass, "all_7_pass": bool(all7),
       "alignment_ok": bool(aligned), "aligned_h1_index": aligned_h1_index, "alignment": align_detail,
       "recorded_plans": len(recs), "any_kill": bool(anykill), "launch_ok": launch,
       "launch_rule": "cpu_precheck_v610 verdict == PASS AND raw-plan alignment OK AND any_kill == false AND all seven gates pass",
       "cpu_precheck_verdict": None if pre is None else pre.get("verdict"),
       "failed_gates": [k for k in G if not G[k]["pass"]],
       "diagnostic_old_v69_time_indexed": old}
json.dump(res, open(os.path.join(D, "gates_b2v610_stage2.json"), "w"), indent=1, default=float)
print(json.dumps({k: res[k] for k in ("n_rows", "n_pass", "all_7_pass", "alignment_ok", "any_kill", "launch_ok", "failed_gates", "cpu_precheck_verdict")}, indent=0))
for k, v in G.items():
    print(k, "PASS" if v["pass"] else "FAIL", json.dumps(v["values"])[:700])
