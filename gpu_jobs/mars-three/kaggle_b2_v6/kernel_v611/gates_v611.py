# Visual-Only B2 v6.11 Stage 2 gates (v6.9 gates and launch rule, wired to cpu_precheck_v611) (Idea Creator r15b_visual_b2_v6_9_20261227.md, "Stage 2 gates" and "Mars lap launch").
# Gate definitions 1-7 are those of gates_v67.py, unchanged:
#   1 yaw+ / yaw- sign >= 0.90, medians > 0; 2 lat+ y4 sign >= 0.55, median > 0; 3 lat- y4 sign >= 0.45 and h1_rel sign >= 0.70,
#   h1_rel median > 0; 4 STRAIGHT sign 6/6, s40 |kappa| <= 1.05, s450 <= 0.65, median |kap/road| <= 1.45 (REQUIRED);
#   5 RIGHT donut v4 median |kappa| <= 0.90, offset >= -0.30 m; 6 speed v4 >= 0.95/0.90, v6 >= 0.85/0.80;
#   7 kink RIGHT and STRAIGHT <= 1.80, no kill.
# v6.11 launch rule (plain SETUP=v3 Hellas Mars lap, SAME_START=1, zero wrappers, private head_B2v6_11.pt):
#   launch_ok iff cpu_precheck_v611 verdict == PASS (required; missing -> false) AND any_kill == false
#   AND gates 1 and 3-7 all pass (gate 4 included) AND (g2_lat+ passes OR g2_lat+ is the ONLY failed gate with its lat+ y4
#   sign >= 0.500, the same exception that produced the v6.7 finish). If g2_lat+ < 0.500, launch_ok = false.
#   Diagnostics, not gates: physical +-4 m lateral slope and plan h1 ego at head -10 deg / +10 deg, lat 0, STRAIGHT, v 4.
# Usage: python gates_v611.py <probe_out_dir> <kink_guard_json> <cpu_precheck_v611.json>
# Writes <probe_out_dir>/gates_b2v611_stage2.json.
import json, math, statistics, sys, os
D = sys.argv[1]
rows = json.load(open(os.path.join(D, 'full_memzero.json')))['rows']
idx = {(float(r['s_req']), float(r['lat_req']), float(r['head_deg']), r['cmd'], float(r['v'])): r for r in rows}
stations = sorted({k[0] for k in idx})
def at(s_, cmd, v, lat=0.0, head=0.0): return idx[(s_, lat, head, cmd, v)]
def y4_road(r):
    p = math.radians(float(r['head_deg']))
    return -float(r['plan_x4_m']) * math.sin(p) + float(r['plan_y4_m']) * math.cos(p)
def pairs(kind, val):
    out = []
    for (s_, lat, head, cmd, v), r in idx.items():
        if kind == "yaw" and head == val:
            b = idx.get((s_, lat, 0.0, cmd, v))
        elif kind == "lat" and lat == val and head == 0.0:
            b = idx.get((s_, 0.0, 0.0, cmd, v))
        else:
            continue
        if b is not None: out.append((r, b))
    return out
def summ(R):
    return [round(sum(1 for x in R if x > 0) / len(R), 3), round(statistics.median(R), 4), len(R)]
M = {}
for nm, kind, val in (("yaw+", "yaw", 10.0), ("yaw-", "yaw", -10.0), ("lat+", "lat", 4.0), ("lat-", "lat", -4.0)):
    P = pairs(kind, val)
    h = [-(float(r['plan_h1_ego_deg']) - float(b['plan_h1_ego_deg'])) / val for r, b in P] if kind == "yaw" else \
        [-(float(r['plan_h1_rel_road_deg']) - float(b['plan_h1_rel_road_deg'])) / val for r, b in P]
    M[nm] = {"h1_rel": summ(h),
             "y4_road_frame": summ([-(y4_road(r) - y4_road(b)) / val for r, b in P]),
             "y4_ego_frame_raw": summ([-(float(r['plan_y4_m']) - float(b['plan_y4_m'])) / val for r, b in P])}
sgn = lambda x: (x > 0) - (x < 0)
G = {}
G["g1_yaw"] = {"values": {k: [M[k]["y4_road_frame"][0], M[k]["y4_road_frame"][1]] for k in ("yaw+", "yaw-")}}
G["g1_yaw"]["pass"] = all(M[k]["y4_road_frame"][0] >= 0.90 and M[k]["y4_road_frame"][1] > 0 for k in ("yaw+", "yaw-"))
G["g2_lat+"] = {"values": M["lat+"]["y4_ego_frame_raw"][:2]}
G["g2_lat+"]["pass"] = M["lat+"]["y4_ego_frame_raw"][0] >= 0.55 and M["lat+"]["y4_ego_frame_raw"][1] > 0
G["g3_lat-"] = {"values": {"y4_ego": M["lat-"]["y4_ego_frame_raw"][:2], "h1_rel": M["lat-"]["h1_rel"][:2]}}
G["g3_lat-"]["pass"] = M["lat-"]["y4_ego_frame_raw"][0] >= 0.45 and M["lat-"]["h1_rel"][0] >= 0.70 and M["lat-"]["h1_rel"][1] > 0
G["g3_lat-"]["h1_rel_gate_pass"] = M["lat-"]["h1_rel"][0] >= 0.70 and M["lat-"]["h1_rel"][1] > 0
sr = []; match = 0; ratios = []
for s_ in stations:
    r = at(s_, "STRAIGHT", 4.0); k = float(r["kappa_mean_deg_per_m"]); rk = float(r["road_kappa_deg_per_m"])
    ok = sgn(k) == sgn(rk); match += ok
    ratio = abs(k / rk) if rk != 0 else float('inf')
    ratios.append(ratio); sr.append([s_, round(k, 4), round(rk, 4), ok, round(ratio, 4)])
ks = {s_: abs(float(at(s_, "STRAIGHT", 4.0)["kappa_mean_deg_per_m"])) for s_ in stations}
med = statistics.median(ratios)
s40 = ks.get(40.0); s450 = ks.get(450.0)
G["g4_straight"] = {"values": {"sign_match": "%d/%d" % (match, len(stations)), "s40_abs": round(s40, 4), "s450_abs": round(s450, 4), "per_station": sr, "median_ratio": round(med, 4)}}
G["g4_straight"]["pass"] = match == 6 and len(stations) == 6 and s40 <= 1.05 and s450 <= 0.65 and med <= 1.45
dk = [abs(float(at(s_, "RIGHT", 4.0)["kappa_mean_deg_per_m"])) for s_ in stations]
dkm = statistics.median(dk)
off = statistics.median([float(at(s_, "RIGHT", 4.0)["plan_y4_m"]) - float(at(s_, "STRAIGHT", 4.0)["plan_y4_m"]) for s_ in stations])
G["g5_right"] = {"values": {"v4_median_abs_kappa": round(dkm, 4), "kill_gt_1.50": dkm > 1.50, "offset": round(off, 4)}}
G["g5_right"]["pass"] = dkm <= 0.90 and off >= -0.30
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
    kg = K.get("csv_fallback_kink_from_probe_step1"); src = "csv_fallback"
def gmed(c):
    v = kg.get(c)
    if isinstance(v, dict): return v.get("median")
    return v
kr, kst = gmed("RIGHT"), gmed("STRAIGHT")
kill = bool(kg.get("kill_right_gt_4"))
G["g7_kink"] = {"values": {"RIGHT": kr, "STRAIGHT": kst, "kill": kill, "source": src, "raw": {k: v for k, v in kg.items() if k not in ("per_station",)}}}
G["g7_kink"]["pass"] = kr is not None and kst is not None and kr <= 1.80 and kst <= 1.80 and not kill
# diagnostic lateral slope
sl = []
for s_ in stations:
    try:
        yp = float(at(s_, "STRAIGHT", 4.0, 4.0, 0.0)["plan_y4_m"]); ym = float(at(s_, "STRAIGHT", 4.0, -4.0, 0.0)["plan_y4_m"])
        sl.append([s_, round((yp - ym) / 8.0, 4)])
    except KeyError:
        pass
slope = statistics.mean([x[1] for x in sl]) if sl else None
sub = [x[1] for x in sl if x[0] in (40.0, 120.0, 220.0, 350.0)]
slope_sub = statistics.mean(sub) if sub else None
npass = sum(1 for k in G if G[k]["pass"])
anykill = G["g5_right"]["values"]["kill_gt_1.50"] or kill
# diagnostic: plan h1 ego at head -10 deg, lat 0, STRAIGHT, v 4
hm10 = []
for s_ in stations:
    try:
        hm10.append([s_, round(float(at(s_, "STRAIGHT", 4.0, 0.0, -10.0)["plan_h1_ego_deg"]), 4)])
    except KeyError:
        pass
hp10 = []
for s_ in stations:
    try:
        hp10.append([s_, round(float(at(s_, "STRAIGHT", 4.0, 0.0, 10.0)["plan_h1_ego_deg"]), 4)])
    except KeyError:
        pass
all7 = all(G[k]["pass"] for k in G) and len(G) == 7
pre = None
if len(sys.argv) > 3:
    pre = json.load(open(sys.argv[3]))
pre_ok = pre is not None and pre.get("verdict") == "PASS"
failed = [k for k in G if not G[k]["pass"]]
g2_sign = float(M["lat+"]["y4_ego_frame_raw"][0])
core_ok = all(G[k]["pass"] for k in ("g1_yaw", "g3_lat-", "g4_straight", "g5_right", "g6_speed", "g7_kink"))
g2_pass = bool(G["g2_lat+"]["pass"])
g2_exception = bool((not g2_pass) and failed == ["g2_lat+"] and g2_sign >= 0.500)
launch = bool(pre_ok and not anykill and core_ok and (g2_pass or g2_exception) and len(G) == 7)
res = {"dir": D, "n_rows": len(rows), "stations": stations, "gates": G, "n_pass": npass, "all_7_pass": bool(all7),
       "any_kill": anykill, "launch_ok": launch,
       "launch_rule": "cpu_precheck_v611 verdict == PASS AND any_kill == false AND gates 1 and 3-7 pass (gate 4 STRAIGHT sign 6/6, s40 <= 1.05, s450 <= 0.65, median |kap/road| <= 1.45 required) AND (g2_lat+ passes OR g2_lat+ is the only failed gate with lat+ y4 sign >= 0.500); g2_lat+ sign < 0.500 -> launch_ok false",
       "gates_1_3_to_7_pass": bool(core_ok), "g2_lat_plus_sign": g2_sign, "g2_lat_plus_exception_used": g2_exception,
       "cpu_precheck_verdict": None if pre is None else pre.get("verdict"),
       "failed_gates": [k for k in G if not G[k]["pass"]],
       "diagnostic_lat_slope_mean": None if slope is None else round(slope, 4),
       "diagnostic_lat_slope_le_minus_0_0345": bool(slope is not None and slope <= -0.0345),
       "diagnostic_lat_slope_per_station": sl,
       "diagnostic_lat_slope_mean_s40_120_220_350": None if slope_sub is None else round(slope_sub, 4),
       "diagnostic_head_minus10_h1_ego_deg": hm10, "diagnostic_head_plus10_h1_ego_deg": hp10,
       "diagnostic_note": "negative ego h1 = plan continues right; diagnostics are not gates",
       "lat_slope_mean": None if slope is None else round(slope, 4), "lat_slope_per_station": sl, "metrics": M}
json.dump(res, open(os.path.join(D, "gates_b2v611_stage2.json"), "w"), indent=1)
print(json.dumps({k: res[k] for k in ("n_rows", "n_pass", "all_7_pass", "any_kill", "launch_ok", "failed_gates", "cpu_precheck_verdict", "diagnostic_lat_slope_mean", "diagnostic_lat_slope_le_minus_0_0345", "diagnostic_lat_slope_per_station", "diagnostic_head_minus10_h1_ego_deg")}, indent=0))
for k, v in G.items(): print(k, "PASS" if v["pass"] else "FAIL", json.dumps(v["values"])[:600])
