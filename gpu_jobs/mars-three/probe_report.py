"""Markdown summary of a probe_grid.py run (rows = its JSON rows): per-point CPU time and the tables that answer the
R2.1(b) questions (restoring response to lateral offset and heading error, RIGHT vs STRAIGHT over-turn, speed effect).
Plan numbers are in the ego frame: heading deg (+ left), curvature deg/m (+ left, - right); "rel road" = ego heading +
the heading error, i.e. relative to the road tangent. Road kappa is the centreline's mean curvature over the same arc."""

from __future__ import annotations

import math
import statistics


def _ok(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


def _f(v, nd=2) -> str:
    return f"{v:.{nd}f}" if _ok(v) else "-"


def _get(rows, **kw):
    out = [r for r in rows if all(abs(r[k] - v) < 1e-6 if isinstance(v, float) else r[k] == v for k, v in
                                  ((k, kv) for k, kv in {"s_req": kw.get("s"), "lat_req": kw.get("lat"), "head_deg": kw.get("head"),
                                                          "cmd": kw.get("cmd"), "v": kw.get("v")}.items() if kv is not None))]
    return out[0] if out else None


def table(head: list[str], body: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"] +
                     ["| " + " | ".join(r) + " |" for r in body]) + "\n"


def markdown(rows: list[dict], meta: dict) -> str:
    L: list[str] = []
    ss = sorted({r["s_req"] for r in rows})
    lats = sorted({r["lat_req"] for r in rows})
    out = [f"# hydra_mdp pose-grid probe ({meta.get('preset')}, {len(rows)} points, SETUP={meta.get('setup')}, CPU)\n"]
    fw, rd, cpu = [r["forward_s"] for r in rows], [r["render_s"] for r in rows if r["render_s"] > 0.05], [r["cpu_s"] for r in rows]
    out.append(f"Model load {meta.get('load_s')} s. Forward (one hydra_mdp plan, CPU): median {statistics.median(fw):.1f} s, "
               f"min {min(fw):.1f}, max {max(fw):.1f}. Render of the 3-camera frame (once per pose, reused for every cmd/v): "
               f"median {statistics.median(rd) if rd else 0:.1f} s. Process CPU seconds per point (incl. render when it ran, "
               f"multi-thread): median {statistics.median(cpu):.1f} s. Wall total {meta.get('wall_s_total')} s for "
               f"{len(rows)} points = {meta.get('wall_s_total', 0) / max(1, len(rows)):.1f} s/point wall.\n")
    # --- A: restoring response to lateral offset (heading 0, v 4)
    for cmd in ("STRAIGHT", "RIGHT"):
        body = []
        for s in ss:
            vals = {lat: _get(rows, s=s, lat=lat, head=0.0, cmd=cmd, v=4.0) for lat in lats}
            if not any(vals.values()):
                continue
            h = {lat: (vals[lat]["plan_h1_rel_road_deg"] if vals[lat] else float("nan")) for lat in lats}
            k = {lat: (vals[lat]["kappa_mean_deg_per_m"] if vals[lat] else float("nan")) for lat in lats}
            any_r = next(v for v in vals.values() if v)
            d = h.get(-4.0, float("nan")) - h.get(0.0, float("nan"))
            d2 = h.get(4.0, float("nan")) - h.get(0.0, float("nan"))
            body.append([f"{s:g}", _f(any_r["road_kappa_deg_per_m"])] + [_f(h.get(l)) for l in lats] + [_f(d), _f(d2)] +
                        [_f(k.get(l)) for l in lats])
        if body:
            out.append(f"## A. {cmd}: plan heading at +1 s relative to the road tangent (deg) vs lateral offset, heading error 0, v 4 m/s\n")
            out.append(table(["s", "road kappa"] + [f"h1 lat {l:+g}" for l in lats] + ["h1(-4)-h1(0)", "h1(+4)-h1(0)"] +
                             [f"kappa lat {l:+g}" for l in lats], body))
            out.append("A restoring response would be + for lat -4 (steer back left) and - for lat +4: h1(-4)-h1(0) > 0 and h1(+4)-h1(0) < 0.\n")
    # --- B: RIGHT vs STRAIGHT over-turn (lat 0, head 0, v 4)
    body = []
    for s in ss:
        a, b = _get(rows, s=s, lat=0.0, head=0.0, cmd="STRAIGHT", v=4.0), _get(rows, s=s, lat=0.0, head=0.0, cmd="RIGHT", v=4.0)
        if a and b:
            body.append([f"{s:g}", a["natural_cmd"], _f(a["road_kappa_deg_per_m"]), _f(a["kappa_mean_deg_per_m"]),
                         _f(a["kappa_ratio"], 1), _f(b["kappa_mean_deg_per_m"]), _f(b["kappa_ratio"], 1),
                         _f(b["kappa_peak_deg_per_m"]), _f(b["plan_h1_ego_deg"]), _f(a["plan_h1_ego_deg"])])
    if body:
        out.append("## B. RIGHT vs STRAIGHT at lat 0, heading 0, v 4 m/s (kappa = mean plan curvature over the first 2 s, deg/m; ratio = plan / road)\n")
        out.append(table(["s", "route-rule cmd here", "road kappa", "STRAIGHT kappa", "ratio", "RIGHT kappa", "ratio",
                          "RIGHT peak kappa", "RIGHT h1 (ego)", "STRAIGHT h1 (ego)"], body))
    # --- C: heading error and speed slices
    for title, axis, vals in (("heading error (lat 0, v 4)", "head", sorted({r["head_deg"] for r in rows})),
                              ("ego speed (lat 0, heading 0)", "v", sorted({r["v"] for r in rows}))):
        body = []
        for s in ss:
            for cmd in ("STRAIGHT", "RIGHT"):
                cells = []
                for val in vals:
                    kw = dict(s=s, lat=0.0, cmd=cmd, head=0.0, v=4.0)
                    kw[axis] = val
                    r = _get(rows, **kw)
                    cells.append((r["plan_h1_rel_road_deg"], r["kappa_mean_deg_per_m"]) if r else None)
                if sum(c is not None for c in cells) >= 2:
                    body.append([f"{s:g}", cmd] + [f"{_f(c[0])} / {_f(c[1])}" if c else "-" for c in cells])
        if body:
            out.append(f"## C. {title}: plan heading rel road at +1 s (deg) / mean plan kappa (deg/m)\n")
            out.append(table(["s", "cmd"] + [f"{axis}={v:g}" for v in vals], body))
    # --- D: decision rules from ROUNDS.md
    dec = []
    d_lat = [r_h(rows, s, "STRAIGHT") for s in ss]
    d_lat = [x for x in d_lat if x is not None]
    if d_lat:
        dec.append(f"- Lateral restoring signal: mean |h1(lat -4) - h1(0)| over stations (STRAIGHT, v 4) = {statistics.mean(abs(x) for x in d_lat):.2f} deg "
                   f"(rule: < 1 deg = no lateral restoring signal).")
    rr = []
    for s in ss:
        b = _get(rows, s=s, lat=0.0, head=0.0, cmd="RIGHT", v=4.0)
        if b and _ok(b["kappa_ratio"]):
            rr.append((s, b["kappa_ratio"]))
    if rr:
        dec.append("- RIGHT plan kappa / road kappa by station (lat 0, v 4): " + ", ".join(f"s{s:g}: {x:.1f}x" for s, x in rr))
    if dec:
        out.append("## D. Decision-rule readings\n" + "\n".join(dec) + "\n")
    return "\n".join(out)


def r_h(rows, s, cmd):
    a, b = _get(rows, s=s, lat=-4.0, head=0.0, cmd=cmd, v=4.0), _get(rows, s=s, lat=0.0, head=0.0, cmd=cmd, v=4.0)
    return (a["plan_h1_rel_road_deg"] - b["plan_h1_rel_road_deg"]) if a and b else None

# ---------------------------------------------------------------- R2.3 governor slice (probe_grid.py PROBE_GOV=1)

def gov_slice_markdown(rows: list[dict], meta: dict, full_json) -> str:
    """Comparison of a PROBE_GOV=1 run (rows carry raw_* = the ungoverned plan of the same forward) with the same cells of the
    non-governed full grid (full_json = out/probe_grid/full.json)."""
    import json
    from pathlib import Path

    full = json.loads(Path(full_json).read_text())["rows"] if Path(full_json).exists() else []
    ss = sorted({r["s_req"] for r in rows})
    kmax = meta.get("gov_kmax_deg_per_m")
    out = [f"# hydra_mdp pose-grid probe with the R2.3 governor (GOV kmax {kmax} deg/m, {len(rows)} points, SETUP={meta.get('setup')}, CPU)\n",
           "Columns: **full** = the same cell of the non-governed full grid (out/probe_grid/full.json); **raw** = the ungoverned plan of this run's own "
           "forward (a rerun of the full-grid cell: it should match full); **GOV** = the governed plan (what the lap would follow). "
           "h1 = plan heading at +1 s relative to the road tangent (deg; ego heading + heading error); h1e = in the ego frame; "
           "kappa = mean plan curvature over the first 2 s (deg/m, - = right). Governor shift = largest pose move of the clip (m).\n"]
    # --- per-cell table
    body = []
    for s in ss:
        for cmd in ("STRAIGHT", "RIGHT"):
            for lat, head in ((-4.0, 0.0), (0.0, 0.0), (4.0, 0.0), (0.0, -10.0), (0.0, 10.0)):
                g = _get(rows, s=s, lat=lat, head=head, cmd=cmd, v=4.0)
                f0 = _get(full, s=s, lat=lat, head=head, cmd=cmd, v=4.0)
                if not g:
                    continue
                body.append([f"{s:g}", cmd, f"{lat:+g}", f"{head:+g}",
                             _f(f0["plan_h1_rel_road_deg"]) if f0 else "-", _f(g.get("raw_plan_h1_rel_road_deg")), _f(g["plan_h1_rel_road_deg"]),
                             _f(f0["kappa_mean_deg_per_m"]) if f0 else "-", _f(g.get("raw_kappa_mean_deg_per_m")), _f(g["kappa_mean_deg_per_m"]),
                             _f(g.get("raw_max_kappa_cum_deg_per_m")), "yes" if g.get("gov_active") else "no", _f(g.get("gov_max_shift_m"))])
    out.append("## A. Every cell (v 4 m/s)\n")
    out.append(table(["s", "cmd", "lat", "head", "h1 full", "h1 raw", "h1 GOV", "kappa full", "kappa raw", "kappa GOV",
                      "raw max cum kappa", "cap active", "shift m"], body))
    # --- lateral restoring
    def d(src, key_, s, cmd, lat, head=0.0):
        a, b = _get(src, s=s, lat=lat, head=head, cmd=cmd, v=4.0), _get(src, s=s, lat=0.0, head=head, cmd=cmd, v=4.0)
        return a[key_] - b[key_] if a and b else None
    body = []
    for s in ss:
        for cmd in ("STRAIGHT", "RIGHT"):
            row = [f"{s:g}", cmd]
            for lat in (-4.0, 4.0):
                row += [_f(d(full, "plan_h1_rel_road_deg", s, cmd, lat)), _f(d(rows, "raw_plan_h1_rel_road_deg", s, cmd, lat)),
                        _f(d(rows, "plan_h1_rel_road_deg", s, cmd, lat))]
            gv, fv = d(rows, "plan_h1_rel_road_deg", s, cmd, -4.0), d(full, "plan_h1_rel_road_deg", s, cmd, -4.0)
            gp = d(rows, "plan_h1_rel_road_deg", s, cmd, 4.0)
            row.append("kept" if (gv is not None and gv > 0) else "LOST")
            row.append("kept" if (gp is not None and gp < 0) else "lost/none")
            body.append(row)
    out.append("## B. Lateral restoring response: h1(lat) - h1(0), heading 0 (restoring = + at lat -4, - at lat +4)\n")
    out.append(table(["s", "cmd", "lat-4 full", "lat-4 raw", "lat-4 GOV", "lat+4 full", "lat+4 raw", "lat+4 GOV", "GOV left-restoring (lat -4 > 0)", "GOV right-restoring (lat +4 < 0)"], body))
    # --- heading correction
    def hc(src, key_, s, cmd, head):
        a, b = _get(src, s=s, lat=0.0, head=head, cmd=cmd, v=4.0), _get(src, s=s, lat=0.0, head=0.0, cmd=cmd, v=4.0)
        return a[key_] - b[key_] if a and b else None
    body = []
    for s in ss:
        for cmd in ("STRAIGHT", "RIGHT"):
            row = [f"{s:g}", cmd]
            for head in (-10.0, 10.0):
                row += [_f(hc(full, "plan_h1_ego_deg", s, cmd, head)), _f(hc(rows, "raw_plan_h1_ego_deg", s, cmd, head)),
                        _f(hc(rows, "plan_h1_ego_deg", s, cmd, head))]
            body.append(row)
    out.append("## C. Heading-error correction: h1e(head) - h1e(0) at lat 0 (ego-frame plan heading at +1 s; full correction = +10 for head -10 and -10 for head +10; 0 = keeps its heading)\n")
    out.append(table(["s", "cmd", "head-10 full", "head-10 raw", "head-10 GOV", "head+10 full", "head+10 raw", "head+10 GOV"], body))
    shifts = [r.get("gov_max_shift_m") or 0.0 for r in rows]
    act = sum(1 for r in rows if r.get("gov_active"))
    out.append(f"Cap active at {act} of {len(rows)} points; largest governor shift {max(shifts):.2f} m.\n")
    return "\n".join(out)


# ---------------------------------------------------------------- R3.1 mirror average (probe_grid.py PROBE_MIRROR=1)

def mirror_slice_markdown(rows: list[dict], meta: dict, full_json) -> str:
    """One PROBE_MIRROR=1 run (with or without PROBE_GOV=1): per cell the plain plan (rerun of the full-grid cell), its mirrored-back
    twin, the average and the arm's final plan, against the same cell of the non-governed full grid."""
    import json
    from pathlib import Path

    full = json.loads(Path(full_json).read_text())["rows"] if Path(full_json).exists() else []
    gov = meta.get("gov_kmax_deg_per_m")
    arm = "mirror average" + (f" + GOV cap {gov} deg/m" if gov is not None else "")
    out = [f"# hydra_mdp pose-grid probe, {arm} ({len(rows)} points, SETUP={meta.get('setup')}, CPU)\n",
           "Per point two forwards: plain, and on the mirrored scene (frames flipped, l0 / r0 swapped, LEFT / RIGHT swapped, vy / ay negated), "
           "the second plan mirrored back. plain = ungoverned plain plan (a rerun of the full-grid cell; should equal full); back = mirrored-back plan; "
           "avg = mean of the two"
           + ("; final = avg after the cap" if gov is not None else " (= final)") + ". h1 = plan heading at +1 s relative to the road tangent (deg), "
           "y4 = plan lateral at +4 s (m, + left, ego frame), kappa = mean plan curvature over 2 s (deg/m).\n"]
    body = []
    for r in sorted(rows, key=lambda r: (r["s_req"], r["cmd"], r["lat_req"], r["head_deg"])):
        f0 = _get(full, s=r["s_req"], lat=r["lat_req"], head=r["head_deg"], cmd=r["cmd"], v=r["v"])
        body.append([f"{r['s_req']:g}", r["cmd"], f"{r['lat_req']:+g}", f"{r['head_deg']:+g}",
                     _f(f0["plan_h1_rel_road_deg"]) if f0 else "-", _f(r["plain_plan_h1_rel_road_deg"]), _f(r["back_plan_h1_rel_road_deg"]),
                     _f(r["mavg_plan_h1_rel_road_deg"]), _f(r["plan_h1_rel_road_deg"]),
                     _f(f0["plan_y4_m"]) if f0 else "-", _f(r["plain_plan_y4_m"]), _f(r["back_plan_y4_m"]), _f(r["mavg_plan_y4_m"]), _f(r["plan_y4_m"]),
                     _f(r["plain_kappa_mean_deg_per_m"]), _f(r["mavg_kappa_mean_deg_per_m"]), _f(r["kappa_mean_deg_per_m"]),
                     _f(r["forward_first_s"], 1), _f(r["forward_mirror_s"], 1)])
    out.append(table(["s", "cmd", "lat", "head", "h1 full", "h1 plain", "h1 back", "h1 avg", "h1 final", "y4 full", "y4 plain", "y4 back", "y4 avg",
                      "y4 final", "kappa plain", "kappa avg", "kappa final", "fwd 1 (s)", "fwd 2 (s)"], body))
    plain_err = [abs(r["plain_plan_h1_rel_road_deg"] - _get(full, s=r["s_req"], lat=r["lat_req"], head=r["head_deg"], cmd=r["cmd"], v=r["v"])["plan_h1_rel_road_deg"])
                 for r in rows if _get(full, s=r["s_req"], lat=r["lat_req"], head=r["head_deg"], cmd=r["cmd"], v=r["v"])]
    if plain_err:
        out.append(f"Plain pass vs the full grid's cell: max |h1 difference| {max(plain_err):.4f} deg over {len(plain_err)} cells.\n")
    fw1 = [r["forward_first_s"] for r in rows]
    fw2 = [r["forward_mirror_s"] for r in rows]
    out.append(f"Forward seconds per point: plain pass median {statistics.median(fw1):.1f} (mean {statistics.mean(fw1):.1f}), "
               f"mirrored pass median {statistics.median(fw2):.1f} (mean {statistics.mean(fw2):.1f}); render median "
               f"{statistics.median([r['render_s'] for r in rows if r['render_s'] > 0.05] or [0]):.1f} s (once per pose).\n")
    return "\n".join(out)


ARMS = (("full", "plain, no cap"), ("gov", "cap only"), ("mavg", "mirror average"), ("mavg_gov", "mirror average + cap"))


def compare_markdown(paths: dict) -> str:
    """Four-arm comparison of the R3.2 slice. paths: arm -> JSON of probe_grid rows (full grid for 'full')."""
    import json
    from pathlib import Path

    data = {a: json.loads(Path(paths[a]).read_text()) for a in paths}
    R = {a: d["rows"] for a, d in data.items()}
    ss = sorted({r["s_req"] for r in R["mavg"]})

    def cell(a, s, cmd, lat, head):
        return _get(R[a], s=s, lat=lat, head=head, cmd=cmd, v=4.0)

    def val(a, key_, s, cmd, lat=0.0, head=0.0):
        c = cell(a, s, cmd, lat, head)
        return c[key_] if c else None

    out = ["# R3.2: mirror average vs bias, restoring and heading correction (hydra_mdp, CPU, v 4 m/s, SETUP=v3)\n",
           "Arms: **full** = plain plan, no cap (out/probe_grid/full.json cell); **gov** = cap only (out/probe_grid_gov/slice.json); "
           "**mavg** = mirror average (out/probe_grid_mavg/slice.json); **mavg+gov** = average, then cap (out/probe_grid_mavg_gov/slice.json). "
           "h1 = plan heading at +1 s relative to the road tangent (deg); y4 = plan lateral at +4 s in the ego frame (m, + left); "
           "kappa = mean plan curvature over the first 2 s (deg/m, - right).\n"]
    # --- A: straight-road style bias at lat 0, heading 0
    body = []
    for s in ss:
        for cmd in ("STRAIGHT", "RIGHT"):
            rk = val("mavg", "road_kappa_deg_per_m", s, cmd)
            row = [f"{s:g}", cmd, _f(rk)]
            for key_, nd in (("plan_h1_rel_road_deg", 2), ("kappa_mean_deg_per_m", 2), ("plan_y4_m", 2)):
                for a in ("full", "gov", "mavg", "mavg_gov"):
                    row.append(_f(val(a, key_, s, cmd), nd))
            x4 = val("mavg", "plan_x4_m", s, cmd)
            row.append(_f(0.5 * math.radians(rk) * x4 * x4) if _ok(rk) and x4 else "-")
            pl, bk = val("mavg", "plain_plan_y4_m", s, cmd), val("mavg", "back_plan_y4_m", s, cmd)
            row.append(_f(0.5 * (pl - bk)) if pl is not None and bk is not None else "-")
            body.append(row)
    out.append("## A. Lat 0, heading 0: STRAIGHT / RIGHT plan vs road (the right-lean test)\n")
    out.append(table(["s", "cmd", "road kappa"] + [f"h1 {a}" for a in ("full", "gov", "mavg", "mavg+gov")] + [f"kappa {a}" for a in ("full", "gov", "mavg", "mavg+gov")]
                     + [f"y4 {a}" for a in ("full", "gov", "mavg", "mavg+gov")] + ["ideal y4 (road kappa, 0.5 k x4^2)", "bias est. = (y4 plain - y4 back)/2"], body))
    # --- B: lateral restoring
    def diff(a, key_, s, cmd, lat):
        x, y = val(a, key_, s, cmd, lat), val(a, key_, s, cmd, 0.0)
        return x - y if x is not None and y is not None else None
    body = []
    for s in ss:
        for cmd in ("STRAIGHT", "RIGHT"):
            row = [f"{s:g}", cmd]
            for lat in (-4.0, 4.0):
                row += [_f(diff(a, "plan_h1_rel_road_deg", s, cmd, lat)) for a in ("full", "gov", "mavg", "mavg_gov")]
            body.append(row)
    out.append("\n## B. Lateral restoring: h1(lat) - h1(0), heading 0 (restoring = + at lat -4, - at lat +4)\n")
    out.append(table(["s", "cmd"] + [f"lat-4 {a}" for a in ("full", "gov", "mavg", "mavg+gov")] + [f"lat+4 {a}" for a in ("full", "gov", "mavg", "mavg+gov")], body))
    # --- C: heading correction
    def hc(a, s, cmd, head):
        x, y = val(a, "plan_h1_ego_deg", s, cmd, 0.0, head), val(a, "plan_h1_ego_deg", s, cmd, 0.0, 0.0)
        return x - y if x is not None and y is not None else None
    body = []
    for s in ss:
        for cmd in ("STRAIGHT", "RIGHT"):
            row = [f"{s:g}", cmd]
            for head in (-10.0, 10.0):
                row += [_f(hc(a, s, cmd, head)) for a in ("full", "gov", "mavg", "mavg_gov")]
            body.append(row)
    out.append("\n## C. Heading-error correction at lat 0: h1e(head) - h1e(0) (ego-frame plan heading at +1 s; full correction = +10 for head -10, -10 for head +10)\n")
    out.append(table(["s", "cmd"] + [f"head-10 {a}" for a in ("full", "gov", "mavg", "mavg+gov")] + [f"head+10 {a}" for a in ("full", "gov", "mavg", "mavg+gov")], body))
    # --- D: time
    out.append("\n## D. CPU seconds per point\n")
    body = []
    for a in ("mavg", "mavg_gov"):
        rr = R[a]
        f1, f2 = [r["forward_first_s"] for r in rr], [r["forward_mirror_s"] for r in rr]
        rd = [r["render_s"] for r in rr if r["render_s"] > 0.05]
        body.append([a.replace("_", "+"), str(len(rr)), f"{statistics.median(f1):.1f}", f"{statistics.mean(f1):.1f}", f"{statistics.median(f2):.1f}",
                     f"{statistics.mean(f2):.1f}", f"{statistics.median(rd):.1f}" if rd else "-", f"{data[a]['meta'].get('wall_s_total')}"])
    for a in ("gov",):
        rr = R[a]
        body.append([a, str(len(rr)), f"{statistics.median([r['forward_s'] for r in rr]):.1f}", f"{statistics.mean([r['forward_s'] for r in rr]):.1f}", "-", "-",
                     f"{statistics.median([r['render_s'] for r in rr if r['render_s'] > 0.05]):.1f}", f"{data[a]['meta'].get('wall_s_total')}"])
    out.append(table(["run", "points", "fwd pass 1 median", "mean", "fwd pass 2 (mirror) median", "mean", "render median (per pose)", "wall total (s)"], body))
    return "\n".join(out)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    if len(sys.argv) == 3 and sys.argv[1] == "compare":
        job = Path(__file__).resolve().parent / "out"
        paths = {"full": job / "probe_grid" / "full.json", "gov": job / "probe_grid_gov" / "slice.json",
                 "mavg": job / "probe_grid_mavg" / "slice.json", "mavg_gov": job / "probe_grid_mavg_gov" / "slice.json"}
        Path(sys.argv[2]).write_text(compare_markdown(paths))
        print(f"wrote {sys.argv[2]}")
    else:
        raise SystemExit("usage: probe_report.py compare <out.md>")

