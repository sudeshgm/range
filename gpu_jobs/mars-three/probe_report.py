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
