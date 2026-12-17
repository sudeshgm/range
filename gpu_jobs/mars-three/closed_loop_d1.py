#!/usr/bin/env python3
"""Offline closed-loop kinematic check for D1 heading-memory heads (Idea Creator, range_iter/r6_d1_v3_20261217.md section 3).
Port of /workspace/idea_creator/scratch/r6_forensics/closed_loop_check.py, extended with the +-20 deg / +-4 m starts, the 120 s RIGHT
run, the V-mask views and the GO / KILL gate logic, and with the v3 memory.

Frozen view tokens, so the heading memory is the only feedback.
Plant: kinematic unicycle at constant v, control dt 0.1 s, replan every 0.5 s, euclid pure pursuit with lookahead max(4 m, 1.0 s x v),
|kappa| <= 0.3 1/m. The memory is updated from the simulated yaw change (mean over 0.5 s). Perturbed starts (dyaw, dlat) set the pose
AND are injected into the onset memory (as probe_grid PROBE_MEM_MODE=injected).

Views: 'blank' = mid-grey stitch (V-blank, gate); 'mask' = held-out OpenScene near-straight STRAIGHT stitches with lower_mask
degradation (V-mask, gate, median over frames); 'rangeNN' = Run 22 frames (V-range, diagnostic only, never a gate, and never used
inside the Kaggle kernel).

  python3 closed_loop_d1.py --head <head.pt> --version v2|v3|v31 --trunk <trunk.safetensors> [--range-frames DIR] [--out result.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import mirror_tied_model as MT  # noqa: E402
import heading_mem_model as HM  # noqa: E402
import heading_mem_v3_model as V3  # noqa: E402
try:  # v3.1 is optional so the embedded D1 v3 kernel (which does not carry heading_mem_v31_model) still imports this module
    import heading_mem_v31_model as V31  # noqa: E402
except ImportError:  # pragma: no cover
    V31 = None

# (no global grad switch: this module is imported by the training kernel; inference runs under no_grad below)
CM = {"L": [1., 0, 0, 0], "S": [0, 1., 0, 0], "R": [0, 0, 1., 0]}
STARTS = ((0, 0), (math.radians(10), 0), (math.radians(-10), 0), (0, 2.0), (0, -2.0),
          (math.radians(20), 0), (math.radians(-20), 0), (0, 4.0), (0, -4.0))
PROTO_STARTS = STARTS[:5]  # the prototype's starts (+-10 deg, +-2 m)


def load_head(path, version: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if version == "v2":
        h = HM.HMHead()
        h.load_state_dict(ck["state_dict"])
        return HM.HeadingMemTied(None, h.eval(), True).eval()
    h = V3.HMHeadV3()
    h.load_state_dict(ck["state_dict"])
    if version == "v31":
        return V31.HeadingMemV31Tied(None, h.eval(), True).eval()
    return V3.HeadingMemV3Tied(None, h.eval(), True).eval()


def head_version(path) -> str:
    fmt = torch.load(path, map_location="cpu", weights_only=False).get("format", "")
    return "v31" if (V31 is not None and fmt == V31.HEAD_FORMAT) else ("v3" if fmt == V3.HEAD_FORMAT else "v2")


@torch.no_grad()
def stitch_tokens(trunk, stitch_chw: torch.Tensor):
    x = MT.stitch_to_trunk_input(stitch_chw)
    return trunk(x), trunk(torch.flip(x, [3]))


def blank_view(trunk):
    return stitch_tokens(trunk, torch.full((1, 3, 256, 1024), 0.5))


def mask_views(trunk, stitches: list, n: int = 20) -> list:
    """stitches: uint8 (256, 1024, 3) held-out near-straight STRAIGHT frames -> lower_mask degraded tokens."""
    out = []
    for i, st in enumerate(stitches[:n]):
        deg = HM.ground_degrade(st, np.random.default_rng(1000 + i), "lower_mask")
        x = torch.from_numpy(np.asarray(deg).copy()).float().permute(2, 0, 1)[None] / 255.0
        out.append(stitch_tokens(trunk, x))
    return out


def range_views(trunk, folder: Path) -> dict:
    from PIL import Image

    out = {}
    for st in (0, 64):
        ims = []
        for cam, w in (("l0", 272), ("f0", 480), ("r0", 272)):
            im = Image.open(folder / f"heading_mem_d1_openscene_v3_step{st:02d}_cam_{cam}.png").convert("RGB")
            if im.size != (w, 256):
                im = im.resize((w, 256), Image.BILINEAR)
            ims.append(np.asarray(im))
        s = torch.from_numpy(np.concatenate(ims, 1).copy()).float().permute(2, 0, 1)[None] / 255.0
        out["range%02d" % st] = stitch_tokens(trunk, s)
    return out


def lookahead_kappa(plan_xy, L):
    pts = np.vstack([[0, 0], plan_xy])
    for i in range(1, len(pts)):
        if np.hypot(*pts[i]) >= L:
            a, b = pts[i - 1], pts[i]
            lo, hi = 0., 1.
            for _ in range(30):
                m = (lo + hi) / 2
                p = a + (b - a) * m
                if np.hypot(*p) < L:
                    lo = m
                else:
                    hi = m
            tgt = a + (b - a) * lo
            break
    else:
        tgt = pts[-1]
    d2 = max(float(tgt @ tgt), 1e-6)
    return max(-0.3, min(0.3, 2 * tgt[1] / d2))


@torch.no_grad()
def rollout(model, view, cmd, version, v=6.0, T=30.0, dyaw=0.0, dlat=0.0):
    """-> list of dicts per replan call: t, psi (world heading, rad), x, y, memory heading error (rad), memory lateral, plan."""
    a, b = view
    mem = HM.HeadingMemory() if version == "v2" else (V31.HeadingMemoryV31() if version == "v31" else V3.HeadingMemoryV3())
    x = y = 0.0
    psi = dyaw
    y = dlat
    psi_prev = psi
    log = []
    for k in range(int(round(T / 0.5))):
        yaw_rate = (psi - psi_prev) / 0.5
        psi_prev = psi
        mem.update(CM[cmd], yaw_rate, v, 0.5)
        if k == 0 and (dyaw or dlat):
            if version == "v2":
                pr = HM.perturb_raw(torch.tensor([mem.raw()], dtype=torch.float64), torch.tensor([dyaw], dtype=torch.float64),
                                    torch.tensor([dlat], dtype=torch.float64))[0].tolist()
                mem.dpsi, mem.xa, mem.ya = pr[0], pr[1], pr[2]
            else:  # v3 and v3.1 share perturb_raw (dpsi += dyaw, lat += dlat)
                pr = V3.perturb_raw(torch.tensor([mem.raw()], dtype=torch.float64), torch.tensor([dyaw], dtype=torch.float64),
                                    torch.tensor([dlat], dtype=torch.float64))[0].tolist()
                mem.dpsi, mem.lat = pr[0], pr[2]
        u = torch.tensor([CM[cmd] + [v, 0., 0., 0.]])
        p = model.combine(a, b, u, torch.tensor([mem.raw()], dtype=torch.float32), torch.tensor([mem.t]), torch.tensor([v]))[0].numpy()
        st = mem.state(v)
        c, s = math.cos(psi), math.sin(psi)
        plan_w = np.stack([x + c * p[:, 0] - s * p[:, 1], y + s * p[:, 0] + c * p[:, 1]], 1)
        log.append({"t": k * 0.5, "psi": psi, "x": x, "y": y, "herr": math.radians(st["heading_error_deg"]),
                    "lat": st["lateral_offset_m"], "plan": p.copy()})
        for _ in range(5):
            c, s = math.cos(psi), math.sin(psi)
            rel = plan_w - [x, y]
            pe = np.stack([c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1]], 1)
            kap = lookahead_kappa(pe[pe[:, 0] > -1], max(4.0, v * 1.0))
            psi += kap * v * 0.1
            x += v * math.cos(psi) * 0.1
            y += v * math.sin(psi) * 0.1
    log.append({"t": T, "psi": psi, "x": x, "y": y, "herr": None, "lat": None, "plan": None})
    return log


def proto_summary(lg) -> dict:
    """The prototype's summary (same keys and rounding)."""
    hd = [math.degrees(r["psi"]) for r in lg[:-1]]
    tt = [r["t"] for r in lg[:-1]]
    rate = [(hd[i] - hd[i - 1]) / 0.5 for i in range(1, len(hd))]
    late = [rate[i] for i in range(len(rate)) if tt[i + 1] >= 10]
    dyaw0 = hd[0]
    return {"dpsi30_deg": round(hd[-1] - dyaw0, 1), "mean_rate_10_30": round(float(np.mean(late)), 2),
            "max_abs_rate": round(float(np.max(np.abs(rate))), 2), "y30": round(lg[-2]["y"], 1),
            "herr_final": round(math.degrees(lg[-2]["herr"]), 1), "lat_feat_final": round(lg[-2]["lat"], 1)}


def prototype_reproduction(model, trunk, range_dir: Path | None) -> dict:
    """Exactly the prototype's loop (v2, blank + range views, prototype starts) -> same dict as closed_loop_v2_result.json."""
    V = {"blank": blank_view(trunk)}
    if range_dir is not None:
        V.update(range_views(trunk, range_dir))
    res = {}
    for vn in [k for k in ("blank", "range00", "range64") if k in V]:
        for cmd in "SRL":
            for v in (6.0, 3.0):
                for dyaw, dlat in PROTO_STARTS:
                    if (dyaw or dlat) and v != 6.0:
                        continue
                    lg = rollout(model, V[vn], cmd, "v2", v, 30.0, dyaw, dlat)
                    res[f"{vn} {cmd} v{v:g} dyaw{math.degrees(dyaw):+.0f} dlat{dlat:+g}"] = proto_summary(lg)
    return res


# ---------------------------------------------------------------------------------------------------------------- gates
def at(lg, t):
    return min(lg, key=lambda r: abs(r["t"] - t))


def rates_deg(lg):
    ps = [math.degrees(r["psi"]) for r in lg]
    return [((ps[i] - ps[i - 1]) / 0.5, lg[i]["t"]) for i in range(1, len(ps))]


@torch.no_grad()
def memory_response(model, view, version, v=6.0) -> dict:
    """Frozen view, STRAIGHT, onset: central differences of the plan w.r.t. the memory perturbation.
    heading: d h(1 s) / d(heading error), heading error = -(injected dyaw) -> -(h(+d) - h(-d)) / (2 d)
    lateral: d y(2 s) / d(lat), lat = injected dlat -> (y(+l) - y(-l)) / (2 l). Compared with the label response."""
    a, b = view
    u = torch.tensor([CM["S"] + [v, 0., 0., 0.]])
    zero = torch.zeros(1, 5)

    def plan(dyaw, dlat):
        raw = (HM if version == "v2" else (V31 if version == "v31" else V3)).perturb_raw(zero, torch.tensor([dyaw]), torch.tensor([dlat]))
        return model.combine(a, b, u, raw, torch.zeros(1), torch.tensor([v]))[0]

    def lab(dyaw, dlat):
        base = torch.zeros(8, 3)
        base[:, 0] = torch.arange(1, 9) * 0.5 * v
        return MT.perturb_target(base, 0.5, dyaw, dlat)

    d = math.radians(5.0)
    hp, hm_ = plan(d, 0.0), plan(-d, 0.0)
    lh_p, lh_m = lab(d, 0.0), lab(-d, 0.0)
    g_h = -float(hp[1, 2] - hm_[1, 2]) / (2 * d)
    l_h = -float(lh_p[1, 2] - lh_m[1, 2]) / (2 * d)
    ell = 1.0
    yp, ym = plan(0.0, ell), plan(0.0, -ell)
    ly_p, ly_m = lab(0.0, ell), lab(0.0, -ell)
    g_l = float(yp[3, 1] - ym[3, 1]) / (2 * ell)
    l_l = float(ly_p[3, 1] - ly_m[3, 1]) / (2 * ell)
    return {"heading_gain": g_h, "heading_label": l_h, "heading_ratio": g_h / l_h if l_h else float("nan"),
            "lat_gain": g_l, "lat_label": l_l, "lat_ratio": g_l / l_l if l_l else float("nan")}


def view_gates(model, view, version, full_starts=True) -> dict:
    starts = STARTS if full_starts else PROTO_STARTS
    R = {}
    for cmd in "SRL":
        for v in (6.0, 3.0):
            R[(cmd, v, 0.0, 0.0)] = rollout(model, view, cmd, version, v, 30.0)
        for dy, dl in starts[1:]:
            for cmd in "SRL":
                R[(cmd, 6.0, dy, dl)] = rollout(model, view, cmd, version, 6.0, 30.0, dy, dl)
    R[("R", 6.0, "120")] = rollout(model, view, "R", version, 6.0, 120.0)
    out = {"memory": memory_response(model, view, version)}

    # G2 STRAIGHT recovery from +-20 deg / +-4 m (or the prototype's +-10 / +-2 if not full)
    rec = []
    for dy, dl in starts[1:]:
        if not full_starts and abs(math.degrees(dy)) > 10.5:
            continue
        lg = R[("S", 6.0, dy, dl)]
        e10, l10 = at(lg, 10.0), at(lg, 10.0)
        herr0 = abs(dy) if dy else 0.0
        lat0 = abs(dl)
        after5 = [abs(r["psi"]) for r in lg if r["t"] >= 5.0]
        init = max(herr0, 1e-9)
        ok_h = abs(e10["psi"]) < math.radians(3.0)
        ok_l = abs(l10["y"]) < 0.5
        ok_osc = (max(after5) < 0.5 * herr0) if dy else True
        worse = (abs(e10["psi"]) > herr0 + 1e-9) if dy else (abs(l10["y"]) > lat0 + 1e-9)
        rec.append({"dyaw_deg": round(math.degrees(dy), 1), "dlat_m": dl, "herr_10s_deg": round(math.degrees(e10["psi"]), 2),
                    "lat_10s_m": round(l10["y"], 3), "peak_herr_after_5s_deg": round(math.degrees(max(after5)), 2),
                    "pass": bool(ok_h and ok_l and ok_osc), "worse_than_start": bool(worse)})
    out["straight_recovery"] = rec

    # G3 RIGHT / LEFT 30 s
    turns = {}
    for cmd in "RL":
        for v in (6.0, 3.0):
            lg = R[(cmd, v, 0.0, 0.0)]
            tot = math.degrees(lg[-1]["psi"] - lg[0]["psi"])
            rr = rates_deg(lg)
            late = [abs(r) for r, t in rr if t >= 10.0]
            turns[f"{cmd} v{v:g}"] = {"heading_change_deg": round(tot, 2), "mean_abs_rate_10_30": round(float(np.mean(late)), 3),
                                      "max_abs_rate": round(max(abs(r) for r, _ in rr), 3)}
    out["turns_30s"] = turns

    # G4 120 s RIGHT + wrap check on the memory heading error
    lg = R[("R", 6.0, "120")]
    herr = [r["herr"] for r in lg if r["herr"] is not None]
    wrap_flip = any((herr[i] * herr[i - 1] < 0) and abs(herr[i] - herr[i - 1]) > math.pi / 2 for i in range(1, len(herr)))
    out["right_120s"] = {"heading_change_deg": round(math.degrees(lg[-1]["psi"] - lg[0]["psi"]), 2), "wrap_sign_flip": bool(wrap_flip),
                         "max_abs_mem_heading_error_deg": round(math.degrees(max(abs(h) for h in herr)), 2)}

    # G5 perturbed RIGHT / LEFT within 5 deg of the unperturbed rollout at t = 10 s
    pert = []
    for cmd in "RL":
        base = math.degrees(at(R[(cmd, 6.0, 0.0, 0.0)], 10.0)["psi"])
        for dy, dl in starts[1:]:
            h10 = math.degrees(at(R[(cmd, 6.0, dy, dl)], 10.0)["psi"])
            pert.append({"cmd": cmd, "dyaw_deg": round(math.degrees(dy), 1), "dlat_m": dl, "diff_deg": round(h10 - base, 2)})
    out["perturbed_turns"] = pert

    # mirror: LEFT rollout = mirror of RIGHT
    lr, rr_ = R[("L", 6.0, 0.0, 0.0)], R[("R", 6.0, 0.0, 0.0)]
    out["mirror"] = {"max_dy_m": max(abs(p["y"] + q["y"]) for p, q in zip(lr, rr_)),
                     "max_dpsi_rad": max(abs(p["psi"] + q["psi"]) for p, q in zip(lr, rr_))}
    out["max_abs_heading_change_30s_RL_deg"] = max(abs(math.degrees(R[(c, v, dy, dl)][-1]["psi"] - R[(c, v, dy, dl)][0]["psi"]))
                                                  for c in "RL" for v in (6.0, 3.0) for dy, dl in starts
                                                  if (c, v, dy, dl) in R)
    return out


def turn_ok(cmd, m):
    lo, hi = (-90.0, -20.0) if cmd == "R" else (20.0, 90.0)
    return lo <= m["heading_change_deg"] <= hi and m["mean_abs_rate_10_30"] <= 3.0 and m["max_abs_rate"] <= 20.0


def gates(per_view: dict, offline: dict | None = None) -> dict:
    """per_view: {'blank': view_gates(...), 'mask': [view_gates(...) ...]}. Median over V-mask for the continuous criteria."""
    crit, kill = {}, {}
    blank = per_view["blank"]
    masks = per_view.get("mask") or []

    def med(vals):
        return float(np.median(vals)) if vals else float("nan")

    mh_b, ml_b = blank["memory"]["heading_ratio"], blank["memory"]["lat_ratio"]
    crit["1_memory_alive_blank"] = 0.3 <= mh_b <= 2.0 and 0.3 <= ml_b <= 2.0
    if masks:
        mh = [m["memory"]["heading_ratio"] for m in masks]
        ml = [m["memory"]["lat_ratio"] for m in masks]
        crit["1_memory_alive_mask_median"] = 0.3 <= med(mh) <= 2.0 and 0.3 <= med(ml) <= 2.0
        crit["1_memory_sign_mask_ge_0.95"] = (np.mean([x > 0 for x in mh]) >= 0.95) and (np.mean([x > 0 for x in ml]) >= 0.95)
        alive_median = med(mh + ml)
    else:
        alive_median = float(np.median([mh_b, ml_b]))
    views = [blank] + masks
    crit["2_straight_recovery"] = all(r["pass"] for w in views for r in w["straight_recovery"])
    crit["3_turns_30s"] = all(turn_ok(k[0], m) for w in views for k, m in w["turns_30s"].items())
    crit["4_right_120s"] = all(abs(w["right_120s"]["heading_change_deg"]) <= 135.0 and not w["right_120s"]["wrap_sign_flip"] for w in views)
    crit["5_perturbed_turns_within_5deg"] = all(abs(p["diff_deg"]) <= 5.0 for w in views for p in w["perturbed_turns"])
    mir = max(blank["mirror"]["max_dy_m"], blank["mirror"]["max_dpsi_rad"])
    crit["6_mirror_le_1e-3"] = mir <= 1e-3
    if offline is not None:
        crit["7_offline_road_visible_sign_ge_0.9"] = bool(offline.get("road_visible_sign_ge_0.9"))
        crit["7_offline_command_spread_onset_ge_2.0m"] = bool(offline.get("command_spread_onset_ge_2.0m"))
        crit["7_offline_held_ade_le_B_plus_0.15"] = bool(offline.get("held_ade_le_B_plus_0.15"))
    kill["memory_alive_median_lt_0.15"] = alive_median < 0.15
    kill["turn_30s_heading_change_gt_180"] = any(w["max_abs_heading_change_30s_RL_deg"] > 180.0 for w in views)
    kill["straight_perturbed_worse_at_10s"] = any(r["worse_than_start"] for w in views for r in w["straight_recovery"])
    kill["mirror_gt_1e-2"] = mir > 1e-2
    verdict = "GO" if all(crit.values()) else ("KILL" if any(kill.values()) else "NO-GO")
    return {"verdict": verdict, "criteria": {k: bool(v) for k, v in crit.items()}, "kill": {k: bool(v) for k, v in kill.items()},
            "memory_alive_median": alive_median, "mirror_error": mir, "vmask_frames": len(masks)}


class _single_thread:
    """Batch-1 head forwards on CPU are ~30x slower with many torch threads (thread sync overhead, worse when the box is
    loaded): 24.9 s vs 0.74 s per 30 s rollout measured at 4 vs 1 threads. Results are unchanged. The previous thread
    count is restored afterwards so the training kernel that imports this module is unaffected."""

    def __enter__(self):
        self.prev = torch.get_num_threads()
        torch.set_num_threads(1)
        return self

    def __exit__(self, *exc):
        torch.set_num_threads(self.prev)
        return False


def run_check(model, trunk, version, mask_stitches: list | None = None, range_dir: Path | None = None, offline=None,
              log=print) -> dict:
    with _single_thread():
        return _run_check(model, trunk, version, mask_stitches, range_dir, offline, log)


def _run_check(model, trunk, version, mask_stitches: list | None = None, range_dir: Path | None = None, offline=None,
               log=print) -> dict:
    per_view = {"blank": view_gates(model, blank_view(trunk), version)}
    log("closed loop: V-blank done", json.dumps(per_view["blank"]["turns_30s"]))
    if mask_stitches:
        per_view["mask"] = []
        for i, vw in enumerate(mask_views(trunk, mask_stitches)):
            per_view["mask"].append(view_gates(model, vw, version))
        log(f"closed loop: V-mask done ({len(per_view['mask'])} frames)")
    res = {"version": version, "blank": per_view["blank"], "mask": per_view.get("mask", [])}
    if range_dir is not None:
        res["range_diagnostic"] = {k: view_gates(model, v, version) for k, v in range_views(trunk, range_dir).items()}
    res["gates"] = gates(per_view, offline)
    return res


# ---------------------------------------------------------------- D1 v3.2: post-onset lateral response gate (opt-in)
POST_ONSET_T = (5.0, 10.0, 20.0)     # s since onset
POST_ONSET_V = (3.0, 6.0)            # m/s
POST_ONSET_MIN = 0.2                 # lateral response (ratio to the label response) must be >= 0.2


@torch.no_grad()
def post_onset_lateral_response(model, view, version, t: float, v: float) -> float:
    """Lateral response at time t since onset, as in gate 1 but with the memory clock at t (and its onset flag):
    d y(2 s) / d(lat) from central differences lat = +-1 m, divided by the label response."""
    a, b = view
    u = torch.tensor([CM["S"] + [v, 0., 0., 0.]])
    zero = torch.zeros(1, 5)
    mod = HM if version == "v2" else (V31 if version == "v31" else V3)
    tt = torch.tensor([float(t)])

    def plan(dlat):
        raw = mod.perturb_raw(zero, torch.tensor([0.0]), torch.tensor([dlat]))
        return model.combine(a, b, u, raw, tt, torch.tensor([v]))[0]

    base = torch.zeros(8, 3)
    base[:, 0] = torch.arange(1, 9) * 0.5 * v
    l_l = float(MT.perturb_target(base, 0.5, 0.0, 1.0)[3, 1] - MT.perturb_target(base, 0.5, 0.0, -1.0)[3, 1]) / 2
    g_l = float(plan(1.0)[3, 1] - plan(-1.0)[3, 1]) / 2
    return g_l / l_l if l_l else float("nan")


def post_onset_lateral_check(model, views: dict, mask_views_: list | None = None, version: str = "v31") -> dict:
    """views: {'blank': view}. Returns per-case responses, the gate (>= 0.2 everywhere) and the KILL flag (any negative)."""
    res = {"blank": {}, "mask_median": {}}
    for v in POST_ONSET_V:
        for t in POST_ONSET_T:
            res["blank"][f"v{v:g} t{t:g}"] = post_onset_lateral_response(model, views["blank"], version, t, v)
            if mask_views_:
                vals = [post_onset_lateral_response(model, mv, version, t, v) for mv in mask_views_]
                res["mask_median"][f"v{v:g} t{t:g}"] = float(np.median(vals))
    allv = list(res["blank"].values()) + list(res["mask_median"].values())
    res["min_response"] = float(min(allv)) if allv else float("nan")
    res["pass"] = bool(allv) and all(x >= POST_ONSET_MIN for x in allv)
    res["kill_negative"] = any(x < 0 for x in allv)
    res["vmask_frames"] = len(mask_views_ or [])
    return res


def apply_post_onset_gate(gates_: dict, post: dict) -> dict:
    """Add the post-onset lateral gate to a gates dict (v3.2 only): a GO also needs it; a negative response is a KILL."""
    g = json.loads(json.dumps(gates_))
    g["criteria"]["9_post_onset_lateral_response_ge_0.2"] = bool(post.get("pass"))
    g["kill"]["post_onset_lateral_response_negative"] = bool(post.get("kill_negative"))
    if post.get("kill_negative"):
        g["verdict"] = "KILL"
    elif g["verdict"] == "GO" and not post.get("pass"):
        g["verdict"] = "NO-GO"
    g["post_onset_lateral"] = post
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True)
    ap.add_argument("--version", default=None, choices=(None, "v2", "v3", "v31"))
    ap.add_argument("--trunk", required=True)
    ap.add_argument("--range-frames", default=None)
    ap.add_argument("--post-onset", action="store_true", help="D1 v3.2: also run the post-onset lateral response gate (V-blank)")
    ap.add_argument("--prototype", action="store_true", help="reproduce the prototype's closed_loop_v2_result.json exactly")
    ap.add_argument("--out", default=None)
    A = ap.parse_args()
    version = A.version or head_version(A.head)
    model = load_head(A.head, version)
    trunk = MT.Dinov2Trunk(A.trunk)
    rd = Path(A.range_frames) if A.range_frames else None
    res = prototype_reproduction(model, trunk, rd) if A.prototype else run_check(model, trunk, version, None, rd)
    txt = json.dumps(res, indent=1)
    if A.out:
        Path(A.out).write_text(txt)
    if A.post_onset and not A.prototype:
        with _single_thread():
            post = post_onset_lateral_check(model, {"blank": blank_view(trunk)}, None, version)
        res["gates"] = apply_post_onset_gate(res["gates"], post)
    print(txt if A.prototype else json.dumps(res["gates"], indent=1))


if __name__ == "__main__":
    main()
