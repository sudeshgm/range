#!/usr/bin/env python3
"""CNCB63-HET-CAL v1 (r30) Gate 1 CPU precheck (Idea Creator r29b_cncb63_het_ensemble_20261231.md).

Adds the r29b Gate 0 checks: curve vx constant and s2_prior logged with their public train-split source and
frozen before epoch 1; mirror and vx-invariance error 0.0; finite NLL grads; K=4 members, 4,030,644 params;
clean-only NLL mask; every epoch saved per member; torch version stored.
No GPU. Mars renders are diagnostic only (except yaw restoring sign 6/6).

Gate 1 HARD checks (ANY FAIL -> exit 2, STOP before Stage 2):
  1  Integrity: weights_only=True load; format visual_cncb63het-v1 / arm CNCB63HETv1 / symmetric True;
     teacher None / distillation False; train_zoom == input_zoom == 1.00; mask_accel True;
     trunk 0/174 changed vs head_B2v6_3.pt (max abs diff 0.0); oddness_fp32 <= 1e-5;
     wrappers unset; dlat_rows == 0; epochs == 8; results status complete.
  2  Moving-held OpenScene: held_recovery_1s >= 0.35.
  3  Mars audit_v66lap renders: yaw restoring sign == 6/6.

Gate 1 DIAGNOSTIC ONLY (reported, never blocks Gate 1):
  kap4_gain, lookahead_ratio, kap2s_over_road, lat_slope, lat_slope_s350, dy4/deg, dh1/deg, median |off| on clean moving-held rows,
  wrapped_jump, swapped_cmd_y4_R_minus_S_median.

Usage:
  python3 gpu_jobs/mars-three/kaggle_b2_v6/kernel_cncb63het_v1/cpu_precheck_cncb63het_v1.py \
      --head /workspace/gpubot/cncb63het-v1/train/kout/head_CNCB63HETv1.pt \
      --v63 /workspace/gpubot/b2-visual-v6-3/kout/head_B2v6_3.pt \
      --results /workspace/gpubot/cncb63het-v1/train/kout/results.json \
      --renders /workspace/idea_creator/research/range_iter/audit_v71/mars \
      --head-renders /workspace/idea_creator/research/range_iter/audit_v66lap/renders \
      --out /workspace/gpubot/cncb63het-v1/precheck_cncb63het_v1.json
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

V63_SHA = "f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b"
STATIONS = [40, 100, 200, 350, 450, 540]
ROAD_KAPPA = {40: -0.6284, 100: -0.4414, 200: -0.1204, 350: -0.6684, 450: -0.3178, 540: -0.8033}
KEYS = ("cam_l0", "cam_f0", "cam_r0")
WRAPPERS = ("GOV", "MIRROR_AVG", "TOAD", "EGO_CF", "ORACLE_EDGES")
MIN_HELD_REC_1S = 0.35


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def open_adapter(head: Path, root: Path):
    import registry

    d = root / "weights" / "visual_cncb63hetcal"
    d.mkdir(parents=True, exist_ok=True)
    dst = d / head.name
    if not dst.exists():
        dst.symlink_to(head.resolve())
    from adapters.visual_scr_cncb import VisualCncb63hetcalAdapter
    os.environ["VISUAL_CNCB63HETCAL_HEAD"] = str(head.resolve())
    ad = VisualCncb63hetcalAdapter(registry.get("visual_cncb63hetcal"), root)
    ad.open()
    ad.model.float().cpu().eval()
    ad.device = "cpu"
    if isinstance(getattr(ad, "info", None), dict):
        ad.info["device"] = "cpu"
        ad.info["dtype"] = "fp32"
    return ad


def plan(ad, fr: dict, v: float) -> np.ndarray:
    ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [float(v), 0.0], "acceleration": [0.0, 0.0]}
    ad.reset()
    pl, _ex, _pr = ad.step([fr], ego)
    return np.asarray(pl.trajectory[0], dtype=np.float64)


def plan_metrics(p: np.ndarray) -> dict:
    pts = np.vstack([np.zeros((1, 2)), p[:, :2]])
    ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.cumsum(ds)
    k2 = math.degrees(float(p[3, 2])) / float(arc[3]) if arc[3] > 1e-6 else 0.0
    k4 = math.degrees(float(p[7, 2])) / float(arc[7]) if arc[7] > 1e-6 else 0.0
    return {"k2": k2, "k4": k4, "arc2s": float(arc[3]), "arc4s": float(arc[7])}


def oddness_fp32(ad) -> float:
    import mirror_tied_model as MT

    rng = np.random.default_rng(20)
    mx = 0.0
    for cmd in ([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]):
        st = torch.from_numpy(rng.random((1, 3, 256, 1024), dtype=np.float32))
        x = MT.stitch_to_trunk_input(st)
        u = torch.tensor([cmd + [4.0, 0.2, 0.1, -0.3]], dtype=torch.float32)
        with torch.no_grad():
            p1 = ad.model(x, u).float()
            p2 = ad.model(torch.flip(x, dims=[-1]), MT.mirror_status(u)).float()
        mx = max(mx, float((p2 - MT.mirror_plan(p1)).abs().max()))
    return mx


def het_checks(ad, ck: dict, res: dict | None, epoch_dir: Path | None) -> dict:
    """r29b Gate 0: curve vx constant and s2_prior provenance/freeze, mirror and vx invariance, finite NLL grads,
    param counts, clean-only NLL mask, every epoch saved per member."""
    import math

    import mirror_tied_model as MT
    import visual_cncb63het_model as HET
    import visual_cncb63hetcal_model as CAL

    head = ad.model.head
    out: dict = {}

    def provenance(key, info_key, src_key, frozen_key, res_key, adapter_val, head_val):
        v = ck.get(key)
        info = ck.get(info_key) or {}
        res_info = (res or {}).get(res_key) or {}
        src = ck.get(src_key)
        logged = (
            v is not None
            and isinstance(src, str) and "training split" in src and "public OpenScene" in src
            and info.get(key) is not None and float(info[key]) == float(v)
            and info.get("set_from_mars_or_sim") is False
            and (res is None or (res_info.get(key) is not None and float(res_info[key]) == float(v)
                                 and res_info.get("source_split") == src))
        )
        frozen = (
            ck.get(frozen_key) is True and bool(head_val[1])
            and adapter_val is not None and float(adapter_val) == float(v)
            and head_val[0] is not None and float(head_val[0]) == float(v)
            and (res is None or res_info.get("frozen_before_training_loop") is True)
        )
        return {"value": v, "source": src, "info": info, "results": res_info,
                "logged_with_source": bool(logged), "frozen_before_epoch_1": bool(frozen)}

    out["curve_vx"] = provenance("curve_vx_constant", "curve_vx_info", "curve_vx_source", "curve_vx_frozen_before_epoch_1",
                                 "curve_vx", getattr(ad, "curve_vx_constant", None),
                                 (getattr(head, "curve_vx_constant", None), getattr(head, "curve_vx_frozen", False)))
    out["s2_prior"] = provenance("s2_prior", "s2_prior_info", "s2_prior_source", "s2_prior_frozen_before_epoch_1",
                                 "s2_prior", getattr(ad, "s2_prior", None),
                                 (getattr(head, "s2_prior", None), getattr(head, "s2_prior_frozen", False)))
    out["s2_prior"]["command_neutral"] = (ck.get("s2_prior_info") or {}).get("command_neutral") is True

    out["k_members"] = int(getattr(head, "k_members", 0))
    out["member_params"] = [int(sum(q.numel() for q in m.parameters())) for m in head.members]
    out["head_params"] = int(sum(q.numel() for q in head.parameters()))
    out["params_ok"] = (out["k_members"] == 4 and out["member_params"] == [1_007_661] * 4 and out["head_params"] == 4_030_644)

    g = torch.Generator().manual_seed(29)
    a = torch.randn(6, 324, 384, generator=g)
    b = torch.randn(6, 324, 384, generator=g)
    u = torch.zeros(6, 8)
    for i, c in enumerate([0, 1, 2, 0, 1, 2]):
        u[i, c] = 1.0
    u[:, 4] = torch.tensor([0.0, 2.0, 4.0, 6.0, 9.5, 12.0])
    u[:, 5] = torch.tensor([0.0, 0.1, -0.2, 0.3, 0.0, -0.1])
    head.eval()
    with torch.no_grad():
        ds1, kap1, r1, o1, ale1, epi1, w1 = head.parts_full(a, b, u)
        ds2, kap2, r2, o2, ale2, epi2, w2 = head.parts_full(b, a, MT.mirror_status(u))
        p1 = HET.plan(ds1, kap1, r1, o1)
        p2 = HET.plan(ds2, kap2, r2, o2)
        lv_all = torch.cat([o[5].flatten() for o in head.member_outputs(a, b, u)])
    mx = lambda t: float(t.abs().max())
    mirror = {
        "ds_even": mx(ds1 - ds2), "kap_odd": mx(kap1 + kap2), "ramp_odd": mx(r1 + r2), "off_odd": mx(o1 + o2),
        "s2_ale_even": mx(ale1 - ale2), "s2_epi_even": mx(epi1 - epi2), "w_even": mx(w1 - w2),
        "plan_x_even": mx(p1[..., 0] - p2[..., 0]), "plan_y_odd": mx(p1[..., 1] + p2[..., 1]),
        "plan_psi_odd": mx(p1[..., 2] + p2[..., 2]),
    }
    out["mirror"] = mirror
    out["mirror_error_zero"] = all(v == 0.0 for v in mirror.values())

    kaps, ws, dss = [], [], []
    with torch.no_grad():
        for v in (2.0, 4.0, 6.0):
            uv = u.clone()
            uv[:, :3] = 0.0
            uv[:, 1] = 1.0
            uv[:, 4] = v
            dsv, kv, _, _, _, _, wv = head.parts_full(a, b, uv)
            kaps.append(kv); ws.append(wv); dss.append(dsv)
    out["vx_invariance"] = {
        "kap_span": max(mx(k - kaps[0]) for k in kaps),
        "w_span": max(mx(w - ws[0]) for w in ws),
        "ds_changes_with_vx": not torch.equal(dss[0], dss[2]),
    }
    out["vx_invariance_zero"] = out["vx_invariance"]["kap_span"] == 0.0 and out["vx_invariance"]["w_span"] == 0.0
    out["log_var_within_clamp"] = bool((lv_all >= HET.LOG_VAR_MIN).all() and (lv_all <= HET.LOG_VAR_MAX).all())

    # NLL gradient: finite on every member's log_var_kap, and no gradient reaches lv through the deployed w.
    grads = []
    for m in head.members:
        m.zero_grad(set_to_none=True)
        ds, kap_raw, ramp, off, lv = m.raw_parts(a, b, u)
        loss = HET.shifted_gaussian_nll(kap_raw, lv, torch.full_like(kap_raw, 0.01), torch.ones(len(a), dtype=torch.bool))
        loss.backward()
        gb = m.log_var_kap.bias.grad
        gw = m.log_var_kap.weight.grad
        grads.append({"bias": None if gb is None else float(gb.abs().max()),
                      "weight_finite": gw is not None and bool(torch.isfinite(gw).all()),
                      "finite": gb is not None and bool(torch.isfinite(gb).all()) and gw is not None and bool(torch.isfinite(gw).all())})
    out["nll_grads"] = grads
    out["nll_grads_finite"] = all(x["finite"] for x in grads) and any((x["bias"] or 0.0) > 0.0 for x in grads)
    for m in head.members:
        m.zero_grad(set_to_none=True)
    _, kap_dep, _, _, _, _, w_dep = head.parts_full(a, b, u)
    kap_dep.sum().backward()
    out["no_grad_through_w_into_lv"] = all(
        m.log_var_kap.weight.grad is None or float(m.log_var_kap.weight.grad.abs().max()) == 0.0 for m in head.members)
    for m in head.members:
        m.zero_grad(set_to_none=True)

    train_txt = (HERE / "train_cncb63het_v1.py").read_text() if (HERE / "train_cncb63het_v1.py").is_file() else ""
    out["clean_only_nll_mask"] = (
        "clean_j = (cond[j.cpu()] == 0)" in train_txt
        and "l_nll = HET.shifted_gaussian_nll(kap_p, lv_p, kap_t[j], clean_j)" in train_txt
        and "l_ramp = clean_ramp_loss(ramp_p, ramp_t[j], clean_j)" in train_txt
    )

    # r30 Gate 0: tau_cal logged with its public held source split, frozen in [0.05, 5], never from Mars or sim.
    tau = ck.get("tau_cal")
    tinfo = ck.get("tau_cal_info") or {}
    res_tau = ((res or {}).get("tau_cal_by_epoch") or {})
    ep_sel = ck.get("selected_epoch") or ((ck.get("train") or {}).get("selected_epoch"))
    res_tau_sel = res_tau.get(f"ep{int(ep_sel):02d}") if ep_sel is not None else None
    out["tau_cal"] = {
        "value": tau,
        "source": ck.get("tau_cal_source"),
        "source_split": ck.get("tau_cal_source_split"),
        "set_from_mars_or_sim": ck.get("tau_cal_set_from_mars_or_sim"),
        "info": tinfo,
        "adapter_tau_cal": getattr(ad, "tau_cal", None),
        "head_tau_cal": getattr(head, "tau_cal", None),
        "results_tau_cal_selected_epoch": res_tau_sel,
        "n_rows": tinfo.get("n_rows"),
    }
    out["tau_cal_logged_with_source"] = (
        tau is not None
        and ck.get("tau_cal_source") == CAL.TAU_CAL_SOURCE_TAG
        and isinstance(ck.get("tau_cal_source_split"), str)
        and "public OpenScene" in ck.get("tau_cal_source_split") and "held" in ck.get("tau_cal_source_split")
        and tinfo.get("tau_cal") is not None and float(tinfo["tau_cal"]) == float(tau)
        and tinfo.get("source_split") == ck.get("tau_cal_source_split")
        and tinfo.get("set_from_mars_or_sim") is False
        and (res is None or (res_tau_sel is not None and float(res_tau_sel) == float(tau)
                             and res.get("tau_cal_set_from_mars_or_sim") is False))
    )
    out["tau_cal_frozen_in_checkpoint"] = (
        ck.get("tau_cal_frozen") is True and bool(getattr(head, "tau_cal_frozen", False))
        and tau is not None and CAL.TAU_MIN <= float(tau) <= CAL.TAU_MAX
        and getattr(head, "tau_cal", None) is not None and float(head.tau_cal) == float(tau)
        and getattr(ad, "tau_cal", None) is not None and float(ad.tau_cal) == float(tau)
    )
    out["tau_cal_set_from_mars_or_sim_false"] = (
        ck.get("tau_cal_set_from_mars_or_sim") is False
        and (res is None or res.get("tau_cal_set_from_mars_or_sim") is False)
        and (ck.get("curve_vx_info") or {}).get("set_from_mars_or_sim") is False
        and (ck.get("s2_prior_info") or {}).get("set_from_mars_or_sim") is False
    )

    saved = {}
    if epoch_dir is not None and Path(epoch_dir).is_dir():
        for ep in range(1, 9):
            ens = Path(epoch_dir) / f"head_CNCB63HETCALv1_ep{ep:02d}.pt"
            mem = [Path(epoch_dir) / f"head_CNCB63HETCALv1_ep{ep:02d}_m{k}.pt" for k in range(4)]
            ok = ens.is_file() and all(x.is_file() for x in mem)
            if ok:
                eck = torch.load(ens, map_location="cpu", weights_only=True)
                msd = eck.get("member_state_dicts") or []
                ok = len(msd) == 4 and eck.get("tau_cal_frozen") is True and eck.get("tau_cal") is not None \
                    and CAL.TAU_MIN <= float(eck["tau_cal"]) <= CAL.TAU_MAX
                for k in range(4 if ok else 0):
                    mk = torch.load(mem[k], map_location="cpu", weights_only=True)
                    ok = ok and sorted(mk["state_dict"]) == sorted(msd[k]) and all(
                        torch.equal(mk["state_dict"][n].float(), msd[k][n].float()) for n in msd[k])
            saved[f"ep{ep:02d}"] = bool(ok)
    out["epoch_member_files"] = saved
    out["every_epoch_saved_per_member"] = bool(saved) and all(saved.values())
    return out


def mars_shrinkage_w(ad, renders: Path) -> dict:
    """Diagnostic only (after selection): deployed shrinkage w on Mars audit renders, STRAIGHT v4 lat 0."""
    import mirror_tied_model as MT

    out = {}
    try:
        head = ad.model.head
        for s_ in STATIONS:
            z = np.load(Path(renders) / f"s{s_}_lat0.npz")
            fr = {k: z[k] for k in KEYS}
            stitch = np.concatenate([fr[k] for k in KEYS], axis=1)
            st = torch.from_numpy(np.ascontiguousarray(stitch)).permute(2, 0, 1).float().div_(255.0)[None]
            x = MT.stitch_to_trunk_input(st)
            u = torch.tensor([[0.0, 1.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0]])
            with torch.no_grad():
                ta = ad.model.tokens(x).float()
                tb = ad.model.tokens(torch.flip(x, dims=[-1])).float()
                _, _, _, _, ale, epi, w = head.parts_full(ta, tb, u)
            out[str(s_)] = {"w": float(w), "s2_ale": float(ale), "s2_epi": float(epi)}
        ws = [v["w"] for v in out.values()]
        return {"per_station": out, "median_w": float(statistics.median(ws)), "s2_prior": head.s2_prior,
                "note": "diagnostic only; never used for selection or launch"}
    except Exception as e:  # diagnostic must never break the precheck
        return {"error": repr(e), "note": "diagnostic only"}


def sd_diff(a: dict, b: dict) -> dict:
    assert set(a) == set(b), (len(a), len(b))
    changed = sorted(k for k in a if not torch.equal(a[k].cpu().float(), b[k].cpu().float()))
    mx = 0.0
    for k in a:
        x, y = a[k].cpu(), b[k].cpu()
        if x.is_floating_point():
            mx = max(mx, float((x.double() - y.double()).abs().max()) if x.numel() else 0.0)
        elif not torch.equal(x, y):
            mx = float("inf")
    return {"tensors": len(a), "changed": len(changed), "max_abs_diff": mx, "bit_identical": not changed and mx == 0.0}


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
    return {
        "median_abs_lookahead_k_over_road": float(np.median(list(ratios_la.values()))),
        "lookahead_ratio_per_station": {str(s): ratios_la[s] for s in STATIONS},
        "median_abs_kap2s_over_road": float(np.median(list(ratios_k2.values()))),
        "kap2s_ratio_per_station": {str(s): ratios_k2[s] for s in STATIONS},
        "lat_slope": float(np.mean(list(slope_per.values()))),
        "lat_slope_s350": float(slope_per[350]),
        "lat_slope_per_station": {str(s): slope_per[s] for s in STATIONS},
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
        if not zp.is_file():
            plus[str(s)] = None
            continue
        pp = plan(ad, {k: np.load(zp)[k] for k in KEYS}, 4.0)
        z0p = np.load(head_renders / f"s{s}_lat0_h0.npz")
        p0 = plan(ad, {k: z0p[k] for k in KEYS}, 4.0)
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
    ap.add_argument("--v63", default="/workspace/gpubot/b2-visual-v6-3/kout/head_B2v6_3.pt")
    ap.add_argument("--results", default=None)
    ap.add_argument("--renders", default="/workspace/idea_creator/research/range_iter/audit_v71/mars")
    ap.add_argument("--head-renders", default="/workspace/idea_creator/research/range_iter/audit_v66lap/renders")
    ap.add_argument("--out", default=None)
    ap.add_argument("--epoch-heads", default=None, help="Directory of head_CNCB63HETv1_epXX.pt files; diagnostic yaw report per epoch")
    a = ap.parse_args()

    head = Path(a.head)
    v63 = Path(a.v63)
    ck = torch.load(head, map_location="cpu", weights_only=True)
    ck63 = torch.load(v63, map_location="cpu", weights_only=True)
    res = json.loads(Path(a.results).read_text()) if a.results and Path(a.results).is_file() else None

    wrappers_set = {w: os.environ.get(w) for w in WRAPPERS if os.environ.get(w)}
    trunk_cmp = sd_diff(ck["trunk_state_dict"], ck63["trunk_state_dict"])
    epoch_yaw = None
    tmp = Path(tempfile.mkdtemp(prefix="cncb63het_v1_precheck_"))
    try:
        ad = open_adapter(head, tmp)
        odd = oddness_fp32(ad)
        mars = renders_eval(ad, Path(a.renders))
        yaw = yaw_restoration_guard(ad, Path(a.head_renders))
        if a.epoch_heads:
            epoch_yaw = {}
            for hp in sorted(Path(a.epoch_heads).glob("head_CNCB63HETCALv1_ep[0-9][0-9].pt")):
                sub = Path(tempfile.mkdtemp(prefix="cncb63_ep_", dir=tmp))
                ead = open_adapter(hp, sub)
                epoch_yaw[hp.name] = yaw_restoration_guard(ead, Path(a.head_renders))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    tr = ck.get("train") or {}
    held_sel = _selected_held_report(ck, res)
    kap4_gain = (held_sel.get("curvature_gain") or {}).get("median_abs_kap4_pred_over_gt")
    rec_1s = held_sel.get("held_recovery_heading_per_deg_1s")
    drop_info = (res or {}).get("pure_dlat_drop") or tr.get("pure_dlat_drop") or {}
    dlat_rem = drop_info.get("remaining_dlat_rows")

    # HARD checks only (r20 Gate 1): integrity + moving-held recovery 1 s >= 0.35 + Mars yaw sign 6/6
    het = het_checks(ad, ck, res, Path(a.epoch_heads) if a.epoch_heads else Path(a.head).resolve().parent)
    mars_w = mars_shrinkage_w(ad, Path(a.renders))

    checks = {
        "curve_vx_logged_with_source": het["curve_vx"]["logged_with_source"],
        "curve_vx_frozen_before_epoch_1": het["curve_vx"]["frozen_before_epoch_1"],
        "s2_prior_logged_with_source": het["s2_prior"]["logged_with_source"] and het["s2_prior"]["command_neutral"],
        "s2_prior_frozen_before_epoch_1": het["s2_prior"]["frozen_before_epoch_1"],
        "mirror_error_zero": het["mirror_error_zero"],
        "vx_invariance_zero": het["vx_invariance_zero"] and het["vx_invariance"]["ds_changes_with_vx"],
        "nll_grads_finite": het["nll_grads_finite"],
        "no_grad_through_w_into_lv": het["no_grad_through_w_into_lv"],
        "het_params_ok": het["params_ok"],
        "log_var_within_clamp": het["log_var_within_clamp"],
        "clean_only_nll_mask": het["clean_only_nll_mask"],
        "every_epoch_saved_per_member": het["every_epoch_saved_per_member"],
        "torch_version_stored": isinstance(ck.get("torch_version"), str) and len(ck.get("torch_version")) > 0,
        "v63_sha_ok": sha256_file(v63) == V63_SHA,
        "trunk_bit_identical_vs_v63": bool(trunk_cmp["bit_identical"]),
        "meta_format_arm_sym": (ck.get("format") == "visual_cncb63hetcal-v1" and ck.get("arm") == "CNCB63HETCALv1" and ck.get("symmetric") is True),
        "no_teacher_no_distill": (ck.get("teacher") is None and ck.get("distillation") is False),
        "train_zoom_1_00": abs(float(ck.get("train_zoom", -1)) - 1.00) < 1e-9,
        "input_zoom_1_00": abs(float(ck.get("input_zoom", -1)) - 1.00) < 1e-9 and abs(ad.input_zoom - 1.00) < 1e-9,
        "mask_accel_true": ck.get("mask_accel") is True,
        "oddness_fp32_zero": odd <= 1e-5,
        "wrappers_unset": not wrappers_set,
        "dlat_rows_zero": dlat_rem == 0,
        "epochs_8": int(ck.get("epochs", 0)) == 8,
        "results_complete": (res is None or res.get("status") == "complete"),
        "held_recovery_1s_ge_0_35": (rec_1s is not None and float(rec_1s) >= MIN_HELD_REC_1S),
        "mars_yaw_sign_6_of_6": bool(yaw["restoring_sign_6_of_6"]),
        # r30 Gate 0 additions
        "tau_cal_logged_with_source": bool(het["tau_cal_logged_with_source"]),
        "tau_cal_frozen_in_checkpoint": bool(het["tau_cal_frozen_in_checkpoint"]),
        "tau_cal_set_from_mars_or_sim_false": bool(het["tau_cal_set_from_mars_or_sim_false"]),
    }
    verdict = "PASS" if all(checks.values()) else "FAIL"
    report = {
        "verdict": verdict,
        "head": str(head),
        "head_sha256": sha256_file(head),
        "selected_epoch": ck.get("selected_epoch") or tr.get("selected_epoch"),
        "torch_version": str(torch.__version__),
        "checkpoint_torch_version": ck.get("torch_version"),
        "het": het,
        "mars_shrinkage_w_diagnostic": mars_w,
        "trunk_compare_v63": trunk_cmp,
        "oddness_fp32": odd,
        "wrappers_set": wrappers_set,
        "held_openscene_moving": {
            "b1_loss_final": held_sel.get("b1_loss_final"),
            "stages": held_sel.get("stages"),
            "kap4_gain_selected": kap4_gain,
            "held_recovery_1s_selected": rec_1s,
            "held_recovery_1s_threshold": MIN_HELD_REC_1S,
            "held_recovery_4s_selected": held_sel.get("held_recovery_heading_per_deg_4s"),
            "wrapped_jump_selected": held_sel.get("wrapped_jump"),
            "label_wrapped_jump": held_sel.get("label_wrapped_jump"),
            "swapped_cmd_y4_R_minus_S_median": held_sel.get("swapped_cmd_y4_R_minus_S_median"),
            "road_sign_LEFT": held_sel.get("road_sign_LEFT"),
            "road_sign_STRAIGHT": held_sel.get("road_sign_STRAIGHT"),
            "road_sign_RIGHT": held_sel.get("road_sign_RIGHT"),
            "kap4_gain_by_epoch": (res or {}).get("held_curvature_gain_by_epoch") or tr.get("held_curvature_gain_by_epoch"),
        },
        "diagnostics_only": {
            "kap4_gain": kap4_gain,
            "lookahead_ratio": mars["median_abs_lookahead_k_over_road"],
            "kap2s_over_road": mars["median_abs_kap2s_over_road"],
            "lat_slope": mars["lat_slope"],
            "lat_slope_s350": mars["lat_slope_s350"],
            "dy4_per_deg": yaw["median_dy4_per_deg"],
            "dh1_per_deg": yaw["median_dh1_per_deg"],
            "wrapped_jump": held_sel.get("wrapped_jump"),
            "label_wrapped_jump": held_sel.get("label_wrapped_jump"),
            "swapped_cmd_y4_R_minus_S_median": held_sel.get("swapped_cmd_y4_R_minus_S_median"),
            "clean_median_abs_off_deg": held_sel.get("clean_median_abs_off_deg"),
        },
        "mars_renders": mars,
        "mars_yaw_guard": yaw,
        "epoch_yaw_diagnostic": epoch_yaw,
        "precheck_device": "cpu",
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
