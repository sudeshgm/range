#!/usr/bin/env python3
"""ELR v1 Gate 1 CPU precheck (Idea Creator r23_ego_lifted_resnet_planner_v1_20261230.md).
No GPU. No B2 v6.3 head required (ELR v1 has its own end-to-end ResNet-34 encoder).
Mars renders are diagnostic only (except yaw restoring sign 6/6 when renders are provided).

Gate 1 HARD checks (ANY FAIL -> exit 2, STOP before Stage 2):
  1  Integrity: weights_only=True load; format visual_elr-v1 / arm ELRv1 / symmetric True;
     encoder_model resnet34.a1_in1k; teacher None / distillation False; train_zoom == input_zoom == 1.00;
     mask_accel True; param_count == 1,473,899; torch_version non-empty str; oddness_fp32 <= 1e-5;
     wrappers unset; dlat_rows == 0; epochs in (4, 6); results status complete.
  2  Moving-held OpenScene: held_recovery_1s >= 0.35.
  3  Mars audit_v66lap renders: yaw restoring sign == 6/6 (unless --skip-renders is explicitly passed).

Gate 1 DIAGNOSTIC ONLY (reported, never blocks Gate 1):
  kap4_gain, lookahead_ratio, kap2s_over_road, lat_slope, lat_slope_s350, dy4/deg, dh1/deg,
  wrapped_jump, swapped_cmd_y4_R_minus_S_median, cmd_bias_right,
  and bias-removed Mars render plans (STRAIGHT and RIGHT, to see whether any RIGHT curvature comes from the bias).

Usage:
  python3 gpu_jobs/mars-three/kaggle_b2_v6/kernel_elr_v1/cpu_precheck_elr_v1.py \
      --head /path/to/head_ELRv1.pt \
      --results /path/to/results.json \
      --renders /workspace/idea_creator/research/range_iter/audit_v71/mars \
      --head-renders /workspace/idea_creator/research/range_iter/audit_v66lap/renders \
      --out /path/to/precheck_elr_v1.json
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

STATIONS = [40, 100, 200, 350, 450, 540]
ROAD_KAPPA = {40: -0.6284, 100: -0.4414, 200: -0.1204, 350: -0.6684, 450: -0.3178, 540: -0.8033}
KEYS = ("cam_l0", "cam_f0", "cam_r0")
WRAPPERS = ("GOV", "MIRROR_AVG", "TOAD", "EGO_CF", "ORACLE_EDGES")
MIN_HELD_REC_1S = 0.35
EXPECTED_PARAMS = 1_473_899
ALLOWED_EPOCHS = (4, 6)


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def open_adapter(head: Path, root: Path):
    import registry
    from adapters.visual_elr import VisualElrAdapter

    d = root / "weights" / "visual_elr"
    d.mkdir(parents=True, exist_ok=True)
    dst = d / head.name
    if not dst.exists():
        dst.symlink_to(head.resolve())
    os.environ["VISUAL_ELR_HEAD"] = head.name
    ad = VisualElrAdapter(registry.get("visual_elr"), root)
    ad.open()
    return ad


def plan(ad, fr: dict, v: float, cmd: list[float] | None = None, use_bias: bool = True) -> np.ndarray:
    c = cmd if cmd is not None else [0.0, 1.0, 0.0, 0.0]
    ego = {"command": c, "velocity": [float(v), 0.0], "acceleration": [0.0, 0.0]}
    if use_bias:
        ad.reset()
        pl, _ex, _pr = ad.step([fr], ego)
        return np.asarray(pl.trajectory[0], dtype=np.float64)
    import visual_elr_model as ELR
    inp = ad.preprocess([fr], ego)
    st = inp["stitch"].to(ad.device)
    u = inp["status"].to(ad.device)
    x = ELR.stitch_to_elr_input(st)
    with torch.no_grad():
        pl = ad.model(x, u, use_bias=False).float().cpu().numpy()[0]
    return np.asarray(pl, dtype=np.float64)


def plan_metrics(p: np.ndarray) -> dict:
    pts = np.vstack([np.zeros((1, 2)), p[:, :2]])
    ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.cumsum(ds)
    la_i = int(np.argmin(np.abs(arc - 6.0)))
    x_la, y_la = float(p[la_i, 0]), float(p[la_i, 1])
    k_la = math.degrees(2.0 * y_la / max(x_la * x_la + y_la * y_la, 1e-6))
    k_2s = math.degrees(float(p[3, 2])) / max(float(arc[3]), 1e-6)
    return {"y4_m": float(p[7, 1]), "h1_deg": math.degrees(float(p[1, 2])), "lookahead_k_deg_m": k_la, "kap2s_deg_m": k_2s}


def load_frame(d: Path) -> dict[str, np.ndarray]:
    from PIL import Image
    return {k: np.asarray(Image.open(d / f"{k}.png").convert("RGB"), dtype=np.uint8) for k in KEYS}


def oddness_fp32(ad) -> float:
    import mirror_tied_model as MT
    import visual_elr_model as ELR

    rng = np.random.default_rng(0)
    x = ELR.stitch_to_elr_input(torch.from_numpy(rng.random((2, 3, 256, 1024), dtype=np.float32)))
    u = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0, 4.0, 0.3, 0.2, -0.1], [0.0, 1.0, 0.0, 0.0, 5.5, -0.2, 0.0, 0.4]],
        dtype=torch.float32,
    )
    m = ad.model.float().cpu().eval()
    with torch.no_grad():
        pa = m(x, u)
        pb = m(torch.flip(x, dims=[-1]), MT.mirror_status(u))
    return float((pb - MT.mirror_plan(pa)).abs().max())


def renders_eval(ad, renders: Path) -> dict:
    ratios_la, ratios_2s, slopes = [], [], []
    by_s = {}
    bias_removed = {}
    for s in STATIONS:
        fr0 = load_frame(renders / f"s{s}_lat+0.0")
        m0 = plan_metrics(plan(ad, fr0, 4.0))
        m_pos = plan_metrics(plan(ad, load_frame(renders / f"s{s}_lat+1.5"), 4.0))
        m_neg = plan_metrics(plan(ad, load_frame(renders / f"s{s}_lat-1.5"), 4.0))
        slope = (m_pos["y4_m"] - m_neg["y4_m"]) / 3.0
        rk = ROAD_KAPPA[s]
        r_la = abs(m0["lookahead_k_deg_m"] / rk)
        r_2s = abs(m0["kap2s_deg_m"] / rk)
        ratios_la.append(r_la)
        ratios_2s.append(r_2s)
        slopes.append(slope)
        by_s[f"s{s}"] = {**m0, "road_k": rk, "abs_lookahead_over_road": r_la, "abs_kap2s_over_road": r_2s, "lat_slope": slope}

        # Spec diagnostic: recompute RIGHT and STRAIGHT plans with command bias removed
        m_r_bias = plan_metrics(plan(ad, fr0, 4.0, cmd=[0.0, 0.0, 1.0, 0.0], use_bias=True))
        m_r_nobias = plan_metrics(plan(ad, fr0, 4.0, cmd=[0.0, 0.0, 1.0, 0.0], use_bias=False))
        m_s_nobias = plan_metrics(plan(ad, fr0, 4.0, cmd=[0.0, 1.0, 0.0, 0.0], use_bias=False))
        bias_removed[f"s{s}"] = {
            "right_with_bias_kap2s": m_r_bias["kap2s_deg_m"],
            "right_no_bias_kap2s": m_r_nobias["kap2s_deg_m"],
            "straight_no_bias_kap2s": m_s_nobias["kap2s_deg_m"],
            "right_with_bias_y4": m_r_bias["y4_m"],
            "right_no_bias_y4": m_r_nobias["y4_m"],
        }

    return {
        "median_abs_lookahead_k_over_road": float(statistics.median(ratios_la)),
        "median_abs_kap2s_over_road": float(statistics.median(ratios_2s)),
        "lat_slope": float(statistics.mean(slopes)),
        "lat_slope_s350": float(by_s["s350"]["lat_slope"]),
        "by_station": by_s,
        "bias_removed_diagnostic": bias_removed,
    }


def yaw_restoration_guard(ad, head_renders: Path) -> dict:
    dy4s, dh1s = [], []
    by_s = {}
    for s in STATIONS:
        mp = plan_metrics(plan(ad, load_frame(head_renders / f"s{s}_yaw+10"), 4.0))
        mn = plan_metrics(plan(ad, load_frame(head_renders / f"s{s}_yaw-10"), 4.0))
        dy4 = (mp["y4_m"] - mn["y4_m"]) / 20.0
        dh1 = (mp["h1_deg"] - mn["h1_deg"]) / 20.0
        dy4s.append(dy4)
        dh1s.append(dh1)
        by_s[f"s{s}"] = {"dy4_per_deg": dy4, "dh1_per_deg": dh1, "restoring_sign": (dy4 < 0.0 and dh1 < 0.0)}
    n_sign = sum(1 for v in by_s.values() if v["restoring_sign"])
    return {
        "by_station": by_s,
        "restoring_sign_count": n_sign,
        "median_dy4_per_deg": float(statistics.median(dy4s)),
        "median_dh1_per_deg": float(statistics.median(dh1s)),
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
    ap.add_argument("--results", default=None)
    ap.add_argument("--renders", default="/workspace/idea_creator/research/range_iter/audit_v71/mars")
    ap.add_argument("--head-renders", default="/workspace/idea_creator/research/range_iter/audit_v66lap/renders")
    ap.add_argument("--skip-renders", action="store_true", help="Skip Mars render checks (for VMs without render dirs)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    head = Path(a.head)
    ck = torch.load(head, map_location="cpu", weights_only=True)
    res = json.loads(Path(a.results).read_text()) if a.results and Path(a.results).is_file() else None

    wrappers_set = {w: os.environ.get(w) for w in WRAPPERS if os.environ.get(w)}
    renders_dir = Path(a.renders) if a.renders else None
    head_renders_dir = Path(a.head_renders) if a.head_renders else None
    run_renders = (not a.skip_renders) and renders_dir is not None and renders_dir.is_dir() and head_renders_dir is not None and head_renders_dir.is_dir()
    if (not a.skip_renders) and not run_renders:
        raise SystemExit(
            f"Mars render directories not found (--renders {a.renders!r}, --head-renders {a.head_renders!r}). "
            "Run on the box CPU with the render dirs, or pass --skip-renders for integrity-only check."
        )

    tmp = Path(tempfile.mkdtemp(prefix="elr_v1_precheck_"))
    try:
        ad = open_adapter(head, tmp)
        param_count = sum(p.numel() for p in ad.model.parameters())
        odd = oddness_fp32(ad)
        mars = renders_eval(ad, renders_dir) if run_renders else None
        yaw = yaw_restoration_guard(ad, head_renders_dir) if run_renders else None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    tr = ck.get("train") or {}
    held_sel = _selected_held_report(ck, res)
    kap4_gain = (held_sel.get("curvature_gain") or {}).get("median_abs_kap4_pred_over_gt")
    rec_1s = held_sel.get("held_recovery_heading_per_deg_1s")
    drop_info = (res or {}).get("pure_dlat_drop") or tr.get("pure_dlat_drop") or {}
    dlat_rem = drop_info.get("remaining_dlat_rows")
    ep_count = int(ck.get("epochs", 0))

    checks = {
        "meta_format_arm_sym": (ck.get("format") == "visual_elr-v1" and ck.get("arm") == "ELRv1" and ck.get("symmetric") is True),
        "encoder_resnet34_a1_in1k": ck.get("encoder_model") == "resnet34.a1_in1k",
        "no_teacher_no_distill": (ck.get("teacher") is None and ck.get("distillation") is False),
        "train_zoom_1_00": abs(float(ck.get("train_zoom", -1)) - 1.00) < 1e-9,
        "input_zoom_1_00": abs(float(ck.get("input_zoom", -1)) - 1.00) < 1e-9 and abs(ad.input_zoom - 1.00) < 1e-9,
        "mask_accel_true": ck.get("mask_accel") is True,
        "torch_version_recorded": isinstance(ck.get("torch_version"), str) and len(ck.get("torch_version", "")) > 0,
        "param_count_1473899": param_count == EXPECTED_PARAMS,
        "oddness_fp32_zero": odd <= 1e-5,
        "wrappers_unset": not wrappers_set,
        "dlat_rows_zero": dlat_rem == 0,
        "epochs_4_or_6": ep_count in ALLOWED_EPOCHS,
        "results_complete": (res is None or res.get("status") == "complete"),
        "held_recovery_1s_ge_0_35": (rec_1s is not None and float(rec_1s) >= MIN_HELD_REC_1S),
    }
    if run_renders:
        checks["mars_yaw_sign_6_of_6"] = bool(yaw["restoring_sign_6_of_6"])

    verdict = "PASS" if all(checks.values()) else "FAIL"
    report = {
        "verdict": verdict,
        "head": str(head),
        "head_sha256": sha256_file(head),
        "selected_epoch": ck.get("selected_epoch") or tr.get("selected_epoch"),
        "epochs": ep_count,
        "param_count": param_count,
        "torch_version_ckpt": ck.get("torch_version"),
        "torch_version_precheck": str(torch.__version__),
        "oddness_fp32": odd,
        "wrappers_set": wrappers_set,
        "renders_checked": run_renders,
        "held_openscene_moving": {
            "b1_loss_final": held_sel.get("b1_loss_final"),
            "kap4_gain_selected": kap4_gain,
            "held_recovery_1s_selected": rec_1s,
            "held_recovery_1s_threshold": MIN_HELD_REC_1S,
            "held_recovery_4s_selected": held_sel.get("held_recovery_heading_per_deg_4s"),
            "wrapped_jump_selected": held_sel.get("wrapped_jump"),
            "label_wrapped_jump": held_sel.get("label_wrapped_jump"),
            "swapped_cmd_y4_R_minus_S_median": held_sel.get("swapped_cmd_y4_R_minus_S_median"),
            "cmd_bias_right": held_sel.get("cmd_bias_right"),
            "road_sign_LEFT": held_sel.get("road_sign_LEFT"),
            "road_sign_STRAIGHT": held_sel.get("road_sign_STRAIGHT"),
            "road_sign_RIGHT": held_sel.get("road_sign_RIGHT"),
            "kap4_gain_by_epoch": (res or {}).get("held_curvature_gain_by_epoch") or tr.get("held_curvature_gain_by_epoch"),
            "held_recovery_by_epoch": (res or {}).get("held_recovery_by_epoch") or tr.get("held_recovery_by_epoch"),
        },
        "diagnostics_only": {
            "kap4_gain": kap4_gain,
            "lookahead_ratio": mars["median_abs_lookahead_k_over_road"] if mars else None,
            "kap2s_over_road": mars["median_abs_kap2s_over_road"] if mars else None,
            "lat_slope": mars["lat_slope"] if mars else None,
            "lat_slope_s350": mars["lat_slope_s350"] if mars else None,
            "dy4_per_deg": yaw["median_dy4_per_deg"] if yaw else None,
            "dh1_per_deg": yaw["median_dh1_per_deg"] if yaw else None,
            "wrapped_jump": held_sel.get("wrapped_jump"),
            "label_wrapped_jump": held_sel.get("label_wrapped_jump"),
            "swapped_cmd_y4_R_minus_S_median": held_sel.get("swapped_cmd_y4_R_minus_S_median"),
            "cmd_bias_right": held_sel.get("cmd_bias_right"),
        },
        "mars_renders": mars,
        "mars_yaw_guard": yaw,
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
