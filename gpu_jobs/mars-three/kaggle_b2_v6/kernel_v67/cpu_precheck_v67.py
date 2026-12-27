#!/usr/bin/env python3
"""Visual-Only B2 v6.7 CPU pre-checks before Stage 2 (Idea Creator r13_visual_b2_v6_7_20261227.md, "CPU pre-checks").
No GPU. head_B2v6_7.pt = head_B2v6_6.pt weights with only checkpoint metadata input_zoom 1.30 -> 1.00. Checks:
  1  head and trunk tensors identical to head_B2v6_6.pt (sha256 8ae0c9c4...): 0 changed, max abs diff exactly 0.0;
     only metadata input_zoom differs
  2  loaded input_zoom is 1.00 (format visual_b2-v6, arm B2v6, mask_accel True), through adapters/visual_b2.py;
     fp32 oddness residual 0.000
  3  saved Mars probe renders, STRAIGHT, head 0, v 4, lat 0: median |kap/road| <= 1.45 (expected about 1.326).
     Kappa = 2 s heading / arc, as in Idea Creator audit_v66lap/zoom.py; road kappa from the v6.6 Stage 2 probe.
  4  same renders, lateral slope (mean over s40/100/200/350/450/540 of (y4(+4) - y4(-4)) / 8) <= -0.0345
     (v6.6 at Z 1.30; expected about -0.0805). If positive, stop.
  5  median plan_x4 at v 4 <= 23.0 m (expected about 21.87 m); if above 23 m, stop. Median plan_x4 at v 6 reported.
  6  wrappers unset (GOV, MIRROR_AVG, TOAD, EGO_CF, ORACLE_EDGES).
If check 3 or 4 fails, do not run Stage 2. Z=1.15 is never substituted; the numbers are reported as measured.
Usage:
  python kaggle_b2_v6/kernel_v67/cpu_precheck_v67.py --head /workspace/gpubot/b2-v6-7/head_B2v6_7.pt \
      --v66 /workspace/gpubot/b2-v6-6/train/kout/head_B2v6_6.pt \
      --renders /workspace/idea_creator/research/range_iter/audit_v71/mars --out /workspace/gpubot/b2-v6-7/precheck_v67.json
Exit code 0 = PASS (go to Stage 2), 2 = FAIL / STOP.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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
STATIONS = [40, 100, 200, 350, 450, 540]
# road_kappa_deg_per_m, STRAIGHT, head 0, v 4, lat 0, from the v6.6 Stage 2 probe (full_memzero.csv)
ROAD_KAPPA = {40: -0.6284, 100: -0.4414, 200: -0.1204, 350: -0.6684, 450: -0.3178, 540: -0.8033}
KEYS = ("cam_l0", "cam_f0", "cam_r0")
WRAPPERS = ("GOV", "MIRROR_AVG", "TOAD", "EGO_CF", "ORACLE_EDGES")
KAP_LIMIT = 1.45
SLOPE_LIMIT = -0.0345
X4_V4_LIMIT = 23.0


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


def tensor_compare(head: Path, v66: Path) -> dict:
    sys.path.insert(0, str(HERE))
    import make_head_v67 as MH  # noqa: E402
    a = torch.load(head, map_location="cpu", weights_only=True)
    b = torch.load(v66, map_location="cpu", weights_only=True)
    c = MH.compare(b, a)  # compare(src=v66, dst=head): metadata "v66" / "v67"
    c["meta"] = {k: a.get(k) for k in ("format", "arm", "ablation", "variant", "input_zoom", "mask_accel", "symmetric")}
    c["v66_meta"] = {k: b.get(k) for k in ("format", "arm", "ablation", "variant", "input_zoom", "mask_accel", "symmetric")}
    return c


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True)
    ap.add_argument("--v66", required=True)
    ap.add_argument("--renders", default="/workspace/idea_creator/research/range_iter/audit_v71/mars")
    ap.add_argument("--out", default="precheck_v67.json")
    a = ap.parse_args()
    torch.set_num_threads(8)
    head, v66, renders = Path(a.head), Path(a.v66), Path(a.renders)
    res: dict = {"spec": "r13_visual_b2_v6_7_20261227.md", "head": str(head), "head_sha256": sha256_file(head),
                 "head_bytes": head.stat().st_size, "v66": str(v66), "v66_sha256": sha256_file(v66), "renders": str(renders)}
    res["v66_sha_ok"] = res["v66_sha256"] == V66_SHA
    res["tensors"] = tensor_compare(head, v66)
    tmp = Path(tempfile.mkdtemp(prefix="v67_pre_"))
    try:
        ad = open_adapter(head, tmp)
        res["adapter"] = {"format": ad.info.get("format"), "arm": ad.info.get("arm"), "input_zoom": ad.input_zoom,
                          "mask_accel": ad.info.get("mask_accel"), "head_sha256": ad.info.get("head_sha256")}
        res["oddness_fp32"] = oddness_fp32(ad)
        res["renders_eval"] = renders_eval(ad, renders)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    res["wrappers"] = {w: os.environ.get(w) for w in WRAPPERS}
    t = res["tensors"]
    ev = res["renders_eval"]
    meta = t["meta"]
    checks = {
        "v66_sha_ok": res["v66_sha_ok"],
        "head_tensors_identical_to_v66": t["state_dict"]["same_keys"] and t["state_dict"]["changed_tensors"] == 0
        and t["state_dict"]["max_abs_diff"] == 0.0,
        "trunk_tensors_identical_to_v66": t["trunk_state_dict"]["same_keys"] and t["trunk_state_dict"]["changed_tensors"] == 0
        and t["trunk_state_dict"]["max_abs_diff"] == 0.0,
        "only_input_zoom_metadata_changed": set(t["metadata_changed"]) == {"input_zoom"},
        "checkpoint_meta_ok": meta["format"] == "visual_b2-v6" and meta["arm"] == "B2v6" and meta["symmetric"] is True
        and meta["mask_accel"] is True and abs(float(meta["input_zoom"]) - 1.00) < 1e-9,
        "loaded_input_zoom_1_00": res["adapter"]["format"] == "visual_b2-v6" and res["adapter"]["arm"] == "B2v6"
        and abs(float(res["adapter"]["input_zoom"]) - 1.00) < 1e-9 and res["adapter"]["mask_accel"] is True,
        "oddness_fp32_eq_0": res["oddness_fp32"] == 0.0,
        "median_abs_kap_over_road_le_1_45": ev["median_abs_kap_over_road"] <= KAP_LIMIT,
        "lat_slope_not_positive": not (ev["lat_slope"] > 0),
        "lat_slope_le_minus_0_0345": ev["lat_slope"] <= SLOPE_LIMIT,
        "median_plan_x4_v4_le_23": ev["median_plan_x4_v4"] <= X4_V4_LIMIT,
        "wrappers_unset": all(v is None for v in res["wrappers"].values()),
    }
    res["thresholds"] = {"median_abs_kap_over_road_max": KAP_LIMIT, "lat_slope_max": SLOPE_LIMIT,
                         "median_plan_x4_v4_max_m": X4_V4_LIMIT,
                         "expected": {"median_abs_kap_over_road": 1.326, "lat_slope": -0.0805, "median_plan_x4_v4": 21.87}}
    res["checks"] = checks
    res["verdict"] = "PASS" if all(checks.values()) else "FAIL"
    res["stage2_allowed"] = res["verdict"] == "PASS"
    res["note"] = "Z=1.15 is never substituted on failure; numbers are as measured at the loaded input_zoom."
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"verdict": res["verdict"], "checks": checks,
                      "median_abs_kap_over_road": ev["median_abs_kap_over_road"], "lat_slope": ev["lat_slope"],
                      "median_plan_x4_v4": ev["median_plan_x4_v4"], "median_plan_x4_v6": ev["median_plan_x4_v6"],
                      "oddness_fp32": res["oddness_fp32"], "input_zoom": res["adapter"]["input_zoom"],
                      "head_changed": t["state_dict"]["changed_tensors"], "trunk_changed": t["trunk_state_dict"]["changed_tensors"],
                      "head_sha256": res["head_sha256"]}, indent=1))
    return 0 if res["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
