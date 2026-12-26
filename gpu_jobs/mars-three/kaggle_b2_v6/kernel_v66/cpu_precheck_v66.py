#!/usr/bin/env python3
"""Visual-Only B2 v6.6 CPU pre-checks before Stage 2 (Idea Creator r12_visual_b2_v6_6_20261226.md, "CPU checks before Stage 2").
No GPU needed. Checks, on the trained head_B2v6_6.pt:
  1  trunk tensors identical to head_B2v6_3.pt (sha256 f7810fa2...): 0 changed, max abs diff exactly 0.0
  2  oddness residual 0.000 fp32 (mirror-tied plan: predict(flip) == mirror_plan(predict)), through adapters/visual_b2.py
  3  saved Mars probe renders, physical lat +-4 m slope (STRAIGHT, head 0, v4): mean over stations s40/100/200/350/450/540 of
     (y4(+4) - y4(-4)) / 8, y4 = plan pose index 7 lateral. Same logic as Idea Creator audit_v65/forensic.py.
     Spec: must not be worse than v6.3 (-0.012); if positive, stop.
     v6.3 on these renders is -0.011806895025074482 (prints as -0.0118, "-0.012" in the spec). The literal test
     slope <= -0.012 would reject v6.3 itself, so "not worse than v6.3" is evaluated as slope <= v6.3 slope + 1e-6, with the
     v6.3 slope recomputed on the same renders by the same code (and checked against -0.011806895025074482).
Usage:
  python kaggle_b2_v6/kernel_v66/cpu_precheck_v66.py --head head_B2v6_6.pt --v63 head_B2v6_3.pt \
      --renders /workspace/idea_creator/research/range_iter/audit_v71/mars --out precheck_v66.json
Exit code 0 = PASS (go to Stage 2), 2 = STOP.
"""
from __future__ import annotations

import argparse
import hashlib
import json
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

V63_SHA = "f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b"
V63_SLOPE_REF = -0.011806895025074482
STATIONS = [40, 100, 200, 350, 450, 540]
KEYS = ("cam_l0", "cam_f0", "cam_r0")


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
    import os
    os.environ["VISUAL_B2_HEAD"] = head.name
    ad = VB.VisualB2Adapter(registry.get("visual_b2"), cache.resolve())
    ad.open()
    ad.model.cpu().float().eval()
    return ad


def plan(ad, fr) -> np.ndarray:
    inp = ad.preprocess([{k: fr[k] for k in KEYS}], {"command": [0, 1, 0, 0], "velocity": [4.0, 0.0],
                                                     "acceleration": [0.0, 0.0]})
    p, _ = ad.forward(inp)
    return p[0].detach().cpu().float().numpy()


def phys_slope(ad, renders: Path) -> dict:
    per = []
    for s in STATIONS:
        ys = {}
        for lat in (-4, 4):
            z = np.load(renders / f"s{s}_lat{lat}.npz")
            ys[lat] = float(plan(ad, {k: z[k] for k in KEYS})[7, 1])
        per.append((ys[4] - ys[-4]) / 8.0)
    return {"slope": float(np.mean(per)), "per_station": dict(zip(map(str, STATIONS), per))}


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
        # mirrored input: swap the two mirror branches (b, a) and mirror the status (command L<->R, negate lateral terms)
        um = MT.mirror_status(u) if hasattr(MT, "mirror_status") else None
        if um is None:
            raise RuntimeError("mirror_tied_model.mirror_status missing")
        pm = m.combine(b, a, um).float()
    return float((pm - MT.mirror_plan(p)).abs().max())


def trunk_compare(head: Path, v63: Path) -> dict:
    a = torch.load(head, map_location="cpu", weights_only=True)
    b = torch.load(v63, map_location="cpu", weights_only=True)
    ta, tb = a["trunk_state_dict"], b["trunk_state_dict"]
    same_keys = set(ta) == set(tb)
    changed, mx = [], 0.0
    if same_keys:
        for k in tb:
            x, y = ta[k].cpu(), tb[k].cpu()
            if not torch.equal(x, y):
                changed.append(k)
            if x.is_floating_point() and x.numel():
                mx = max(mx, float((x.double() - y.double()).abs().max()))
    meta = {k: a.get(k) for k in ("format", "arm", "ablation", "variant", "input_zoom", "mask_accel", "symmetric")}
    return {"same_keys": same_keys, "trunk_tensors": len(tb), "changed_tensors": len(changed), "changed": changed[:20],
            "max_abs_diff": mx, "meta": meta,
            "meta_ok": meta["format"] == "visual_b2-v6" and meta["arm"] == "B2v6" and meta["symmetric"] is True
            and abs(float(meta["input_zoom"]) - 1.30) < 1e-9 and meta["mask_accel"] is True}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True)
    ap.add_argument("--v63", required=True)
    ap.add_argument("--renders", default="/workspace/idea_creator/research/range_iter/audit_v71/mars")
    ap.add_argument("--out", default="precheck_v66.json")
    a = ap.parse_args()
    torch.set_num_threads(8)
    head, v63, renders = Path(a.head), Path(a.v63), Path(a.renders)
    res: dict = {"head": str(head), "head_sha256": sha256_file(head), "v63": str(v63), "v63_sha256": sha256_file(v63)}
    res["v63_sha_ok"] = res["v63_sha256"] == V63_SHA
    res["trunk"] = trunk_compare(head, v63)
    tmp = Path(tempfile.mkdtemp(prefix="v66_pre_"))
    ad = open_adapter(head, tmp)
    res["adapter"] = {"format": ad.info.get("format"), "arm": ad.info.get("arm"), "input_zoom": ad.input_zoom}
    res["oddness_fp32"] = oddness_fp32(ad)
    res["phys_lat4"] = phys_slope(ad, renders)
    ad63 = open_adapter(v63, tmp)
    res["phys_lat4_v63"] = phys_slope(ad63, renders)
    slope = res["phys_lat4"]["slope"]
    s63 = res["phys_lat4_v63"]["slope"]
    res["slope_rule"] = {"literal_le_minus_0_012": slope <= -0.012, "not_worse_than_v63": slope <= s63 + 1e-6,
                         "positive_stop": slope > 0, "v63_reference": V63_SLOPE_REF,
                         "v63_recomputed_matches_reference": abs(s63 - V63_SLOPE_REF) < 1e-6}
    checks = {
        "v63_sha_ok": res["v63_sha_ok"],
        "trunk_identical_to_v63": res["trunk"]["same_keys"] and res["trunk"]["changed_tensors"] == 0
        and res["trunk"]["max_abs_diff"] == 0.0,
        "checkpoint_meta_ok": res["trunk"]["meta_ok"],
        "oddness_fp32_eq_0": res["oddness_fp32"] == 0.0,
        "slope_not_positive": not (slope > 0),
        "slope_not_worse_than_v63": slope <= s63 + 1e-6,
    }
    res["checks"] = checks
    res["verdict"] = "PASS" if all(checks.values()) else "STOP"
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({"verdict": res["verdict"], "checks": checks, "slope": slope, "slope_v63": s63,
                      "oddness_fp32": res["oddness_fp32"], "trunk_changed": res["trunk"]["changed_tensors"],
                      "trunk_max_abs_diff": res["trunk"]["max_abs_diff"]}, indent=1))
    shutil.rmtree(tmp, ignore_errors=True)
    return 0 if res["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
