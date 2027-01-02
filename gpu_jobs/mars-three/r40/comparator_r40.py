"""Load the preregistered r39b Gate 1 comparator from hash-pinned saved results."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREREG = HERE / "PREREG_r40.md"
OFFSET_SUMMARY = HERE / "comparator" / "offset_check_summary.json"
R39B_VERDICT = HERE / "comparator" / "verdict_V63BEVKINLATv1.json"

PREREG_SHA256 = "a0d64b4debaccd534e55053f1f169f17728ca0284b214a83aeee2a7c91924405"
OFFSET_SUMMARY_SHA256 = "1fe30111a71a9d2a8b3d37504838e52ace0d5fb1a057940cdf1747874e236186"
R39B_VERDICT_SHA256 = "3e4f8164e734bfe8ce24399e4641055334cef9bea5b4ea3a3c3f814679f4c9fd"
R39B_HEAD_SHA256 = "521a8e26b73d8a9a0fd60501477322ee05063934a5eabc0abb04e8afc8c52536"
PLANS_SHA256 = "e12816a0fb16c120531d9e5b1ad5fe978139f52b6dfd916209ff3067f4d9e953"
HELD_PREDS_SHA256 = "0c01b4f2cbf9f2b39af4480919955258242135927198a0b1b773b85bea61e55f"


def _verified(path: Path, expected: str) -> bytes:
    data = Path(path).read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got != expected:
        raise RuntimeError(f"Comparator SHA256 mismatch for {path}: got {got}, expected {expected}")
    return data


def load_r39b_comparator(
    prereg: Path = PREREG,
    offset_summary: Path = OFFSET_SUMMARY,
    r39b_verdict: Path = R39B_VERDICT,
) -> dict[str, float]:
    """Return full-precision values, cross-checked against the rounded values in PREREG_r40.md.
    The offset check does not record kap4_gain, which comes from the saved r39b verdict."""
    pre = _verified(prereg, PREREG_SHA256).decode("utf-8")
    off = json.loads(_verified(offset_summary, OFFSET_SUMMARY_SHA256))
    ver = json.loads(_verified(r39b_verdict, R39B_VERDICT_SHA256))
    for h in (R39B_HEAD_SHA256, PLANS_SHA256):
        if h not in pre:
            raise RuntimeError(f"Preregistration does not pin comparator artifact {h}")
    if ver.get("head_sha256") != R39B_HEAD_SHA256 or ver.get("held_preds_sha256") != HELD_PREDS_SHA256:
        raise RuntimeError("r39b verdict refers to a different comparator head or held predictions")
    h = off["heads"]["r39b"]
    s3 = h["suite3"]["logged"]
    if (h["suite1"]["all"]["n"], s3["outside_severe_n"]) != (119, 88):
        raise RuntimeError("r39b comparator sample sizes do not match Gate 1")
    ref = {
        "kap4_gain": float(ver["held_kap4_gain_selected"]),
        "suite1_median_R_real": float(h["suite1"]["all"]["median"]),
        "suite2B_median_R_lat": float(h["suite2"]["median_R_lat_2B_abs2"]),
        "suite2B_delta_R_mask": float(h["suite2"]["delta_R_mask_abs2"]),
        "suite3_outside_median_R_comb": float(s3["outside_severe_median_R_comb"]),
        "suite3_outside_divergence": float(s3["outside_severe_divergence"]),
    }
    gate = pre.split("### Gate 1", 1)[1].split("### Gate 2", 1)[0]
    recorded = re.findall(r"r39b point value \(([0-9.]+)\)", gate)
    order = [
        "suite1_median_R_real", "suite2B_median_R_lat", "suite2B_delta_R_mask",
        "suite3_outside_median_R_comb", "suite3_outside_divergence", "kap4_gain",
    ]
    if len(recorded) != len(order):
        raise RuntimeError(f"Expected {len(order)} preregistered comparator values, found {len(recorded)}")
    for key, want in zip(order, recorded):
        got = ref[key]
        if not math.isfinite(got) or f"{got:.4f}" != want:
            raise RuntimeError(f"Comparator {key}={got} does not match preregistered {want}")
    return ref


def validate_r39b_comparator(ref: dict[str, float]) -> None:
    if ref != load_r39b_comparator():
        raise RuntimeError("Gate 1 comparator differs from the preregistered r39b comparator")


def gate1_checks(g: dict, ref: dict[str, float]) -> dict[str, bool]:
    s1 = g["suite1"]
    s2 = g["suite2B"]
    s3 = g["suite3_outside"]
    r2 = s2["median_R_lat_2B"]
    dm = s2["delta_R_mask"]
    r3 = s3["median_R_comb"]
    d3 = s3["divergence"]
    return {
        "suite1_line": bool(s1["all"]["pt"] >= 0.45 and s1["left_start"]["sign_acc"] >= 0.80 and s1["right_start"]["sign_acc"] >= 0.80),
        "suite1_beats_r39b": bool(s1["all"]["ci95"][0] > ref["suite1_median_R_real"]),
        "suite1_side_symmetry": bool(s1["side_ci_overlap"]),
        "suite2B_line": bool(r2["pt"] >= 0.50 and dm["pt"] <= 0.25),
        "suite2B_beats_r39b": bool(r2["ci95"][0] > ref["suite2B_median_R_lat"] and dm["ci95"][1] < ref["suite2B_delta_R_mask"]),
        "suite3_line": bool(r3["pt"] >= 0.40 and d3["pt"] <= 0.15),
        "suite3_beats_r39b": bool(r3["ci95"][0] > ref["suite3_outside_median_R_comb"] and d3["ci95"][1] < ref["suite3_outside_divergence"]),
        "kap4_gain_beats_r39b": bool(g["kap4_gain"]["ci95"][0] > ref["kap4_gain"]),
    }


def rescore_summary(summary: dict) -> dict:
    ref = load_r39b_comparator()
    epochs = []
    for e in summary["epochs"]:
        g = e["gate1"]
        checks = gate1_checks(g, ref)
        epochs.append({
            "epoch": e["epoch"],
            "original_r39b_ref": g.get("r39b_ref"),
            "original_gate1_pass": g["gate1_pass"],
            "checks": checks,
            "gate1_pass": bool(all(checks.values())),
        })
    return {
        "prereg_sha256": PREREG_SHA256,
        "offset_summary_sha256": OFFSET_SUMMARY_SHA256,
        "r39b_verdict_sha256": R39B_VERDICT_SHA256,
        "r39b_ref": ref,
        "epochs": epochs,
        "any_gate1_pass": any(e["gate1_pass"] for e in epochs),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Rescore saved Gate 1 results without retraining.")
    ap.add_argument("summary", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.out and a.out.resolve() == a.summary.resolve():
        ap.error("--out must differ from the saved input summary")
    result = rescore_summary(json.loads(a.summary.read_text()))
    text = json.dumps(result, indent=2) + "\n"
    if a.out:
        a.out.write_text(text)
    else:
        print(text, end="")
