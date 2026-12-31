#!/usr/bin/env python3
"""r30 CNCB63-HET-CAL v1 step 2: rerun the r29b held-only selection on the calibrated plans (no retraining).

For each calibrated epoch copy, the r29b held_epoch_report (moving-held B1.loss_fn on the final plan, kap4 gain,
held recovery 1 s, ...) is recomputed with that epoch's frozen tau_cal, using the r29b functions unchanged, on the
same public held split and the FP32 token cache written by the calibration step. Then the unchanged r29b
select_epoch rule: eligible if held kap4 gain >= 0.30 and rec1s >= 0.35; lowest moving-held B1; fallback lowest B1.
Writes head_CNCB63HETCALv1.pt (selected epoch) and results.json (r30) for the precheck. Public held data only.

Usage:
  python3 select_cncb63hetcal_v1.py --cal-dir <out dir of calibration> --prep <prep dir or .tar> [--device cpu|cuda]
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import held_public_cncb63hetcal_v1 as HP  # noqa: E402

TR = HP.TR
import visual_cncb63hetcal_model as CAL  # noqa: E402

EPOCHS = 8


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal-dir", required=True)
    ap.add_argument("--prep", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--token-cache", default=None)
    ap.add_argument("--work", default="/var/tmp/cncb63hetcal/work")
    a = ap.parse_args()
    dev = a.device
    cal = Path(a.cal_dir)
    tok_cache = Path(a.token_cache) if a.token_cache else cal / "held_tokens_fp32.pt"

    eps = []
    for e in range(1, EPOCHS + 1):
        p = cal / f"head_CNCB63HETCALv1_ep{e:02d}.pt"
        ck = torch.load(p, map_location="cpu", weights_only=True)
        if ck.get("format") != CAL.HEAD_FORMAT or ck.get("tau_cal_frozen") is not True:
            raise RuntimeError(f"{p}: not a calibrated r30 epoch head")
        if ck.get("tau_cal_set_from_mars_or_sim") is not False:
            raise RuntimeError(f"{p}: tau_cal provenance missing")
        eps.append((e, p, ck))

    trunk_model = HP.load_trunk_model(eps[0][2], dev)
    d, split_info = HP.build_held_split(Path(a.prep), Path(a.work))
    cache, tok_info = HP.held_tokens(trunk_model, d, dev, tok_cache)

    r29 = json.loads((cal / "results_r29b.json").read_text()) if (cal / "results_r29b.json").is_file() else None
    history, tau1_history = [], []
    preds = {}
    for e, p, ck in eps:
        head = CAL.CNCB63HetCalEnsemble(k_members=int(ck.get("k_members", 4)))
        head.load_state_dict(ck["state_dict"], strict=True)
        head.freeze_curve_vx(float(ck["curve_vx_constant"]))
        head.freeze_s2_prior(float(ck["s2_prior"]))
        head.freeze_tau_cal(float(ck["tau_cal"]))
        model = trunk_model
        model.head = head.float().to(dev).eval()
        rep, payload = TR.held_epoch_report(model, d, dev, held_tok_cache=cache)
        rep["tau_cal"] = float(ck["tau_cal"])
        history.append({"epoch": e, "held_report": rep})
        preds[e] = payload
        # diagnostic: same epoch at tau_cal = 1 (reproduces the r29b deployed plan) to show the calibration effect
        h1 = CAL.CNCB63HetCalEnsemble(k_members=int(ck.get("k_members", 4)))
        h1.load_state_dict(ck["state_dict"], strict=True)
        h1.freeze_curve_vx(float(ck["curve_vx_constant"]))
        h1.freeze_s2_prior(float(ck["s2_prior"]))
        h1.freeze_tau_cal(1.0)
        model.head = h1.float().to(dev).eval()
        rep1, _ = TR.held_epoch_report(model, d, dev, held_tok_cache=cache)
        tau1_history.append({"epoch": e, "held_report": rep1})
        m = TR.epoch_metrics(e, rep)
        print(f"ep{e:02d} tau={ck['tau_cal']:.6f} b1={m['b1']} kap4_gain={m['kap4_gain']} rec1s={m['rec1s']} "
              f"eligible={m['eligible']} | tau=1 b1={rep1.get('b1_loss_final')}", flush=True)

    sel = TR.select_epoch(history)
    sel1 = TR.select_epoch(tau1_history)
    se = sel["selected_epoch"]
    if se is None:
        raise RuntimeError("selection returned no epoch")
    ck = eps[se - 1][2]
    out_ck = copy.deepcopy(ck)
    out_ck["selected_epoch"] = int(se)
    rep_sel = history[se - 1]["held_report"]
    tr = dict(out_ck.get("train") or {})
    tr["selected_epoch"] = int(se)
    tr["held_report_selected"] = rep_sel
    tr["r30_selection"] = sel
    out_ck["train"] = tr
    dst = cal / "head_CNCB63HETCALv1.pt"
    torch.save(out_ck, dst)
    np.savez(cal / "held_preds.npz", **preds[se])

    def table(h):
        return [TR.epoch_metrics(x["epoch"], x["held_report"]) for x in h]

    results = copy.deepcopy(r29) if r29 else {}
    results.update({
        "round": "r30 CNCB63-HET-CAL v1 (no retrain; r29b epoch heads + frozen public-held tau_cal)",
        "format": CAL.HEAD_FORMAT,
        "arm": CAL.ARM,
        "status": "complete",
        "epochs": EPOCHS,
        "head_file": dst.name,
        "head_sha256": HP.sha256_file(dst),
        "history": history,
        "held_metrics_by_epoch": table(history),
        "selection": sel,
        "selection_fallback": sel["selection_fallback"],
        "selection_rule": sel["rule"],
        "selected_epoch": int(se),
        "selected_moving_held_b1_loss": history[se - 1]["held_report"].get("b1_loss_final"),
        "tau_cal_by_epoch": {f"ep{e:02d}": float(c["tau_cal"]) for e, _, c in eps},
        "tau_cal_selected": float(ck["tau_cal"]),
        "tau_cal_source": ck.get("tau_cal_source"),
        "tau_cal_source_split": ck.get("tau_cal_source_split"),
        "tau_cal_set_from_mars_or_sim": False,
        "diagnostic_tau1_history": tau1_history,
        "diagnostic_tau1_selection": sel1,
        "r29b_selection": (r29 or {}).get("selection"),
        "r29b_selected_epoch": (r29 or {}).get("selected_epoch"),
        "tokens": tok_info,
        "split_info": split_info,
        "selection_inputs": "public held OpenScene rows only (moving clean held + moving near-straight held dyaw rows)",
    })
    (cal / "results.json").write_text(json.dumps(results, indent=2, default=str) + "\n")
    print(json.dumps({"selection": sel, "tau_cal_selected": float(ck["tau_cal"]),
                      "diagnostic_tau1_selection": sel1, "r29b_selected_epoch": (r29 or {}).get("selected_epoch"),
                      "head": str(dst), "head_sha256": results["head_sha256"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
