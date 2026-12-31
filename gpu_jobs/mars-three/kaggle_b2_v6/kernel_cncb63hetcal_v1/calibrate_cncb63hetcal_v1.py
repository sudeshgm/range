#!/usr/bin/env python3
"""r30 CNCB63-HET-CAL v1 step 1: calibrate tau_cal for every saved r29b epoch (no retraining).

For each saved r29b epoch head head_CNCB63HETv1_epNN.pt (ensemble), on all moving clean public held OpenScene rows of
the r29b held split (split == 1, cond == 0, moving == 1; about 1,059 rows):
    kap_raw = mean_k(kap_vis_k) + mean_k(bias_k)      (deployed ensemble curvature before shrinkage)
    s2_ale  = mean_k exp(lv_k)
    tau_cal = clamp(mean((kap_raw - kap_t)^2 / max(s2_ale, 1e-12)), 0.05, 5.0)
Writes new checkpoint copies head_CNCB63HETCALv1_epNN.pt (format visual_cncb63hetcal-v1) with tau_cal frozen in the
metadata, plus copies of the per-member files (unchanged weights, same metadata added) and the FP32 held-token cache
for the selection step. tau_cal is never set from Mars or sim data (set_from_mars_or_sim = false).
FP32 throughout.

Usage:
  python3 calibrate_cncb63hetcal_v1.py --heads-dir <dir with r29b heads + results.json> --prep <prep dir or .tar> \
      --out-dir <dir for calibrated copies> [--device cpu|cuda] [--token-cache <path>]
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import held_public_cncb63hetcal_v1 as HP  # noqa: E402

JOB = HP.JOB
import visual_cncb63het_model as HET  # noqa: E402
import visual_cncb63hetcal_model as CAL  # noqa: E402
import visual_scr_model as SCR  # noqa: E402

EPOCHS = 8


def load_r29b_head(path: Path, device: str):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("format") != HET.HEAD_FORMAT or ck.get("arm") != HET.ARM:
        raise RuntimeError(f"{path}: not an r29b CNCB63-HET v1 head ({ck.get('format')}, {ck.get('arm')})")
    head = HET.CNCB63HetEnsemble(k_members=int(ck.get("k_members", HET.K_MEMBERS)))
    head.load_state_dict(ck["state_dict"], strict=True)
    head.freeze_curve_vx(float(ck["curve_vx_constant"]))
    head.freeze_s2_prior(float(ck["s2_prior"]))
    return ck, head.float().to(device).eval()


@torch.no_grad()
def ensemble_raw(head, a, b, u, bs: int = 128):
    """Returns (kap_raw, s2_ale, s2_epi, member_kap_raw, member_s2) on CPU FP32."""
    KR, AL, EP, MK, MS = [], [], [], [], []
    for k in range(0, a.shape[0], bs):
        outs = head.member_outputs(a[k:k + bs], b[k:k + bs], u[k:k + bs])
        kv = torch.stack([o[1] for o in outs], 0).float()
        bi = torch.stack([o[2] for o in outs], 0).float()
        lv = torch.stack([o[5] for o in outs], 0).float()
        KR.append((kv.mean(0) + bi.mean(0)).cpu())
        AL.append(torch.exp(lv).mean(0).cpu())
        EP.append(kv.var(0, unbiased=False).cpu())
        MK.append((kv + bi).cpu())
        MS.append(torch.exp(lv).cpu())
    return torch.cat(KR), torch.cat(AL), torch.cat(EP), torch.cat(MK, 1), torch.cat(MS, 1)


def calibrated_copy(ck: dict, tau_info: dict, epoch: int, src_name: str, src_sha: str) -> dict:
    out = copy.deepcopy(ck)
    out["format"] = CAL.HEAD_FORMAT
    out["arm"] = CAL.ARM
    out["ablation"] = CAL.ARM
    out["source_format"] = ck.get("format")
    out["source_arm"] = ck.get("arm")
    out["source_head_r29b"] = {"name": src_name, "sha256": src_sha, "epoch": int(epoch)}
    out["tau_cal"] = float(tau_info["tau_cal"])
    out["tau_cal_frozen"] = True
    out["tau_cal_source"] = CAL.TAU_CAL_SOURCE_TAG
    out["tau_cal_source_split"] = HP.HELD_SOURCE_SPLIT
    out["tau_cal_set_from_mars_or_sim"] = False
    out["tau_cal_info"] = dict(tau_info)
    out["shrinkage_formula"] = "w = (s2_prior / (s2_prior + tau_cal * s2_ale + s2_epi)).detach(); kap = w * mean(kap_vis) + mean(bias)"
    out["r30_no_retrain"] = True
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads-dir", required=True)
    ap.add_argument("--prep", required=True, help="ELR prep cache: directory with prep.pkl + frames/, or the .tar")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--token-cache", default=None)
    ap.add_argument("--work", default="/var/tmp/cncb63hetcal/work")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    heads = Path(a.heads_dir)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = a.device
    tok_cache = Path(a.token_cache) if a.token_cache else out / "held_tokens_fp32.pt"

    manifest = heads / "heads_SHA256SUMS.txt"
    expected = {}
    if manifest.is_file():
        for line in manifest.read_text().splitlines():
            if line.strip():
                dg, nm = line.split()
                expected[Path(nm).name] = dg

    ep_paths = [heads / f"head_CNCB63HETv1_ep{e:02d}.pt" for e in range(1, EPOCHS + 1)]
    for p in ep_paths:
        if not p.is_file():
            raise FileNotFoundError(p)
    sha_check = {}
    for p in sorted(heads.glob("head_CNCB63HETv1*.pt")):
        got = HP.sha256_file(p)
        sha_check[p.name] = {"sha256": got, "manifest": expected.get(p.name),
                             "ok": (expected.get(p.name) == got) if expected else None}
    bad = [k for k, v in sha_check.items() if v["ok"] is False]
    if bad:
        raise RuntimeError(f"r29b head sha mismatch: {bad}")

    ck1 = torch.load(ep_paths[0], map_location="cpu", weights_only=True)
    trunk_model = HP.load_trunk_model(ck1, dev)
    del ck1
    d, split_info = HP.build_held_split(Path(a.prep), Path(a.work))
    cache, tok_info = HP.held_tokens(trunk_model, d, dev, tok_cache)
    del trunk_model

    rows = HP.moving_clean_held_rows(d)
    n_rows = int(len(rows))
    A = torch.stack([cache[int(r)][0] for r in rows.tolist()]).to(dev)
    B = torch.stack([cache[int(r)][1] for r in rows.tolist()]).to(dev)
    U = d["u"][rows].float().to(dev)
    Y = d["y"][rows].float()
    kap_t, _ = SCR.curve_target(Y)
    frames = d["frame"][rows].clone()

    res29 = json.loads((heads / "results.json").read_text()) if (heads / "results.json").is_file() else None
    r29_n = None
    if res29 and res29.get("history"):
        r29_n = res29["history"][0]["held_report"].get("moving_held_clean_n")
    frames_match_r29b = None
    hp29 = heads / "held_preds.npz"
    if hp29.is_file():
        import numpy as np
        z = np.load(hp29)
        frames_match_r29b = bool(np.array_equal(np.asarray(z["frame"]), frames.numpy()))

    report = {
        "round": "r30 CNCB63-HET-CAL v1",
        "step": "calibrate",
        "formula": "tau_cal = clamp(mean((kap_raw - kap_t)^2 / max(s2_ale, 1e-12)), 0.05, 5.0)",
        "kap_raw": "mean_k(kap_vis_k) + mean_k(bias_k) (ensemble, before shrinkage)",
        "s2_ale": "mean_k exp(lv_k)",
        "tau_cal_source": CAL.TAU_CAL_SOURCE_TAG,
        "tau_cal_source_split": HP.HELD_SOURCE_SPLIT,
        "set_from_mars_or_sim": False,
        "n_rows": n_rows,
        "r29b_moving_held_clean_n": r29_n,
        "frames_equal_r29b_held_preds": frames_match_r29b,
        "split_info": split_info,
        "tokens": tok_info,
        "device": dev,
        "dtype": "fp32",
        "torch_version": str(torch.__version__),
        "r29b_head_sha256": sha_check,
        "epochs": [],
    }
    for e, p in enumerate(ep_paths, 1):
        ck, head = load_r29b_head(p, dev)
        kr, al, ep_, mk, ms = ensemble_raw(head, A, B, U)
        fit = CAL.fit_tau_mle(kr, kap_t, al)
        members = []
        for k in range(mk.shape[0]):
            mf = CAL.fit_tau_mle(mk[k], kap_t, ms[k])
            members.append({"member": k, **mf})
        info = {
            **fit,
            "epoch": e,
            "tau_cal_source": CAL.TAU_CAL_SOURCE_TAG,
            "source_split": HP.HELD_SOURCE_SPLIT,
            "set_from_mars_or_sim": False,
            "clamp": [CAL.TAU_MIN, CAL.TAU_MAX],
            "member_tau_diagnostic_not_used": members,
            "s2_ale_median": float(al.median()),
            "sq_err_median": float((kr.reshape(-1) - kap_t.reshape(-1)).pow(2).median()),
        }
        src_sha = HP.sha256_file(p)
        dst = out / f"head_CNCB63HETCALv1_ep{e:02d}.pt"
        torch.save(calibrated_copy(ck, info, e, p.name, src_sha), dst)
        mfiles = []
        for k in range(4):
            mp = heads / f"head_CNCB63HETv1_ep{e:02d}_m{k}.pt"
            if mp.is_file():
                mck = torch.load(mp, map_location="cpu", weights_only=True)
                md = out / f"head_CNCB63HETCALv1_ep{e:02d}_m{k}.pt"
                torch.save(calibrated_copy(mck, info, e, mp.name, HP.sha256_file(mp)), md)
                mfiles.append(md.name)
        chk = torch.load(dst, map_location="cpu", weights_only=True)
        same_sd = sorted(chk["state_dict"]) == sorted(ck["state_dict"]) and all(
            torch.equal(chk["state_dict"][n], ck["state_dict"][n]) for n in ck["state_dict"])
        report["epochs"].append({"epoch": e, "tau_cal": fit["tau_cal"], "tau_mle_unclamped": fit["tau_mle_unclamped"],
                                  "tau_ratio_median": fit["tau_ratio_median"], "n_rows": fit["n_rows"],
                                  "member_tau_diagnostic_not_used": [m["tau_cal"] for m in members],
                                  "file": dst.name, "sha256": HP.sha256_file(dst), "member_files": mfiles,
                                  "state_dict_identical_to_r29b": bool(same_sd)})
        print(f"ep{e:02d} tau_cal={fit['tau_cal']:.6f} (unclamped {fit['tau_mle_unclamped']:.6f}, median ratio "
              f"{fit['tau_ratio_median']:.6f}) n={fit['n_rows']} members={[round(m['tau_cal'], 4) for m in members]}",
              flush=True)
        del ck, head
    if (heads / "results.json").is_file():
        shutil.copy2(heads / "results.json", out / "results_r29b.json")
    (out / "calibration_cncb63hetcal_v1.json").write_text(json.dumps(report, indent=2) + "\n")
    ok = (r29_n is None or int(r29_n) == n_rows) and frames_match_r29b is not False
    print(json.dumps({k: report[k] for k in ("n_rows", "r29b_moving_held_clean_n", "frames_equal_r29b_held_preds",
                                             "tokens")}))
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
