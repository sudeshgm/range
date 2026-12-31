"""r30 CNCB63-HET-CAL v1: rebuild the r29b public OpenScene held split and cache its frozen-trunk tokens.

Same prepared data (ELR prep cache, signature visual_elr-prep-v1), same view table (seed 0), same pure-dlat drop and
same moving filter as kaggle_b2_v6/kernel_cncb63het_v1/train_cncb63het_v1.py. Public OpenScene data only; nothing from
Mars or the simulator is read here.
"""
from __future__ import annotations

import hashlib
import os
import pickle
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
JOB = HERE.parent.parent
KDIR = HERE.parent / "kernel_cncb63het_v1"
for _p in (JOB, JOB / "kaggle_b1", JOB / "kaggle_b2", KDIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

os.environ.setdefault("CNCB_OUT", "/var/tmp/cncb63hetcal/train_import_out")
os.environ.setdefault("CNCB_TMP", "/var/tmp/cncb63hetcal/train_import_tmp")

import train_cncb63het_v1 as TR  # noqa: E402
import train_b2_v5 as T5  # noqa: E402

HELD_SOURCE_SPLIT = (
    "public OpenScene v1.1 trainval, 8 smallest camera shards, held-out split (held logs, same held split as r29b): "
    "moving clean rows (split == 1, cond == 0, moving == 1 i.e. vx >= 1.5 m/s and label x4 >= 6 m) of the view table "
    "after the pure-dlat drop; kap_t = SCR curve_target of the clean human label"
)


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 22), b""):
            h.update(ch)
    return h.hexdigest()


def _restore_tar(tar_path: Path, dest: Path):
    import shutil

    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:*") as tf:
        first = tf.next()
        if first is None or first.name != "prep.pkl" or not first.isfile():
            raise RuntimeError(f"{tar_path}: not an ELR prepared-data archive")
        meta = pickle.load(tf.extractfile(first))
        expected = set(meta["files"].values())
        seen = set()
        while True:
            m = tf.next()
            if m is None:
                break
            parts = Path(m.name).parts
            if (not m.isfile() or m.name not in expected or m.name in seen or len(parts) != 2
                    or parts[0] != "frames" or not parts[1].endswith(".png") or ".." in parts):
                raise RuntimeError(f"{tar_path}: unexpected entry {m.name!r}")
            with tf.extractfile(m) as src, (dest / parts[1]).open("wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            seen.add(m.name)
    if seen != expected:
        raise RuntimeError(f"{tar_path}: missing {len(expected - seen)} prepared images")
    return meta, {tok: str(dest / Path(name).name) for tok, name in meta["files"].items()}


def load_prep(prep: Path, work: Path):
    prep = Path(prep)
    if prep.is_dir():
        meta = pickle.load(open(prep / "prep.pkl", "rb"))
        store = {tok: str(prep / name) for tok, name in meta["files"].items()}
    else:
        meta, store = _restore_tar(prep, Path(work) / "prep_frames")
    if meta.get("signature") != TR._prep_signature():
        raise RuntimeError(f"{prep}: incompatible prep cache signature {meta.get('signature')}")
    missing = [s for s in store.values() if not Path(s).is_file()]
    if missing:
        raise FileNotFoundError(f"{prep}: {len(missing)} prepared images missing, e.g. {missing[0]}")
    return meta, store


def build_held_split(prep: Path, work: Path) -> tuple[dict, dict]:
    meta, store = load_prep(prep, work)
    rows_all = meta["rows"]
    table = type("FT", (), {"rows": rows_all})()
    keep = {r["fid"] for r in rows_all if not r["held"] and T5.is_moving(r)}
    rows = [r for r in rows_all if r["held"] or r["fid"] in keep]
    loader = T5.Loader(table, store)
    vt = TR.ViewTable(TR.cache_capacity(rows))
    TR.build_view_table(rows, vt, np.random.default_rng(0))
    d = vt.tensors()
    d, drop_info = TR.drop_pure_dlat_rows(d)
    d["_loader"] = loader
    info = {"moving_filter": meta.get("moving_filter"), "pure_dlat_drop": drop_info,
            "prep": str(prep), "prep_signature": meta.get("signature")}
    return d, info


def moving_clean_held_rows(d: dict) -> torch.Tensor:
    return torch.nonzero((d["split"] == 1) & (d["cond"] == 0) & (d["moving"] == 1)).flatten()


def load_trunk_model(head_ck: dict, device: str):
    """Frozen v6.3 trunk from an r29b head checkpoint, FP32."""
    import visual_b2_model as B2
    import visual_cncb63het_model as HET

    trunk = B2.TrainableTrunk(None, k=0)
    trunk.load_state_dict(head_ck["trunk_state_dict"], strict=True)
    model = HET.VisualCncb63het(trunk, HET.CNCB63HetEnsemble(), mask_accel=bool(head_ck.get("mask_accel", True)))
    model.trunk.float()
    model.float().to(device).eval()
    return model


@torch.no_grad()
def held_tokens(model, d: dict, device: str, cache_path: Path | None = None, bs: int = 16) -> tuple[dict, dict]:
    """FP32 tokens of every moving held row (clean + dyaw), keyed by view-table row. Optionally cached to disk."""
    held_ids = torch.nonzero((d["split"] == 1) & (d["moving"] == 1)).flatten()
    frames = d["frame"][held_ids].clone()
    if cache_path is not None and Path(cache_path).is_file():
        c = torch.load(cache_path, map_location="cpu", weights_only=True)
        if torch.equal(c["held_ids"], held_ids) and torch.equal(c["frames"], frames):
            cache = {int(r): (c["a"][i].float(), c["b"][i].float()) for i, r in enumerate(held_ids.tolist())}
            return cache, {"mode": "loaded", "path": str(cache_path), "rows": len(cache), "dtype": "fp32"}
        raise RuntimeError(f"{cache_path}: token cache does not match this held split")
    t0 = time.time()
    aa, bb = [], []
    for k in range(0, len(held_ids), bs):
        ids = held_ids[k:k + bs]
        st = TR.render_rows(d["_loader"], d, ids)
        xa, xb = TR.trunk_inputs(st, None, device)
        aa.append(model.tokens(xa.float()).float().cpu())
        bb.append(model.tokens(xb.float()).float().cpu())
    A, Bm = torch.cat(aa), torch.cat(bb)
    cache = {int(r): (A[i], Bm[i]) for i, r in enumerate(held_ids.tolist())}
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"held_ids": held_ids, "frames": frames, "a": A, "b": Bm, "dtype": "fp32"}, cache_path)
    return cache, {"mode": "computed", "rows": len(cache), "dtype": "fp32", "device": device,
                   "seconds": round(time.time() - t0, 1)}
