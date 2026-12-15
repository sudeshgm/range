#!/usr/bin/env python3
"""Step 2: road segmentation from the front camera image only (CPU).

  A  colour / texture threshold   one hand-readable rule: the single feature + threshold (+ sign) with the best IoU on the TRAINING frames
  B  logistic regression          on per-pixel colour + multi-scale local mean / texture features
  C  small MLP                    same features, 2 x 32 hidden
  D  tiny CNN                     5 conv layers (3 dilated), RGB + row/col coordinates, ~7k parameters, trained on CPU
(SAM ViT-B is not used: see README, only if all of A-D fail.)

  python3 tools/cam_lat/segment.py train     # fits A-D on the training frames, writes results/models/*.npz|pt and results/seg_train.json
  python3 tools/cam_lat/segment.py eval      # IoU of A-D on the held-out test frames (results/seg_test.json) and caches the probability maps

Labels (road = |lateral offset| <= halfWidth, from the sim's centreline) are used to FIT and to SCORE; the estimator never sees them.
The images are processed at half resolution (480x256); probability maps are resized back to 960x512 for the edge step.
"""
from __future__ import annotations

import json
import sys
import time

import cv2
import numpy as np

from common import DATA, OUT

H2, W2 = 256, 480
MODELS = OUT / "models"
FEAT_NAMES: list[str] = []


def load_split(split: str, k_max: int | None = None):
    rows = [json.loads(x) for x in (DATA / split / "poses.jsonl").read_text().splitlines()]
    rows.sort(key=lambda r: r["k"])
    return rows[:k_max] if k_max else rows


def read_pair(split: str, k: int):
    img = cv2.imread(str(DATA / split / f"f{k:03d}.png"))
    lab = cv2.imread(str(DATA / split / f"l{k:03d}.png"), 0)
    return img, lab


def half(img, interp=cv2.INTER_AREA):
    return cv2.resize(img, (W2, H2), interpolation=interp)


def features(img_bgr: np.ndarray) -> np.ndarray:
    """(H2, W2, F) float32 per-pixel features from a half-res BGR image. Colour, multi-scale local means and local texture
    energy; no pixel-position-derived geometry except the normalised row / column (a camera prior, no pose)."""
    global FEAT_NAMES
    small = half(img_bgr)
    f = small.astype(np.float32) / 255.0
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] /= 255.0
    lab[..., 1:] = (lab[..., 1:] - 128.0) / 64.0
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat, val = hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
    L = lab[..., 0]
    chans = {"R": f[..., 2], "G": f[..., 1], "B": f[..., 0], "L": L, "a": lab[..., 1], "b": lab[..., 2], "sat": sat,
             "rg": f[..., 2] - f[..., 1], "gb": f[..., 1] - f[..., 0]}
    out, names = [], []
    for n, c in chans.items():
        out.append(c); names.append(n)
    for sg in (2.0, 6.0, 16.0):
        for n in ("L", "a", "b", "sat"):
            m = cv2.GaussianBlur(chans[n], (0, 0), sg)
            out.append(m); names.append(f"{n}_m{int(sg)}")
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    gm = np.sqrt(gx * gx + gy * gy)
    for sg in (2.0, 6.0):
        out.append(cv2.GaussianBlur(gm, (0, 0), sg)); names.append(f"grad_m{int(sg)}")
        mu = cv2.GaussianBlur(L, (0, 0), sg)
        var = np.maximum(cv2.GaussianBlur(L * L, (0, 0), sg) - mu * mu, 0)
        out.append(np.sqrt(var)); names.append(f"Lstd{int(sg)}")
    # high-pass (fine texture) energy
    hp = L - cv2.GaussianBlur(L, (0, 0), 1.5)
    out.append(cv2.GaussianBlur(np.abs(hp), (0, 0), 3.0)); names.append("hp_energy")
    vv, uu = np.mgrid[0:H2, 0:W2].astype(np.float32)
    out.append(vv / H2); names.append("row")
    out.append(uu / W2 - 0.5); names.append("col")
    FEAT_NAMES = names
    return np.stack(out, axis=-1).astype(np.float32)


def label_half(lab: np.ndarray) -> np.ndarray:
    """Binary road target at half-res: road + painted edge line (the line sits ON the road)."""
    r = ((lab == 1) | (lab == 2)).astype(np.float32)
    return r if r.shape == (H2, W2) else cv2.resize(r, (W2, H2), interpolation=cv2.INTER_AREA)


def iou(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray | None = None) -> dict:
    p, t = pred.astype(bool), truth.astype(bool)
    if valid is not None:
        p, t = p[valid], t[valid]
    tp = float((p & t).sum()); fp = float((p & ~t).sum()); fn = float((~p & t).sum())
    return dict(iou=tp / max(tp + fp + fn, 1.0), precision=tp / max(tp + fp, 1.0), recall=tp / max(tp + fn, 1.0))


def sample_pixels(split_rows, split: str, per_frame: int, rng) -> tuple[np.ndarray, np.ndarray]:
    X, Y = [], []
    for r in split_rows:
        img, lab = read_pair(split, r["k"])
        F = features(img).reshape(-1, len(FEAT_NAMES) or 1) if FEAT_NAMES else features(img).reshape(-1, 28)
        T = (label_half(lab).reshape(-1) > 0.5).astype(np.float32)
        # skip sky: rows above the horizon are never road; keep a few so the model sees them
        idx = rng.choice(F.shape[0], per_frame, replace=False)
        X.append(F[idx]); Y.append(T[idx])
    return np.concatenate(X), np.concatenate(Y)


# ---------------------------------------------------------------- A: best single-feature threshold
def fit_threshold(X, Y):
    best = None
    for j, n in enumerate(FEAT_NAMES):
        if n in ("row", "col"):
            continue
        x = X[:, j]
        qs = np.quantile(x, np.linspace(0.02, 0.98, 97))
        for q in qs:
            for sgn in (1, -1):
                p = (sgn * (x - q)) > 0
                tp = (p & (Y > 0.5)).sum(); fp = (p & (Y <= 0.5)).sum(); fn = (~p & (Y > 0.5)).sum()
                v = tp / max(tp + fp + fn, 1)
                if best is None or v > best[0]:
                    best = (float(v), n, float(q), sgn)
    return dict(iou_pixels=best[0], feature=best[1], threshold=best[2], sign=best[3])


class Threshold:
    def __init__(self, spec):
        self.spec = spec

    def prob(self, img):
        F = features(img)
        j = FEAT_NAMES.index(self.spec["feature"])
        x = self.spec["sign"] * (F[..., j] - self.spec["threshold"])
        return (1.0 / (1.0 + np.exp(-x / (0.05 * (F[..., j].std() + 1e-6))))).astype(np.float32)


# ---------------------------------------------------------------- B, C: per-pixel torch models
class PixelModel:
    def __init__(self, kind: str, mean=None, std=None, state=None):
        import torch
        self.torch = torch
        self.kind = kind
        d = 28
        self.net = (torch.nn.Linear(d, 1) if kind == "logreg"
                    else torch.nn.Sequential(torch.nn.Linear(d, 32), torch.nn.ReLU(), torch.nn.Linear(32, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1)))
        self.mean, self.std = mean, std
        if state is not None:
            self.net.load_state_dict(state)

    def fit(self, X, Y, epochs=1, iters=400, lr=0.05, seed=0):
        torch = self.torch
        torch.manual_seed(seed)
        self.mean, self.std = X.mean(0), X.std(0) + 1e-6
        Xt = torch.tensor((X - self.mean) / self.std); Yt = torch.tensor(Y)[:, None]
        opt = torch.optim.Adam(self.net.parameters(), lr=lr if self.kind == "logreg" else 0.01)
        n = Xt.shape[0]
        g = torch.Generator().manual_seed(seed)
        for it in range(iters if self.kind == "logreg" else iters * 2):
            idx = torch.randint(0, n, (16384,), generator=g)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(self.net(Xt[idx]), Yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        return float(loss)

    def prob(self, img):
        torch = self.torch
        F = features(img)
        with torch.no_grad():
            z = self.net(torch.tensor((F.reshape(-1, F.shape[-1]) - self.mean) / self.std))
        return torch.sigmoid(z).reshape(H2, W2).numpy()


# ---------------------------------------------------------------- D: tiny CNN
def make_cnn():
    import torch.nn as nn
    def blk(i, o, d):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=d, dilation=d), nn.BatchNorm2d(o), nn.ReLU())
    return nn.Sequential(blk(5, 12, 1), blk(12, 16, 2), blk(16, 16, 4), blk(16, 16, 8), nn.Conv2d(16, 1, 1))


def cnn_input(img_bgr):
    small = half(img_bgr).astype(np.float32) / 255.0
    vv, uu = np.mgrid[0:H2, 0:W2].astype(np.float32)
    x = np.concatenate([small[..., ::-1], (vv / H2)[..., None], (uu / W2 - 0.5)[..., None]], axis=-1)
    return np.ascontiguousarray(x.transpose(2, 0, 1))


class CnnModel:
    def __init__(self, state=None):
        import torch
        self.torch = torch
        self.net = make_cnn()
        if state is not None:
            self.net.load_state_dict(state)
        self.net.eval()

    def fit(self, X, Y, epochs=14, seed=0, log=print):
        torch = self.torch
        torch.manual_seed(seed)
        opt = torch.optim.Adam(self.net.parameters(), lr=3e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        n = len(X)
        rng = np.random.default_rng(seed)
        for ep in range(epochs):
            self.net.train()
            perm = rng.permutation(n)
            tot = 0.0
            for b in range(0, n, 6):
                ids = perm[b:b + 6]
                xb = torch.tensor(np.stack([X[i] for i in ids])); yb = torch.tensor(np.stack([Y[i] for i in ids]))[:, None]
                loss = torch.nn.functional.binary_cross_entropy_with_logits(self.net(xb), yb)
                opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(ids)
            sched.step()
            log(f"  cnn epoch {ep + 1}/{epochs} loss {tot / n:.4f}")
        self.net.eval()

    def prob(self, img):
        torch = self.torch
        with torch.no_grad():
            return torch.sigmoid(self.net(torch.tensor(cnn_input(img))[None]))[0, 0].numpy()


def load_models():
    import torch
    th = json.loads((MODELS / "threshold.json").read_text())
    models = {"threshold": Threshold(th)}
    for kind in ("logreg", "mlp"):
        blob = torch.load(MODELS / f"{kind}.pt", weights_only=False)
        models[kind] = PixelModel(kind, blob["mean"], blob["std"], blob["state"])
    models["cnn"] = CnnModel(torch.load(MODELS / "cnn.pt", weights_only=False)["state"])
    return models


def cmd_train():
    import torch
    torch.set_num_threads(4)
    MODELS.mkdir(parents=True, exist_ok=True)
    rows = load_split("train")
    rng = np.random.default_rng(7)
    t0 = time.process_time()
    features(read_pair("train", rows[0]["k"])[0])
    X, Y = sample_pixels(rows, "train", 3000, rng)
    print("pixel sample", X.shape, "road share", Y.mean(), flush=True)
    th = fit_threshold(X, Y)
    (MODELS / "threshold.json").write_text(json.dumps(th, indent=1))
    print("A threshold", th, flush=True)
    report = {"A_threshold": th}
    for kind in ("logreg", "mlp"):
        m = PixelModel(kind)
        loss = m.fit(X, Y)
        torch.save({"mean": m.mean, "std": m.std, "state": m.net.state_dict()}, MODELS / f"{kind}.pt")
        report[kind] = {"final_batch_loss": loss}
        print(kind, "loss", loss, flush=True)
    imgs = [cnn_input(read_pair("train", r["k"])[0]) for r in rows]
    labs = [label_half(read_pair("train", r["k"])[1]) for r in rows]
    cnn = CnnModel()
    cnn.fit(imgs, labs)
    torch.save({"state": cnn.net.state_dict()}, MODELS / "cnn.pt")
    report["cnn_params"] = sum(p.numel() for p in cnn.net.parameters())
    report["train_cpu_s"] = time.process_time() - t0
    (OUT / "seg_train.json").write_text(json.dumps(report, indent=1))
    with open(DATA / "cpu_log.txt", "a") as fh:
        fh.write(f"segment train cpu_s={report['train_cpu_s']:.1f}\n")
    print(json.dumps(report), flush=True)


def cmd_eval():
    import torch
    torch.set_num_threads(4)
    t0 = time.process_time()
    models = load_models()
    rows = load_split("test")
    cache = DATA / "probs"
    cache.mkdir(exist_ok=True)
    acc = {k: [] for k in models}
    for r in rows:
        img, lab = read_pair("test", r["k"])
        truth = label_half(lab) > 0.5
        below = np.arange(H2)[:, None] > 130  # roughly below the horizon (rows >= 260 of 512); used for the below-horizon IoU
        for name, m in models.items():
            p = m.prob(img)
            np.save(cache / f"{name}_{r['k']:03d}.npy", p.astype(np.float16))
            a = iou(p > 0.5, truth); b = iou(p > 0.5, truth, np.broadcast_to(below, truth.shape))
            acc[name].append(dict(k=r["k"], **a, below_iou=b["iou"]))
    res = {}
    for name, v in acc.items():
        res[name] = {m: float(np.mean([x[m] for x in v])) for m in ("iou", "precision", "recall", "below_iou")}
        res[name]["iou_p10"] = float(np.percentile([x["iou"] for x in v], 10))
        res[name]["iou_min"] = float(min(x["iou"] for x in v))
    res["cpu_s"] = time.process_time() - t0
    (OUT / "seg_test.json").write_text(json.dumps({"summary": res, "per_frame": acc}, indent=1))
    with open(DATA / "cpu_log.txt", "a") as fh:
        fh.write(f"segment eval cpu_s={res['cpu_s']:.1f}\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"train": cmd_train, "eval": cmd_eval}[sys.argv[1]]()
