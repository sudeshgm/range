#!/usr/bin/env python3
"""CPU tests for Visual-First B2 (visual_b2_model.py, adapters/visual_b2.py, ROVER=visual_b2, kaggle_b2). Synthetic data, no downloads.

  mirror equivariance of the B2 model (<= 1e-5 fp32), also after one optimiser step with unfrozen blocks; symmetric scene
  F(A(S)) = A(F(S)) augmentation equivariance; one A shared by the clean + perturbed views of a frame and both mirror branches
  unfreeze parameter groups for K = 4 and K = 2
  timing / epoch / subset / K budget sizing rule
  Stage 1 gate verdict logic (pass and fail cases)
  existing rovers / adapters / probe_grid semantics unchanged except the additive visual_b2 entries
  kaggle_b2 kernel build current; built kernel main() on fake shards (real trunk) -> head_B2.pt -> adapter load, single(), reset()
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB))
sys.path.insert(0, str(JOB / "kaggle_b2"))
sys.path.insert(0, str(JOB / "kaggle_b1"))
os.environ.setdefault("B2_OUT", tempfile.mkdtemp())
os.environ.setdefault("B2_TMP", tempfile.mkdtemp())

import mirror_tied_model as MT  # noqa: E402
import visual_b2_model as B2  # noqa: E402
import registry  # noqa: E402
import train_b2 as T  # noqa: E402

TRUNK = JOB / "cache" / "weights" / "mirror_tied" / "vit_small_patch14_dinov2.lvd142m.safetensors"
torch.manual_seed(0)
torch.set_num_threads(2)


class BiasedTrunk(torch.nn.Module):
    """Random conv trunk with a built-in left/right bias (not mirror equivariant), like the B1 property tests."""

    def __init__(self):
        super().__init__()
        self.c = torch.nn.Conv2d(3, 384, 14, 28)
        self.bias = torch.nn.Parameter(torch.randn(1, 384, 1, 1))

    def forward(self, x):
        t = self.c(x) + self.bias * torch.linspace(-1, 1, x.shape[-1] // 28)[None, None, None, :]
        return torch.nn.functional.adaptive_avg_pool2d(t, (9, 36)).flatten(2).transpose(1, 2)


def _status(n=4):
    u = torch.zeros(n, 8)
    u[:, 1] = 1
    u[:, 4] = 5
    if n > 2:
        u[1, :4] = torch.tensor([0.0, 0, 1, 0])
        u[2, 5] = 0.3
    return u


def test_mirror_equivariance():
    torch.manual_seed(1)
    m = B2.VisualB2(BiasedTrunk(), MT.Head()).eval()
    x = torch.rand(4, 3, 252, 1008)
    u = _status()
    with torch.no_grad():
        p = m(x, u)
        pm = m(torch.flip(x, [-1]), MT.mirror_status(u))
        single = m.head(m.trunk(x), u)
    err = (pm - MT.mirror_plan(p)).abs().max().item()
    assert err <= 1e-5, err
    assert (single - p).abs().max() > 1e-3  # the bias is real; the tie removes it
    # symmetric scene: left-right symmetric stitch, STRAIGHT, zero lateral status -> |y|, |heading| ~ 0
    xs = torch.rand(1, 3, 252, 504)
    xs = torch.cat([xs, torch.flip(xs, [-1])], -1)
    us = torch.tensor([[0.0, 1, 0, 0, 4.0, 0, 0, 0]])
    with torch.no_grad():
        ps = m(xs, us)
    sym = max(ps[..., 1].abs().max().item(), ps[..., 2].abs().max().item())
    assert sym <= 1e-5, sym
    print(f"  mirror equivariance (biased trunk) max err {err:.2e}; symmetric scene |y|,|h| {sym:.2e}")


def test_real_trunk_equivariance_after_step():
    if not TRUNK.is_file():
        print("  SKIP real trunk equivariance (trunk file absent)")
        return
    trunk = B2.TrainableTrunk(str(TRUNK), k=4)
    m = B2.VisualB2(trunk, MT.Head())
    x = MT.stitch_to_trunk_input(torch.rand(1, 3, 256, 1024))
    u = _status(1)
    def odd():
        m.eval()
        with torch.no_grad():
            return (m(torch.flip(x, [-1]), MT.mirror_status(u)) - MT.mirror_plan(m(x, u))).abs().max().item()
    e0 = odd()
    m.train()
    before = {k: v.clone() for k, v in trunk.state_dict().items()}
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    loss = (m(x, u) - 1.0).abs().mean()
    loss.backward()
    opt.step()
    changed = [k for k, v in trunk.state_dict().items() if not torch.equal(v, before[k])]
    assert changed and all(k.startswith("vit.norm") or int(k.split(".")[2]) >= 8 for k in changed), changed[:5]
    e1 = odd()
    assert e0 <= 1e-5 and e1 <= 1e-5, (e0, e1)
    assert m.trunk is trunk  # both passes use the same module object
    print(f"  real DINOv2 trunk: oddness {e0:.2e} before, {e1:.2e} after one optimiser step; changed trunk tensors {len(changed)} "
          "(blocks 8-11 + norm only)")


def test_augmentation_equivariance():
    rng = np.random.default_rng(3)
    x = torch.rand(2, 3, 256, 1024)
    worst, n_id, worst_colour = 0.0, 0, 0.0
    for k in range(80):
        a = B2.sample_aug(rng)
        if a["identity"]:
            n_id += 1
            assert torch.equal(B2.apply_aug(x, a), x)
            continue
        if k % 2 == 0:  # force every item on
            for key in ("bcs", "hue_on", "perm_on", "gray", "tint_on", "gamma_on", "noise_on", "blur_on", "illum_on", "erase_on"):
                a[key] = True
        lhs = torch.flip(B2.apply_aug(x, a), [-1])
        rhs = B2.apply_aug(torch.flip(x, [-1]), a, mirrored=True)
        worst = max(worst, (lhs - rhs).abs().max().item())
    assert worst <= 1e-5, worst
    assert 0.1 < n_id / 80 < 0.45, n_id
    for nm in B2.OOD_NAMES:
        d = (torch.flip(B2.ood_transform(x, nm), [-1]) - B2.ood_transform(torch.flip(x, [-1]), nm)).abs().max().item()
        assert d == 0.0, (nm, d)
    print(f"  F(A(S)) = A(F(S)): max diff {worst:.2e} over 80 draws ({n_id} unaugmented, ~25 %); 5 OOD transforms commute exactly")


def test_shared_augmentation_per_frame():
    # same (epoch, frame) -> same A; different frame or epoch -> different A; the loader hands one A per frame to every view slot
    a1 = T.frame_augs([5, 6], 1)
    a1b = T.frame_augs([5, 6], 1)
    a2 = T.frame_augs([5, 6], 2)
    assert a1 == a1b and a1[0] != a1[1]
    assert a1 != a2 or all(a.get("identity") for a in a1 + a2)
    src = (JOB / "kaggle_b2" / "train_b2.py").read_text()
    assert "xs, xf = augment_views(slots, augs)" in src and "frame_augs(fb, ep + 1, seed)" in src
    # the same A applied to two views (clean, perturbed): pair difference stays geometric; check apply is deterministic
    a = {"identity": False, "bcs": True, "brightness": 1.2, "contrast": 0.8, "saturation": 1.5, "hue_on": True, "hue": 0.3,
         "perm_on": True, "perm": (2, 0, 1), "gray": False, "tint_on": True, "tint": [1.3, 0.7, 1.1], "gamma_on": True, "gamma": 1.4,
         "noise_on": True, "noise_sigma": 0.03, "noise_seed": 7, "blur_on": True, "blur_sigma": 1.0, "illum_on": True, "illum_a": 0.3,
         "illum_theta": 0.4, "erase_on": True, "erase": [(0.2, 0.3, 0.2, 0.1, [0.5, 0.5, 0.5])]}
    v0, v1 = torch.rand(2, 3, 256, 1024), torch.rand(2, 3, 256, 1024)
    xs, xf = T.augment_views([v0, v1], [a, a])
    ref = torch.flip(MT.stitch_to_trunk_input(torch.stack([B2.apply_aug(v0[i:i + 1], a)[0] for i in range(2)])), [-1])
    assert (xf[0] - ref).abs().max() <= 1e-5
    assert torch.equal(B2.apply_aug(v1, a), B2.apply_aug(v1, a))
    print("  one A per (frame, epoch), shared by the clean + perturbed views and both mirror branches")


def test_unfreeze_groups():
    if not TRUNK.is_file():
        print("  SKIP unfreeze groups (trunk file absent)")
        return
    for k, first in ((4, 8), (2, 10)):
        tr = B2.TrainableTrunk(str(TRUNK), k=k)
        v = tr.vit
        for i, blk in enumerate(v.blocks):
            want = i >= first
            assert all(p.requires_grad == want for p in blk.parameters()), (k, i)
        assert all(p.requires_grad for p in v.norm.parameters())
        for nm in ("patch_embed",):
            assert all(not p.requires_grad for p in getattr(v, nm).parameters())
        assert not v.pos_embed.requires_grad and not v.cls_token.requires_grad
        n_un = sum(p.numel() for p in tr.unfrozen_parameters())
        print(f"  K={k}: blocks {first}-11 + final norm trainable ({n_un} params), the rest frozen", end="; ")
    print()
    groups_ok = (T.LR_TRUNK, T.WD_TRUNK, T.LR_HEAD, T.WD_HEAD, T.MICRO, T.ACCUM, T.GRAD_CLIP) == (2e-5, 0.05, 3e-4, 0.01, 16, 4, 1.0)
    assert groups_ok
    assert T.lr_factor(0, 100) < 0.25 and abs(T.lr_factor(4, 100) - 1.0) < 1e-9 and abs(T.lr_factor(100, 100) - 0.1) < 1e-9


def test_budget_sizing():
    n = 10000
    b = B2.choose_budget({4: {"s_frame": 0.05, "oom": False}}, n)  # t_epoch 500 s -> E = 9
    assert b["K"] == 4 and b["epochs"] == 8 and b["n_epoch_frames"] == n and not b["rotating_subset"], b
    b = B2.choose_budget({4: {"s_frame": 0.16, "oom": False}}, n)  # t_epoch 1600 s -> E = 3 < 5; subset floor(800/0.16) = 5000 -> capped at all frames
    assert b["K"] == 4 and b["epochs"] == 6, b
    b = B2.choose_budget({4: {"s_frame": 0.1, "oom": False}}, n)  # t_epoch 1000 s, E = 4; subset floor(800/0.1) = 8000 >= 50%
    assert b["K"] == 4 and b["epochs"] == 6 and b["n_epoch_frames"] == 8000 and b["rotating_subset"], b
    b = B2.choose_budget({4: {"s_frame": 1.2, "oom": False}}, n)  # subset 4000 < 50 % -> K=2 timing needed
    assert b.get("needs_k2_timing") and b["K"] == 2, b
    b = B2.choose_budget({4: {"s_frame": 1.2, "oom": False}, 2: {"s_frame": 0.9, "oom": False}}, n)
    assert b["K"] == 2 and b["n_epoch_frames"] == 888 and b["epochs"] == 6, b
    b = B2.choose_budget({4: {"oom": True}, 2: {"s_frame": 0.1, "oom": False}}, n)
    assert b["K"] == 2 and b["fallback_reason"] == "K=4 OOM" and b["epochs"] == 6, b
    by_log = {f"log{i}": list(range(i * 100, i * 100 + 100)) for i in range(4)}
    subs = [B2.rotating_subset(by_log, 200, ep) for ep in range(2)]
    assert all(len(s) == 200 for s in subs)
    assert len(set(subs[0]) | set(subs[1])) == 400  # every frame used across the two epochs
    for s in subs:
        assert all(sum(1 for f in s if f // 100 == i) == 50 for i in range(4))
    print("  budget sizing rules 2-5 and rotating stratified subsets OK")


def _checks(clean=0.95, ood=0.9, ade=1.1, odd=1e-6, cmd=0.95):
    blk = lambda v: {s: {"sign_correct_frac": v, "median_R": 0.5, "n": 10} for s in B2.SIDES}  # noqa: E731
    return {"oddness_fp32": odd, "held_ade_xy_m": ade, "clean": blk(clean), "ood": {nm: blk(ood) for nm in B2.OOD_NAMES},
            "command_onset": {"order_pass_frac": cmd}}


def test_stage1_verdict():
    assert B2.stage1_verdict(_checks())["verdict"] == "GO"
    fails = {
        "odd": _checks(odd=2e-4), "ade": _checks(ade=1.3), "clean": _checks(clean=0.85, ood=0.85),
        "ood_low": _checks(ood=0.79), "ood_drop": _checks(clean=0.99, ood=0.85), "cmd": _checks(cmd=0.8),
    }
    for nm, c in fails.items():
        v = B2.stage1_verdict(c)
        assert v["verdict"] == "NO-GO", (nm, v)
    c = _checks()
    c["clean"]["lat-"]["sign_correct_frac"] = 0.89
    assert B2.stage1_verdict(c)["verdict"] == "NO-GO"
    c = _checks()
    del c["ood"]["gray"]
    assert B2.stage1_verdict(c)["verdict"] == "NO-GO"
    assert B2.stage1_verdict(_checks(clean=0.9, ood=0.8))["verdict"] == "GO"  # boundaries inclusive
    print("  Stage 1 verdict: GO on pass, NO-GO on each failing check (oddness, ADE, clean sign, OOD sign, OOD drop, command order)")


def test_existing_files_and_registry():
    spec = registry.get("visual_b2")
    assert spec.adapter == "adapters.visual_b2:VisualB2Adapter" and spec.weights == ()
    assert 'ROVER not in ("heading_mem_d1", "heading_mem_d1v3", "heading_mem_d1v31")' in (JOB / "probe_grid.py").read_text()
    r = subprocess.run(["git", "-C", str(JOB), "diff", "--quiet", "HEAD", "--", "adapters/mirror_tied.py", "adapters/heading_mem_v31.py",
                        "mirror_tied_model.py", "heading_mem_v31_model.py", "kaggle_d1v4"], capture_output=True)
    assert r.returncode == 0, "existing adapters / models changed"
    diff = subprocess.run(["git", "-C", str(JOB), "diff", "HEAD", "--", "probe_grid.py", "registry.py"], capture_output=True, text=True).stdout
    removed = [l for l in diff.splitlines() if l.startswith("-") and not l.startswith("---")]
    assert removed in ([], ['-    if mem_mode and ROVER not in ("heading_mem_d1", "heading_mem_d1v3", "heading_mem_d1v31"):']), removed
    assert len(T.LOGS) == 49 and sum(T.B1.is_held_out(l) for l in T.LOGS) == 7
    print("  registry visual_b2 entry; probe_grid only adds PROBE_MEM_MODE=zero for visual_b2; existing adapters untouched; 49 logs, 7 held-out")


def test_kernel_build_is_current():
    spec = importlib.util.spec_from_file_location("build_kernel_b2", JOB / "kaggle_b2" / "build_kernel.py")
    Bm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Bm)
    built = JOB / "kaggle_b2" / "kernel" / "train_b2_kernel.py"
    assert built.is_file() and built.read_text() == Bm.build() == Bm.build(), "run kaggle_b2/build_kernel.py"
    meta = json.loads((JOB / "kaggle_b2" / "kernel" / "kernel-metadata.json").read_text())
    assert meta["is_private"] == "true" and meta["enable_internet"] == "true"
    print("  kaggle_b2 kernel build current and reproducible; sha256", hashlib.sha256(built.read_bytes()).hexdigest())


def _make_fake(root: Path):
    """Tiny fake shards: 1 train log x 12 frames = 4 samples, 1 held-out log x 10 straight frames = 2 samples. Small camera
    images (1920 x 1080, B1 decode path); the kernel's quarter-scale decode path is exercised by B1's own tests."""
    import cv2

    rng = np.random.default_rng(0)
    S, R = [0, 1, 0, 0], [0, 0, 1, 0]
    train_log = T.SHARD_LOGS[146][0]
    held_log = [l for l in T.LOGS if T.B1.is_held_out(l)][0]
    for lg, n_frames in ((train_log, 12), (held_log, 10)):
        frames, x, y, h = [], 0.0, 0.0, 0.0
        held = T.B1.is_held_out(lg)
        for k in range(n_frames):
            c = S if held else (R if k < 4 else S)
            frames.append({"ego2global_translation": [x, y, 0.0], "ego2global_rotation": [math.cos(h / 2), 0, 0, math.sin(h / 2)],
                           "driving_command": c, "ego_dynamic_state": [5.0, 0.0, 0.0, 0.0], "token": f"{lg}_{k}",
                           "cams": {cm: {"data_path": f"blob/{lg}/{cm}/{k}.jpg"} for cm in T.B1.CAMS}})
            if not held:
                h -= 0.01
            x += 2.5 * math.cos(h)
            y += 2.5 * math.sin(h)
            sh = [s for s in T.SHARDS if lg in T.SHARD_LOGS[s]][0]
            for cm in T.B1.CAMS:
                pth = root / f"shard_{sh}" / lg / cm / f"{k}.jpg"
                pth.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(pth), cv2.GaussianBlur(rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8), (0, 0), 6))
        (root / "meta").mkdir(parents=True, exist_ok=True)
        pickle.dump(frames, open(root / "meta" / f"{lg}.pkl", "wb"))


def test_fake_shard_e2e_and_adapter():
    if not TRUNK.is_file():
        print("  SKIP fake-shard e2e (trunk file absent)")
        return
    base = Path(tempfile.mkdtemp())
    _make_fake(base / "tmp" / "fake")
    out = base / "out"
    env = dict(os.environ, B2_FAKE="1", B2_OUT=str(out), B2_TMP=str(base / "tmp"), B2_TRUNK=str(TRUNK), B2_TIMING_FRAMES="2",
               B2_WARMUP_FRAMES="1", B2_MICRO="2", B2_EPOCHS_FORCE="1", B2_WORKERS="2")
    r = subprocess.run([sys.executable, str(JOB / "kaggle_b2" / "kernel" / "train_b2_kernel.py")], env=env, capture_output=True,
                       text=True, timeout=3000)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    res = json.loads((out / "results.json").read_text())
    assert res["status"] == "complete", (res.get("status"), res.get("traceback"))
    assert (out / "rc").read_text().strip() == "0"
    assert res["step0"]["train_frames"] == 4 and res["step0"]["held_frames"] == 2, res["step0"]
    assert res["stage1"]["held_near_straight_frames"] > 0 and all(s in res["stage1"]["clean"] for s in B2.SIDES)
    assert res["stage1"]["oddness_fp32"] <= 1e-5
    v = json.loads((out / "verdict_B2.json").read_text())
    assert v["verdict"] in ("GO", "NO-GO") and len(v["criteria"]) == 5
    ck = torch.load(out / "head_B2.pt", weights_only=True)
    assert ck["format"] == "visual_b2-v1" and ck["arm"] == "B2" and ck["symmetric"] is True
    assert len(ck["trunk_state_dict"]) == 174 and ck["trunk"]["unfrozen"] == "blocks 8-11 + norm"
    # adapter load from the private checkpoint, no trunk download
    cache = base / "cache"
    (cache / "weights" / "visual_b2").mkdir(parents=True)
    shutil.copy(out / "head_B2.pt", cache / "weights" / "visual_b2" / "head.pt")
    from adapters.base import make_adapter

    a = make_adapter("visual_b2", cache).open()
    s = a.single()
    assert s["state"] == "loaded" and s["poses"] == 8 and s["arm"] == "B2", s
    a.reset()
    grad = np.linspace(50, 200, 1024)[None, :, None].repeat(256, 0).repeat(3, 2).astype(np.uint8)
    frames = [{"cam_l0": grad[:, :272], "cam_f0": grad[:, 272:752], "cam_r0": grad[:, 752:]}]
    ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [4.0, 0.0], "acceleration": [0.0, 0.0]}
    p1, e1, _ = a.step(frames, ego)
    a.reset()
    p2, _, _ = a.step(frames, ego)
    assert torch.equal(p1.trajectory, p2.trajectory)
    inp = a.preprocess(frames, ego)
    assert set(inp) == {"stitch", "status"} and inp["status"].shape == (1, 8)
    # wrong format rejected
    bad = dict(ck)
    bad["arm"] = "D1v4"
    torch.save(bad, cache / "weights" / "visual_b2" / "bad.pt")
    os.environ["VISUAL_B2_HEAD"] = "bad.pt"
    try:
        make_adapter("visual_b2", cache).open()
        raise AssertionError("bad arm accepted")
    except RuntimeError:
        pass
    finally:
        os.environ.pop("VISUAL_B2_HEAD", None)
    print(f"  built kernel end to end on fake shards: status {res['status']}, budget {json.dumps(res['budget'])}, Stage 1 "
          f"{v['verdict']}, oddness {res['stage1']['oddness_fp32']:.1e}; adapter load + single() + reset() OK; bad arm rejected")


def test_metadata_download_and_early_stop():
    import tarfile

    base = Path(tempfile.mkdtemp())
    src = base / "src"
    (src / "openscene-v1.1" / "meta_datas" / "trainval").mkdir(parents=True)
    md = src / "openscene-v1.1" / "meta_datas" / "trainval"
    for i, lg in enumerate(T.LOGS):
        pickle.dump([{"log": lg, "i": i}], open(md / f"{lg}.pkl", "wb"))
    for i in range(5):  # trailing unwanted logs after all wanted ones
        pickle.dump([{"unwanted": i}], open(md / f"zz_unwanted_{i}.pkl", "wb"))
    tgz = base / "meta.tgz"
    with tarfile.open(tgz, "w:gz") as tf:
        tf.add(src / "openscene-v1.1", arcname="openscene-v1.1")
    old_tmp, old_url, old_open = T.TMP, T.META_URL, tarfile.open
    reads = {"members": 0}

    class Counting:
        def __init__(self, tf):
            self.tf = tf

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.tf.close()

        def __iter__(self):
            for m in self.tf:
                reads["members"] += 1
                yield m

        def extractfile(self, m):
            return self.tf.extractfile(m)

    try:
        T.TMP = base / "tmp"
        T.TMP.mkdir()
        T.META_URL = tgz.resolve().as_uri()
        tarfile.open = lambda *a, **k: Counting(old_open(*a, **k))
        kept = T.stream_metadata()
    finally:
        tarfile.open = old_open
        T.TMP, T.META_URL = old_tmp, old_url
    assert sorted(kept) == T.LOGS and all(kept[lg][0]["log"] == lg for lg in T.LOGS)
    assert len(list((base / "tmp" / "meta").glob("*.pkl"))) == 49
    assert not (base / "tmp" / "openscene_metadata_trainval.tgz").exists(), "temporary tgz not deleted"
    total = 1 + 1 + 49 + 5  # directory members + files (approx; counted below)
    with old_open(tgz, "r:gz") as tf:
        n_all = sum(1 for _ in tf)
    assert reads["members"] < n_all, (reads["members"], n_all)
    print(f"  stream_metadata: 49/49 wanted logs kept from a real .tgz via file:// URL, stopped after {reads['members']} of "
          f"{n_all} members (early break, no ReadError), temporary .tgz deleted")


def test_probe_grid_zero_mode():
    code = ("import sys, os; sys.path.insert(0, %r); os.environ['ROVER'] = 'visual_b2'; import probe_grid as p; print(p.ROVER)" % str(JOB))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=dict(os.environ, SETUP="v3"))
    assert r.returncode == 0 and "visual_b2" in r.stdout, r.stderr[-1000:]
    print("  probe_grid imports with ROVER=visual_b2")


if __name__ == "__main__":
    tests = [test_mirror_equivariance, test_real_trunk_equivariance_after_step, test_augmentation_equivariance,
             test_shared_augmentation_per_frame, test_unfreeze_groups, test_budget_sizing, test_stage1_verdict,
             test_existing_files_and_registry, test_kernel_build_is_current, test_metadata_download_and_early_stop, test_fake_shard_e2e_and_adapter, test_probe_grid_zero_mode]
    only = os.environ.get("B2_TESTS", "")
    for t in tests:
        if only and t.__name__ not in only.split(","):
            continue
        t()
        print("OK", t.__name__)
    print("done")
