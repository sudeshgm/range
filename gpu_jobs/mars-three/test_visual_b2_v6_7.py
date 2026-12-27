#!/usr/bin/env python3
"""CPU tests for Visual-Only B2 v6.7 (zero training: head_B2v6_6.pt weights, checkpoint metadata input_zoom 1.30 -> 1.00;
Idea Creator r13_visual_b2_v6_7_20261227.md). Run: /workspace/rcb25-b2-data/bench-venv/bin/python test_visual_b2_v6_7.py
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
for _p in (JOB, JOB / "adapters"):
    sys.path.insert(0, str(_p))

PY = sys.executable
V67 = JOB / "kaggle_b2_v6" / "kernel_v67"
SRC66 = Path("/workspace/gpubot/b2-v6-6/train/kout/head_B2v6_6.pt")
SRC66_SHA = "8ae0c9c4eece73919e6fffd50cc2581506f25e5d47cfe4b96fd94a0aec87132f"
HEAD67 = Path("/workspace/gpubot/b2-v6-7/head_B2v6_7.pt")
PROBE66 = Path("/workspace/gpubot/b2-v6-6/stage2-probe/kout/full_memzero.json")
KINK66 = Path("/workspace/gpubot/b2-v6-6/stage2-probe/kink_guard_B2v6_6_post.json")
torch.set_num_threads(2)


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _variant(src: Path, dst: Path, **meta):
    ck = torch.load(src, map_location="cpu", weights_only=True)
    ck.update(meta)
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, dst)
    return dst


def _adapter(path: Path, cache: Path):
    from adapters.base import make_adapter
    (cache / "weights" / "visual_b2").mkdir(parents=True, exist_ok=True)
    shutil.copy(path, cache / "weights" / "visual_b2" / "head.pt")
    os.environ.pop("VISUAL_B2_HEAD", None)
    ad = make_adapter("visual_b2", cache)
    ad.open()
    ad.model.cpu().float().eval()
    return ad


def _frames(seed=0):
    rng = np.random.default_rng(seed)
    return {"cam_l0": rng.integers(0, 256, (256, 272, 3), dtype=np.uint8),
            "cam_f0": rng.integers(0, 256, (256, 480, 3), dtype=np.uint8),
            "cam_r0": rng.integers(0, 256, (256, 272, 3), dtype=np.uint8)}


def _plan(ad, fr, cmd=(0, 1, 0, 0), v=4.0):
    inp = ad.preprocess([fr], {"command": list(cmd), "velocity": [v, 0.0], "acceleration": [0.0, 0.0]})
    p, _ = ad.forward(inp)
    return inp["stitch"], p


def test_v67_scripts_parse_and_kink_copy():
    for f in ("make_head_v67.py", "cpu_precheck_v67.py", "gates_v67.py", "kink_post_v67.py"):
        ast.parse((V67 / f).read_text())
    a = (V67 / "kink_post_v67.py").read_text().splitlines()
    b = (JOB / "kaggle_b2_v6" / "kernel_v66" / "kink_post_v66.py").read_text().splitlines()
    assert a[1:] == b, "kink_post_v67.py must be kink_post_v66.py verbatim (plus one header comment)"
    print("  kernel_v67 scripts parse; kink_post_v67.py == kink_post_v66.py verbatim")


def test_v67_centered_zoom_identity_and_z130_unchanged():
    import visual_b2_model as B2
    g = torch.Generator().manual_seed(3)
    st = torch.rand(1, 3, 256, 1024, generator=g)
    out = B2.centered_zoom_stitch(st, 1.0)
    assert out is st and torch.equal(out, st)
    z13 = B2.centered_zoom_stitch(st, 1.30)
    assert not torch.equal(z13, st)
    # the model function is unchanged vs HEAD (only the adapter loader changed)
    repo = JOB.parent.parent
    r = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", "gpu_jobs/mars-three/visual_b2_model.py"])
    assert r.returncode == 0
    print("  centered_zoom_stitch(st, 1.0) is the input itself (bit-identical); Z 1.30 still zooms; visual_b2_model.py unchanged")


def test_v67_loader_accepts_1_00_rejects_others():
    if not SRC66.is_file():
        print("  SKIP loader test: head_B2v6_6.pt not present")
        return
    assert _sha(SRC66) == SRC66_SHA
    base = Path(tempfile.mkdtemp(prefix="b2v67_ld_", dir="/tmp"))
    import visual_b2 as VB
    assert VB.INPUT_ZOOM_V67 == 1.00
    ad66 = _adapter(SRC66, base / "c66")
    assert ad66.input_zoom == 1.30 and ad66.info["format"] == "visual_b2-v6"
    h67 = _variant(SRC66, base / "h67.pt", input_zoom=1.00)
    ad67 = _adapter(h67, base / "c67")
    assert ad67.info["format"] == "visual_b2-v6" and ad67.info["arm"] == "B2v6"
    assert ad67.input_zoom == 1.00 and ad67.info["input_zoom"] == 1.00 and ad67.model.mask_accel is True
    rejected = []
    for i, (fmt, arm, z) in enumerate([("visual_b2-v6", "B2v6", 1.15), ("visual_b2-v6", "B2v6", 2.0),
                                       ("visual_b2-v6", "B2v6", 1.45), ("visual_b2-v5", "B2v5", 1.00),
                                       ("visual_b2-v4", "B2v4", 1.00), ("visual_b2-v7", "B2v7", 1.00)]):
        p = _variant(SRC66, base / f"bad{i}.pt", format=fmt, arm=arm, input_zoom=z)
        try:
            _adapter(p, base / f"cbad{i}")
        except RuntimeError as e:
            assert "input_zoom" in str(e), str(e)
            rejected.append((fmt, z))
        else:
            raise AssertionError(f"loader accepted {fmt}/{arm} input_zoom {z}")
    # zoom 1.00 passes the stitch unchanged: adapter input to the trunk equals the un-zoomed stitch
    import mirror_tied_model as MT
    fr = _frames(1)
    st, p67 = _plan(ad67, fr)
    seen = {}
    orig = MT.stitch_to_trunk_input

    def spy(x):
        seen["st"] = x.clone()
        return orig(x)
    MT.stitch_to_trunk_input = spy
    try:
        _plan(ad67, fr)
        st67 = seen["st"]
        _plan(ad66, fr)
        st66 = seen["st"]
    finally:
        MT.stitch_to_trunk_input = orig
    assert torch.equal(st67, st), "zoom 1.00 must feed the unchanged stitch"
    import visual_b2_model as B2
    assert torch.equal(st66, B2.centered_zoom_stitch(st, 1.30)), "Z 1.30 path must be unchanged"
    assert not torch.equal(p67, _plan(ad66, fr)[1])
    # same weights at Z 1.30 through the v6.7 loader: identical plan to the original v6.6 checkpoint
    h67_130 = _variant(h67, base / "h67_130.pt", input_zoom=1.30)
    ad = _adapter(h67_130, base / "c67_130")
    assert ad.input_zoom == 1.30 and torch.equal(_plan(ad, fr)[1], _plan(ad66, fr)[1])
    print(f"  loader: v6/B2v6 accepts 1.00 and 1.30; rejected {rejected}; Z 1.00 stitch unchanged; Z 1.30 bit-identical to v6.6")


def test_v67_make_head_zero_tensor_diff():
    if not SRC66.is_file():
        print("  SKIP make_head test: head_B2v6_6.pt not present")
        return
    base = Path(tempfile.mkdtemp(prefix="b2v67_mk_", dir="/tmp"))
    dst = base / "head_B2v6_7.pt"
    r = subprocess.run([PY, str(V67 / "make_head_v67.py"), "--src", str(SRC66), "--dst", str(dst),
                        "--sums", str(base / "SHA256SUMS.txt")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    a = torch.load(SRC66, map_location="cpu", weights_only=True)
    b = torch.load(dst, map_location="cpu", weights_only=True)
    for grp in ("state_dict", "trunk_state_dict"):
        assert set(a[grp]) == set(b[grp])
        assert all(torch.equal(a[grp][k], b[grp][k]) and a[grp][k].dtype == b[grp][k].dtype for k in a[grp]), grp
    diff = {k for k in set(a) | set(b) if k not in ("state_dict", "trunk_state_dict") and a.get(k) != b.get(k)}
    assert diff == {"input_zoom"} and b["input_zoom"] == 1.0 and a["input_zoom"] == 1.3, diff
    assert (base / "SHA256SUMS.txt").read_text().split()[0] == _sha(dst)
    if HEAD67.is_file():
        assert _sha(HEAD67) == _sha(dst), "private head_B2v6_7.pt differs from a fresh rebuild"
    bad = base / "bad_src.pt"
    _variant(SRC66, bad, ablation="x")
    r2 = subprocess.run([PY, str(V67 / "make_head_v67.py"), "--src", str(bad), "--dst", str(base / "x.pt")],
                        capture_output=True, text=True)
    assert r2.returncode == 2 and not (base / "x.pt").exists()
    print(f"  make_head_v67: 0/46 head + 0/174 trunk tensor diffs, only input_zoom changed; sha256 {_sha(dst)}; wrong source refused")


def _gates(probe: Path, kink: Path, pre: Path | None, work: Path):
    d = Path(tempfile.mkdtemp(prefix="g_", dir=work))
    shutil.copy(probe, d / "full_memzero.json")
    args = [PY, str(V67 / "gates_v67.py"), str(d), str(kink)] + ([str(pre)] if pre else [])
    r = subprocess.run(args, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return json.loads((d / "gates_b2v67_stage2.json").read_text())


def test_v67_gates_strict_7_of_7():
    if not (PROBE66.is_file() and KINK66.is_file()):
        print("  SKIP gates test: v6.6 Stage 2 probe output not present")
        return
    work = Path(tempfile.mkdtemp(prefix="b2v67_g_", dir="/tmp"))
    pre_pass = work / "pre_pass.json"
    pre_pass.write_text(json.dumps({"verdict": "PASS"}))
    pre_fail = work / "pre_fail.json"
    pre_fail.write_text(json.dumps({"verdict": "FAIL"}))
    rows = json.loads(PROBE66.read_text())

    def mod(fn, name):
        d = json.loads(json.dumps(rows))
        for r in d["rows"]:
            fn(r)
        p = work / name
        p.write_text(json.dumps(d))
        return p

    # v6.6 probe: gate 4 fails (median |kap/road| 1.9472) -> no launch under the strict v6.7 rule
    g = _gates(PROBE66, KINK66, pre_pass, work)
    assert g["gates"]["g4_straight"]["pass"] is False and g["launch_ok"] is False and "g4_straight" in g["failed_gates"]
    assert g["n_pass"] == 6
    h = g["diagnostic_head_minus10_h1_ego_deg"]
    assert [x[0] for x in h] == [40.0, 100.0, 200.0, 350.0, 450.0, 540.0]
    assert abs(h[0][1] - (-2.0306)) < 1e-3, h
    assert abs(g["diagnostic_lat_slope_mean"] - (-0.0345)) < 1e-3

    # make gate 4 pass by scaling STRAIGHT v4 kappa so s40, s450 and the median ratio meet the targets
    stations = [40.0, 100.0, 200.0, 350.0, 450.0, 540.0]

    def fix_g4(r):
        if r["cmd"] == "STRAIGHT" and float(r["v"]) == 4.0 and float(r["lat_req"]) == 0.0 and float(r["head_deg"]) == 0.0:
            r["kappa_mean_deg_per_m"] = 0.9 * float(r["road_kappa_deg_per_m"])
    good = mod(fix_g4, "good.json")
    g = _gates(good, KINK66, pre_pass, work)
    assert g["gates"]["g4_straight"]["pass"] is True, g["gates"]["g4_straight"]
    assert g["all_7_pass"] is True and g["launch_ok"] is True, g["failed_gates"]
    # pre-check FAIL or missing -> no launch
    assert _gates(good, KINK66, pre_fail, work)["launch_ok"] is False
    assert _gates(good, KINK66, None, work)["launch_ok"] is False

    # gate 4 median ratio 1.50 (> 1.45) but <= 1.86: v6.6 would have allowed it, v6.7 must not
    def mid(r):
        if r["cmd"] == "STRAIGHT" and float(r["v"]) == 4.0 and float(r["lat_req"]) == 0.0 and float(r["head_deg"]) == 0.0:
            s = float(r["s_req"])
            f = 0.9 if s in (40.0, 450.0) else 1.6
            r["kappa_mean_deg_per_m"] = f * float(r["road_kappa_deg_per_m"])
    gm = _gates(mod(mid, "mid.json"), KINK66, pre_pass, work)
    assert gm["gates"]["g4_straight"]["values"]["median_ratio"] > 1.45
    assert gm["gates"]["g4_straight"]["pass"] is False and gm["launch_ok"] is False

    # gate 4 s40 above 1.05
    def s40(r):
        fix_g4(r)
        if r["cmd"] == "STRAIGHT" and float(r["v"]) == 4.0 and float(r["lat_req"]) == 0.0 and float(r["head_deg"]) == 0.0 \
                and float(r["s_req"]) == 40.0:
            r["kappa_mean_deg_per_m"] = -1.10
    assert _gates(mod(s40, "s40.json"), KINK66, pre_pass, work)["launch_ok"] is False

    # gate 6: v4 arc ratio below 0.95
    def slow(r):
        fix_g4(r)
        if float(r["v"]) == 4.0:
            r["arc2s_m"] = 0.9 * 2.0 * 4.0
    gs = _gates(mod(slow, "slow.json"), KINK66, pre_pass, work)
    assert gs["gates"]["g6_speed"]["pass"] is False and gs["launch_ok"] is False
    # gate 6: v6 x4 ratio below 0.80 (longer-plan check still bounded below)
    def slow6(r):
        fix_g4(r)
        if float(r["v"]) == 6.0:
            r["plan_x4_m"] = 0.75 * 4.0 * 6.0
    gs6 = _gates(mod(slow6, "slow6.json"), KINK66, pre_pass, work)
    assert gs6["gates"]["g6_speed"]["pass"] is False and gs6["launch_ok"] is False

    # gate 7 kink above 1.80
    k = json.loads(KINK66.read_text())
    k["stage2_kink_guard"]["RIGHT"]["median"] = 1.9
    kp = work / "kink_bad.json"
    kp.write_text(json.dumps(k))
    gk = _gates(good, kp, pre_pass, work)
    assert gk["gates"]["g7_kink"]["pass"] is False and gk["launch_ok"] is False
    print("  gates_v67: v6.6 probe 6/7 -> launch_ok False; synthetic 7/7 + precheck PASS -> True; precheck FAIL/missing, "
          "gate 4 median 1.6, s40 1.10, gate 6 v4/v6 and gate 7 failures -> False; head -10 diagnostic matches spec")


if __name__ == "__main__":
    order = ["test_v67_scripts_parse_and_kink_copy", "test_v67_centered_zoom_identity_and_z130_unchanged",
             "test_v67_loader_accepts_1_00_rejects_others", "test_v67_make_head_zero_tensor_diff",
             "test_v67_gates_strict_7_of_7"]
    fails = 0
    for name in order:
        print(name, flush=True)
        try:
            globals()[name]()
            print("  PASS", flush=True)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            fails += 1
            print("  FAIL", repr(e), flush=True)
    print(f"{len(order) - fails}/{len(order)} passed")
    raise SystemExit(1 if fails else 0)
