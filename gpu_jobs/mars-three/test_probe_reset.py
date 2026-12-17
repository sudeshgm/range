#!/usr/bin/env python3
"""CPU tests of the per-point reset in probe_grid.py (adapters/base.py Adapter.reset, adapters/heading_mem.py reset).

  1. base reset() is a no-op: every adapter class inherits it unless it overrides it, calling it leaves the adapter's attributes
     unchanged, and probe_grid.py calls adapter.reset() before each point.
  2. heading_mem_d1 reset() clears the heading memory: after reset the next call is a command onset (t = 0, reset flag), the same as
     a fresh adapter.
  3. probing heading_mem_d1 twice at the same point, reached in different orders (after other points with other commands), gives the
     same plan: the real probe_grid.py on the Hellas scene (SETUP=v3), the trained D1 head when present, else a random head.
Runs probe_grid in this process with a temporary output tag and removes what it wrote; nothing is downloaded.
"""
from __future__ import annotations

import importlib
import inspect
import os
import pkgutil
import shutil
import sys
import tempfile
from pathlib import Path

JOB = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB))
os.environ.setdefault("SETUP", "v3")

import torch  # noqa: E402

import heading_mem_model as HM  # noqa: E402
import registry  # noqa: E402
from adapters import base  # noqa: E402

TRAINED_HEAD = Path("/workspace/gpubot/d1-heading-mem-gonogo/kout_v2/head_D1.pt")
PLAN_KEYS = ("plan_h1_ego_deg", "plan_h1_rel_road_deg", "plan_y1_m", "plan_x1_m", "arc2s_m", "plan_h2_deg",
             "kappa_mean_deg_per_m", "kappa_peak_deg_per_m", "plan_x4_m", "plan_y4_m", "plan_h4_deg")


def adapter_classes() -> dict:
    import adapters

    out = {}
    for m in pkgutil.iter_modules(adapters.__path__):
        try:
            mod = importlib.import_module(f"adapters.{m.name}")
        except Exception:  # noqa: BLE001  optional dependencies of some rovers
            continue
        for name, obj in inspect.getmembers(mod, inspect.isclass):
            if issubclass(obj, base.Adapter) and obj is not base.Adapter and obj.__module__ == mod.__name__:
                out[f"{m.name}.{name}"] = obj
    return out


def test_base_reset_is_noop():
    a = base.Adapter.__new__(base.Adapter)
    a.spec, a.rover, a.cache, a.info, a.model, a.forwards, a.device = None, "x", Path("."), {"k": 1}, object(), 3, "cpu"
    before = dict(a.__dict__)
    assert base.Adapter.reset(a) is None and a.__dict__ == before
    classes = adapter_classes()
    overrides = sorted(k for k, c in classes.items() if "reset" in c.__dict__)
    assert overrides == ["heading_mem.HeadingMemAdapter", "heading_mem_v3.HeadingMemV3Adapter", "heading_mem_v31.HeadingMemV31Adapter"], overrides
    src = (JOB / "probe_grid.py").read_text()
    body = src[src.index("def run_point("):]
    assert body.index("adapter.reset()") < body.index("adapter.step(") and body.index("adapter.reset()") < body.index("mirror(")
    print(f"  base reset() no-op; {len(classes)} adapter classes, only heading_mem overrides reset; probe_grid resets before each point")


def _frames():
    import numpy as np

    g = np.linspace(30, 220, 480, dtype=np.float64)[None, :, None]
    img = lambda w: np.repeat(np.repeat(g[:, :w], 256, 0), 3, 2).astype(np.uint8)
    return [{"cam_l0": img(272), "cam_f0": img(480), "cam_r0": img(272)}]


def _ego(cmd):
    return {"command": list(cmd), "velocity": [3.0, 0.0], "acceleration": [0.0, 0.0],
            "can_bus_frames": [{"yaw_rate": 0.05}], "history": [[0, 0, 0]] * 4}


def _head_cache() -> tuple[Path, str]:
    cache = Path(tempfile.mkdtemp())
    (cache / "weights" / "heading_mem_d1").mkdir(parents=True)
    trunk_src = JOB / "cache" / "weights" / "mirror_tied" / "vit_small_patch14_dinov2.lvd142m.safetensors"
    (cache / "weights" / "mirror_tied").mkdir(parents=True)
    os.symlink(trunk_src.resolve(), cache / "weights" / "mirror_tied" / trunk_src.name)
    if TRAINED_HEAD.is_file():
        shutil.copy(TRAINED_HEAD, cache / "weights" / "heading_mem_d1" / "head.pt")
        return cache, "trained D1 head"
    torch.manual_seed(0)
    head = HM.HMHead()
    torch.save({"format": "heading_mem_d1-v1", "state_dict": head.state_dict(), "symmetric": True, "arm": "test",
                "trunk": {"sha256": base.registry.get("mirror_tied").weights[0].known_sha256 and
                          dict(base.registry.get("mirror_tied").weights[0].known_sha256)[
                              base.registry.get("mirror_tied").weights[0].files[0]]}},
               cache / "weights" / "heading_mem_d1" / "head.pt")
    return cache, "random head"


def test_heading_mem_reset_is_onset():
    if not (JOB / "cache" / "weights" / "mirror_tied" / "vit_small_patch14_dinov2.lvd142m.safetensors").exists():
        print("  SKIP: trunk file absent")
        return
    cache, which = _head_cache()
    S, R = [0, 1, 0, 0], [0, 0, 1, 0]
    a = base.make_adapter("heading_mem_d1", cache).open()
    fresh = base.make_adapter("heading_mem_d1", cache).open()
    for cmd in (S, S, R, R, R):
        a.step(_frames(), _ego(cmd))
    assert a.mem.t > 0
    a.reset()
    assert a.mem.cmd is None and a.mem.t == 0.0 and a.mem.calls == 0
    # the designer's point: clearing the state but NOT cmd would integrate one step on an unchanged command
    b = base.make_adapter("heading_mem_d1", cache).open()
    for cmd in (R, R, R):
        b.step(_frames(), _ego(cmd))
    b.mem.reset()  # state cleared, cmd kept
    _, eb, _ = b.step(_frames(), _ego(R))
    assert eb["heading_mem"]["t_since_onset_s"] > 0.0
    p1, e1, _ = a.step(_frames(), _ego(R))
    p0, e0, _ = fresh.step(_frames(), _ego(R))
    assert e1["heading_mem"]["reset"] is True and e1["heading_mem"]["t_since_onset_s"] == 0.0
    assert torch.equal(p1.trajectory, p0.trajectory), (p1.trajectory - p0.trajectory).abs().max()
    print(f"  heading_mem_d1 reset ({which}): next call is a command onset (t = 0), plan bit-identical to a fresh adapter")


def _probe(tag: str, axes: dict) -> list[dict]:
    return _probe_full(tag, axes)[0]


def _probe_full(tag: str, axes: dict) -> tuple[list[dict], dict, Path]:
    import json

    env = {"SETUP": "v3", "ROVER": "heading_mem_d1", "PROBE_PRESET": "full", "PROBE_TAG": tag, **axes}
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    argv = sys.argv
    sys.argv = ["probe_grid.py"]
    try:
        import probe_grid

        importlib.reload(probe_grid)
        probe_grid.main()
        folder = JOB / "out" / "probe_grid_heading_mem_d1"
        suffix = f"_mem{env['PROBE_MEM_MODE']}" if env.get("PROBE_MEM_MODE") else ""
        js = json.loads((folder / f"{tag}{suffix}.json").read_text())
        return js["rows"], js["meta"], folder / f"{tag}{suffix}.json"
    finally:
        sys.argv = argv
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _cleanup(tag_prefix: str):
    folder = JOB / "out" / "probe_grid_heading_mem_d1"
    for f in folder.glob(f"{tag_prefix}*"):
        f.unlink()
    if folder.is_dir() and not any(folder.iterdir()):
        folder.rmdir()


def _place_head() -> tuple[Path, bool, str]:
    d = JOB / "cache" / "weights" / "heading_mem_d1"
    hp = d / "head.pt"
    if hp.is_file():
        return hp, False, "head already in place"
    cache, which = _head_cache()
    d.mkdir(parents=True)
    shutil.copy(cache / "weights" / "heading_mem_d1" / "head.pt", hp)
    return hp, True, which


def test_probe_order_independent():
    if not (JOB / "cache" / "weights" / "mirror_tied" / "vit_small_patch14_dinov2.lvd142m.safetensors").exists():
        print("  SKIP: trunk file absent")
        return
    hp, placed, which = _place_head()
    prefix = f"resettest_{os.getpid()}"
    try:
        # order A: the grid order (grouped by pose). Target point T = (s 100, lat 0, head 0, STRAIGHT) is reached after
        # STRAIGHT / RIGHT points at s 40 and the RIGHT point at its own pose.
        rows_a = _probe(prefix + "_a", {"PROBE_S": "40,100", "PROBE_LAT": "0", "PROBE_HEAD": "0", "PROBE_V": "4",
                                         "PROBE_CMD": "STRAIGHT,RIGHT"})
        # order B: T is the very first point (fresh adapter), then other poses and commands
        rows_b = _probe(prefix + "_b", {"PROBE_S": "100", "PROBE_LAT": "0", "PROBE_HEAD": "0", "PROBE_V": "4",
                                         "PROBE_CMD": "STRAIGHT"})
        rows_c = _probe(prefix + "_c", {"PROBE_S": "100,200", "PROBE_LAT": "0,3", "PROBE_HEAD": "0,-5", "PROBE_V": "4",
                                         "PROBE_CMD": "STRAIGHT,RIGHT"})
    finally:
        _cleanup(prefix)
        if placed:
            hp.unlink()
            if hp.parent.is_dir() and not any(hp.parent.iterdir()):
                hp.parent.rmdir()
    T = (100.0, 0.0, 0.0, "STRAIGHT", 4.0)
    pick = lambda rows: [r for r in rows if (r["s_req"], r["lat_req"], r["head_deg"], r["cmd"], r["v"]) == T]
    ta, tb, tc = pick(rows_a), pick(rows_b), pick(rows_c)
    assert len(ta) == len(tb) == len(tc) == 1
    ia = [ (r["s_req"], r["lat_req"], r["head_deg"], r["cmd"]) for r in rows_a ].index(T[:4])
    assert ia > 0, "order A must reach T after other points"
    for other, name in ((tb[0], "B (T first)"), (tc[0], "C (other poses)")):
        for k in PLAN_KEYS:
            assert ta[0][k] == other[k], (name, k, ta[0][k], other[k])
    print(f"  probe heading_mem_d1 ({which}): T={T} plan identical in order A (position {ia + 1}/{len(rows_a)}), B (first) and C; "
          f"h1 {ta[0]['plan_h1_ego_deg']:.4f} deg, y4 {ta[0]['plan_y4_m']:.4f} m")


def _plan_tuple(r):
    return tuple(r[k] for k in PLAN_KEYS)


def test_mem_modes_and_injected_sign():
    """PROBE_MEM_MODE zero = default (reset to onset); injected = onset memory moved by (head, lat), left +. At head 0 / lat 0 the
    injected memory is the onset memory, so injected == zero == default there; at +lat / +head vs -lat / -head the plans differ in
    the restoring direction."""
    if not (JOB / "cache" / "weights" / "mirror_tied" / "vit_small_patch14_dinov2.lvd142m.safetensors").exists():
        print("  SKIP: trunk file absent")
        return
    import math

    hp, placed, which = _place_head()
    prefix = f"resettest_{os.getpid()}_m"
    common = {"PROBE_S": "100", "PROBE_V": "4", "PROBE_CMD": "STRAIGHT"}
    out = {}
    try:
        for mode in ("", "zero", "injected"):
            rows, meta, folder = _probe_full(prefix + (mode or "default"),
                                             {**common, "PROBE_LAT": "-3,0,3", "PROBE_HEAD": "-10,0,10", "PROBE_MEM_MODE": mode})
            out[mode] = {(r["lat_req"], r["head_deg"]): r for r in rows}
            if mode:
                assert meta["mem_mode"] == mode and folder.name == f"{prefix}{mode}_mem{mode}.json", (mode, meta.get("mem_mode"))
            else:
                assert "mem_mode" not in meta
    finally:
        _cleanup(prefix)
        if placed:
            hp.unlink()
            if hp.parent.is_dir() and not any(hp.parent.iterdir()):
                hp.parent.rmdir()
    for k in out[""]:
        assert _plan_tuple(out[""][k]) == _plan_tuple(out["zero"][k]), ("zero != default", k)
    assert _plan_tuple(out[""][(0.0, 0.0)]) == _plan_tuple(out["injected"][(0.0, 0.0)]), "injected at 0/0 must equal onset"
    diffs = {k: out["injected"][k]["plan_y4_m"] - out["zero"][k]["plan_y4_m"] for k in out["zero"]}
    assert any(abs(v) > 1e-6 for k, v in diffs.items() if k != (0.0, 0.0)), diffs
    # sign convention, checked on the memory itself: + head / + lat (left) -> memory heading change > 0 and position left of onset
    a_raw = HM.perturb_raw(torch.zeros(1, 5, dtype=torch.float64), torch.tensor([math.radians(10.0)], dtype=torch.float64),
                           torch.tensor([3.0], dtype=torch.float64))[0]
    n_raw = HM.perturb_raw(torch.zeros(1, 5, dtype=torch.float64), torch.tensor([math.radians(-10.0)], dtype=torch.float64),
                           torch.tensor([-3.0], dtype=torch.float64))[0]
    assert a_raw[0] > 0 and a_raw[2] > 0 and n_raw[0] < 0 and n_raw[2] < 0, (a_raw, n_raw)
    src = (JOB / "probe_grid.py").read_text()
    assert 'adapter.inject_memory(math.radians(float(p["head"])), float(p["lat"]))' in src
    # through the adapter: reset + inject, then one call -> the logged memory carries the injected pose, left +
    cache, _ = _head_cache()
    a = base.make_adapter("heading_mem_d1", cache).open()
    S = [0, 1, 0, 0]
    got = {}
    for head, lat in ((10.0, 3.0), (-10.0, -3.0), (0.0, 0.0)):
        a.reset()
        a.inject_memory(math.radians(head), lat)
        _, e, _ = a.step(_frames(), _ego(S))
        hm = e["heading_mem"]
        got[(head, lat)] = hm
        assert hm["reset"] is True and hm["t_since_onset_s"] == 0.0 and hm["probe_injected"] == {"dyaw_deg": head, "dlat_m": lat}
    pos, neg, zer = got[(10.0, 3.0)], got[(-10.0, -3.0)], got[(0.0, 0.0)]
    assert pos["heading_change_deg"] > 0 and pos["lateral_offset_m"] > 0, pos
    assert neg["heading_change_deg"] < 0 and neg["lateral_offset_m"] < 0, neg
    assert zer["heading_change_deg"] == 0 and zer["lateral_offset_m"] == 0, zer
    a.reset()
    _, e, _ = a.step(_frames(), _ego(S))
    assert "probe_injected" not in e["heading_mem"] and a.probe_inject is None  # injection is one-shot
    print(f"  adapter injected memory: +10 deg/+3 m -> heading change {pos['heading_change_deg']:+.2f} deg, lateral "
          f"{pos['lateral_offset_m']:+.3f} m; -10 deg/-3 m -> {neg['heading_change_deg']:+.2f} deg, {neg['lateral_offset_m']:+.3f} m "
          "(left +)")
    print(f"  PROBE_MEM_MODE ({which}): zero == default at all {len(out[''])} points; injected == onset at lat 0 / head 0; "
          f"injected - zero plan_y4 (m): " + ", ".join(f"lat{k[0]:+g}/head{k[1]:+g}: {v:+.3f}" for k, v in sorted(diffs.items())))


if __name__ == "__main__":
    tests = [t for t in [test_base_reset_is_noop, test_heading_mem_reset_is_onset, test_probe_order_independent,
                         test_mem_modes_and_injected_sign] if t.__name__ in os.environ.get("PROBE_RESET_TESTS", "").split(",")
             or not os.environ.get("PROBE_RESET_TESTS")]
    for t in tests:
        t()
        print("OK", t.__name__)
    print(f"OK {len(tests)} tests")
