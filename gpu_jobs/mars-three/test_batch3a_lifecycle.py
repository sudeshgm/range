#!/usr/bin/env python3
"""Stub lifecycle tests for the batch-3a adapters (loopdrive, hybriddrive_r50, fpd_drive, fastworld, momadv2, distilldrive).

Drives infer.py's real entry points (MODE=single, and SETUP=v3 MODE=mars STEPS=2) with a tiny stub model injected at
each adapter's load_model boundary, so setup/open/load ordering, preprocess, to_plan, single()'s return format and the
Mars controller loop are checked without real weights or network. setup()'s fetches (repo clone, pip deps, weights,
the VAD lib) are replaced by recorders. The stub returns a straight plan in each model's own output convention.

  /workspace/range-venv/bin/python3 gpu_jobs/mars-three/test_batch3a_lifecycle.py [rover ...]
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

JOB = Path(__file__).resolve().parent
ROVERS = ("loopdrive", "hybriddrive_r50", "fpd_drive", "fastworld", "momadv2", "distilldrive")
EVENTS: list[str] = []


def _straight(n: int, step: float, heading: bool):
    import torch
    rows = [[step * (i + 1), 0.0] + ([0.0] if heading else []) for i in range(n)]
    return torch.tensor([rows], dtype=torch.float32)


def stub_model():
    import torch

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def __call__(self, *a, **kw):
            return {"trajectory": _straight(8, 2.0, True)}
    return M().eval()


def install_stubs(rover: str) -> None:
    import importlib
    from pathlib import Path as P

    import torch

    import pinned_fetch

    mod = importlib.import_module(f"adapters.{rover}")
    from adapters.base import Adapter as _Base
    adapter_cls = next(c for c in vars(mod).values() if isinstance(c, type) and issubclass(c, _Base)
                       and c is not _Base and c.__module__ == mod.__name__)

    real_setup, real_load = adapter_cls.setup, adapter_cls.load

    def setup(self):
        EVENTS.append("setup")
        return real_setup(self)

    def load(self):
        EVENTS.append("load")
        assert "setup" in EVENTS, "load() ran before setup()"
        return real_load(self)

    adapter_cls.setup = setup
    adapter_cls.load = load

    def fake_repo(dest, *a, **kw):
        EVENTS.append("ensure_repo")
        return P(dest)

    pinned_fetch.ensure_repo = fake_repo
    if hasattr(mod, "ensure_repo"):
        mod.ensure_repo = lambda dest, *a, **kw: (EVENTS.append("ensure_repo"), P(dest))[1]
    if hasattr(mod, "ensure_weights"):
        def fake_weights(folder, *a, **kw):
            EVENTS.append("ensure_weights")
            files = sorted(q for q in Path(folder).rglob("*") if q.is_file())
            if not files:
                raise FileNotFoundError(f"no stub weight under {folder}")
            return files[0]
        mod.ensure_weights = fake_weights
    if hasattr(mod, "ensure_deps"):
        mod.ensure_deps = lambda deps_dir, *a, **kw: {}  # adapters store the returned dict in info, so it must be JSON-safe

    if rover in ("momadv2", "distilldrive"):
        import adapters.vad as V
        V.ensure_lib = lambda dest, *a, **kw: P(dest)

        class StubSD(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.p = torch.nn.Parameter(torch.zeros(1))

        def fake_load_model(*a, **kw):
            EVENTS.append("load_model")
            return StubSD().eval(), {"model": f"stub-{rover}"}

        n = 12 if rover == "momadv2" else 6

        def fake_forward(model, images, T_globals, timestamps, projection, cmd, *a, **kw):
            EVENTS.append("forward")
            # LiDAR frame: x right, y forward
            xy = torch.tensor([[[0.0, 1.5 * (i + 1)] for i in range(n)]], dtype=torch.float32)
            return xy, {"vad_command": "stub", "temporal": "replay"}

        mod.load_model = fake_load_model
        if hasattr(mod, "forward"):
            mod.forward = fake_forward
        else:  # distilldrive inherits SparseDriveAdapter, which calls adapters.sparsedrive.forward
            import adapters.sparsedrive as S
            S.forward = fake_forward
        return

    def fake_load_model(*a, **kw):
        EVENTS.append("load_model")
        if rover == "hybriddrive_r50":
            class BB(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.p = torch.nn.Parameter(torch.zeros(1))

                def forward(self, px):
                    class O:
                        hidden_states = (torch.zeros(px.shape[0], 4, 8),)
                    return O()

            class AH(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.p = torch.nn.Parameter(torch.zeros(1))

                def get_action(self, hidden, inputs):
                    return {"pred_traj": _straight(8, 2.0, True)}
            return {"backbone": BB().eval(), "action_head": AH().eval()}, {"model": "stub-hybriddrive"}
        return stub_model(), {"model": f"stub-{rover}"}

    mod.load_model = fake_load_model


def child(rover: str, mode: str) -> None:
    import atexit
    atexit.register(lambda: print("LIFECYCLE", " ".join(EVENTS), flush=True))
    sys.path.insert(0, str(Path.cwd().resolve()))
    install_stubs(rover)
    import infer
    infer.main()


def run_child(rover: str, mode: str, job: Path) -> tuple[int, str]:
    env = {k: v for k, v in os.environ.items() if k not in (
        "GOV", "MIRROR_AVG", "TOAD", "EGO_CF", "ORACLE_EDGES", "ROUTE_CMD", "SETUP", "STEPS")}
    env.update({"ROVER": rover, "MODE": mode, "CUDA_VISIBLE_DEVICES": ""})
    if mode == "mars":
        env.update({"STEPS": "2", "SETUP": "v3", "SAME_START": "1"})
    p = subprocess.run([sys.executable, str(job / Path(__file__).name), "--child", rover, mode], cwd=job,
                       env=env, capture_output=True, text=True, timeout=1800)
    return p.returncode, p.stdout + p.stderr


def main() -> None:
    rovers = sys.argv[1:] or list(ROVERS)
    sys.path.insert(0, str(JOB))
    import registry
    tmp = Path(tempfile.mkdtemp(prefix="batch3a_lifecycle_", dir=str(JOB.parents[1])))
    (tmp / "public").symlink_to(JOB.parent.parent / "public")
    job = tmp / "mars-three"
    shutil.copytree(JOB, job, ignore=shutil.ignore_patterns("cache", "out", "__pycache__"))
    (job / "out").mkdir()
    src_grid = JOB / "cache" / "mars"
    if src_grid.is_dir():
        shutil.copytree(src_grid, job / "cache" / "mars")
    for rover in ROVERS:
        for rel in registry.expected_files(rover):
            f = job / "cache" / "weights" / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"stub")
    failures = []
    try:
        for rover in rovers:
            for mode in ("single", "mars"):
                rc, log = run_child(rover, mode, job)
                ok = rc == 0
                detail = ""
                entry = None
                man = job / "out" / "manifest.json"
                if man.is_file():
                    for k, v in json.loads(man.read_text()).get("rovers", {}).items():
                        if k.startswith(rover):
                            entry = v
                ok = ok and isinstance(entry, dict) and entry.get("state") == "loaded"
                if mode == "single":
                    cmds = None
                    for t in (job / "out").glob("trace*.json"):
                        cars = json.loads(t.read_text()).get("cars", {})
                        for k, v in cars.items():
                            if k.startswith(rover):
                                cmds = v
                    cmd = (entry or {}).get("command")
                    ok = ok and cmds is not None and isinstance(cmd, list) and len(cmd) == 3
                    ok = ok and isinstance((entry or {}).get("trajectory"), list)
                    detail = f"state={(entry or {}).get('state')} command={cmd} trace={cmds is not None}"
                else:
                    files = sorted(f for f in (job / "out").glob("mars_*.json") if f.name.startswith(f"mars_{rover}"))
                    if files:
                        d = json.loads(files[-1].read_text())
                        calls = d.get("calls")
                        ncalls = len(calls) if isinstance(calls, list) else calls
                        detail = f"{files[-1].name} state={d.get('state')} calls={ncalls}"
                        ok = ok and d.get("state", "loaded") != "blocked"
                    else:
                        detail = "no mars json"
                    ok = ok and bool(files)
                life = [e for e in log.splitlines() if e.startswith("LIFECYCLE ")]
                detail += " " + (life[-1] if life else "no lifecycle line")
                seq = life[-1].split()[1:] if life else []
                ok = ok and "setup" in seq and "load" in seq and "load_model" in seq and seq.index("setup") < seq.index("load")
                print(f"{'OK  ' if ok else 'FAIL'} {rover} MODE={mode} rc={rc} {detail}", flush=True)
                if not ok:
                    failures.append((rover, mode))
                    print(log[-3000:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if failures:
        raise SystemExit(f"FAILED: {failures}")
    print(f"OK lifecycle: {len(rovers)} adapters x MODE=single + MODE=mars STEPS=2")


def _pytest_stub_single(rover: str) -> None:
    """pytest entry: stub MODE=single lifecycle for one rover (the stub MODE=mars STEPS=2 path needs the slow CPU
    ray-march renderer and is only run by the script's main())."""
    import pytest
    tmp = Path(tempfile.mkdtemp(prefix="batch3a_pytest_"))
    try:
        (tmp / "public").symlink_to(JOB.parent.parent / "public")
        job = tmp / "mars-three"
        shutil.copytree(JOB, job, ignore=shutil.ignore_patterns("cache", "out", "__pycache__"))
        (job / "out").mkdir()
        for rel in (f"{rover}/stub.bin",):
            f = job / "cache" / "weights" / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"stub")
        rc, log = run_child(rover, "single", job)
        entry = json.loads((job / "out" / "manifest.json").read_text()).get("rovers", {}).get(rover) if (job / "out" / "manifest.json").is_file() else None
        life = [e for e in log.splitlines() if e.startswith("LIFECYCLE ")]
        seq = life[-1].split()[1:] if life else []
        ok = (rc == 0 and isinstance(entry, dict) and entry.get("state") == "loaded"
              and isinstance(entry.get("command"), list) and len(entry["command"]) == 3
              and any(k.startswith(rover) for t in (job / "out").glob("trace*.json")
                      for k in json.loads(t.read_text()).get("cars", {}))
              and "setup" in seq and "load" in seq and "load_model" in seq and seq.index("setup") < seq.index("load"))
        if not ok:
            pytest.fail(f"{rover} stub MODE=single rc={rc} entry={entry} lifecycle={seq}\n{log[-3000:]}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_loopdrive_stub_single():
    _pytest_stub_single("loopdrive")


def test_hybriddrive_r50_stub_single():
    _pytest_stub_single("hybriddrive_r50")


def test_fpd_drive_stub_single():
    _pytest_stub_single("fpd_drive")


def test_fastworld_stub_single():
    _pytest_stub_single("fastworld")


def test_momadv2_stub_single():
    _pytest_stub_single("momadv2")


def test_distilldrive_stub_single():
    _pytest_stub_single("distilldrive")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3])
    else:
        main()
