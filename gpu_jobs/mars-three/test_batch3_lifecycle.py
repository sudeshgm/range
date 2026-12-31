#!/usr/bin/env python3
"""Lifecycle & controller-probe tests for Batch-3 outside adapters: latent_wam, vavam_b, nord, minddriver.

Runs the real infer.py (MODE=single and SETUP=v3 MODE=mars STEPS=2 SAME_START=1) on CPU with CUDA hidden
and stubbed model bundles so every adapter's setup() -> load() -> preprocess() -> forward() -> to_plan()
-> tracking.path_action() -> plant_action() path is exercised end-to-end.
"""

from __future__ import annotations

import concurrent.futures
import importlib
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
ROVERS = ("latent_wam", "vavam_b", "nord", "minddriver")
EVENTS: list[str] = []


def stub_bundle(rover: str) -> tuple[dict, dict]:
    if rover == "latent_wam":
        class _StubLW(torch.nn.Module):
            def predict(self, images, ego_status):
                B = images.shape[0]
                t = torch.zeros((B, 8, 3), dtype=torch.float32)
                t[:, :, 0] = torch.arange(1, 9, dtype=torch.float32) * 3.5
                return {"trajectory": t}

            def forward(self, feats):
                B = feats["images"].shape[0]
                t = torch.zeros((B, 8, 3), dtype=torch.float32)
                t[:, :, 0] = torch.arange(1, 9, dtype=torch.float32) * 3.5
                return {"trajectory": t}
        return {"model": _StubLW(), "device": "cpu", "cfg": None}, {"model": "stub_latent_wam", "device": "cpu"}

    if rover == "vavam_b":
        class _StubTok:
            def __call__(self, x):
                return torch.zeros((x.shape[0], 18, 32), dtype=torch.long)
        class _StubVam:
            def __call__(self, visual_tokens, cmd, dtype):
                t = torch.zeros((1, 1, 6, 2), dtype=torch.float32)
                t[0, 0, :, 0] = torch.arange(1, 7, dtype=torch.float32) * 3.5
                return t
        return {
            "image_tokenizer": _StubTok(),
            "vam": _StubVam(),
            "device": "cpu",
            "dtype": torch.float32,
            "context_length": 8,
            "prev_frames": None,
            "step_idx": 0,
        }, {"model": "stub_vavam_b", "device": "cpu"}

    if rover == "nord":
        class _StubProc:
            def apply_chat_template(self, messages, **kw):
                return "stub_prompt"
            def __call__(self, text, images, **kw):
                return {"input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long)}
            def batch_decode(self, ids, **kw):
                return ["TRAJ_0001 TRAJ_0002 TRAJ_0003 TRAJ_0004 TRAJ_0005 TRAJ_0006 TRAJ_0007 TRAJ_0008"]
        class _StubModel:
            def generate(self, **kw):
                return torch.tensor([[1, 2, 3, 10, 11]], dtype=torch.long)
        class _StubKDisc:
            def encode(self, traj_10hz):
                return [1, 2, 3]
            def decode(self, token_ids):
                poses = np.zeros((40, 3), dtype=np.float32)
                poses[:, 0] = np.linspace(0.7, 28.0, 40)
                return poses
        return {
            "model": _StubModel(),
            "processor": _StubProc(),
            "kdisc": _StubKDisc(),
            "device": "cpu",
            "dtype": torch.float32,
        }, {"model": "stub_nord", "device": "cpu"}

    if rover == "minddriver":
        class _StubProc:
            def apply_chat_template(self, messages, **kw):
                return "stub_prompt"
            def __call__(self, text, images, **kw):
                return {"input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long)}
            def batch_decode(self, ids, **kw):
                return [
                    "<think>clear</think>\n<answer>[(0.00,3.50), (0.00,7.00), (0.00,10.50), "
                    "(0.00,14.00), (0.00,17.50), (0.00,21.00)]</answer>"
                ]
        class _StubModel:
            def generate(self, **kw):
                return torch.tensor([[1, 2, 3, 10, 11]], dtype=torch.long)
        return {
            "model": _StubModel(),
            "processor": _StubProc(),
            "device": "cpu",
            "dtype": torch.float32,
            "front_history": [],
        }, {"model": "stub_minddriver", "device": "cpu"}

    raise ValueError(rover)


def install_stubs(rover: str) -> None:
    import pinned_fetch

    mod = importlib.import_module(f"adapters.{rover}")
    adapter_cls = next(
        c for c in vars(mod).values()
        if isinstance(c, type) and issubclass(c, mod.Adapter)
        and c is not mod.Adapter and c.__module__ == mod.__name__
    )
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
    pinned_fetch.ensure_repo = lambda dest, url, sha: (EVENTS.append("ensure_repo"), Path(dest))[1]
    pinned_fetch.ensure_weights = lambda root, sources: (EVENTS.append("ensure_weights"), [])[1]
    mod.ensure_deps = lambda deps_dir: Path(deps_dir)
    mod.load_models = lambda *a, **kw: (EVENTS.append("load_models"), stub_bundle(rover))[1]


def child(rover: str, mode: str) -> None:
    import atexit
    atexit.register(lambda: print("LIFECYCLE", " ".join(EVENTS), flush=True))
    job = Path.cwd().resolve()
    sys.path.insert(0, str(job))
    install_stubs(rover)
    import infer
    infer.main()


def run_child(rover: str, mode: str, job: Path) -> tuple[int, str]:
    env = {k: v for k, v in os.environ.items() if k not in (
        "GOV", "MIRROR_AVG", "TOAD", "EGO_CF", "ORACLE_EDGES", "ROUTE_CMD", "SETUP", "STEPS")}
    env.update({"ROVER": rover, "MODE": mode, "CUDA_VISIBLE_DEVICES": ""})
    if mode == "mars":
        env.update({"STEPS": "2", "SETUP": "v3", "SAME_START": "1"})
    p = subprocess.run(
        [sys.executable, str(job / Path(__file__).name), "--child", rover, mode],
        cwd=job, env=env, capture_output=True, text=True, timeout=900,
    )
    return p.returncode, p.stdout + p.stderr


def run_one_rover(rover: str) -> list[str]:
    tmp = Path(tempfile.mkdtemp(prefix=f"b3_{rover}_", dir="/var/tmp"))
    try:
        (tmp / "public").symlink_to(JOB.parent.parent / "public")
        (tmp / "gpu_jobs").mkdir()
        job = tmp / "gpu_jobs" / "mars-three"
        shutil.copytree(JOB, job, ignore=shutil.ignore_patterns("cache", "out", "__pycache__"))
        (job / "out").mkdir()
        src_grid = JOB / "cache" / "mars"
        if src_grid.is_dir():
            (job / "cache").mkdir(exist_ok=True)
            (job / "cache" / "mars").symlink_to(src_grid)

        msgs: list[str] = []
        for mode in ("single", "mars"):
            rc, log = run_child(rover, mode, job)
            ok = rc == 0
            entry = None
            man = job / "out" / "manifest.json"
            if man.is_file():
                for k, v in json.loads(man.read_text()).get("rovers", {}).items():
                    if k.startswith(rover):
                        entry = v
            ok = ok and isinstance(entry, dict) and entry.get("state") == "loaded"
            if mode == "single":
                cmd = (entry or {}).get("command")
                ok = ok and isinstance(cmd, list) and len(cmd) == 3
                ok = ok and isinstance((entry or {}).get("trajectory"), list)
                detail = f"state={(entry or {}).get('state')} command={cmd}"
            else:
                files = sorted(f for f in (job / "out").glob("mars_*.json") if f.name.startswith(f"mars_{rover}"))
                if files:
                    d = json.loads(files[-1].read_text())
                    calls = d.get("calls")
                    ncalls = len(calls) if isinstance(calls, list) else calls
                    detail = f"{files[-1].name} calls={ncalls} state={(entry or {}).get('state')}"
                    ok = ok and d.get("state", "loaded") != "blocked" and ncalls == 2
                else:
                    detail = "no mars json"
                    ok = False
            life = [e for e in log.splitlines() if e.startswith("LIFECYCLE ")]
            seq = life[-1].split()[1:] if life else []
            ok = ok and "setup" in seq and "load" in seq and "load_models" in seq and seq.index("setup") < seq.index("load")
            if not ok:
                raise RuntimeError(f"FAIL {rover} MODE={mode} rc={rc} {detail}\n{log[-2500:]}")
            msgs.append(f"  OK  {rover} MODE={mode} rc=0 {detail} ({' '.join(seq)})")
        return msgs
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    if len(sys.argv) >= 4 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3])
        return

    rovers = sys.argv[1:] or list(ROVERS)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(run_one_rover, r): r for r in rovers}
        for fut in concurrent.futures.as_completed(futs):
            for line in fut.result():
                print(line, flush=True)
    print(f"OK lifecycle: {len(rovers)} adapters x MODE=single + MODE=mars STEPS=2")


if __name__ == "__main__":
    main()
