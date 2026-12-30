#!/usr/bin/env python3
"""Lifecycle tests for the 5 second-batch SOTA adapters (curious_vla, wam_flow, drivema_2b, cordriver, minddrive_05b).

Drives infer.py's real entry points (main() with MODE=single, and MODE=mars STEPS=2) with a tiny stub model bundle
injected at the load boundary (each adapter's load_models), so setup/open/load ordering and single()'s return format
are checked without real weights. setup()'s network fetches (repo clone, pip deps, weight download) are replaced by
recorders; everything else (preprocess, forward, to_plan, the mars loop, the renderer) is the real code.

  /workspace/range-venv/bin/python3 gpu_jobs/mars-three/test_batch2_lifecycle.py [rover ...]

Each (rover, mode) runs in its own subprocess; outputs go to a temporary copy of the job dir under /tmp.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

JOB = Path(__file__).resolve().parent
ROVERS = ("cordriver", "wam_flow", "drivema_2b", "minddrive_05b", "curious_vla")
EVENTS: list[str] = []


def _straight_xy(n: int, step: float) -> list[tuple[float, float]]:
    return [(step * (i + 1), 0.0) for i in range(n)]


def stub_bundle(rover: str):
    import numpy as np
    import torch

    if rover == "cordriver":
        class M:
            prev_frame_info = None

            def forward_test(self, **kw):
                off = torch.tensor([[0.0, 2.0]] * 6)
                return [{"pts_bbox": {"ego_fut_mpc": off}}]
        return {"model": M(), "box_type": object, "device": "cpu"}, {"model": "stub-cordriver"}

    if rover == "minddrive_05b":
        import adapters.minddrive_05b as MD

        class M:
            tokenizer = None

            def __call__(self, data, return_loss=False):
                return [{"pts_bbox": {"ego_fut_preds": torch.tensor([[0.0, 2.0 * (i + 1)] for i in range(6)])}}]
        # the real _build_minddrive_input_ids imports the official mmcv pipeline; stub it at that import
        MD._build_minddrive_input_ids = lambda model, text, device: [torch.zeros(4, dtype=torch.long)] * 2
        return {"model": M(), "box_type": object, "device": "cpu", "lidar2img": MD.build_lidar2img_all(),
                "cam_intrinsics": [MD.cam_intrinsic_640(110.0 if c == "cam_b0" else 70.0).astype(np.float32)
                                   for c in MD.CAMS]}, {"model": "stub-minddrive"}

    if rover == "wam_flow":
        class Tok:
            def encode(self, text, add_special_tokens=True):
                return [1, 5, 6, 2]

            def batch_decode(self, samples, skip_special_tokens=True):
                pts = ",".join(f"{x:.2f},{y:.2f}" for x, y in _straight_xy(8, 2.0))
                return [f"Trajectory: {pts} Driving decision: straight"]

        class Proc:
            sft_format = "x"
            system_prompt = "y"
            image_id = 99
            pad_id = 0
            tokenizer = Tok()

            def apply_sft_template_for_multi_turn_prompts(self, conversations, sft_format, system_prompt):
                return "prompt"

            def add_image_token(self, image_indices, input_ids):
                return input_ids, None

        class Solver:
            def sample(self, **kw):
                return torch.zeros(1, 4, dtype=torch.long)

        class Head:
            def __call__(self, xy):
                return torch.zeros(xy.shape[0], xy.shape[1], 1)
        return {"processor": Proc(), "solver": Solver(), "heading_model": Head(), "device": "cpu",
                "vocab_txt": 100, "steps": 2, "dtype": torch.float32}, {"model": "stub-wam"}

    # drivema_2b and curious_vla: HF-style processor + generate
    class Proc:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
            return "prompt"

        def __call__(self, text, images=None, return_tensors="pt", padding=True):
            return {"input_ids": torch.ones(1, 5, dtype=torch.long)}

        def batch_decode(self, ids, skip_special_tokens=True):
            if rover == "drivema_2b":
                if ids.shape[1] == 7:  # turn 1 (5 prompt + 2 new)
                    return ["GO_STRAIGHT"]
                return [", ".join(f"[{x:.2f}, {y:.2f}]" for x, y in _straight_xy(5, 4.0))]
            pts = ", ".join(f"({0.0}, {0.0}, {0.0})" for _ in range(8))
            return ['{"future_trajectory": [' + pts + "']}}"]

    class M:
        def generate(self, input_ids, **kw):
            new = 2 if (rover == "drivema_2b" and not hasattr(self, "_t1")) else 3
            if rover == "drivema_2b":
                self._t1 = True
            return torch.cat([input_ids, torch.ones(1, new, dtype=torch.long)], dim=1)
    return {"model": M(), "processor": Proc(), "device": "cpu", "dtype": torch.float32}, {"model": f"stub-{rover}"}


def install_stubs(rover: str) -> None:
    import importlib

    import pinned_fetch

    mod = importlib.import_module(f"adapters.{rover}")
    cls = mod.Adapter.__subclasses__()
    adapter_cls = next(c for c in vars(mod).values() if isinstance(c, type) and issubclass(c, mod.Adapter)
                       and c is not mod.Adapter and c.__module__ == mod.__name__)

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

    def fake_repo(dest, url, sha):
        assert isinstance(dest, Path) and isinstance(url, str) and isinstance(sha, str), (dest, url, sha)
        EVENTS.append("ensure_repo")
        return Path(dest)

    def fake_weights(root, sources):
        EVENTS.append("ensure_weights")
        return []

    pinned_fetch.ensure_repo = fake_repo
    pinned_fetch.ensure_weights = fake_weights
    mod.ensure_deps = lambda deps_dir: Path(deps_dir)

    def fake_load_models(*a, **kw):
        EVENTS.append("load_models")
        return stub_bundle(rover)

    mod.load_models = fake_load_models


def child(rover: str, mode: str) -> None:
    import atexit
    atexit.register(lambda: print("LIFECYCLE", " ".join(EVENTS), flush=True))
    job = Path.cwd().resolve()  # the temporary copy of the job dir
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
    p = subprocess.run([sys.executable, str(job / Path(__file__).name), "--child", rover, mode], cwd=job,
                       env=env, capture_output=True, text=True, timeout=5400)
    return p.returncode, p.stdout + p.stderr


def registry_expected(rover: str) -> list[str]:
    sys.path.insert(0, str(JOB))
    import registry
    return list(registry.expected_files(rover))


def main() -> None:
    rovers = sys.argv[1:] or list(ROVERS)
    tmp = Path(tempfile.mkdtemp(prefix="batch2_lifecycle_", dir=str(JOB.parents[1])))  # sibling of public/
    (tmp / "public").symlink_to(JOB.parent.parent / "public")  # mars_scene ROOT/public assets
    job = tmp / "mars-three"
    shutil.copytree(JOB, job, ignore=shutil.ignore_patterns("cache", "out", "__pycache__"))
    (job / "out").mkdir()
    # reuse the baked Hellas height grid if this checkout already has one (saves ~1 min)
    src_grid = JOB / "cache" / "mars"
    if src_grid.is_dir():
        shutil.copytree(src_grid, job / "cache" / "mars")
    # dummy (never read) weight files so load()'s existence checks pass; load_models itself is stubbed
    for rover in ROVERS:
        for rel in registry_expected(rover):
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
                    detail = f"state={(entry or {}).get('state')} command={cmd} trace={cmds}"
                else:
                    files = sorted(f for f in (job / "out").glob("mars_*.json") if f.name.startswith(f"mars_{rover}"))
                    if files:
                        d = json.loads(files[-1].read_text())
                        calls = d.get("calls")
                        ncalls = len(calls) if isinstance(calls, list) else calls
                        detail = (f"{files[-1].name} state={d.get('state')} calls={ncalls} "
                                  f"state_entry={(entry or {}).get('state')}")
                        ok = ok and d.get("state", "loaded") != "blocked"
                    else:
                        detail = "no mars json"
                    ok = ok and bool(files)
                life = [e for e in log.splitlines() if e.startswith("LIFECYCLE ")]
                detail += " " + (life[-1] if life else "no lifecycle line")
                seq = life[-1].split()[1:] if life else []
                ok = ok and "setup" in seq and "load" in seq and "load_models" in seq and \
                    seq.index("setup") < seq.index("load")
                print(f"{'OK  ' if ok else 'FAIL'} {rover} MODE={mode} rc={rc} {detail}", flush=True)
                if not ok:
                    failures.append((rover, mode))
                    print(log[-3000:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if failures:
        raise SystemExit(f"FAILED: {failures}")
    print(f"OK lifecycle: {len(rovers)} adapters x MODE=single + MODE=mars STEPS=2")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3])
    else:
        main()
