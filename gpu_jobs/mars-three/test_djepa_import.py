#!/usr/bin/env python3
"""Local import test for the Drive-JEPA navsim package (no torch required).

Clones LinhanWang/Drive-JEPA at the pinned SHA into a temp dir and checks that
`navsim.agents.drive_jepa_perception_free.drive_jepa_model` is discoverable after
navsim_path.use_navsim, and that the old stub_enums pattern (empty navsim in
sys.modules, no __path__) cannot hide it again.

  python3 gpu_jobs/mars-three/test_djepa_import.py
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))
import navsim_path

# infer.py imports torch at module level; keep the pin here too so this test stays torch-free.
DJEPA_REPO = "https://github.com/linhanwang/Drive-JEPA.git"
DJEPA_SHA = "548bb8215e3aae18e162a0f12f1ba83b4d3eb57e"
TARGET = "navsim.agents.drive_jepa_perception_free.drive_jepa_model"


def clone_pinned(dest: Path) -> Path:
    dest.mkdir(parents=True)
    subprocess.check_call(["git", "init", "-q", str(dest)])
    subprocess.check_call(["git", "remote", "add", "origin", DJEPA_REPO], cwd=dest)
    subprocess.check_call(["git", "fetch", "-q", "--depth", "1", "origin", DJEPA_SHA], cwd=dest)
    subprocess.check_call(["git", "checkout", "-q", "FETCH_HEAD"], cwd=dest)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if not sha.startswith(DJEPA_SHA[:12]):
        raise SystemExit(f"cloned HEAD {sha} is not {DJEPA_SHA}")
    nav = dest / "navsim_v1"
    if not (nav / "navsim" / "agents" / "drive_jepa_perception_free" / "drive_jepa_model.py").is_file():
        raise SystemExit(f"Drive-JEPA checkout at {dest} has no {TARGET} file")
    return nav


def assert_spec(name: str, root: Path) -> None:
    spec = navsim_path.find_navsim_spec(name)
    if spec is None:
        raise SystemExit(f"find_spec({name!r}) is None after use_navsim({root})")
    if spec.origin is None and not spec.submodule_search_locations:
        raise SystemExit(f"find_spec({name!r}) has no origin: {spec}")


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="range-djepa-import-"))
    try:
        nav = clone_pinned(tmp / "Drive-JEPA")
        # --- the bug: an empty navsim stub without __path__ shadows the real package
        sys.path.insert(0, str(nav))
        sys.modules["navsim"] = types.ModuleType("navsim")
        sys.modules["navsim.common"] = types.ModuleType("navsim.common")
        try:
            hidden = importlib.util.find_spec("navsim.agents") is None
        except ModuleNotFoundError:
            hidden = True  # Python 3.13: "__path__ attribute not found on 'navsim'"
        if not hidden:
            raise SystemExit("expected the un-pathed stub to hide navsim.agents (test of the original bug)")
        navsim_path.drop_modules("navsim")

        # --- the fix
        navsim_path.use_navsim(nav)
        navsim_path.stub_nuplan()
        for name in ("navsim", "navsim.common", "navsim.common.enums",
                     "navsim.agents", "navsim.agents.drive_jepa_perception_free", TARGET):
            assert_spec(name, nav)
        from navsim.common.enums import StateSE2Index

        if StateSE2Index.HEADING != 2 or StateSE2Index.STATE_SE2 != slice(0, 3):
            raise SystemExit(f"enums patch failed: HEADING={StateSE2Index.HEADING!r}")
        try:
            import navsim.agents.drive_jepa_perception_free.drive_jepa_model as m  # noqa: F401
        except ModuleNotFoundError as exc:
            missing = getattr(exc, "name", "") or str(exc)
            if missing == "navsim" or str(exc).startswith("No module named 'navsim"):
                raise SystemExit(f"navsim still failed to import: {exc}") from exc
            # torch / einops / yaml / torchvision are expected on a bare interpreter
            print(f"module spec ok; import stopped at missing dependency: {exc}")
        else:
            print("imported drive_jepa_model (all of its dependencies were already installed)")

        # iPad / SGDrive, if a local checkout is present (optional, still torch-free)
        extras = {
            "ipad": Path("/workspace/range-prep/iPad"),
            "sgdrive": Path("/workspace/range-prep/SGDrive"),
        }
        want = {
            "ipad": "navsim.agents.pad.pad_model",
            "sgdrive": "navsim.agents.sgdrive.sgdrive_diffusion_planner",
        }
        for rover, root in extras.items():
            if not (root / "navsim").is_dir():
                print(f"skip {rover}: no checkout at {root}")
                continue
            navsim_path.use_navsim(root)
            if rover == "ipad":
                navsim_path.stub_nuplan_for_pad()
            else:
                navsim_path.stub_navsim_for_sg()
            assert_spec(want[rover], root)
            print(f"{rover}: find_spec({want[rover]}) ok")
        print("OK", DJEPA_SHA)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
