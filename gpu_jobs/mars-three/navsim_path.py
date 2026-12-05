#!/usr/bin/env python3
"""Per-rover navsim / nuplan import setup. No torch. Used by infer.py and test_djepa_import.py.

Each official repo (Drive-JEPA navsim_v1, iPad, SGDrive) ships its own `navsim` package. A single process
runs one rover, so we drop any previous `navsim.*` modules, put that rover's tree first on sys.path, and only
then install stubs. Stubs are never allowed to replace the `navsim` package itself: a ModuleType without
__path__ makes `import navsim.agents...` fail with "navsim is not a package".
"""

from __future__ import annotations

import ast
import importlib.machinery
import importlib.util
import sys
import types
from enum import Enum
from pathlib import Path


def drop_modules(*prefixes: str) -> None:
    """Remove packages and their submodules from sys.modules so the next import can pick a different tree."""
    hold = set(prefixes)
    for name in list(sys.modules):
        if name in hold or any(name.startswith(p + ".") for p in prefixes):
            del sys.modules[name]


def use_navsim(root: Path) -> Path:
    """Put the official `navsim` package under `root` on sys.path and clear earlier navsim imports.

    `root` is the directory that *contains* `navsim/` (Drive-JEPA's navsim_v1, the iPad repo, or the SGDrive repo).
    Also rewrites navsim.common.enums so StateSE2Index.HEADING is the integer 2 on Python 3.13.
    """
    root = Path(root).resolve()
    pkg = root / "navsim"
    if not pkg.is_dir():
        raise SystemExit(f"no navsim package under {root}")
    drop_modules("navsim")
    path = str(root)
    if path in sys.path:
        sys.path.remove(path)
    sys.path.insert(0, path)
    # Import the real packages (their __init__.py files are empty) so enums can hang off them.
    import navsim  # noqa: F401
    import navsim.common  # noqa: F401

    if not getattr(sys.modules["navsim"], "__path__", None):
        raise RuntimeError(f"navsim at {root} has no __path__; it is not a package")
    patch_navsim_enums(pkg / "common" / "enums.py")
    return pkg


def _stub_package(name: str) -> types.ModuleType:
    """A namespace package stub. Always has __path__ so a later child stub (or a real submodule) can load."""
    if name in sys.modules:
        mod = sys.modules[name]
        if getattr(mod, "__path__", None) is None:
            mod.__path__ = []
        if getattr(mod, "__spec__", None) is None:
            mod.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)
            mod.__spec__.submodule_search_locations = mod.__path__
        return mod
    mod = types.ModuleType(name)
    mod.__path__ = []
    mod.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)
    mod.__spec__.submodule_search_locations = mod.__path__
    sys.modules[name] = mod
    return mod


def _stub_module(name: str) -> types.ModuleType:
    parts = name.split(".")
    for i in range(1, len(parts)):
        _stub_package(".".join(parts[:i]))
    if name in sys.modules:
        return sys.modules[name]
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
    sys.modules[name] = mod
    return mod


def stub_nuplan() -> None:
    """TrajectorySampling, used at import time by all three official models. nuplan-devkit is not installed."""
    name = "nuplan.planning.simulation.trajectory.trajectory_sampling"
    if name in sys.modules and hasattr(sys.modules[name], "TrajectorySampling"):
        return
    mod = _stub_module(name)

    class TrajectorySampling:
        def __init__(self, time_horizon: float = 4.0, interval_length: float = 0.5, **_: object) -> None:
            self.time_horizon = time_horizon
            self.interval_length = interval_length
            self.num_poses = int(round(time_horizon / interval_length))

    mod.TrajectorySampling = TrajectorySampling


def stub_nuplan_for_pad() -> None:
    """PadConfig imports three nuplan names only for type defaults. nuplan-devkit is not installed on Kaggle."""
    stub_nuplan()
    mods = {
        "nuplan.common.actor_state.tracked_objects_types": (
            "TrackedObjectType",
            ["VEHICLE", "PEDESTRIAN", "BICYCLE", "TRAFFIC_CONE", "BARRIER", "CZONE_SIGN", "GENERIC_OBJECT", "EGO"],
        ),
        "nuplan.common.maps.abstract_map": (
            "SemanticMapLayer",
            ["LANE", "INTERSECTION", "STOP_LINE", "TURN_STOP", "CROSSWALK", "DRIVABLE_AREA", "YIELD",
             "TRAFFIC_LIGHT", "STOP_SIGN", "EXTENDED_PUDO", "SPEED_BUMP", "LANE_CONNECTOR", "BASELINE_PATHS",
             "BOUNDARIES", "WALKWAYS", "CARPARK_AREA", "PUDO", "ROADBLOCK", "ROADBLOCK_CONNECTOR"],
        ),
    }
    for name, (cls, members) in mods.items():
        mod = _stub_module(name)
        if not hasattr(mod, cls):
            setattr(mod, cls, Enum(cls, {m: i for i, m in enumerate(members)}))


def stub_navsim_for_sg() -> None:
    """The planner module imports NAVSIM/nuplan scoring only for GRPO training rewards. Inference never calls them.

    Only the leaf modules are stubbed. Parent packages stay the official SGDrive `navsim` (already selected by
    use_navsim). The official dataclasses.py would otherwise pull in nuplan maps at import time.
    """
    stub_nuplan()

    class _Unused:
        def __init__(self, *args, **kwargs):
            self.args, self.kwargs = args, kwargs

    def _unused_fn(*_a, **_k):
        raise RuntimeError("NAVSIM PDM scoring is training-only and not available here")

    names = {
        "navsim.common.dataclasses": {"Trajectory": _Unused},
        "navsim.common.dataloader": {"MetricCacheLoader": _Unused},
        "navsim.evaluate.pdm_score": {"pdm_score": _unused_fn},
        "navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer": {"PDMScorer": _Unused,
                                                                              "PDMScorerConfig": _Unused},
        "navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator": {"PDMSimulator": _Unused},
    }
    for name, attrs in names.items():
        # Keep already-imported official parent packages; replace only the leaf.
        if name in sys.modules:
            del sys.modules[name]
        mod = _stub_module(name)
        for key, value in attrs.items():
            setattr(mod, key, value)



def _index_privates(cls) -> dict[str, int]:
    out = {}
    for name in dir(cls):
        if name.startswith("_") and not name.startswith("__"):
            val = getattr(cls, name)
            if isinstance(val, int) and not callable(val):
                out[name] = int(val)
    return out


def _plain_index_attrs(cls) -> None:
    """Turn official @classmethod @property index aliases into plain ints and slices."""
    priv = _index_privates(cls)
    for name, val in priv.items():
        setattr(cls, name[1:], val)  # _HEADING -> HEADING = 2
    if "_X" in priv and "_Y" in priv:
        if hasattr(cls, "POINT"):
            setattr(cls, "POINT", slice(priv["_X"], priv["_Y"] + 1))
        if hasattr(cls, "POINT2D"):
            setattr(cls, "POINT2D", slice(priv["_X"], priv["_Y"] + 1))
    if "_X" in priv and "_Z" in priv and hasattr(cls, "POSITION"):
        setattr(cls, "POSITION", slice(priv["_X"], priv["_Z"] + 1))
    if "_X" in priv and "_HEADING" in priv and hasattr(cls, "STATE_SE2"):
        setattr(cls, "STATE_SE2", slice(priv["_X"], priv["_HEADING"] + 1))
    if "_LENGTH" in priv and "_HEIGHT" in priv and hasattr(cls, "DIMENSION"):
        setattr(cls, "DIMENSION", slice(priv["_LENGTH"], priv["_HEIGHT"] + 1))


def _strip_class_properties(source: str, filename: str):
    """Drop @classmethod @property methods so the IntEnum class body can execute on any Python."""

    class _Strip(ast.NodeTransformer):
        def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
            self.generic_visit(node)
            body = []
            for stmt in node.body:
                if isinstance(stmt, ast.FunctionDef) and _is_class_property(stmt):
                    continue
                body.append(stmt)
            node.body = body
            return node

    def _is_class_property(stmt: ast.FunctionDef) -> bool:
        names = []
        for dec in stmt.decorator_list:
            if isinstance(dec, ast.Name):
                names.append(dec.id)
            elif isinstance(dec, ast.Attribute):
                names.append(dec.attr)
        return "classmethod" in names and "property" in names

    tree = _Strip().visit(ast.parse(source, filename=filename))
    ast.fix_missing_locations(tree)
    return compile(tree, filename, "exec")


def _load_enums_module(enums_path: Path):
    drop_modules("navsim.common.enums")
    try:
        import navsim.common.enums as enums
        return enums
    except Exception:
        pass
    mod = types.ModuleType("navsim.common.enums")
    mod.__file__ = str(enums_path)
    mod.__spec__ = importlib.machinery.ModuleSpec("navsim.common.enums", loader=None, origin=str(enums_path))
    sys.modules["navsim.common.enums"] = mod
    exec(_strip_class_properties(enums_path.read_text(), str(enums_path)), mod.__dict__)  # noqa: S102
    return mod


def patch_navsim_enums(enums_path: Path | None = None) -> None:
    """Make navsim.common.enums index attributes plain ints/slices.

    Official StateSE2Index uses @classmethod stacked on @property. On Python 3.13 that either fails at
    class-body execution or binds HEADING/X/Y as methods, so `trajectory[..., StateSE2Index.HEADING]`
    breaks. After the official module is loaded (or a stripped copy, if the class body raised), we set
    the values those properties were written to return. `size()` stays a classmethod.
    """
    if enums_path is None:
        import navsim

        enums_path = Path(next(iter(navsim.__path__))) / "common" / "enums.py"
    enums_path = Path(enums_path)
    if not enums_path.is_file():
        return
    enums = _load_enums_module(enums_path)
    for name in ("StateSE2Index", "BoundingBoxIndex", "LidarIndex"):
        if hasattr(enums, name):
            _plain_index_attrs(getattr(enums, name))
    se2 = enums.StateSE2Index
    if se2.HEADING != 2 or se2.X != 0 or se2.STATE_SE2 != slice(0, 3):
        raise RuntimeError(
            f"navsim.common.enums rewrite did not produce integer indices: HEADING={se2.HEADING!r}"
        )


def find_navsim_spec(name: str = "navsim.agents.drive_jepa_perception_free.drive_jepa_model"):
    """Return the importlib spec or None. Used by the local import test."""
    return importlib.util.find_spec(name)
