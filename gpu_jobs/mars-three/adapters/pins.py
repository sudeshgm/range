"""In-place dependency pins for the heavy A100 adapters (Alpamayo 1.5, Alpamayo 2 Edge, SimWAM).

They need different transformers versions (4.57.1, 5.17.0, 4.49.0). infer.py runs one rover per process, so each adapter makes the
environment match its own pins before it imports the library: a missing or differently-versioned pin is installed with pip under
a constraints file that holds torch and numpy at their current versions (torch is never installed or changed). Run these rovers in
their own venv / conda env, not in an env that other things use: the pins are switched IN PLACE when the rovers alternate.
"""

from __future__ import annotations

import importlib.metadata as md
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch


def installed(dist: str) -> str | None:
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return None


def ensure(cache: Path, wants: tuple[tuple[str, str, str | None], ...], tag: str, imported: tuple[str, ...] = ()) -> dict:
    """wants: (distribution, pip requirement, exact version or None = any version). Returns {distribution: installed version}.
    imported: modules that must not be imported yet (a switched version needs a fresh process)."""
    before = torch.__version__
    need = [req for dist, req, exact in wants if installed(dist) is None or (exact is not None and installed(dist) != exact)]
    if need:
        late = [m for m in imported if m in sys.modules]
        if late:
            raise RuntimeError(f"{late} already imported in this process at another version; start a fresh process for {tag}")
        pins = cache / f"pip_constraints_{tag}.txt"
        pins.parent.mkdir(parents=True, exist_ok=True)
        pins.write_text(f"torch=={before}\nnumpy=={np.__version__}\n")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), *need])
    if torch.__version__ != before:
        raise RuntimeError(f"torch changed {before} -> {torch.__version__}; refusing")
    out = {dist: installed(dist) for dist, _req, _exact in wants}
    bad = {d: v for (d, _r, exact), v in zip(wants, out.values()) if exact is not None and v != exact}
    if bad:
        raise RuntimeError(f"{tag}: pins not satisfied after install: {bad}")
    return out
