"""Keep adapter dependency directories from shadowing the environment's torch packages."""
from __future__ import annotations

import functools
import importlib
import re
import shutil
from pathlib import Path

_LOCAL_TORCH = re.compile(
    r"^(torch|torchvision|torchaudio|functorch|torchgen)"
    r"(\.libs|-[0-9][^/]*\.(dist-info|egg-info)|\.pyc|\.py|\.data)?$"
)


def is_local_torch(name: str) -> bool:
    return bool(_LOCAL_TORCH.match(name))


def remove_local_torch(deps_dir) -> list[str]:
    """Delete torch, torchvision and torchaudio copies from an adapter's private dependency directory."""
    d = Path(deps_dir)
    removed = []
    if not d.is_dir():
        return removed
    for p in list(d.iterdir()):
        if is_local_torch(p.name):
            if p.is_symlink() or not p.is_dir():
                p.unlink()
            else:
                shutil.rmtree(p)
            removed.append(p.name)
    if removed:
        importlib.invalidate_caches()
    return removed


def use_system_torch(fn):
    """Run before and after ensure_deps, including when an existing marker skips installation."""
    @functools.wraps(fn)
    def wrapper(deps_dir, *args, **kwargs):
        remove_local_torch(deps_dir)
        try:
            return fn(deps_dir, *args, **kwargs)
        finally:
            remove_local_torch(deps_dir)
    return wrapper
