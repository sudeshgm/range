"""Choose distutils before importing mmcv / mmdet (and therefore torch.utils.cpp_extension)."""
from __future__ import annotations

import importlib.machinery
import os
import sysconfig

_REQUIRED = ("core", "filelist", "errors", "util", "sysconfig", "extension", "command")


def stdlib_distutils_complete() -> bool:
    """Look only in the standard library directories, bypassing setuptools' distutils shim.

    Finds specs without importing distutils or setuptools.
    """
    paths = sysconfig.get_paths()
    roots = []
    for key in ("stdlib", "platstdlib"):
        root = paths.get(key)
        if root and root not in roots:
            roots.append(root)
    found = set()
    for root in roots:
        pkg = importlib.machinery.PathFinder.find_spec("distutils", [root])
        if pkg is None or not pkg.submodule_search_locations:
            continue
        locs = list(pkg.submodule_search_locations)
        for name in _REQUIRED:
            if importlib.machinery.PathFinder.find_spec("distutils." + name, locs) is not None:
                found.add(name)
    return found == set(_REQUIRED)


def prepare_distutils_for_mmcv() -> None:
    """mmcv imports torch.utils.cpp_extension -> setuptools; on Ubuntu py3.10 the setuptools
    _distutils_hack asserts when stdlib distutils is already loaded. Use stdlib distutils only
    when it is complete; otherwise leave SETUPTOOLS_USE_DISTUTILS unchanged.
    """
    if stdlib_distutils_complete():
        os.environ["SETUPTOOLS_USE_DISTUTILS"] = "stdlib"
