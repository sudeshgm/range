"""Pinned source and weight fetch for the worlddrive, pwm, impromptu_vla and unidrivevla adapters.

Only these four adapters import this module. provenance.py records plans and does not fetch anything, so each of
those adapters used to call provenance.ensure_repo / provenance.ensure_weights, which do not exist.

ensure_repo(dest, url, sha): clone `url` into `dest` when it is not a git checkout yet, check out the pinned
`sha` and verify HEAD.
ensure_weights(weights_root, sources): put every file of every registry.WeightSource under
weights_root/<subdir>/<file>, the layout download_weights.sh uses, reusing files that are already present, then
verify each known_sha256.
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path


def _git(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, text=True, capture_output=True)


def git_head(dest: Path) -> str:
    r = _git(["rev-parse", "HEAD"], cwd=dest)
    return r.stdout.strip() if r.returncode == 0 else ""


def ensure_repo(dest: Path, url: str, sha: str) -> Path:
    dest = Path(dest)
    if not (dest / ".git").exists():
        if dest.exists() and any(dest.iterdir()):
            raise RuntimeError(f"{dest} exists but is not a git checkout")
        dest.parent.mkdir(parents=True, exist_ok=True)
        r = _git(["clone", "--quiet", url, str(dest)])
        if r.returncode != 0:
            raise RuntimeError(f"git clone {url} failed: {r.stderr.strip()}")
    if git_head(dest) != sha:
        r = _git(["-c", "advice.detachedHead=false", "checkout", "--quiet", "--detach", sha], cwd=dest)
        if r.returncode != 0 or git_head(dest) != sha:
            _git(["fetch", "--quiet", "origin", sha], cwd=dest)
            if _git(["cat-file", "-e", f"{sha}^{{commit}}"], cwd=dest).returncode != 0:
                _git(["fetch", "--quiet", "origin"], cwd=dest)
            r = _git(["-c", "advice.detachedHead=false", "checkout", "--quiet", "--detach", sha], cwd=dest)
            if r.returncode != 0:
                raise RuntimeError(f"cannot check out {sha} in {dest}: {r.stderr.strip()}")
    head = git_head(dest)
    if head != sha:
        raise RuntimeError(f"{dest} HEAD {head} is not the pinned {sha}")
    return dest


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _present(p: Path) -> bool:
    return p.is_file() and p.stat().st_size > 0


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def _fetch_one(ws, weights_root: Path) -> None:
    folder = weights_root / ws.subdir
    folder.mkdir(parents=True, exist_ok=True)
    kind = ws.kind
    if kind == "hf":
        missing = [f for f in ws.files if not _present(folder / f)]
        if missing:
            cmd = ["hf", "download", ws.repo, *missing]
            if ws.repo_type and ws.repo_type != "model":
                cmd += ["--repo-type", ws.repo_type]
            cmd += ["--local-dir", str(folder)]
            _run(cmd)
    elif kind == "gdrive_folder":
        sentinel = ws.sentinel or (ws.files[0] if ws.files else "")
        if not sentinel or not _present(folder / sentinel):
            _run(["gdown", "--folder", "--remaining-ok", ws.url, "-O", str(folder)])
    elif kind in ("gdrive_file", "url_file"):
        target = folder / ws.files[0]
        if not _present(target):
            if kind == "gdrive_file":
                _run(["gdown", ws.url, "-O", str(target)])
            else:
                _run(["curl", "-fL", "--retry", "3", "--retry-delay", "5", ws.url, "-o", str(target)])
    else:
        raise ValueError(f"unknown weight source kind {kind!r} for {ws.subdir}")


def ensure_weights(weights_root: Path, sources) -> list[Path]:
    weights_root = Path(weights_root)
    out: list[Path] = []
    for ws in sources:
        _fetch_one(ws, weights_root)
        folder = weights_root / ws.subdir
        known = dict(ws.known_sha256)
        for rel in ws.files:
            p = folder / rel
            if not _present(p):
                raise FileNotFoundError(f"weight missing after fetch: {p}")
            want = known.get(rel)
            if want:
                got = sha256_file(p)
                if got != want:
                    raise RuntimeError(f"sha256 mismatch for {p}: got {got}, expected {want}")
            out.append(p)
    return out
