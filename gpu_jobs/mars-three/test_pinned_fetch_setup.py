#!/usr/bin/env python3
"""Regression checks for the setup fetch bug in worlddrive, pwm, impromptu_vla and unidrivevla.

Those adapters called provenance.ensure_repo / provenance.ensure_weights, which provenance.py does not define,
so Adapter.open() failed with AttributeError. Checks, on CPU and without network:
  1. every `module.attr` reference to a local mars-three module in the eight batch adapters resolves;
  2. each of the four adapters' fetch functions clones and checks out a pinned sha from a local git repo,
     fetches every registry WeightSource into cache/weights/<subdir>/<file> through a mocked download,
     reuses files already present, and rejects a sha256 mismatch;
  3. the paths each adapter reads after setup match where the weights land.
"""
from __future__ import annotations

import ast
import hashlib
import importlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

JOB = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB))

import pinned_fetch  # noqa: E402
import registry  # noqa: E402

BATCH = ["genad", "pwm", "worlddrive", "impromptu_vla", "unidrivevla", "resworld", "uncad", "chainflow_vla"]
FOUR = ["worlddrive", "pwm", "impromptu_vla", "unidrivevla"]


def _local_module_file(name: str) -> Path | None:
    for base in (JOB, JOB / "adapters"):
        if (base / f"{name}.py").is_file():
            return base / f"{name}.py"
        if (base / name / "__init__.py").is_file():
            return base / name / "__init__.py"
    return None


def _module_level_names(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                names.update(n.id for n in ast.walk(t) if isinstance(n, ast.Name))
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
    return names


def _local_aliases(tree: ast.AST) -> dict[str, str]:
    alias: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                top = a.name.split(".")[0]
                if "." not in a.name and _local_module_file(a.name):
                    alias[a.asname or a.name] = a.name
                elif a.name.startswith("adapters.") and _local_module_file(a.name.split(".")[1]):
                    alias[a.asname or top] = a.name.split(".")[1] if a.asname else top
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level == 0 and mod in ("", "adapters"):
                for a in node.names:
                    if _local_module_file(a.name):
                        alias[a.asname or a.name] = a.name
            elif mod.startswith("adapters."):
                sub = mod.split(".")[1]
                if _local_module_file(sub) and (JOB / "adapters" / sub / "__init__.py").is_file():
                    for a in node.names:
                        alias[a.asname or a.name] = f"{sub}.{a.name}"
    return alias


def test_local_module_attributes_resolve():
    problems = []
    total = 0
    for name in BATCH:
        path = JOB / "adapters" / f"{name}.py"
        tree = ast.parse(path.read_text())
        alias = _local_aliases(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in alias:
                mod = alias[node.value.id]
                total += 1
                mf = _local_module_file(mod.replace(".", "/")) or _local_module_file(mod)
                if mf is None or node.attr not in _module_level_names(mf):
                    problems.append(f"{name}.py:{node.lineno} {node.value.id}.{node.attr} (module {mod})")
            # adapters.<module>.<attr>
            if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute)
                    and isinstance(node.value.value, ast.Name) and node.value.value.id == "adapters"):
                mf = _local_module_file(node.value.attr)
                if mf is not None:
                    total += 1
                    if node.attr not in _module_level_names(mf):
                        problems.append(f"{name}.py:{node.lineno} adapters.{node.value.attr}.{node.attr}")
    assert not problems, "unresolved local module attributes:\n" + "\n".join(problems)
    print(f"  checked {total} local module attribute references in {len(BATCH)} adapters")


def _git(args, cwd=None):
    return subprocess.run(["git", *args], cwd=cwd, check=True, text=True, capture_output=True,
                          env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                               "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}).stdout.strip()


def _make_source_repo(root: Path) -> tuple[Path, str, str]:
    src = root / "src"
    src.mkdir()
    _git(["init", "--quiet", "-b", "main"], cwd=src)
    (src / "README.md").write_text("one\n")
    _git(["add", "."], cwd=src)
    _git(["commit", "--quiet", "-m", "one"], cwd=src)
    pinned = _git(["rev-parse", "HEAD"], cwd=src)
    (src / "README.md").write_text("two\n")
    _git(["commit", "--quiet", "-am", "two"], cwd=src)
    tip = _git(["rev-parse", "HEAD"], cwd=src)
    return src, pinned, tip


class FakeDownload:
    """Stands in for hf / gdown / curl: writes small files where the real tool would put them."""

    def __init__(self, corrupt: bool = False):
        self.calls: list[list[str]] = []
        self.corrupt = corrupt

    def __call__(self, cmd: list[str]) -> None:
        self.calls.append(list(cmd))
        if cmd[0] == "hf":
            files = cmd[3:]
            repo_type = "model"
            if "--repo-type" in files:
                i = files.index("--repo-type")
                repo_type = files[i + 1]
                files = files[:i] + files[i + 2:]
            i = files.index("--local-dir")
            local = Path(files[i + 1])
            for f in files[:i]:
                p = local / f
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(self.content(cmd[2], f))
        else:
            raise AssertionError(f"unexpected download command {cmd}")

    def content(self, repo: str, f: str) -> bytes:
        return f"{repo}:{f}".encode()


def _sources_with_fake_digests(sources, fake: FakeDownload):
    import dataclasses
    out = []
    for ws in sources:
        known = tuple((rel, hashlib.sha256(fake.content(ws.repo, rel)).hexdigest()) for rel, _ in ws.known_sha256)
        out.append(dataclasses.replace(ws, known_sha256=known))
    return tuple(out)


def test_fetch_functions_of_four_adapters():
    for name in FOUR:
        mod = importlib.import_module(f"adapters.{name}")
        fetch = mod.provenance
        assert fetch is pinned_fetch, f"{name} does not use pinned_fetch"
        spec = registry.get(name)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, pinned, tip = _make_source_repo(root)
            dest = root / "cache" / "repos" / name
            fetch.ensure_repo(dest, str(src), pinned)
            assert pinned_fetch.git_head(dest) == pinned, name
            assert (dest / "README.md").read_text() == "one\n"
            # idempotent reuse, and moving an existing checkout that sits on another commit to the pin
            fetch.ensure_repo(dest, str(src), pinned)
            _git(["checkout", "--quiet", "--detach", tip], cwd=dest)
            fetch.ensure_repo(dest, str(src), pinned)
            assert pinned_fetch.git_head(dest) == pinned, name
            try:
                fetch.ensure_repo(root / "cache" / "repos" / "bad", str(src), "0" * 40)
            except RuntimeError:
                pass
            else:
                raise AssertionError(f"{name}: unknown sha accepted")

            fake = FakeDownload()
            real = pinned_fetch._run
            pinned_fetch._run = fake
            try:
                sources = _sources_with_fake_digests(spec.weights, fake)
                weights = root / "cache" / "weights"
                paths = fetch.ensure_weights(weights, sources)
                for ws in sources:
                    assert ws.kind == "hf", (name, ws.kind)
                    for rel in ws.files:
                        p = weights / ws.subdir / rel
                        assert p.is_file() and p in paths, (name, p)
                n_calls = len(fake.calls)
                assert n_calls == len(sources), (name, fake.calls)
                # reuse: a second call downloads nothing
                fetch.ensure_weights(weights, sources)
                assert len(fake.calls) == n_calls, (name, "re-downloaded present files")
                # a missing file is fetched alone
                ws0 = sources[0]
                victim = weights / ws0.subdir / ws0.files[-1]
                victim.unlink()
                fetch.ensure_weights(weights, sources)
                assert len(fake.calls) == n_calls + 1 and ws0.files[-1] in fake.calls[-1], (name, fake.calls[-1])
                # mismatch is rejected
                victim.write_bytes(b"corrupt")
                try:
                    fetch.ensure_weights(weights, sources)
                except RuntimeError as e:
                    assert "sha256 mismatch" in str(e), e
                else:
                    if ws0.known_sha256:
                        raise AssertionError(f"{name}: corrupt weight accepted")
            finally:
                pinned_fetch._run = real
        print(f"  {name}: ensure_repo pin/reuse/verify and ensure_weights fetch/reuse/verify ok")


def test_weight_paths_match_load_paths():
    import adapters.worlddrive as WD
    import adapters.pwm as PW
    import adapters.impromptu_vla as IM
    import adapters.unidrivevla as UN
    cache = Path("/cache")
    w = cache / "weights"
    wd = registry.get("worlddrive")
    assert {s.subdir for s in wd.weights} == {"worlddrive", "worlddrive/cogvideox_2b"}
    ckpt_dir = w / "worlddrive"
    for rel in wd.weights[0].files:
        assert (ckpt_dir / rel).parent == ckpt_dir
    for rel in wd.weights[1].files:
        assert str(ckpt_dir / "cogvideox_2b" / rel) == str(w / wd.weights[1].subdir / rel)
    pw = registry.get("pwm")
    assert {s.subdir for s in pw.weights} == {"pwm", "pwm/phi-1_5"}
    assert w / "pwm" / "phi-1_5" == w / pw.weights[1].subdir
    im = registry.get("impromptu_vla")
    assert im.weights[0].subdir == "impromptu_vla"
    assert all(f.startswith(IM.CKPT_SUBDIR + "/") for f in im.weights[0].files)
    un = registry.get("unidrivevla")
    assert w / un.weights[0].subdir / UN.CKPT_FILE == w / "unidrivevla" / un.weights[0].files[0]
    assert w / un.weights[1].subdir == w / "unidrivevla_cfg"
    for mod in (WD, PW, IM, UN):
        src = Path(mod.__file__).read_text()
        assert 'provenance.ensure_weights(self.cache / "weights", self.spec.weights)' in src, mod.__name__
    print("  weight landing paths match the paths load() reads")


if __name__ == "__main__":
    for fn in (test_local_module_attributes_resolve, test_fetch_functions_of_four_adapters,
               test_weight_paths_match_load_paths):
        fn()
        print(f"PASS {fn.__name__}")
    print("test_pinned_fetch_setup: OK")
