#!/usr/bin/env python3
"""Run every pending Range closed-loop lap back to back on YOUR machine (T4 16 GB or A100) and push each lap's
predictions / trace / metrics / a few frames to GitHub as it finishes.

  bash gpu_jobs/mars-three/run_all_local.sh setup            # once: venv, deps, headless Chrome, weights
  bash gpu_jobs/mars-three/run_all_local.sh plan             # CPU dry-run: prints the plan + checks, runs nothing
  bash gpu_jobs/mars-three/run_all_local.sh run              # runs the laps (resumable: just run it again)
  bash gpu_jobs/mars-three/run_all_local.sh status           # what is done / claimed / pending, summary table

Every lap is exactly the repo's own command (nothing here touches physics, fairness or the models):
  SETUP=v3 MODE=mars STEPS=finish SAME_START=1 ROVER=<r> [RANGE_WORLD=underwood] [round-1 switch] python3 gpu_jobs/mars-three/infer.py
Results go to the results branch (default results-local), never to the code branch. See RUN_LOCAL.md.
Stdlib only: the plan / status / dry-run commands need no torch."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import fnmatch
import gzip
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

JOB = Path(__file__).resolve().parent
REPO = JOB.parents[1]
OUT = JOB / "out"
HOME = Path(os.environ.get("RANGE_LOCAL_HOME") or (REPO / ".local-run")).resolve()
VENV = HOME / "venv"
RESULTS_WT = HOME / "results-wt"
LOGS = HOME / "logs"
RESULTS_BRANCH_DEFAULT = "results-local"
CODE_BRANCH = "generic-adapters"
SCENES = ("hellas", "underwood")
FRAME_EVERY_LOCAL = "4"      # local frame stride (every 2 s); only the last few frames are pushed. No effect on the lap.
SELECTED_FRAME_CAP_BYTES = 8_000_000
MARS_JSON_RAW_MAX = 8_000_000     # above this the mars json is gzipped
FILE_CAP_BYTES = 60_000_000       # a pushed file above this is slimmed (GitHub hard limit is 100 MB)
CLAIM_TTL_H = float(os.environ.get("CLAIM_TTL_H", "40"))
MAX_ATTEMPTS = int(os.environ.get("MAX_ATTEMPTS", "2"))   # failed attempts per lap per machine before it is skipped

# Rovers that already existed before the top-10 adapter build: everything else in registry.py is a "new adapter".
BUILT = {"djepa", "ipad", "sgdrive", "ltf", "recogdrive", "hydra_mdp", "diffusiondrive", "tcp", "vad", "uniad",
         "gtrs_dense", "ego_mlp", "prix", "drivor", "gtrs_aug", "gtrs_dp", "law", "ssr", "sparsedrive"}
# Batch-2 rovers that only fit an A100-class GPU (VLA / world-action models): always A100-only, on top of --a100-only / A100_ONLY.
DEFAULT_A100_ONLY = {"alpamayo15", "simwam_waymo_rl", "simwam_waymo_il", "alpamayo2_edge"}
# Rovers whose trained part has no download source: skipped ("skip-weights") until the file is in cache/weights by hand.
HAND_PLACED = {"mirror_tied": "mirror_tied/head.pt",  # B1 head from kaggle_b1/train_b1.py (GPU Bot's Kaggle run)
               "heading_mem_d1": "heading_mem_d1/head.pt",
               "heading_mem_d1v3": "heading_mem_d1v3/head.pt",
               "heading_mem_d1v31": "heading_mem_d1v31/head.pt"}  # D1 v2 head from kaggle_d1/train_d1.py (head_D1.pt, by hand)
TOP10_KEYWORDS = ("ztrs", "drivesuprim", "simscale", "diffusiondrive", "clap", "veteran", "ltfv7", "rap")


# --------------------------------------------------------------------------------------------------------------
# the lap catalogue
# --------------------------------------------------------------------------------------------------------------
@dataclass
class Lap:
    key: str                      # e.g. hydra_mdp.egocf  (scene is added: hydra_mdp.egocf@hellas)
    rover: str
    arm: str                      # v3 | egocf | a8sweep | toad | oracle | adapter
    stage: int
    scenes: tuple = SCENES
    env: dict = field(default_factory=dict)
    est_t4_h: float | None = None  # T4 hours, Hellas (woods laps are not measured yet)
    est_note: str = ""
    a100_only: bool = False
    min_vram_gb: float = 0.0
    ram_gb: float = 0.0
    weights: tuple = ()           # ROVER= values for download_weights.sh
    diagnostic: bool = False
    label: str = ""


def catalogue(extra_a100_only: set[str]) -> list[Lap]:
    v3 = {"SETUP": "v3", "MODE": "mars", "STEPS": "finish", "SAME_START": "1"}
    laps = [
        # stage 1: SETUP=v3 baselines
        Lap("hydra_mdp.v3", "hydra_mdp", "v3", 1, env={}, est_t4_h=2.1, est_note="derived: 7.7 s/call", weights=("hydra_mdp",), label="baseline"),
        Lap("sgdrive.v3", "sgdrive", "v3", 1, env={}, est_t4_h=4.6, est_note="derived: 16.8 s/call", ram_gb=14, weights=("sgdrive",), label="baseline"),
        # stage 2: Round 1 (b06424a)
        Lap("hydra_mdp.egocf", "hydra_mdp", "egocf", 2, env={"EGO_CF": "pick"}, est_t4_h=3.3, weights=("hydra_mdp",), label="R1.1 method (EGO_CF=pick)"),
        Lap("hydra_mdp.toad", "hydra_mdp", "toad", 2, env={"TOAD": "1"}, est_t4_h=3.5, ram_gb=9, weights=("hydra_mdp", "toad"), label="R1.2 method (TOAD=1)"),
        Lap("hydra_mdp.oracle", "hydra_mdp", "oracle", 2, scenes=("hellas",), env={"ORACLE_EDGES": "1"}, est_t4_h=2.1, weights=("hydra_mdp",),
            diagnostic=True, label="R1.3 DIAGNOSTIC ONLY (oracle edge lines, Hellas only)"),
        Lap("ltf.egocf", "ltf", "egocf", 2, env={"EGO_CF": "pick"}, est_t4_h=1.9, weights=("ltf",), label="R1.1 method (EGO_CF=pick)"),
        Lap("sgdrive.a8sweep", "sgdrive", "a8sweep", 2, env={"EGO_CF": "sweep", "EGO_CF_CALLS": "20", "STEPS": "40"}, est_t4_h=0.6, ram_gb=14,
            weights=("sgdrive",), diagnostic=True, label="R1.1 A8 sweep DIAGNOSTIC (EGO_CF_CALLS=20 STEPS=40)"),
        Lap("gtrs_dense.toad", "gtrs_dense", "toad", 2, env={"TOAD": "1"}, est_t4_h=3.5, est_note="assumed = hydra TOAD", ram_gb=9,
            weights=("gtrs_dense", "toad"), label="R1.2 method (TOAD=1)"),
        Lap("sgdrive.egocf", "sgdrive", "egocf", 2, env={"EGO_CF": "pick"}, est_t4_h=16.0, ram_gb=14, weights=("sgdrive",), label="R1.1 method (EGO_CF=pick), longest lap, last"),
    ]
    for lap in laps:
        lap.env = {**v3, **lap.env}
    # stage 3: new adapter rovers present in this checkout's registry.py
    for rover in registry_names():
        if rover in BUILT:
            continue
        laps.append(Lap(f"{rover}.v3", rover, "adapter", 3, env=dict(v3), weights=(rover,), label="new adapter baseline",
                        a100_only=rover in extra_a100_only))
    for extra in filter(None, os.environ.get("EXTRA_ROVERS", "").split(",")):
        if extra not in BUILT and not any(lap.rover == extra for lap in laps):
            laps.append(Lap(f"{extra}.v3", extra, "adapter", 3, env=dict(v3), weights=(extra,), label="extra rover (EXTRA_ROVERS)",
                            a100_only=extra in extra_a100_only))
    for lap in laps:
        if lap.rover in extra_a100_only:
            lap.a100_only = True
    return laps


def registry_names() -> list[str]:
    try:
        out = subprocess.check_output([sys.executable, str(JOB / "registry.py"), "names"], text=True, cwd=str(REPO), timeout=60)
        return out.split()
    except Exception as exc:  # noqa: BLE001
        log(f"WARN: could not read registry names ({exc})")
        return []


@dataclass
class Job:
    lap: Lap
    scene: str
    tag: str
    env: dict
    status: str = "pending"       # pending | done-results | done-gpubot | claimed | skip-a100 | skip-weights | skip-vram | skip-failed | skip-filter
    note: str = ""

    @property
    def id(self) -> str:
        return f"{self.lap.key}@{self.scene}"


def compute_tag(rover: str, env: dict) -> str:
    """The output tag infer.py will use, from the repo's own route.output_tag with this lap's environment."""
    code = (
        "import sys; sys.path.insert(0, %r); import route; "
        "print(route.output_tag(%r, route.resolve_mode(route.route_cmd_mode(), %r)))" % (str(JOB), rover, rover)
    )
    full = {**os.environ, **env}
    return subprocess.check_output([sys.executable, "-c", code], env=full, text=True, cwd=str(JOB), timeout=60).strip().splitlines()[-1]


def build_jobs(args) -> list[Job]:
    a100_only = set(filter(None, (args.a100_only or os.environ.get("A100_ONLY", "")).split(","))) | DEFAULT_A100_ONLY
    jobs: list[Job] = []
    scenes = [s for s in args.scenes.split(",") if s]
    for s in scenes:
        if s not in SCENES:
            sys.exit(f"unknown scene {s}; use {','.join(SCENES)}")
    for lap in catalogue(a100_only):
        for scene in lap.scenes:
            if scene not in scenes:
                continue
            env = dict(lap.env)
            if scene == "underwood":
                env["RANGE_WORLD"] = "underwood"
            if args.cold_start:
                env["START_V"] = "0"
            env["FRAME_EVERY"] = os.environ.get("FRAME_EVERY", FRAME_EVERY_LOCAL)
            env["PYTHONUNBUFFERED"] = "1"
            try:
                tag = compute_tag(lap.rover, env)
            except Exception as exc:  # noqa: BLE001
                log(f"SKIP {lap.key}@{scene}: cannot compute output tag ({exc})")
                continue
            jobs.append(Job(lap, scene, tag, env))
    return jobs


# --------------------------------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------------------------------
def now() -> dt.datetime:
    return dt.datetime.now().astimezone()


def log(msg: str) -> None:
    print(f"[{now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def sh(cmd: list[str], cwd: Path | None = None, check: bool = False, timeout: float | None = 600, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(cwd or REPO), text=True, capture_output=True, check=check, timeout=timeout,
                          env={**os.environ, **(env or {})})


def git(*a: str, cwd: Path | None = None, check: bool = False, timeout: float | None = 600) -> subprocess.CompletedProcess:
    ident = []
    if not sh(["git", "config", "user.email"], cwd=cwd).stdout.strip():
        ident = ["-c", "user.name=range-local-runner", "-c", "user.email=range-local@users.noreply.github.com"]
    return sh(["git", *ident, *a], cwd=cwd, check=check, timeout=timeout)


def machine_name(args) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "-", args.machine or os.environ.get("RANGE_MACHINE") or socket.gethostname() or "machine")


def gpu_info() -> dict:
    try:
        out = sh(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], timeout=30).stdout.strip().splitlines()
        if out:
            name, mem = [x.strip() for x in out[0].split(",")]
            return {"name": name, "vram_gb": round(float(mem) / 1024, 1), "count": len(out)}
    except Exception:  # noqa: BLE001
        pass
    return {"name": None, "vram_gb": 0.0, "count": 0}


def profile_of(args, gpu: dict) -> str:
    if args.profile != "auto":
        return args.profile
    return "a100" if gpu["vram_gb"] >= 30 else "t4"


def ram_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 1048576, 1)
    except Exception:  # noqa: BLE001
        pass
    return 0.0


def py_exe() -> str:
    exe = os.environ.get("RANGE_PYTHON")
    if exe:
        return exe
    cand = VENV / "bin" / "python"
    return str(cand) if cand.exists() else sys.executable


def run_env(extra: dict | None = None) -> dict:
    env = {**os.environ, **(extra or {})}
    if (VENV / "bin" / "python").exists() and not os.environ.get("RANGE_PYTHON"):
        env["PATH"] = f"{VENV / 'bin'}{os.pathsep}{env.get('PATH', '')}"   # download_weights.sh calls python3 / pip / hf from PATH
        env["VIRTUAL_ENV"] = str(VENV)
    return env


def fmt_h(h: float | None) -> str:
    return "?" if h is None else f"{h:.1f}"


# --------------------------------------------------------------------------------------------------------------
# remote state: results branch, GPU Bot's results on the code branch, claims
# --------------------------------------------------------------------------------------------------------------
def remote_of(args) -> str:
    return args.remote or os.environ.get("RESULTS_REMOTE") or "origin"


def fetch_ref(remote: str, branch: str, dest: str) -> bool:
    r = git("fetch", "--quiet", remote, f"+refs/heads/{branch}:{dest}", timeout=300)
    return r.returncode == 0


def ls_tree(ref: str, path: str = "") -> list[str]:
    r = git("ls-tree", "-r", "--name-only", ref, *([path] if path else []))
    return r.stdout.split("\n") if r.returncode == 0 else []


def show(ref: str, path: str) -> str | None:
    r = git("show", f"{ref}:{path}")
    return r.stdout if r.returncode == 0 else None


class Remote:
    """What is already done / claimed. Built from the results branch (all machines) and GPU Bot's out/ on the code branch."""

    def __init__(self, args) -> None:
        self.args = args
        self.remote = remote_of(args)
        self.branch = args.results_branch
        self.online = False
        self.done_results: dict[str, str] = {}     # tag -> machine
        self.done_gpubot: set[str] = set()
        self.claims: dict[str, list[dict]] = {}    # tag -> claims
        self.failed: dict[tuple[str, str], int] = {}   # (tag, machine) -> failed attempts
        self.has_results_branch = False

    def refresh(self) -> None:
        self.done_results.clear(); self.done_gpubot.clear(); self.claims.clear(); self.failed.clear()
        if not self.args.offline:
            ok = fetch_ref(self.remote, self.branch, f"refs/remotes/range-local/{self.branch}")
            self.has_results_branch = ok
            okc = fetch_ref(self.remote, CODE_BRANCH, f"refs/remotes/range-local/{CODE_BRANCH}")
            self.online = ok or okc
            if ok:
                self._scan_results_ref(f"refs/remotes/range-local/{self.branch}")
            if okc:
                self._scan_gpubot(f"refs/remotes/range-local/{CODE_BRANCH}")
        self._local_only()

    def _local_only(self) -> None:
        wt = RESULTS_WT
        if (wt / ".git").exists():     # unpushed local results count as done too
            for p in sorted((wt / "results").glob("*/summary.json")):
                self._add_result(p.parent.name)
            for p in sorted((wt / "failed").glob("*")):
                self._add_failed(p.name, local=True)
            for p in sorted((wt / "claims").glob("*.json")):
                self._add_claim(p.read_text())

    def _add_result(self, folder: str) -> None:
        tag, _, machine = folder.partition("__")
        self.done_results[tag] = machine

    def _add_failed(self, folder: str, local: bool = False) -> None:
        parts = folder.split("__")
        if len(parts) >= 2:
            k = (parts[0], parts[1])
            self.failed[k] = self.failed.get(k, 0) + 1

    def _add_claim(self, text: str) -> None:
        try:
            c = json.loads(text)
            lst = self.claims.setdefault(c["tag"], [])
            if not any(x.get("machine") == c.get("machine") for x in lst):
                lst.append(c)
        except Exception:  # noqa: BLE001
            pass

    def _scan_results_ref(self, ref: str) -> None:
        seen_fail: set[str] = set()
        for path in ls_tree(ref):
            parts = path.split("/")
            if len(parts) == 3 and parts[0] == "results" and parts[2] == "summary.json":
                self._add_result(parts[1])
            elif len(parts) >= 2 and parts[0] == "failed" and parts[1] not in seen_fail:
                seen_fail.add(parts[1]); self._add_failed(parts[1])
            elif len(parts) == 2 and parts[0] == "claims" and parts[1].endswith(".json"):
                txt = show(ref, path)
                if txt:
                    self._add_claim(txt)

    def _scan_gpubot(self, ref: str) -> None:
        base = "gpu_jobs/mars-three/out/"
        present = set()
        for p in ls_tree(ref, base.rstrip("/")):
            rest = p[len(base):]
            if p.startswith(base) and rest.startswith("mars_") and rest.endswith(".json") and "/" not in rest:
                present.add(rest[len("mars_"):-len(".json")])
        if not present:
            return
        try:
            rovers = json.loads(show(ref, base + "manifest.json") or "{}").get("rovers", {})
        except Exception:  # noqa: BLE001
            rovers = {}
        for tag in present:
            if rovers.get(tag, {}).get("state") == "loaded":
                self.done_gpubot.add(tag)

    def live_claim(self, tag: str, me: str) -> dict | None:
        for c in self.claims.get(tag, []):
            if c.get("machine") == me:
                continue
            try:
                started = dt.datetime.fromisoformat(c["started"])
            except Exception:  # noqa: BLE001
                continue
            if (now() - started).total_seconds() < CLAIM_TTL_H * 3600:
                return c
        return None


# --------------------------------------------------------------------------------------------------------------
# status of every job
# --------------------------------------------------------------------------------------------------------------
def classify(jobs: list[Job], args, profile: str, gpu: dict, rem: Remote, me: str) -> None:
    only = [p for p in (args.only or "").split(",") if p]
    skip = [p for p in (args.skip or "").split(",") if p]
    for j in jobs:
        key = j.id
        j.note = ""
        if only and not any(fnmatch.fnmatch(key, p) or fnmatch.fnmatch(j.tag, p) for p in only):
            j.status = "skip-filter"; continue
        if any(fnmatch.fnmatch(key, p) or fnmatch.fnmatch(j.tag, p) for p in skip):
            j.status = "skip-filter"; j.note = "--skip"; continue
        if j.lap.rover in HAND_PLACED and not (JOB / "cache" / "weights" / HAND_PLACED[j.lap.rover]).is_file():
            j.status = "skip-weights"; j.note = f"cache/weights/{HAND_PLACED[j.lap.rover]} not placed yet (no download source)"; continue
        if j.lap.a100_only and profile != "a100":
            j.status = "skip-a100"; j.note = "needs an A100-class GPU"; continue
        if gpu["vram_gb"] and j.lap.min_vram_gb > gpu["vram_gb"]:
            j.status = "skip-vram"; j.note = f"needs {j.lap.min_vram_gb:g} GB GPU"; continue
        if not args.force:
            if j.tag in rem.done_results:
                j.status = "done-results"; j.note = f"results/{j.tag}__{rem.done_results[j.tag]}"; continue
            if j.tag in rem.done_gpubot:
                j.status = "done-gpubot"; j.note = "GPU Bot (Kaggle) already pushed out/mars_*.json"; continue
            c = rem.live_claim(j.tag, me) if not args.no_claims else None
            if c:
                j.status = "claimed"; j.note = f"claimed by {c.get('machine')} at {c.get('started')}"; continue
            if rem.failed.get((j.tag, me), 0) >= MAX_ATTEMPTS and not args.retry_failed:
                j.status = "skip-failed"; j.note = f"{rem.failed[(j.tag, me)]} failed attempts here (use --retry-failed)"; continue
        j.status = "pending"


def order_jobs(jobs: list[Job], how: str) -> list[Job]:
    if how == "long-first":
        return sorted(jobs, key=lambda j: -(j.lap.est_t4_h or 0.0))
    return jobs


# --------------------------------------------------------------------------------------------------------------
# preflight checks (used by plan / dry-run and run)
# --------------------------------------------------------------------------------------------------------------
def weight_files(rover: str) -> list[str]:
    r = sh([sys.executable, str(JOB / "registry.py"), "expect", rover], timeout=60)
    return [x for x in r.stdout.split() if x]


def missing_weights(rover: str) -> list[str]:
    root = JOB / "cache" / "weights"
    return [f for f in weight_files(rover) if not (root / f).is_file() or (root / f).stat().st_size == 0]


def chrome_ready() -> tuple[bool, str]:
    exe = os.environ.get("RANGE_CHROME")
    if exe:
        return Path(exe).exists(), f"RANGE_CHROME={exe}"
    code = "from playwright.sync_api import sync_playwright\nwith sync_playwright() as p:\n print(p.chromium.executable_path)"
    r = sh([py_exe(), "-c", code], timeout=120, env=run_env())
    if r.returncode != 0:
        return False, "python playwright not importable (run setup)"
    path = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    return bool(path) and Path(path).exists(), path or "chromium path unknown"


def torch_cuda() -> str:
    r = sh([py_exe(), "-c", "import torch;print(torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"],
           timeout=180, env=run_env())
    return r.stdout.strip() if r.returncode == 0 else "torch not importable (run setup)"


def preflight(args, jobs: list[Job], gpu: dict, profile: str, rem: Remote) -> int:
    """Prints the environment; returns the number of blocking problems."""
    bad = 0
    print("== environment ==")
    print(f"repo            {REPO}  @ {git('rev-parse', '--short', 'HEAD').stdout.strip()}  ({git('rev-parse', '--abbrev-ref', 'HEAD').stdout.strip()})")
    print(f"state dir       {HOME}")
    print(f"machine         {machine_name(args)}   profile={profile}   GPU={gpu['name']} {gpu['vram_gb']} GB x{gpu['count']}   RAM={ram_gb()} GB")
    free = shutil.disk_usage(HOME if HOME.exists() else REPO).free / 1e9
    print(f"disk free       {free:.0f} GB   (recommended >= 60 GB: venv ~8 GB, weights ~12 GB, repo clones, one lap's frames ~0.3 GB)")
    if free < 30:
        print("  PROBLEM: less than 30 GB free"); bad += 1
    print(f"python          {py_exe()}  | {torch_cuda()}")
    if gpu["vram_gb"] == 0:
        print("  NOTE: no NVIDIA GPU detected (fine for 'plan'; 'run' needs one)")
    needs_chrome = any(j.scene == "underwood" for j in jobs if j.status == "pending")
    if needs_chrome:
        ok, where = chrome_ready()
        print(f"headless chrome {'ok' if ok else 'MISSING'}  {where}   (needed for the underwood laps)")
        if not ok:
            bad += 1
    print(f"results remote  {remote_of(args)}  branch {args.results_branch}   online={rem.online}   push={'off (--no-push)' if args.no_push else 'on'}")
    return bad


# --------------------------------------------------------------------------------------------------------------
# the plan (dry-run)
# --------------------------------------------------------------------------------------------------------------
def cmd_line(j: Job) -> str:
    keys = ["SETUP", "RANGE_WORLD", "START_V", "MODE", "STEPS", "SAME_START", "ROVER", "EGO_CF", "EGO_CF_CALLS", "TOAD", "ORACLE_EDGES", "FRAME_EVERY"]
    env = {**j.env, "ROVER": j.lap.rover}
    return " ".join(f"{k}={env[k]}" for k in keys if k in env) + " python3 gpu_jobs/mars-three/infer.py"


def print_plan(jobs: list[Job], args, check_weights: bool) -> None:
    print("\n== plan ==  (order = run order)")
    n = 0
    total = 0.0
    unknown = 0
    for j in jobs:
        run_it = j.status == "pending"
        n += run_it
        if run_it:
            if j.lap.est_t4_h is None:
                unknown += 1
            else:
                total += j.lap.est_t4_h
        est = fmt_h(j.lap.est_t4_h) + ("*" if j.lap.est_note else "")
        print(f"{'RUN ' if run_it else 'skip'} {j.id:34s} tag={j.tag:48s} est {est:>5s} h  [{j.status}{(': ' + j.note) if j.note else ''}]")
        if run_it and args.verbose:
            print(f"       {cmd_line(j)}")
            print(f"       {j.lap.label}")
        if check_weights and run_it:
            miss = []
            for r in j.lap.weights:
                miss += [f"{r}:{f}" for f in missing_weights(r)]
            if miss:
                print(f"       weights not downloaded yet ({len(miss)} files; 'run' fetches them automatically, or use 'setup'): {', '.join(miss[:3])}{' ...' if len(miss) > 3 else ''}")
    print(f"\n{n} laps to run; estimated T4 time for the laps that have an estimate: {total:.1f} h (+{unknown} laps without one)."
          " Estimates are Hellas T4 hours (* = derived); woods (underwood) laps are unmeasured (Chrome render adds time); an A100 should be faster.")
    names = registry_names()
    new = [x for x in names if x not in BUILT]
    print(f"new adapter rovers in this checkout's registry.py: {', '.join(new) if new else 'none'}")
    missing = [k for k in TOP10_KEYWORDS if not any(k in x for x in new)]
    if missing:
        print(f"top-10 adapter keywords with no registry entry in this checkout (skipped, log only): {', '.join(missing)}")


# --------------------------------------------------------------------------------------------------------------
# results worktree
# --------------------------------------------------------------------------------------------------------------
RESULTS_README = """# Range local-run results

Pushed automatically by gpu_jobs/mars-three/run_all_local.sh (a results branch of sudeshgm/range; never merged into code branches).

- results/<tag>__<machine>/   one folder per finished lap: summary.json, mars_<tag>.json[.gz] (full lap log with every model call),
  predictions_<tag>.json[.gz] (the model's plan at every call), trace_<tag>.json (controls, same shape as out/trace_v3*.json),
  run_meta_<tag>.txt, manifest_<tag>.json, frames/ (first frame + last ~5-8 s), lap.log.gz
- failed/<tag>__<machine>__<time>/   a lap that errored (summary.json, failure_tail.txt, lap.log.gz); retried on the next run
- claims/   which machine is running which lap right now (stops two machines running the same lap)
- results/summary_<machine>.csv|md   one row per lap for each machine
"""


def ensure_results_wt(args, rem: Remote) -> Path:
    wt = RESULTS_WT
    branch = args.results_branch
    ref = f"refs/remotes/range-local/{branch}"
    HOME.mkdir(parents=True, exist_ok=True)
    if not (wt / ".git").exists():
        git("worktree", "prune")     # forget a deleted .local-run/results-wt
        have_remote = git("rev-parse", "--verify", "--quiet", ref).returncode == 0
        have_local = git("rev-parse", "--verify", "--quiet", f"refs/heads/{branch}").returncode == 0
        if have_local:
            git("worktree", "add", str(wt), branch, check=True)
        elif have_remote:
            git("worktree", "add", "-b", branch, str(wt), ref, check=True)
        else:
            git("worktree", "add", "--detach", str(wt), "HEAD", check=True)
            git("checkout", "--orphan", branch, cwd=wt, check=True)
            git("rm", "-rf", "-q", ".", cwd=wt)
            for p in list(wt.iterdir()):
                if p.name != ".git":
                    shutil.rmtree(p) if p.is_dir() else p.unlink()
            (wt / "README.md").write_text(RESULTS_README)
            git("add", "-A", cwd=wt, check=True)
            git("commit", "-q", "-m", "results branch: init (run_all_local.sh)", cwd=wt, check=True)
        try:   # keep .local-run out of 'git status' of the code checkout
            excl = Path(git("rev-parse", "--git-path", "info/exclude").stdout.strip())
            excl = excl if excl.is_absolute() else REPO / excl
            if not excl.exists() or ".local-run/" not in excl.read_text():
                excl.parent.mkdir(parents=True, exist_ok=True)
                with excl.open("a") as fh:
                    fh.write("\n.local-run/\n")
        except Exception:  # noqa: BLE001
            pass
    return wt


def push_results(args, wt: Path, what: str) -> bool:
    """pull --rebase + push with retries. True when pushed (or push is off)."""
    if args.no_push:
        return True
    remote, branch = remote_of(args), args.results_branch
    for i in range(1, 7):
        if git("ls-remote", "--exit-code", "--heads", remote, branch, cwd=wt, timeout=120).returncode == 0:
            r = git("pull", "--rebase", "--quiet", remote, branch, cwd=wt, timeout=300)
            if r.returncode != 0:
                log(f"pull --rebase failed ({what}): {r.stderr.strip()[:300]}")
                git("rebase", "--abort", cwd=wt)
        r = git("push", "--quiet", remote, f"HEAD:refs/heads/{branch}", cwd=wt, timeout=600)
        if r.returncode == 0:
            return True
        log(f"push attempt {i}/6 failed ({what}): {r.stderr.strip()[:300]}")
        time.sleep(min(60, 5 * i))
    return False


def commit_all(wt: Path, msg: str) -> bool:
    git("add", "-A", cwd=wt)
    if git("diff", "--cached", "--quiet", cwd=wt).returncode == 0:
        return False
    git("commit", "-q", "-m", msg, cwd=wt, check=True)
    return True


def try_claim(args, rem: Remote, wt: Path, j: Job, me: str) -> bool:
    if args.no_claims or args.no_push:
        return True
    rem.refresh()
    c = None if args.force else rem.live_claim(j.tag, me)
    if c:
        log(f"SKIP {j.id}: claimed by {c.get('machine')} at {c.get('started')}")
        return False
    claim = {"tag": j.tag, "id": j.id, "machine": me, "started": now().isoformat(timespec="seconds"), "host": socket.gethostname()}
    cdir = wt / "claims"
    cdir.mkdir(exist_ok=True)
    (cdir / f"{j.tag}__{me}.json").write_text(json.dumps(claim, indent=1) + "\n")
    commit_all(wt, f"claim {j.tag} ({me})")
    if not push_results(args, wt, "claim"):
        log("WARN: could not push the claim; running anyway")
        return True
    rem.refresh()
    other = None if args.force else rem.live_claim(j.tag, me)
    if other and (other.get("started"), other.get("machine")) < (claim["started"], me):
        log(f"SKIP {j.id}: {other.get('machine')} claimed it first")
        (cdir / f"{j.tag}__{me}.json").unlink(missing_ok=True)
        commit_all(wt, f"release claim {j.tag} ({me})")
        push_results(args, wt, "release")
        return False
    return True


# --------------------------------------------------------------------------------------------------------------
# one lap
# --------------------------------------------------------------------------------------------------------------
def ensure_weights(j: Job) -> str | None:
    for r in [r for r in j.lap.weights if missing_weights(r)]:
        log(f"weights for {r} missing; downloading (download_weights.sh)")
        res = subprocess.run(["bash", str(JOB / "download_weights.sh")], cwd=str(REPO), env=run_env({"ROVER": r}))
        if res.returncode != 0:
            return f"download_weights.sh ROVER={r} failed (rc={res.returncode})"
        if missing_weights(r):
            return f"weights for {r} still missing after download: {missing_weights(r)[:3]}"
    return None


def infer_script() -> str:
    return os.environ.get("RANGE_INFER_PY") or str(JOB / "infer.py")


def run_infer(j: Job, logfile: Path, timeout_h: float) -> tuple[int, float]:
    env = run_env({**j.env, "ROVER": j.lap.rover})
    cmd = [py_exe(), infer_script()]
    t0 = time.time()
    last_echo = 0.0
    with logfile.open("w") as fh:
        fh.write(f"# {now().isoformat(timespec='seconds')} {cmd_line(j)}\n")
        fh.flush()
        proc = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                fh.write(line)
                if time.time() - last_echo > 60:
                    last_echo = time.time()
                    log(f"[{j.id}] {(time.time() - t0) / 3600:.2f} h  {line.rstrip()[:160]}")
                if timeout_h and time.time() - t0 > timeout_h * 3600:
                    fh.write(f"# TIMEOUT after {timeout_h} h, killed\n")
                    proc.kill()
                    break
            rc = proc.wait()
        except KeyboardInterrupt:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise
    return rc, time.time() - t0


def end_state(json_path: Path, world: str) -> dict:
    r = sh([py_exe(), str(Path(__file__).resolve()), "_endstate", str(json_path)], env=run_env({"RANGE_WORLD": world}), timeout=300)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        return {}


def gz_or_raw(data: str, dest: Path, raw_max: int = MARS_JSON_RAW_MAX) -> list[str]:
    b = data.encode()
    if len(b) <= raw_max:
        dest.write_bytes(b)
        return [dest.name]
    gzp = dest.with_name(dest.name + ".gz")
    with gzip.open(gzp, "wb", compresslevel=6) as fh:
        fh.write(b)
    return [gzp.name]


def collect(j: Job, rc: int, wall_s: float, logfile: Path, me: str, gpu: dict, profile: str, wt: Path, t_start: float, code_sha: str) -> tuple[Path, dict]:
    tag = j.tag
    mars_p = OUT / f"mars_{tag}.json"
    fresh = mars_p.exists() and mars_p.stat().st_mtime >= t_start - 1
    manifest_entry: dict = {}
    try:
        manifest_entry = json.loads((OUT / "manifest.json").read_text()).get("rovers", {}).get(tag, {})
    except Exception:  # noqa: BLE001
        pass
    state = manifest_entry.get("state")
    ok = rc == 0 and fresh and state == "loaded"
    stamp = now().strftime("%Y%m%dT%H%M%S")
    dest = wt / ("results" if ok else "failed") / (f"{tag}__{me}" if ok else f"{tag}__{me}__{stamp}")
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    files: list[str] = []
    summary: dict = {
        "id": j.id, "tag": tag, "rover": j.lap.rover, "scene": j.scene, "arm": j.lap.arm, "label": j.lap.label,
        "diagnostic": j.lap.diagnostic, "status": "ok" if ok else "failed", "rc": rc, "machine": me, "profile": profile,
        "gpu": gpu.get("name"), "gpu_vram_gb": gpu.get("vram_gb"), "code_sha": code_sha,
        "finished_at": now().isoformat(timespec="seconds"), "wall_clock_s": round(wall_s, 1), "wall_clock_gpu_h": round(wall_s / 3600, 3),
        "command": cmd_line(j), "manifest_state": state, "why": manifest_entry.get("why"),
    }
    if fresh:
        d = json.loads(mars_p.read_text())
        calls = d.get("calls", [])
        steps = d.get("steps", [])
        le = d.get("lap_events", {})
        events = le.get("events", [])
        es = end_state(mars_p, j.scene)
        pf = d.get("plan_follow") or {}
        sec = manifest_entry.get("seconds", {})
        summary.update({
            "finished": d.get("finished"), "stop_reason": d.get("stop_reason"),
            "distance_scored_m": d.get("scored_progress_m", d.get("progress_m")), "progress_m": d.get("progress_m"),
            "route_length_m": d.get("route_length_m"), "need_m": d.get("need_m"), "lap_time_s": d.get("lap_time_s"),
            "end_s_m": es.get("s"), "end_lateral_m": es.get("lateral_m"), "end_step": steps[-1]["step"] if steps else None,
            "end_t_s": steps[-1]["t"] if steps else None, "end_speed_mps": steps[-1].get("after", {}).get("v") if steps else None,
            "model_calls": len(calls), "off_road_s": le.get("off_road_s"), "max_dist_from_centreline_m": le.get("max_dist_from_centreline_m"),
            "solid_contact_rows": le.get("solid_contact_rows"), "last_event": events[-1] if events else None,
            "plan_follow": pf, "plan_follow_mean_err_m": pf.get("mean_err_m"), "plan_follow_mean_lon_m": pf.get("mean_lon_m"),
            "load_s": sec.get("load"), "render_s": sec.get("render"), "forward_s": sec.get("forward"),
            "round1_summary": d.get("round1_summary"), "round1_arm": d.get("round1_arm"), "setup": d.get("setup"),
            "cuda_max_mem_gib": max([c.get("cuda_max_mem_gib") or 0 for c in calls] or [0]),
            "world_json": manifest_entry.get("world_json"),
        })
        # full lap json (every call + row), gzip if big, slim as a last resort
        names = gz_or_raw(mars_p.read_text(), dest / f"mars_{tag}.json")
        if (dest / names[0]).stat().st_size > FILE_CAP_BYTES:
            (dest / names[0]).unlink()
            slim = dict(d)
            slim["calls"] = [{k: v for k, v in c.items() if k != "provenance"} for c in calls]
            slim["steps"] = [{k: v for k, v in s.items() if k != "controls"} for s in steps]
            slim["slimmed"] = "provenance and per-tick controls dropped (file over the size cap); controls are in trace_<tag>.json"
            names = gz_or_raw(json.dumps(slim), dest / f"mars_{tag}.json", raw_max=0)
            summary["mars_json_slimmed"] = True
        files += names
        # predictions: the model's plan at every call
        preds = [{"call": c.get("call"), "step": c.get("step"), "t": c.get("t"), "pose": c.get("pose"), "v": c.get("v"),
                  "command_fed": c.get("command_fed"), "selected_index": c.get("selected_index"),
                  "raw_plan": c.get("raw_plan"), "world_plan": c.get("world_plan")} for c in calls]
        files += gz_or_raw(json.dumps({"tag": tag, "rover": j.lap.rover, "scene": j.scene, "dt": d.get("dt"), "calls": preds}), dest / f"predictions_{tag}.json")
        # trace (controls): this lap's entry of the shared trace file, same shape
        tname = f"trace_v3{'' if j.scene == 'hellas' else '_' + j.scene}.json"
        try:
            tr = json.loads((OUT / tname).read_text())
            one = {**{k: v for k, v in tr.items() if k != "cars"}, "cars": {tag: tr["cars"][tag]}}
            files += gz_or_raw(json.dumps(one, indent=1), dest / f"trace_{tag}.json")
            summary["trace_path"] = f"results/{tag}__{me}/{files[-1]}"
        except Exception as exc:  # noqa: BLE001
            summary["trace_path"] = None
            summary["trace_note"] = f"no trace entry: {exc}"
        # frames: first frame + the last ~5 s (and the last two saved strides)
        saved: dict[int, list[Path]] = {}
        for p in (OUT / "frames").glob(f"{tag}_step*_cam_*.png"):
            m = re.search(r"_step(\d+)_cam_", p.name)
            if m:
                saved.setdefault(int(m.group(1)), []).append(p)
        if saved and steps:
            last_t = steps[-1]["t"]
            dt_row = d.get("dt", 0.5)
            keep = {s for s in saved if s * dt_row >= last_t - 5.0 - 1e-9}
            keep |= set(sorted(saved)[-2:]) | {min(saved)}
            total = 0
            chosen: list[int] = []
            for s in sorted(keep, reverse=True):
                size = sum(p.stat().st_size for p in saved[s])
                if total + size > SELECTED_FRAME_CAP_BYTES and chosen:
                    continue
                total += size
                chosen.append(s)
            (dest / "frames").mkdir(exist_ok=True)
            for s in chosen:
                for p in saved[s]:
                    shutil.copy2(p, dest / "frames" / p.name)
            summary["frames_pushed_steps"] = sorted(chosen)
            summary["frame_note"] = (f"frames are saved every {j.env.get('FRAME_EVERY')} calls (0.5 s each); pushed: the first frame, the frames "
                                     "within 5 s of the end and the last two saved ones")
    # run meta + manifest entry + log
    meta = OUT / f"run_meta_{tag}.txt"
    if meta.exists() and meta.stat().st_mtime >= t_start - 1:
        meta_text = re.sub(r"^commands_fed=.*$", "commands_fed=<see mars json>", meta.read_text(), flags=re.M)   # ~10 kB of repeated vectors
        (dest / meta.name).write_text(meta_text)
        files.append(meta.name)
    if manifest_entry:
        slim_entry = {k: v for k, v in manifest_entry.items() if k not in ("commands_fed", "model_call_steps", "frames")}
        (dest / f"manifest_{tag}.json").write_text(json.dumps(slim_entry, indent=1) + "\n")
        files.append(f"manifest_{tag}.json")
    raw_log = logfile.read_bytes()
    with gzip.open(dest / "lap.log.gz", "wb") as fh:
        fh.write(raw_log)
    files.append("lap.log.gz")
    if not ok:
        (dest / "failure_tail.txt").write_text(raw_log.decode(errors="replace")[-6000:])
    summary["files"] = files
    (dest / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return dest, summary


CSV_FIELDS = ["rover", "scene", "tag", "arm", "status", "finished", "stop_reason", "distance_scored_m", "progress_m", "need_m", "end_s_m",
              "end_lateral_m", "end_t_s", "model_calls", "off_road_s", "plan_follow_mean_err_m", "plan_follow_mean_lon_m", "wall_clock_gpu_h",
              "diagnostic", "machine", "gpu", "code_sha", "finished_at", "trace_path"]


def write_machine_summary(wt: Path, me: str) -> None:
    rows = []
    for sub in ("results", "failed"):
        for p in sorted((wt / sub).glob("*/summary.json")):
            s = json.loads(p.read_text())
            if s.get("machine") == me:
                rows.append(s)
    (wt / "results").mkdir(exist_ok=True)
    with (wt / "results" / f"summary_{me}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for s in rows:
            w.writerow({k: s.get(k) for k in CSV_FIELDS})
    lines = [f"# Range local-run summary: {me}", "",
             "| rover | scene | arm | status | distance scored (m) | end reason | s / lateral at end (m) | plan_follow err (m) | wall GPU h | trace |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for s in rows:
        lines.append(f"| {s['rover']} | {s['scene']} | {s['arm']}{' (diag)' if s.get('diagnostic') else ''} | {s['status']} | {s.get('distance_scored_m')} | {s.get('stop_reason')} | "
                     f"{s.get('end_s_m')} / {s.get('end_lateral_m')} | {s.get('plan_follow_mean_err_m')} | {s.get('wall_clock_gpu_h')} | {s.get('trace_path')} |")
    (wt / "results" / f"summary_{me}.md").write_text("\n".join(lines) + "\n")


def cleanup_lap_outputs(j: Job) -> None:
    for p in (OUT / "frames").glob(f"{j.tag}_step*.png"):
        p.unlink(missing_ok=True)
    for name in (f"mars_{j.tag}.json", f"run_meta_{j.tag}.txt"):
        (OUT / name).unlink(missing_ok=True)


# --------------------------------------------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------------------------------------------
def prepare(args):
    me = machine_name(args)
    gpu = gpu_info()
    profile = profile_of(args, gpu)
    jobs = build_jobs(args)
    rem = Remote(args)
    rem.refresh()
    classify(jobs, args, profile, gpu, rem, me)
    jobs = order_jobs(jobs, args.order or ("long-first" if profile == "a100" else "list"))
    return jobs, gpu, profile, rem, me


def cmd_plan(args) -> int:
    jobs, gpu, profile, rem, me = prepare(args)
    bad = preflight(args, jobs, gpu, profile, rem)
    print_plan(jobs, args, check_weights=True)
    print(f"\nplan only: nothing was run, downloaded or pushed. {bad} blocking problem(s) found." if bad
          else "\nplan only: nothing was run, downloaded or pushed. No blocking problems.")
    return 0


def cmd_status(args) -> int:
    jobs, gpu, profile, rem, me = prepare(args)
    print_plan(jobs, args, check_weights=False)
    if RESULTS_WT.exists():
        print("\n== finished laps on the results branch (local copy) ==")
        for p in sorted((RESULTS_WT / "results").glob("*/summary.json")):
            s = json.loads(p.read_text())
            print(f"{s['id']:30s} {str(s.get('machine')):14s} {str(s.get('stop_reason')):14s} scored {s.get('distance_scored_m')} m  "
                  f"end s={s.get('end_s_m')} lat={s.get('end_lateral_m')}  {s.get('wall_clock_gpu_h')} h")
    return 0


def cmd_run(args) -> int:
    if args.dry_run:
        return cmd_plan(args)
    jobs, gpu, profile, rem, me = prepare(args)
    if not gpu["vram_gb"] and not os.environ.get("RANGE_INFER_PY"):
        print("no NVIDIA GPU found (nvidia-smi). Refusing to run laps; use 'plan' for a dry run.")
        return 2
    bad = preflight(args, jobs, gpu, profile, rem)
    todo = [j for j in jobs if j.status == "pending"]
    if args.limit:
        todo = todo[: args.limit]
    print_plan(jobs, args, check_weights=False)
    if bad and not args.ignore_problems:
        print(f"\n{bad} blocking problem(s) above; fix them (setup) or pass --ignore-problems.")
        return 2
    if not todo:
        print("nothing to run.")
        return 0
    wt = ensure_results_wt(args, rem)
    code_sha = git("rev-parse", "HEAD").stdout.strip()
    if not args.no_push:   # prove the push works in the first minute, not after the first lap
        commit_all(wt, "init")
        if not push_results(args, wt, "initial push"):
            print("\nCannot push to the results branch. Fix git credentials (RUN_LOCAL.md, 'Push access') or use --no-push.")
            return 2
        rem.refresh()
    LOGS.mkdir(parents=True, exist_ok=True)
    log(f"starting {len(todo)} laps on {me} (profile {profile}); results -> {remote_of(args)} {args.results_branch}")
    done = failed = skipped = 0
    t_all = time.time()
    cur: Job | None = None
    try:
        for i, j in enumerate(todo, 1):
            if args.max_hours and (time.time() - t_all) / 3600 > args.max_hours:
                log(f"--max-hours {args.max_hours} reached; stopping before {j.id}")
                break
            rem.refresh()
            classify([j], args, profile, gpu, rem, me)     # re-check: another machine / GPU Bot may have finished it meanwhile
            if j.status != "pending":
                log(f"SKIP {j.id}: {j.status} {j.note}")
                skipped += 1
                continue
            if not try_claim(args, rem, wt, j, me):
                skipped += 1
                continue
            cur = j
            log(f"===== lap {i}/{len(todo)}: {j.id}  tag={j.tag}  est {fmt_h(j.lap.est_t4_h)} h =====")
            logfile = LOGS / f"{j.tag}__{now().strftime('%Y%m%dT%H%M%S')}.log"
            err = None if args.skip_weights else ensure_weights(j)
            t_start = time.time()
            if err:
                logfile.write_text(f"# not run: {err}\n")
                rc, wall = 97, 0.0
                log(f"FAILED before start: {err}")
            else:
                cleanup_lap_outputs(j)     # a failed lap can never be mistaken for a previous attempt's result
                rc, wall = run_infer(j, logfile, args.timeout_h)
            _dest, summary = collect(j, rc, wall, logfile, me, gpu, profile, wt, t_start, code_sha)
            (wt / "claims" / f"{j.tag}__{me}.json").unlink(missing_ok=True)
            write_machine_summary(wt, me)
            ok = summary["status"] == "ok"
            commit_all(wt, f"local-run {me}: {j.tag} {'rc=0' if ok else f'FAILED rc={rc}'} {summary.get('stop_reason')} "
                           f"scored {summary.get('distance_scored_m')} m, {summary.get('model_calls')} calls, {summary['wall_clock_gpu_h']} h "
                           f"on {gpu.get('name')} @ {code_sha[:7]}")
            pushed = push_results(args, wt, j.tag)
            log(f"{'DONE' if ok else 'FAILED'} {j.id}: {summary.get('stop_reason')} scored {summary.get('distance_scored_m')} m "
                f"end s={summary.get('end_s_m')} lat={summary.get('end_lateral_m')} plan_follow_err={summary.get('plan_follow_mean_err_m')} "
                f"{summary['wall_clock_gpu_h']} h; pushed={pushed}")
            if not pushed:
                log("WARN: push failed; the commit is kept locally and is retried after the next lap / next run")
            cur = None
            done += ok
            failed += not ok
            if (pushed or args.no_push) and not args.keep_local:
                cleanup_lap_outputs(j)
    except KeyboardInterrupt:
        log("interrupted; the lap in progress is not recorded")
        if cur is not None and not args.no_claims and not args.no_push:
            (wt / "claims" / f"{cur.tag}__{me}.json").unlink(missing_ok=True)
            if commit_all(wt, f"release claim {cur.tag} ({me}, interrupted)") and push_results(args, wt, "release"):
                log("claim released")
        return 130
    push_results(args, wt, "final")
    log(f"finished: {done} ok, {failed} failed, {skipped} skipped, {(time.time() - t_all) / 3600:.2f} h wall")
    return 0 if failed == 0 else 1


def cmd_setup(args) -> int:
    if sys.version_info < (3, 10):
        sys.exit("python >= 3.10 required")
    if not (VENV / "bin" / "python").exists():
        log(f"creating venv {VENV}")
        HOME.mkdir(parents=True, exist_ok=True)
        subprocess.check_call([sys.executable, "-m", "venv", str(VENV)])
    vpy = str(VENV / "bin" / "python")
    env = run_env()
    pip = [vpy, "-m", "pip", "install", "--quiet"]
    torch_cmd = pip + (["--index-url", os.environ["TORCH_INDEX_URL"]] if os.environ.get("TORCH_INDEX_URL") else []) + ["torch", "torchvision"]
    steps = [
        ("pip / wheel / setuptools", pip + ["--upgrade", "pip", "wheel", "setuptools"]),
        ("torch + torchvision", torch_cmd),
        ("python deps", pip + ["numpy", "scipy", "pillow", "opencv-python-headless", "timm", "einops", "transformers", "huggingface_hub>=1.0",
                               "safetensors", "pyyaml", "omegaconf", "scikit-learn", "gdown", "brotli>=1.2", "playwright"]),
    ]
    for name, cmd in steps:
        log(f"setup: {name}")
        if subprocess.run(cmd, env=env).returncode != 0:
            print(f"setup step failed: {name}")
            return 1
    log("setup: headless Chromium for the woods renderer (playwright)")
    if subprocess.run([vpy, "-m", "playwright", "install", "chromium"], env=env).returncode != 0:
        print("playwright install chromium failed")
        return 1
    if sys.platform.startswith("linux") and not os.environ.get("SKIP_CHROME_DEPS"):
        log("setup: Chromium system libraries (apt; needs sudo; skip with SKIP_CHROME_DEPS=1)")
        if subprocess.run([vpy, "-m", "playwright", "install-deps", "chromium"], env=env).returncode != 0:
            subprocess.run(["sudo", vpy, "-m", "playwright", "install-deps", "chromium"], env=env)
    ok, where = chrome_ready()
    print(f"chrome: {'ok' if ok else 'NOT READY'} ({where})")
    print(torch_cuda())
    log("setup: CPU sanity check (mars_scene.py --check)")
    subprocess.run([vpy, str(JOB / "mars_scene.py"), "--check"], cwd=str(REPO), env=env)
    if not args.no_weights:
        jobs, gpu, profile, rem, me = prepare(args)
        need: list[str] = []
        for j in jobs:
            if j.status == "pending" or args.all_weights:
                need += [r for r in j.lap.weights if r not in need]
        for r in need:
            if missing_weights(r):
                log(f"setup: weights {r}")
                if subprocess.run(["bash", str(JOB / "download_weights.sh")], cwd=str(REPO), env=run_env({"ROVER": r})).returncode != 0:
                    print(f"weights download failed for {r}")
                    return 1
            else:
                log(f"setup: weights {r} already present")
    print("setup done. Next: 'plan' (dry run), then 'run'.")
    return 0


def cmd_endstate(path: str) -> int:
    """Internal: s / lateral of the rover at the end of a lap (RANGE_WORLD in the environment)."""
    sys.path.insert(0, str(JOB))
    try:
        d = json.loads(Path(path).read_text())
        import mars_scene as ms  # noqa: PLC0415
        world = ms.World()
        last = d["steps"][-1]["after"]
        q = world.project(last["x"], last["z"])
        out = {"s": round(q["s"], 1), "lateral_m": round(q["lateral"], 2), "x": last["x"], "z": last["z"], "on_road": last.get("on_road")}
    except Exception as exc:  # noqa: BLE001
        out = {"error": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(out))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["setup", "plan", "run", "status", "_endstate"])
    ap.add_argument("path", nargs="?", help=argparse.SUPPRESS)
    ap.add_argument("--profile", choices=["auto", "t4", "a100"], default="auto", help="t4 skips A100-only models (default: auto from nvidia-smi, >=30 GB = a100)")
    ap.add_argument("--machine", help="label used in result folders / claims (default: hostname)")
    ap.add_argument("--scenes", default=",".join(SCENES), help="comma list: hellas,underwood")
    ap.add_argument("--only", help="comma list of globs on lap id (hydra_mdp.egocf@hellas) or tag, e.g. 'hydra_mdp.*,*@underwood'")
    ap.add_argument("--skip", help="comma list of globs to leave out")
    ap.add_argument("--a100-only", help="comma list of rovers that need an A100 (also env A100_ONLY)")
    ap.add_argument("--order", choices=["list", "long-first"], help="default: list on t4, long-first on a100")
    ap.add_argument("--cold-start", action="store_true", help="START_V=0 (cold-start arm; tags get the _sv suffix)")
    ap.add_argument("--remote", help="git remote name or URL for results (default origin, env RESULTS_REMOTE)")
    ap.add_argument("--results-branch", default=os.environ.get("RESULTS_BRANCH", RESULTS_BRANCH_DEFAULT))
    ap.add_argument("--no-push", action="store_true", help="commit results locally only")
    ap.add_argument("--no-claims", action="store_true", help="do not claim laps on the results branch")
    ap.add_argument("--offline", action="store_true", help="do not contact the remote (skips done / claimed checks)")
    ap.add_argument("--force", action="store_true", help="run even if results already exist")
    ap.add_argument("--retry-failed", action="store_true", help=f"retry laps that already failed {MAX_ATTEMPTS}x on this machine")
    ap.add_argument("--dry-run", action="store_true", help="same as the plan command")
    ap.add_argument("--limit", type=int, help="run at most N laps")
    ap.add_argument("--max-hours", type=float, help="do not start a new lap after this many hours")
    ap.add_argument("--timeout-h", type=float, default=float(os.environ.get("LAP_TIMEOUT_H", "30")), help="kill a lap after this many hours (0 = never)")
    ap.add_argument("--skip-weights", action="store_true", help="do not auto-download missing weights before a lap")
    ap.add_argument("--keep-local", action="store_true", help="keep out/ frames and mars json after a successful push")
    ap.add_argument("--ignore-problems", action="store_true")
    ap.add_argument("--no-weights", action="store_true", help="setup: skip weight downloads")
    ap.add_argument("--all-weights", action="store_true", help="setup: download weights for every lap, not just the pending ones")
    ap.add_argument("-v", "--verbose", action="store_true", help="plan: print the exact command of every lap")
    args = ap.parse_args()
    if args.command == "_endstate":
        return cmd_endstate(args.path)
    os.chdir(REPO)
    return {"setup": cmd_setup, "plan": cmd_plan, "run": cmd_run, "status": cmd_status}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
