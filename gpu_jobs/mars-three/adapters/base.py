"""The contract every rover's model meets, so infer.py's loop never branches on the rover.

  setup()       pinned repo, dependencies (torch never installed or changed), weight files present
  load()        the official class with every checkpoint tensor matched (n/n) -> self.model, self.info
  preprocess()  rendered NAVSIM frames + simulated ego status -> the model's own inputs (official feature code)
  forward()     the only place the model runs; returns its raw output and per-call extras for the log
  to_plan()     raw output -> plan.Plan in the NAVSIM ego frame (identity for the three NAVSIM planners)
  single()      MODE=single: the original one-forward load check, unchanged

step() chains preprocess -> forward -> to_plan and attaches a provenance record. Nothing in an adapter computes a
steer, throttle or brake; that is the inverter's job (infer.plant_action), from the plan only.
"""

from __future__ import annotations

import importlib
import subprocess
from pathlib import Path

import torch

import plan as plan_mod
import provenance
import registry


def run(cmd: list[str], cwd: Path | None = None) -> None:
    subprocess.check_call(cmd, cwd=cwd)


class Adapter:
    def __init__(self, spec: registry.RoverSpec, cache: Path) -> None:
        self.spec = spec
        self.rover = spec.name
        self.cache = cache
        self.info: dict = {}
        self.model = None
        self.forwards = 0
        self.device = "cpu"

    # lifecycle ------------------------------------------------------------------------------------------------------
    def setup(self) -> None:
        raise NotImplementedError

    def load(self) -> None:
        raise NotImplementedError

    def open(self) -> "Adapter":
        self.setup()
        self.load()
        return self

    def reset(self) -> None:
        """Clear per-point / per-sequence recurrent state. No-op by default (stateless adapters); probe_grid.py calls it before
        each probe point so a stateful adapter (heading_mem_d1) sees every point as a fresh start. The driving loop never calls it."""

    def prepare_preprocess(self) -> None:
        """Weight-free state preprocess() needs (e.g. a camera rig). load() calls it; CPU replays call it alone."""

    # per call -------------------------------------------------------------------------------------------------------
    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        raise NotImplementedError

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        raise NotImplementedError

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        """NAVSIM planners already return (1, poses, 3) in the NAVSIM ego frame at the plan's dt."""
        p = self.spec.plan
        if p.frame != "navsim_ego" or p.fields != "xyh":
            raise NotImplementedError(f"{self.rover}: plan frame {p.frame}/{p.fields} needs its own to_plan")
        return plan_mod.Plan(trajectory=raw, dt=p.dt, frame=p.frame)

    def step(self, frames: list[dict], ego: dict) -> tuple[plan_mod.Plan, dict, dict]:
        inputs = self.preprocess(frames, ego)
        raw, extra = self.forward(inputs)
        self.forwards += 1
        plan = self.to_plan(raw)
        rec = provenance.record(adapter=type(self).__name__, repo_sha=self.spec.repo_sha, inputs=inputs, raw=raw,
                                plan_trajectory=plan.trajectory, device=self.device, forward_index=self.forwards)
        return plan, extra, rec

    # MODE=single ----------------------------------------------------------------------------------------------------
    def single(self) -> dict:
        raise NotImplementedError


def legacy_single_command(trajectory: torch.Tensor) -> list[float]:
    """MODE=single only (the original load check): first pose -> [steer, throttle, brake] with fixed scales. Kept
    byte-for-byte so MODE=single output is unchanged; MODE=mars never uses it (the inverter does)."""
    pose = trajectory[0, 0]
    steer = float(max(-1.0, min(1.0, pose[2].item() / 0.4)))
    speed = float(torch.linalg.norm(pose[:2]).item() / 0.5)
    if speed < 0.4:
        return [round(steer, 3), 0.0, 1.0]
    throttle = float(max(0.0, min(1.0, speed / 6.0)))
    return [round(steer, 3), round(throttle, 3), 0.0]


def adapter_class(name: str) -> type[Adapter]:
    module, cls = registry.get(name).adapter.split(":")
    return getattr(importlib.import_module(module), cls)


def make_adapter(name: str, cache: Path) -> Adapter:
    return adapter_class(name)(registry.get(name), cache)
