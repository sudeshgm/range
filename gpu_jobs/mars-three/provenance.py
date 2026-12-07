"""Per-call proof that a plan came from the model's forward: digests of what went in and what came out.

A call record holds the adapter, pinned repo SHA, torch / device / dtype facts, sha256 of every input tensor (or input
file), sha256 of the raw output tensor plus its full-precision values, and the sha256 of the plan derived from it.
`check_record` recomputes the plan digest from the logged raw values with the adapter's to_plan, so a log whose
plans were edited, or not produced by to_plan(raw), fails. The full-precision raw values also make a later CPU
replay exact (the older logs only keep plans rounded to 4 decimals).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def sha256_tensor(t: torch.Tensor) -> str:
    t = t.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(f"{tuple(t.shape)}|{str(t.dtype)}|".encode())
    h.update(t.numpy().tobytes() if t.dtype != torch.bfloat16 else t.float().numpy().tobytes())
    return h.hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(value) -> object:
    """sha256 for tensors / arrays / files; recurses into dicts, lists and tuples; plain numbers and strings kept."""
    if isinstance(value, torch.Tensor):
        return {"sha256": sha256_tensor(value), "shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, np.ndarray):
        return digest(torch.from_numpy(np.ascontiguousarray(value)))
    if isinstance(value, Path):
        return {"file": value.name, "sha256": sha256_file(value)} if value.is_file() else {"file": value.name}
    if isinstance(value, dict):
        return {str(k): digest(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [digest(v) for v in value]
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return {"type": type(value).__name__}


def plan_sha256(trajectory: torch.Tensor) -> str:
    return sha256_tensor(trajectory.detach().float().cpu())


def record(*, adapter: str, repo_sha: str, inputs: dict, raw: torch.Tensor, plan_trajectory: torch.Tensor,
           device: str, forward_index: int) -> dict:
    raw_f = raw.detach().float().cpu()
    return {
        "adapter": adapter, "repo_sha": repo_sha, "torch": torch.__version__, "device": device,
        "forward_index": forward_index,
        "inputs": digest(inputs),
        "raw": {"sha256": sha256_tensor(raw_f), "shape": list(raw_f.shape), "values": raw_f.tolist()},
        "plan_sha256": plan_sha256(plan_trajectory),
    }


def check_record(rec: dict, to_plan) -> list[str]:
    """Problems with a call record: raw digest vs raw values, and plan digest vs to_plan(raw). Empty = consistent."""
    problems = []
    raw = torch.tensor(rec["raw"]["values"], dtype=torch.float32)
    if sha256_tensor(raw) != rec["raw"]["sha256"]:
        problems.append("raw values do not match the raw sha256")
    if plan_sha256(to_plan(raw).trajectory) != rec["plan_sha256"]:
        problems.append("plan is not to_plan(raw)")
    return problems


def dumps(rec: dict) -> str:
    return json.dumps(rec, sort_keys=True)
