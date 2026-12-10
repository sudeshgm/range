#!/usr/bin/env python3
"""CPU checks for the NAVSIM EgoStatusMLP adapter (adapters/ego_mlp.py). 6.5 MB of weights: runs fully on any box.

  /workspace/range-prep/venv/bin/python gpu_jobs/mars-three/test_ego_mlp.py

Checks: registry entry (no cameras, 8 x 0.5 s plan, digest); the MLP layout and the feature order (velocity,
acceleration, command) against the pinned official source text (cache/navsim-ltf, devkit-v1.1 0811876c, parsed with ast,
no nuplan import); the checkpoint loads strictly (8 tensors); inputs hold the ego status only and ignore the frames and
any extra ego key (target / goal / route); deterministic; the output follows the command (left > straight > right in y).
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import registry  # noqa: E402
from adapters.base import make_adapter  # noqa: E402
import adapters.ego_mlp as em  # noqa: E402
import mars_scene as ms  # noqa: E402

CACHE = JOB / "cache"
REPO = CACHE / "navsim-ltf"
DIGEST = "87d75b0f43d077ac3531370d7cccac98656d4e9b5ce5fa6618e28b7358b3a86b"
EGO = {"command": [0.0, 0.0, 1.0, 0.0], "velocity": [4.2, -0.03], "acceleration": [0.31, 0.02]}


def test_registry_entry():
    s = registry.get("ego_mlp")
    assert s.adapter == "adapters.ego_mlp:EgoMlpAdapter" and s.cams == () and ms.rover_cams("ego_mlp") == []
    assert (s.plan.poses, s.plan.dt, s.plan.fields, s.plan.frame) == (8, 0.5, "xyh", "navsim_ego")
    assert (s.history_frames, s.spawn_back, s.lidar, s.route_target, s.ego_can_bus) == (1, 16.0, "", "", False)
    assert s.repo_sha == "0811876c274e8b058ab2be9b3dcd4d37bd23f177"
    w = s.weights[0]
    assert (w.kind, w.repo, w.files) == ("hf", "autonomousvision/navsim_baselines",
                                          ("ego_status_mlp/ego_status_mlp_seed_0.ckpt",))
    assert dict(w.known_sha256) == {w.files[0]: DIGEST} and em.CKPT_BYTES == 6_518_594
    print("  registry: no cameras, 8 x 0.5 s xyh, navsim 0811876c, ego_status_mlp_seed_0.ckpt + sha256")


def test_matches_official_source():
    path = REPO / em.AGENT_FILE
    if not path.is_file():
        print(f"  SKIP official source check: no {path}")
        return
    src = path.read_text()
    tree = ast.parse(src)
    agent = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "EgoStatusMLPAgent")
    init = next(n for n in agent.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    seq = next(n for n in ast.walk(init) if isinstance(n, ast.Call) and ast.unparse(n.func) == "torch.nn.Sequential")
    layers = [ast.unparse(a) for a in seq.args]
    assert layers == ["torch.nn.Linear(8, hidden_layer_dim)", "torch.nn.ReLU()",
                      "torch.nn.Linear(hidden_layer_dim, hidden_layer_dim)", "torch.nn.ReLU()",
                      "torch.nn.Linear(hidden_layer_dim, hidden_layer_dim)", "torch.nn.ReLU()",
                      "torch.nn.Linear(hidden_layer_dim, self._trajectory_sampling.num_poses * 3)"], layers
    mine = em.build_mlp()
    assert [type(m).__name__ for m in mine] == ["Linear", "ReLU"] * 3 + ["Linear"]
    assert "torch.cat([velocity, acceleration, driving_command], dim=-1)" in src
    assert "SensorConfig.build_no_sensors()" in src and "reshape(-1, self._trajectory_sampling.num_poses, 3)" in src
    yaml = (REPO / "navsim/planning/script/config/common/agent/ego_status_mlp_agent.yaml").read_text()
    assert "hidden_layer_dim: 512" in yaml and "time_horizon: 4" in yaml and "interval_length: 0.5" in yaml
    print("  official: MLP 8-512-512-512-24 (ReLU), cat(velocity, acceleration, command), no sensors, 8 x 0.5 s")


def have_weights() -> bool:
    p = CACHE / "weights" / "ego_mlp" / em.CKPT_FILE
    return p.is_file() and p.stat().st_size == em.CKPT_BYTES


def test_preprocess_inputs():
    ad = make_adapter("ego_mlp", CACHE)
    junk = [{"cam_f0": object()}]  # frames are never read
    inp = ad.preprocess(junk, EGO)
    assert list(inp) == ["ego_status"] and inp["ego_status"].shape == (1, 8)
    assert inp["ego_status"][0].tolist() == [float(torch.tensor(x)) for x in [4.2, -0.03, 0.31, 0.02, 0, 0, 1, 0]]
    ego2 = {**EGO, "target": [9.0, 9.0], "goal": [1, 2], "route": [[1, 1]], "offset": 3.0, "history": [[1, 2, 3]]}
    assert torch.equal(ad.preprocess([], ego2)["ego_status"], inp["ego_status"])
    print("  preprocess: ego_status (1, 8) = velocity, acceleration, command; frames and extra keys ignored")


def test_real_checkpoint():
    if not have_weights():
        print("  SKIP real checkpoint: run ROVER=ego_mlp bash gpu_jobs/mars-three/download_weights.sh")
        return
    ad = make_adapter("ego_mlp", CACHE).open()
    assert ad.info["weights_matched"] == "8/8" and ad.info["params"] == 8 * 512 + 512 + 2 * (512 * 512 + 512) + 512 * 24 + 24
    assert (ad.info["ckpt_epoch"], ad.info["ckpt_global_step"]) == (49, 133000)
    ends = {}
    for name, cmd in (("left", [1.0, 0.0, 0.0, 0.0]), ("straight", [0.0, 1.0, 0.0, 0.0]), ("right", [0.0, 0.0, 1.0, 0.0])):
        inp = ad.preprocess([], {**EGO, "command": cmd})
        t1, e1 = ad.forward(inp)
        t2, _ = ad.forward(inp)
        assert t1.shape == (1, 8, 3) and torch.isfinite(t1).all() and torch.equal(t1, t2) and e1 == {}
        ends[name] = t1[0, -1].tolist()
    assert ends["left"][1] > ends["straight"][1] > ends["right"][1], ends
    assert all(e[0] > 0 for e in ends.values())
    plan = ad.to_plan(t1)
    assert plan.dt == 0.5 and plan.frame == "navsim_ego" and plan.trajectory.shape == (1, 8, 3)
    single = ad.single()
    assert single["state"] == "loaded" and single["poses"] == 8 and len(single["command"]) == 3
    print(f"  real: 8/8 strict, 4.2 m/s end pose left {[round(v, 2) for v in ends['left']]} straight "
          f"{[round(v, 2) for v in ends['straight']]} right {[round(v, 2) for v in ends['right']]}")


def main() -> None:
    tests = [test_registry_entry, test_matches_official_source, test_preprocess_inputs, test_real_checkpoint]
    for t in tests:
        t()
        print(f"OK {t.__name__}")
    print(f"OK {len(tests)} tests")


if __name__ == "__main__":
    main()
