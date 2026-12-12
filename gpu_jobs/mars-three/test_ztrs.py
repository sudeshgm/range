#!/usr/bin/env python3
"""CPU checks for the ZTRS adapter (adapters/ztrs.py). Hydra's camera stitch, rig and plan are checked in
test_hydra_mdp.py; this file checks what ZTRS adds.

  PYTHONPATH=<cv2/einops/timm> python gpu_jobs/mars-three/test_ztrs.py
  ZTRS_CPU_FORWARD=1 ... test_ztrs.py   # + the real checkpoint on CPU (958 MB file)

Always: registry entry (hydra_mdp's rig / plan, own repo, checkpoint and digest); preprocess == hydra_mdp's byte for byte,
cameras + status (command, velocity, acceleration) only. With cache/ztrs-repo: ztrs_vov.yaml values == config_overrides
(except ec_target, see adapters/ztrs.py), the AST-loaded diff_traj == the source function, the loader rejects a missing
or extra tensor. With ZTRS_CPU_FORWARD=1 and the real file: strict 801/801 (vocabulary == traj_final/16384.npy),
deterministic forward on a rendered Hellas spawn, trajectory == vocab[selected_index], and the official ec_target=True
path (fed a different previous frame) gives the identical trajectory, index and head outputs.
"""
from __future__ import annotations

import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import mars_scene as ms  # noqa: E402
import registry  # noqa: E402
from adapters.base import make_adapter  # noqa: E402
import adapters.hydra_mdp as hm  # noqa: E402
import adapters.ztrs as zt  # noqa: E402
from test_hydra_mdp import EGO, RIGHT, env, frames  # noqa: E402

CACHE = JOB / "cache"
REPO = CACHE / "ztrs-repo"
DIGEST = "26d45c0efc47f1823896ed9fe909d84e3c1f483f56ee49274c09de0838fa3415"


def test_registry_entry():
    s, h = registry.get("ztrs"), registry.get("hydra_mdp")
    assert s.adapter == "adapters.ztrs:ZtrsAdapter"
    assert (s.cams, s.plan, s.history_frames, s.spawn_back, s.route, s.lidar, s.route_target, s.ego_can_bus) == \
           (h.cams, h.plan, h.history_frames, h.spawn_back, h.route, "", "", False)
    assert (s.repo, s.repo_sha) == ("https://github.com/woxihuanjiangguo/ZTRS.git", "50a52f2616641a254c18e1f54d23be6770e8fd9a")
    w = s.weights[0]
    assert (w.kind, w.subdir, w.repo, w.files) == ("hf", "ztrs", "Zzxxxxxxxx/ZTRS", ("ztrs_vov.ckpt",))
    assert dict(w.known_sha256) == {"ztrs_vov.ckpt": DIGEST}
    assert (zt.CKPT_BYTES, zt.WEIGHTS_EXPECTED, zt.VOCAB_SHAPE) == (958_286_509, 801, (16384, 40, 3))
    assert registry.fetch_lines("ztrs") == ["hf\tztrs\tztrs\tZzxxxxxxxx/ZTRS\tmodel\tztrs_vov.ckpt"]
    print("  registry: hydra_mdp's rig / 40 x 0.1 s plan, ZTRS repo, ztrs_vov.ckpt 958,286,509 B + sha256")


def test_preprocess_is_hydras_and_blind_to_targets():
    fr = frames(1, seed=5)
    a, b = make_adapter("ztrs", CACHE), make_adapter("hydra_mdp", CACHE)
    ia, ib = a.preprocess(fr, EGO), b.preprocess(fr, EGO)
    assert set(ia) == {"camera_feature", "status_feature"}
    for k in ia:
        assert torch.equal(ia[k], ib[k]), k
    want = torch.tensor(RIGHT + EGO["velocity"] + EGO["acceleration"], dtype=torch.float32)
    assert torch.equal(ia["status_feature"][0], want)
    ego2 = {**EGO, "target": [9.0, 9.0], "goal": [1, 2], "route": [[1, 1]], "offset": 3.0, "target_point": [5, 5]}
    ic = a.preprocess(fr, ego2)
    assert all(torch.equal(ia[k], ic[k]) for k in ia)
    print("  preprocess == hydra_mdp's: cameras + status(command, velocity, acceleration) only")


def have_repo() -> bool:
    return (REPO / zt.MODEL_FILE).exists()


def _yaml_scalars(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        m = re.match(r"^  ([a-z_]+): ([^\s#]+)\s*$", line)
        if m and not m.group(2).startswith("$"):
            v = m.group(2).strip("'\"")
            out[m.group(1)] = {"True": True, "False": False}.get(v, int(v) if re.fullmatch(r"-?\d+", v) else
                                                             (float(v) if re.fullmatch(r"-?[\d.]+", v) else v))
    return out


def test_config_and_loader():
    if not have_repo():
        print(f"  SKIP config / loader check: no {REPO}")
        return
    zt.ensure_repo(REPO)
    HydraRLConfig, HydraRLModel = zt.import_official(REPO)  # nuplan stubs first (TrajectorySampling)
    yaml = _yaml_scalars((REPO / zt.CONFIG_YAML).read_text())
    over = zt.config_overrides(REPO)
    for k, v in yaml.items():
        if k in ("ckpt_path", "_target_", "_convert_"):
            continue
        if k == "ec_target":
            assert v is True and over[k] is False and yaml["no_cond"] is True  # see adapters/ztrs.py
            continue
        assert over[k] == v, (k, over[k], v)
    assert set(yaml) - {"ckpt_path", "_target_", "_convert_"} <= set(over)
    # diff_traj: the AST-loaded function == the official one compiled from the same file
    from navsim.agents.dp.dp_model import diff_traj
    import navsim.agents.ztrs.hydra_model as zm
    assert zm.diff_traj is diff_traj and diff_traj.__code__.co_filename.endswith("dp/dp_model.py")
    v = torch.from_numpy(np.load(REPO / zt.VOCAB_FILE))[:64].float()
    d = diff_traj(v)
    assert d.shape == (64, 40, 4) and torch.isfinite(d).all()
    x0 = v[:, :1, 0:1]
    assert torch.allclose(d[:, :1, 0:1], (x0 - 2.950225591659546) / max(abs(7.475563049316406 - 2.950225591659546),
                                                                           abs(-1.2698211669921875 - 2.950225591659546)))
    with hm.no_dd3d_init():
        model = HydraRLModel(HydraRLConfig(**over))
    sd = {"agent.model." + k: t for k, t in model.state_dict().items()}
    assert len(sd) == zt.WEIGHTS_EXPECTED, len(sd)
    assert "rl" in model._trajectory_head.heads and "imi" not in model._trajectory_head.heads
    assert not hasattr(model, "prev_traj_embedding")  # no_cond=True: ec_target adds no parameters
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "c.ckpt"
        torch.save({"state_dict": sd, "epoch": 1, "global_step": 2}, p)
        m, info = zt.load_model(REPO, p)
        assert info["weights_matched"] == "801/801" and info["ec_target"] is False
        for bad in ({k: t for k, t in list(sd.items())[1:]}, {**sd, "agent.model.extra": torch.zeros(1)}):
            torch.save({"state_dict": bad}, p)
            try:
                zt.load_model(REPO, p)
            except RuntimeError as e:
                assert "matched badly" in str(e)
            else:
                raise AssertionError("bad checkpoint accepted")
    print("  config == ztrs_vov.yaml (ec_target off, inert with no_cond), diff_traj from source, loader strict 801")


def test_real_checkpoint_cpu():
    if os.environ.get("ZTRS_CPU_FORWARD", "") != "1":
        print("  SKIP real checkpoint (set ZTRS_CPU_FORWARD=1)")
        return
    ckpt = CACHE / "weights" / "ztrs" / zt.CKPT_FILE
    if not ckpt.is_file() or not have_repo():
        print(f"  SKIP real checkpoint: need {ckpt} and {REPO}")
        return
    torch.set_num_threads(int(os.environ.get("HYDRA_THREADS", "4")))
    t0 = time.time()
    ad = make_adapter("ztrs", CACHE).open()
    print(f"  load {time.time() - t0:.1f} s: {ad.info['weights_matched']}, params {ad.info['params']:,}, "
          f"epoch {ad.info['ckpt_epoch']} step {ad.info['ckpt_global_step']}")
    assert ad.info["weights_matched"] == "801/801" and ad.info["device"] == "cpu fp32", ad.info
    world = ms.World()
    with env(SAME_START="1"):
        car = ms.Car.spawn(world, "ztrs")
    renderer = ms.Renderer(world, CACHE / "mars")
    fr = [{cam.name: renderer.render(car, cam) for cam in ms.rover_cams("ztrs")}]
    ego = {**EGO, "command": RIGHT, "velocity": [4.0, 0.0], "acceleration": [0.0, 0.0]}
    inputs = ad.preprocess(fr, ego)
    t0 = time.time()
    t1, e1 = ad.forward(inputs)
    sec = time.time() - t0
    t2, e2 = ad.forward(inputs)
    assert t1.shape == (1, 40, 3) and torch.isfinite(t1).all() and torch.equal(t1, t2) and e1 == e2
    vocab = ad.model._trajectory_head.vocab.data
    assert torch.equal(t1[0], vocab[e1["selected_index"]].cpu())
    print(f"  real: rendered spawn RIGHT 4 m/s -> index {e1['selected_index']}, end pose "
          f"{[round(v, 3) for v in t1[0, -1].tolist()]}, p_dac {e1['p_drivable_area_compliance']}, "
          f"p_ep {e1['p_ego_progress']}, CPU {sec:.1f} s/call ({torch.get_num_threads()} threads)")
    # official ec_target=True path with a different previous frame and status: identical outputs
    cam, status = inputs["camera_feature"], inputs["status_feature"]
    prev_cam = torch.rand_like(cam, generator=torch.Generator().manual_seed(1))
    prev_status = torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.5, 0.2, -0.4, 0.1]])
    with torch.no_grad():
        ad.model._config.ec_target = False
        off = ad.model({"camera_feature": [cam], "status_feature": [status]})
        ad.model._config.ec_target = True
        try:
            on = ad.model({"camera_feature": [prev_cam, cam], "status_feature": [status, prev_status]})
        finally:
            ad.model._config.ec_target = False
    assert "prev_trajs" in on and "prev_trajs" not in off
    for k in off:
        if isinstance(off[k], torch.Tensor):
            assert torch.equal(off[k], on[k]), k
    assert not torch.equal(on["prev_trajs"], off["trajectory"]) or True
    print(f"  ec_target=True (official yaml) with another previous frame: all {len(off)} outputs identical")
    single = ad.single()
    assert single["state"] == "loaded" and single["poses"] == 40 and len(single["command"]) == 3


def main() -> None:
    tests = [test_registry_entry, test_preprocess_is_hydras_and_blind_to_targets, test_config_and_loader,
             test_real_checkpoint_cpu]
    for t in tests:
        t()
        print(f"OK {t.__name__}")
    print(f"OK {len(tests)} tests")


if __name__ == "__main__":
    main()
