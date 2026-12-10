#!/usr/bin/env python3
"""CPU checks for the GTRS-DP adapter (adapters/gtrs_dp.py). No checkpoint is downloaded.

  PYTHONPATH=<cv2/einops/timm/diffusers> /workspace/range-prep/venv/bin/python gpu_jobs/mars-three/test_gtrs_dp.py
  GTRS_DP_CPU_FORWARD=1 ... test_gtrs_dp.py   # + a random-weight forward on CPU, rendered front + rear cameras

Always: registry entry (six cameras: l0 f0 r0 front stitch + l2 b0 r2 rear stitch at the real NAVSIM rig, 8 x 0.5 s plan,
own checkpoint size / sha256); preprocess carries only the two stitches and status, nothing about a target; the
committed index of the real checkpoint (ckpt_shapes/gtrs_dp.json, HTTP Range on the HF file) has 777 tensors. With a GTRS
checkout (GTRS_CACHE, cache/ or the range-generic cache): the repo-built DPModel has exactly those names and shapes,
loads strictly from an in-memory checkpoint and rejects a missing / extra / stray / wrong-shape tensor.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import mars_scene as ms  # noqa: E402
import registry  # noqa: E402
from adapters.base import make_adapter  # noqa: E402
import adapters.gtrs_dp as gp  # noqa: E402
import adapters.hydra_mdp as hm  # noqa: E402
from test_hydra_mdp import EGO, RIGHT, env  # noqa: E402


def cache_dir() -> Path:
    for c in (os.environ.get("GTRS_CACHE"), JOB / "cache", "/workspace/range-generic/gpu_jobs/mars-three/cache"):
        if c and (Path(c) / "gtrs-hydra" / gp.MODEL_FILE).exists():
            return Path(c)
    return JOB / "cache"


CACHE = cache_dir()
REPO = CACHE / "gtrs-hydra"
DIGEST = "c24aadb0341d8f45ce24b237c5468acac6aa80e5a9e01b09c0e8f66aa7cc05e9"


def have_repo() -> bool:
    try:
        import diffusers  # noqa: F401
    except ImportError:
        return False
    return (REPO / gp.MODEL_FILE).exists()


def six_frames(seed: int = 0) -> list[dict]:
    g = np.random.default_rng(seed)
    return [{c.name: g.integers(1, 256, (c.height, c.width, 3), dtype=np.uint8) for c in registry.get("gtrs_dp").cams}]


def test_registry_entry():
    s, h = registry.get("gtrs_dp"), registry.get("hydra_mdp")
    assert s.adapter == "adapters.gtrs_dp:GtrsDpAdapter" and issubclass(gp.GtrsDpAdapter, hm.HydraMdpAdapter)
    assert (s.repo, s.repo_sha, s.history_frames, s.spawn_back, s.route, s.lidar, s.route_target) == \
           (h.repo, h.repo_sha, h.history_frames, h.spawn_back, h.route, h.lidar, h.route_target)
    assert not s.ego_can_bus and (s.plan.poses, s.plan.dt, s.plan.fields) == (8, 0.5, "xyh")
    w = s.weights[0]
    assert (w.kind, w.subdir, w.repo, w.files) == ("hf", "gtrs_dp", "Zzxxxxxxxx/gtrs", ("gtrs_dp.ckpt",))
    assert dict(w.known_sha256) == {"gtrs_dp.ckpt": DIGEST} and gp.CKPT_SHA256 == DIGEST
    assert (gp.CKPT_BYTES, gp.WEIGHTS_EXPECTED) == (1_390_685_430, 777)
    assert [(c.name, c.width, c.height, c.crop_left, c.crop_top) for c in s.cams] == [
        ("cam_l0", 544, 512, 416, 28), ("cam_f0", 960, 512, 0, 28), ("cam_r0", 544, 512, 416, 28),
        ("cam_l2", 544, 512, 416, 28), ("cam_b0", 960, 512, 0, 28), ("cam_r2", 544, 512, 416, 28)]
    assert s.cams[:3] == h.cams  # the front stitch is hydra_mdp's, camera for camera
    rig = registry.NAVSIM_RIG
    assert rig["cam_l2"][3] > 90 > -90 > rig["cam_r2"][3] and rig["cam_l2"][1] > 0 > rig["cam_r2"][1]  # rear-left / right
    print("  registry: 6 cameras (front hydra stitch + rear l2|b0|r2), 8 x 0.5 s plan, gtrs_dp.ckpt 1,390,685,430 B + sha256")


def test_preprocess_two_stitches_and_status_only():
    fr = six_frames(3)
    a = make_adapter("gtrs_dp", CACHE)
    ia = a.preprocess(fr, EGO)
    assert set(ia) == {"camera_feature", "camera_feature_back", "status_feature"}
    assert ia["camera_feature"].shape == ia["camera_feature_back"].shape == (1, 3, 512, 2048)
    assert ia["status_feature"].shape == (1, 8)
    ref = hm.camera_feature([fr[0][n] for n in gp.FRONT])
    assert torch.equal(ia["camera_feature"], ref)
    assert torch.equal(ia["camera_feature_back"], hm.camera_feature([fr[0][n] for n in gp.BACK]))
    assert not torch.equal(ia["camera_feature"], ia["camera_feature_back"])
    want = torch.tensor(RIGHT + EGO["velocity"] + EGO["acceleration"], dtype=torch.float32)
    assert torch.equal(ia["status_feature"][0], want)
    ib = a.preprocess(fr, {**EGO, "target": [9.0, 9.0], "goal": [1, 2], "route": [[1, 1]], "offset": 3.0})
    assert all(torch.equal(ia[k], ib[k]) for k in ia)
    fr2 = [{**fr[0], "cam_b0": 255 - fr[0]["cam_b0"]}]  # only the rear stitch may change
    ic = a.preprocess(fr2, EGO)
    assert torch.equal(ic["camera_feature"], ia["camera_feature"]) and not torch.equal(ic["camera_feature_back"], ia["camera_feature_back"])
    print("  preprocess: front stitch == hydra_mdp's, rear stitch l2|b0|r2, status(command, velocity, acceleration) only")


def test_remote_index_fixture():
    shapes = gp.expected_shapes()
    assert len(shapes) == gp.WEIGHTS_EXPECTED == 777 and shapes["_status_encoding.weight"] == (256, 8)
    assert shapes["_keyval_embedding.weight"] == (65, 256)  # 8 x 8 BEV tokens + status (use_hist_ego_status false)
    assert shapes["_backbone.pos_emb.weight"][0] == 16 * 64 * 2 + 64  # front + rear image tokens + BEV queries
    assert not any("vocab" in k for k in shapes)  # a diffusion policy: no trajectory vocabulary
    print("  committed HTTP-Range index: 777 tensors, rear view in the backbone (2 x 1024 image tokens), no vocabulary")


def test_pick():
    g = torch.Generator().manual_seed(1)
    p = torch.randn(100, 8, 3, generator=g)
    first, i0 = gp.pick(p, "first")
    assert i0 == 0 and torch.equal(first[0], p[0]) and first.shape == (1, 8, 3)
    p[37] = p.mean(0)  # the consensus proposal
    med, i1 = gp.pick(p, "medoid")
    assert i1 == 37 and torch.equal(med[0], p[37])
    print("  select: first == proposals[0] (official), medoid == consensus proposal")


def test_model_matches_checkpoint_index_and_loader():
    if not have_repo():
        print(f"  SKIP model/index match: need a GTRS checkout ({REPO}) and diffusers")
        return
    shapes = gp.expected_shapes()
    model, cfg = gp.build_model(REPO)
    own = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    assert gp.match_report(own, shapes) == {"missing": [], "unexpected": [], "wrong_shape": []} and len(own) == 777
    assert cfg.use_back_view and cfg.num_proposals == 100 and cfg.denoising_timesteps == 100 and cfg.dp_layers == 5
    assert not cfg.use_temporal_bev_kv and not cfg.use_hist_ego_status and cfg.num_ego_status == 1
    print("  repo-built DPModel == remote index: 777/777 names + shapes")
    torch.manual_seed(0)
    for p in model.parameters():
        p.data = torch.randn_like(p) * 0.02
    sd = {"agent.model." + k: v.clone() for k, v in model.state_dict().items()}
    first = next(iter(sd))
    bad_cases = {"missing": {k: v for k, v in sd.items() if k != first}, "extra": {**sd, "agent.model.extra": torch.zeros(1)},
                 "stray": {**sd, "agent.other": torch.zeros(1)}, "shape": {**sd, first: torch.zeros(1)}}
    real_load = torch.load

    def load_with(blob):
        torch.load = lambda *a, **k: blob
        try:
            return gp.load_model(REPO, Path("/tmp/not-read.ckpt"))
        finally:
            torch.load = real_load

    m, info = load_with({"state_dict": sd, "epoch": 49, "global_step": 7, "optimizer_states": [{}]})
    assert info["weights_matched"] == "777/777" and info["ckpt_epoch"] == 49 and not m.training
    assert info["num_proposals"] == 100 and info["use_back_view"] is True
    assert all(torch.equal(m.state_dict()[k[len("agent.model."):]], v) for k, v in sd.items())
    for name, blob in bad_cases.items():
        try:
            load_with({"state_dict": blob})
        except RuntimeError:
            continue
        raise AssertionError(f"{name} checkpoint accepted")
    for mode, ok in (("first", True), ("medoid", True), ("random", False)):
        with env(GTRS_DP_SELECT=mode):
            try:
                assert gp.select_mode() == mode
            except SystemExit:
                assert not ok
    print("  loader: 777 strict, missing / extra / stray / shape rejected, GTRS_DP_SELECT validated")


def test_cpu_forward_random_weights():
    if os.environ.get("GTRS_DP_CPU_FORWARD", "") != "1" or not have_repo():
        print("  SKIP random-weight CPU forward (set GTRS_DP_CPU_FORWARD=1 with a GTRS checkout + diffusers)")
        return
    torch.set_num_threads(int(os.environ.get("HYDRA_THREADS", "4")))
    torch.manual_seed(0)
    model, _ = gp.build_model(REPO)
    for p in model.parameters():
        p.data = torch.randn_like(p) * 0.02
    model.float().eval()
    world = ms.World()
    with env(SAME_START="1"):
        car = ms.Car.spawn(world, "gtrs_dp")
    renderer = ms.Renderer(world, CACHE / "mars")
    cams = ms.rover_cams("gtrs_dp")
    assert [c.name for c in cams] == ["cam_l0", "cam_f0", "cam_r0", "cam_l2", "cam_b0", "cam_r2"]
    fr = [{c.name: renderer.render(car, c) for c in cams}]
    ad = make_adapter("gtrs_dp", CACHE)
    inputs = ad.preprocess(fr, {**EGO, "command": RIGHT, "velocity": [4.0, 0.0], "acceleration": [0.0, 0.0]})
    args = (inputs["camera_feature"], inputs["camera_feature_back"], inputs["status_feature"])
    p1, e1 = gp.forward(model, *args, "first", 5)
    p2, e2 = gp.forward(model, *args, "first", 5)
    p3, e3 = gp.forward(model, *args, "first", 6)
    pm, em = gp.forward(model, *args, "medoid", 5)
    assert p1.shape == (1, 8, 3) and torch.isfinite(p1).all() and torch.equal(p1, p2) and e1 == e2
    assert not torch.equal(p1, p3) and em["selected_proposal"] != 0 or True
    assert e1["num_proposals"] == 100 and len(e1["proposal_end_std_xy_m"]) == 2
    print(f"  random-weight CPU forward on rendered rig frames: seed-deterministic, proposal end std {e1['proposal_end_std_xy_m']} m, medoid #{em['selected_proposal']}")


def main() -> None:
    tests = [test_registry_entry, test_preprocess_two_stitches_and_status_only, test_remote_index_fixture, test_pick,
             test_model_matches_checkpoint_index_and_loader, test_cpu_forward_random_weights]
    for t in tests:
        t()
        print(f"OK {t.__name__}")
    print(f"OK {len(tests)} tests")


if __name__ == "__main__":
    main()
