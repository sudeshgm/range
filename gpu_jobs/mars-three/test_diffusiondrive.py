#!/usr/bin/env python3
"""CPU tests for the DiffusionDrive adapter (adapters/diffusiondrive.py) and the synthesized NAVSIM LiDAR (lidar.py).

  PYTHONPATH=<cv2/einops/timm> /workspace/range-prep/venv/bin/python gpu_jobs/mars-three/test_diffusiondrive.py

Always: the registry entry, the LiDAR ray model against real NAVSIM ground returns, a ray-cast scan of the Hellas
scene, preprocess, sanity mirror / blank helpers on a frame with a cloud, to_plan + provenance, and the lap loop with
ROUTE_CMD=turn / straight (forward replaced by a fixed plan; the saved frames include the LiDAR BEV PNG). With the
pinned clone in cache/DiffusionDrive (+ cv2, torchvision): preprocess == the official TransfuserFeatureBuilder
(_get_camera_feature, _get_lidar_feature, compute_features) run from source, and the official config values. With
cache/weights/diffusiondrive/diffusiondrive_navsim_88p1_PDMS (and DD_CPU_FORWARD != 0): strict 763/763 load, seeded
deterministic forwards on rendered frames + ray-cast LiDAR, MODE=single, one real call through the lap loop.
DD_REAL_PCD=<a NAVSIM MergedPointCloud .pcd> also checks every real return lies on a synthesized ray of its ring.
"""
from __future__ import annotations

import ast
import contextlib
import io
import json
import math
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import infer  # noqa: E402
import lidar  # noqa: E402
import mars_scene as ms  # noqa: E402
import registry  # noqa: E402
import replay  # noqa: E402
import sanity  # noqa: E402
from adapters.base import make_adapter  # noqa: E402

import adapters.diffusiondrive as dd  # noqa: E402

LEFT, STRAIGHT, RIGHT = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]
EGO = {"command": RIGHT, "velocity": [4.2, -0.03], "acceleration": [0.31, 0.02],
       "history": [[-6.1, 0.12, 0.021], [-4.05, 0.05, 0.004], [-2.0, 0.0, 0.0], [0.0, 0.0, 0.0]]}
CACHE = JOB / "cache"
REPO = CACHE / "DiffusionDrive"


@contextlib.contextmanager
def env(**kwargs):
    old = {k: os.environ.get(k) for k in kwargs}
    try:
        for k, v in kwargs.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def rand_cloud(n: int = 4000, seed: int = 0) -> np.ndarray:
    g = np.random.default_rng(seed)
    pts = np.stack([g.uniform(-40, 40, n), g.uniform(-40, 40, n), g.uniform(-1.0, 3.0, n)], 1).astype(np.float32)
    pts[:50] = [5.01, -2.02, 0.7]  # one saturated cell (50 > 5 points)
    pts[50:60, 2] = 0.2  # exactly at the split height: not "above"
    pts[60:70, 2] = 150.0  # above max_height_lidar
    return pts


def frames(seed: int = 0) -> list[dict]:
    g = np.random.default_rng(seed)
    fr = {c.name: g.integers(1, 256, (c.height, c.width, 3), dtype=np.uint8) for c in ms.rover_cams("diffusiondrive")}
    fr[ms.LIDAR_KEY] = rand_cloud(seed=seed)
    return [fr]


def have_repo() -> bool:
    return (REPO / dd.MODEL_FILE).exists()


def test_registry_entry():
    spec = registry.get("diffusiondrive")
    assert spec.adapter == "adapters.diffusiondrive:DiffusiondriveAdapter" and spec.route == "navsim4"
    assert (spec.repo, spec.repo_sha) == ("https://github.com/hustvl/DiffusionDrive.git",
                                          "9b52ed0ec06b073d82d6f392ab084c7b301c8681")
    (w,) = spec.weights
    assert (w.kind, w.subdir, w.repo, w.files) == ("hf", "diffusiondrive", "hustvl/DiffusionDrive",
                                                   ("diffusiondrive_navsim_88p1_PDMS",))
    assert dict(w.known_sha256) == {"diffusiondrive_navsim_88p1_PDMS":
                                    "008ffc39cc6c57ff9007025217e601f408818afa036c0bae4e543907993a005b"}
    assert (spec.plan.poses, spec.plan.dt, spec.plan.frame) == (8, 0.5, "navsim_ego")
    assert spec.history_frames == 1 and spec.spawn_back == 16.0 and spec.lidar == "navsim_merged"
    assert spec.cams == registry.get("ltf").cams  # TransfuserFeatureBuilder camera = the LTF stitch
    assert all(registry.get(r).lidar == "" for r in registry.names() if r != "diffusiondrive")
    print("  registry: hustvl/DiffusionDrive 9b52ed0e, 88p1 checkpoint digest, LTF cameras, lidar=navsim_merged")


def test_lidar_rays_match_real_navsim():
    """The fitted five-sensor ray model reproduces the real stationary NAVSIM frame's ground rings on a flat plane."""
    assert [s[0] for s in lidar.NAVSIM_LIDARS] == [0, 1, 2, 3, 4]
    assert [len(s[3]) for s in lidar.NAVSIM_LIDARS] == [40, 40, 40, 20, 20]
    for _id, _o, _rpy, elev, _lo, _hi in lidar.NAVSIM_LIDARS:
        assert list(elev) == sorted(elev)
    try:
        from scipy.spatial.transform import Rotation
    except ImportError:
        Rotation = None
    if Rotation is not None:
        for s in lidar.NAVSIM_LIDARS:
            assert np.allclose(lidar.rotation(s[2]), Rotation.from_euler("xyz", np.radians(s[2])).as_matrix(), atol=1e-12)
    rays = lidar.rays()
    assert 100_000 < sum(len(d) for _, d, _ in rays) < 120_000
    for o, d, ring in rays:
        assert np.allclose(np.linalg.norm(d, axis=1), 1.0)
    ground_z = -registry.NAVSIM_EGO_ORIGIN_HEIGHT
    for sid, rows in lidar.REAL_GROUND_RINGS.items():
        o, d, ring = rays[sid]
        for k, n, real in rows:
            m = (ring == k) & (d[:, 2] < 0)
            t = (ground_z - o[2]) / d[m, 2]
            p = o + t[:, None] * d[m]
            syn = float(np.median(np.hypot(p[:, 0] - o[0], p[:, 1] - o[1])))
            assert abs(syn - real) / real < 0.04, (sid, k, syn, real)
    real_pcd = os.environ.get("DD_REAL_PCD")
    if real_pcd:
        raw = Path(real_pcd).read_bytes()
        i = raw.index(b"DATA binary\n") + len(b"DATA binary\n")
        a = np.frombuffer(raw[i:], dtype=np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("i", "u1"),
                                                   ("lid", "u1"), ("ring", "u1")]))
        for (o, d, ring), s in zip(rays, lidar.NAVSIM_LIDARS):
            b = a[a["lid"] == s[0]]
            u = np.stack([b["x"], b["y"], b["z"]], 1).astype(np.float64) - o
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            worst = 0.0
            for k in np.unique(b["ring"]):
                cos = u[b["ring"] == k] @ d[ring == k].T
                worst = max(worst, float(np.degrees(np.arccos(np.clip(cos.max(1), -1, 1))).max()))
            assert worst < 0.25, (s[0], worst)
        print(f"  real pcd: every return within 0.25 deg of a synthesized ray of its ring ({len(a)} points)")
    cloud = rand_cloud()
    assert np.array_equal(lidar.mirror(lidar.mirror(cloud)), cloud) and np.array_equal(lidar.mirror(cloud)[:, 1], -cloud[:, 1])
    print("  lidar: 5 sensors / 160 rings / ~110k rays; flat-ground ring ranges within 4% of the real NAVSIM frame")


def test_scan_in_scene():
    world = ms.World()
    with env(SAME_START="1"):
        car = ms.Car.spawn(world, "diffusiondrive")
    renderer = ms.Renderer(world, CACHE / "mars", device="cpu")
    pts = renderer.scan_lidar(car)
    assert pts.dtype == np.float32 and pts.shape[1] == 3 and np.isfinite(pts).all() and len(pts) > 50_000
    r = np.hypot(pts[:, 0], pts[:, 1])
    near = (r > 3) & (r < 6)
    assert abs(float(np.median(pts[near, 2])) + registry.NAVSIM_EGO_ORIGIN_HEIGHT) < 0.3  # ground ~0.35 m below
    assert (r < lidar.MAX_RANGE_M + 5).all()
    o, f, left, up = (np.asarray(a, dtype=np.float64) for a in lidar.ego_axes(car))
    side = np.flatnonzero(np.abs(pts[:, 1]) > 5)[:3000]
    errs = {}
    for sign in (1, -1):  # ego y must be +left: back in the world, the hits lie on the terrain only with +1
        q = pts[side].astype(np.float64)
        wpts = o + q[:, :1] * f + sign * q[:, 1:2] * left + q[:, 2:3] * up
        errs[sign] = float(np.median([abs(a[1] - world.height(a[0], a[2])) for a in wpts]))
    assert errs[1] < 0.01 and errs[-1] > 3 * errs[1], errs
    frame = ms.render_frame(renderer, car, ms.rover_cams("diffusiondrive"), "navsim_merged")
    assert np.array_equal(frame[ms.LIDAR_KEY], pts) and set(frame) == set(dd.CAMS) | {ms.LIDAR_KEY}
    feat = dd.lidar_feature(pts)
    print(f"  scan: {len(pts)} points at the spawn, ground z {np.median(pts[near, 2]):.2f}, "
          f"{int((feat > 0).sum())} BEV cells above 0.2 m")


def test_preprocess():
    ad = make_adapter("diffusiondrive", Path(tempfile.gettempdir()))
    fr = frames(3)
    inp = ad.preprocess(fr, EGO)
    want = np.concatenate([fr[0]["cam_l0"], fr[0]["cam_f0"], fr[0]["cam_r0"]], axis=1)
    assert torch.equal(inp["camera_feature"][0], torch.from_numpy(want).float().permute(2, 0, 1) / 255.0)
    assert inp["lidar_feature"].shape == (1, 1, 256, 256) and float(inp["lidar_feature"].max()) == 1.0
    assert torch.equal(inp["status_feature"], torch.tensor([RIGHT + EGO["velocity"] + EGO["acceleration"]]))
    assert np.array_equal(inp["lidar_pc"], fr[0][ms.LIDAR_KEY])
    try:
        ad.preprocess([{k: v for k, v in fr[0].items() if k != ms.LIDAR_KEY}], EGO)
    except KeyError:
        pass
    else:
        raise AssertionError("a frame without LiDAR was accepted")
    assert float(dd.lidar_feature(np.zeros((0, 3), np.float32)).abs().sum()) == 0.0
    print("  preprocess: LTF stitch, BEV (1,1,256,256) from the cloud, status; refuses a frame without LiDAR")


def _official(path: Path, cls_name: str, names: tuple[str, ...], ns: dict) -> dict:
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
    out = {}
    for fn_name in names:
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == fn_name)
        fn.returns = None
        for a in fn.args.args:
            a.annotation = None
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), str(path), "exec"), ns)  # noqa: S102
        out[fn_name] = ns[fn_name]
    return out


def test_preprocess_equals_official():
    try:
        import cv2
        from torchvision import transforms
    except ImportError as exc:
        print(f"  SKIP official preprocess check: {exc}")
        return
    if not have_repo():
        print(f"  SKIP official preprocess check: no {REPO / dd.FEATURES_FILE}")
        return
    import navsim_path

    navsim_path.use_navsim(REPO)
    navsim_path.stub_nuplan_for_pad()
    from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig

    cfg = TransfuserConfig()
    assert (cfg.lidar_min_x, cfg.lidar_max_x, cfg.lidar_min_y, cfg.lidar_max_y) == (dd.LIDAR_MIN, dd.LIDAR_MAX) * 2
    assert (cfg.pixels_per_meter, cfg.hist_max_per_pixel, cfg.lidar_split_height, cfg.max_height_lidar) == \
           (dd.PIXELS_PER_METER, dd.HIST_MAX, dd.SPLIT_HEIGHT, dd.MAX_HEIGHT)
    assert cfg.use_ground_plane is False and cfg.lidar_seq_len == 1 and cfg.latent is False
    assert (cfg.trajectory_sampling.time_horizon, cfg.trajectory_sampling.interval_length) == (4, 0.5)
    yaml = (REPO / dd.CONFIG_YAML).read_text()
    assert "latent: False" in yaml and "interval_length: 0.5" in yaml and "time_horizon: 4" in yaml
    assert "include=[3]" in (REPO / dd.AGENT_DIR / "transfuser_agent.py").read_text()  # all sensors incl. lidar_pc
    lidar_index = types.SimpleNamespace(POSITION=slice(0, 3))
    ns = {"np": np, "cv2": cv2, "transforms": transforms, "torch": torch, "LidarIndex": lidar_index}
    fns = _official(REPO / dd.FEATURES_FILE, "TransfuserFeatureBuilder",
                    ("_get_camera_feature", "_get_lidar_feature", "compute_features"), ns)
    fr = frames(21)
    full = {}
    for c, sc in zip(ms.rover_cams("diffusiondrive"), registry.get("diffusiondrive").cams):
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        img[sc.crop_top:1080 - sc.crop_bottom, sc.crop_left:1920 - sc.crop_right] = fr[0][c.name].repeat(4, 0).repeat(4, 1)
        full[c.name] = types.SimpleNamespace(image=img)
    cloud = fr[0][ms.LIDAR_KEY]
    pc6 = np.concatenate([cloud.T, np.zeros((3, len(cloud)), np.float32)], 0)  # (x, y, z, intensity, ring, id)
    status = types.SimpleNamespace(driving_command=np.array(EGO["command"]), ego_velocity=np.array(EGO["velocity"]),
                                   ego_acceleration=np.array(EGO["acceleration"]))
    agent_input = types.SimpleNamespace(cameras=[types.SimpleNamespace(**full)],
                                        lidars=[types.SimpleNamespace(lidar_pc=pc6)], ego_statuses=[status])
    builder = types.SimpleNamespace(_config=cfg)
    builder._get_camera_feature = lambda ai: fns["_get_camera_feature"](builder, ai)
    builder._get_lidar_feature = lambda ai: fns["_get_lidar_feature"](builder, ai)
    feats = fns["compute_features"](builder, agent_input)
    mine = make_adapter("diffusiondrive", Path(tempfile.gettempdir())).preprocess(fr, EGO)
    for key in ("camera_feature", "lidar_feature", "status_feature"):
        assert torch.equal(mine[key][0], feats[key]), (key, float((mine[key][0] - feats[key]).abs().max()))
    assert feats["lidar_feature"].shape == (1, 256, 256)
    print("  official: camera_feature, lidar_feature, status_feature == TransfuserFeatureBuilder (bit-exact)")


def test_sanity_helpers_with_lidar():
    fr = frames(5)
    m = sanity.mirror_frames(fr)[0]
    assert np.array_equal(m[ms.LIDAR_KEY][:, 1], -fr[0][ms.LIDAR_KEY][:, 1])
    assert np.array_equal(m["cam_l0"], fr[0]["cam_r0"][:, ::-1])
    blank = sanity.solid_frames(fr, 0)[0]
    assert blank[ms.LIDAR_KEY] is fr[0][ms.LIDAR_KEY] and not blank["cam_f0"].any()
    img = ms.lidar_bev_image(fr[0][ms.LIDAR_KEY])
    assert img.shape == (256, 256, 3) and img.dtype == np.uint8 and img.max() == 255
    print("  sanity helpers: mirror flips the cloud (y -> -y); blank keeps it; BEV image 256x256")


def test_to_plan_and_provenance():
    ad = make_adapter("diffusiondrive", Path(tempfile.gettempdir()))
    raw = torch.tensor([[[2.0 * (k + 1), -0.05 * k, -0.01 * k] for k in range(8)]], dtype=torch.float32)
    ad.forward = lambda inputs: (raw, {"lidar_points": len(inputs["lidar_pc"])})
    ad.device = "cpu"
    plan, extra, rec = ad.step(frames(7), EGO)
    assert plan.dt == 0.5 and plan.trajectory is raw and extra == {"lidar_points": 4000}
    assert rec["adapter"] == "DiffusiondriveAdapter" and rec["repo_sha"] == dd.REPO_SHA
    assert rec["inputs"]["lidar_feature"]["shape"] == [1, 1, 256, 256]
    assert rec["inputs"]["lidar_pc"]["shape"] == [4000, 3]  # the synthesized cloud's digest is on record
    print("  to_plan: identity (1,8,3) dt 0.5; provenance records camera, cloud and BEV digests")


def test_lap_loop_turn_and_straight():
    plan = torch.tensor([[[2.0 * (k + 1), 0.0, 0.0] for k in range(8)]], dtype=torch.float32)
    for mode, want in (("turn", RIGHT), ("straight", STRAIGHT)):
        seen = []

        class Recorder(replay.AdapterReplayPlanner):
            def __init__(self, cache):
                super().__init__("diffusiondrive", [{"raw_plan": plan[0].tolist()}] * 20, cache)
                real = self.adapter.preprocess

                def preprocess(fr, ego):
                    inputs = real(fr, ego)
                    seen.append(inputs)
                    return inputs

                self.adapter.preprocess = preprocess

        with tempfile.TemporaryDirectory() as tmp, env(SAME_START="1", STEPS="24", PLAN_HOLD="8", ROUTE_CMD=mode):
            out = Path(tmp)
            with contextlib.redirect_stdout(io.StringIO()):
                res = infer.run_mars("diffusiondrive", cache=out / "cache", out=out, planner=Recorder(out / "cache"),
                                     renderer=replay.DummyRenderer())
            log = json.loads((out / f"mars_diffusiondrive_{mode}.json").read_text())
            pngs = sorted(p.name for p in (out / "frames").glob("*.png"))
        assert len(seen) == 3 and res["output_tag"] == f"diffusiondrive_{mode}" and res["commands_fed"] == [want] * 3
        for inputs in seen:
            assert inputs["status_feature"][0, :4].tolist() == want and inputs["lidar_feature"].shape == (1, 1, 256, 256)
        assert [c["command_fed"] for c in log["calls"]] == [want] * 3
        assert f"diffusiondrive_{mode}_step00_lidar_bev.png" in pngs and f"diffusiondrive_{mode}_step00_cam_f0.png" in pngs
        assert log["calls"][0]["frames"] == [f"diffusiondrive_{mode}_step00_{n}.png" for n in dd.CAMS] + \
               [f"diffusiondrive_{mode}_step00_lidar_bev.png"]
    print("  lap loop: ROUTE_CMD=turn -> RIGHT, straight -> STRAIGHT; frames saved with a LiDAR BEV PNG")


def test_real_checkpoint_cpu():
    ckpt = CACHE / "weights" / "diffusiondrive" / dd.CKPT_FILE
    if os.environ.get("DD_CPU_FORWARD", "1") == "0" or not ckpt.is_file() or not have_repo():
        print(f"  SKIP real checkpoint: need {ckpt} and {REPO} (and DD_CPU_FORWARD != 0)")
        return
    torch.set_num_threads(int(os.environ.get("DD_THREADS", "4")))
    ad = make_adapter("diffusiondrive", CACHE).open()
    assert ad.info["weights_matched"] == "763/763" and ad.info["device"] == "cpu fp32", ad.info
    assert (ad.info["ckpt_epoch"], ad.info["ckpt_global_step"], ad.info["latent"]) == (99, 16700, False)
    assert all(p.dtype == torch.float32 for p in ad.model.parameters())
    world = ms.World()
    with env(SAME_START="1"):
        car = ms.Car.spawn(world, "diffusiondrive")
    renderer = ms.Renderer(world, CACHE / "mars", device="cpu")
    fr = [ms.render_frame(renderer, car, ms.rover_cams("diffusiondrive"), "navsim_merged")]
    ends = {}
    for name, cmd in (("left", LEFT), ("straight", STRAIGHT), ("right", RIGHT)):
        inputs = ad.preprocess(fr, {**EGO, "command": cmd, "velocity": [4.0, 0.0], "acceleration": [0.0, 0.0]})
        t1, e1 = ad.forward(inputs)
        t2, e2 = ad.forward(inputs)
        assert t1.shape == (1, 8, 3) and torch.isfinite(t1).all() and torch.equal(t1, t2) and e1 == e2
        ends[name] = [round(v, 2) for v in t1[0, -1].tolist()]
    single = ad.single()
    assert single["state"] == "loaded" and single["poses"] == 8 and len(single["command"]) == 3
    with tempfile.TemporaryDirectory() as tmp, env(SAME_START="1", STEPS="2", PLAN_HOLD="8", ROUTE_CMD="turn"):
        out = Path(tmp)

        class Opened:
            info = ad.info

            def step(self, history, e):
                return ad.step(history, e)

        with contextlib.redirect_stdout(io.StringIO()):
            res = infer.run_mars("diffusiondrive", cache=CACHE, out=out, planner=Opened(), renderer=renderer)
        log = json.loads((out / "mars_diffusiondrive_turn.json").read_text())
    call = log["calls"][0]
    assert res["commands_fed"] == [RIGHT] and len(call["raw_plan"]) == 8 and call["lidar_points"] > 50_000
    assert call["provenance"]["inputs"]["lidar_pc"]["shape"][1] == 3
    print(f"  real: 763/763; rendered spawn + ray-cast LiDAR at 4 m/s, end poses {ends}; lap call "
          f"{call['lidar_points']} points, {call['lidar_bev_cells']} BEV cells")


def main() -> None:
    tests = [test_registry_entry, test_lidar_rays_match_real_navsim, test_scan_in_scene, test_preprocess,
             test_preprocess_equals_official, test_sanity_helpers_with_lidar, test_to_plan_and_provenance,
             test_lap_loop_turn_and_straight, test_real_checkpoint_cpu]
    for t in tests:
        t()
        print(f"OK {t.__name__}")
    print(f"OK {len(tests)} tests")


if __name__ == "__main__":
    main()
