#!/usr/bin/env python3
"""CPU checks for the Wave 1 adapters: sparsedrive_v2, meanfuser, beyonddrive (MeanFuser + BeyondDrive).

  python gpu_jobs/mars-three/test_wave1_adapters.py          (or pytest)

Always: registry entries (repo + SHA, weights + sha256, rigs, 8 x 0.5 s, no LiDAR, no target point), download lines,
camera-only guards, preprocess contents and blindness to target / goal / route keys, command mapping.
With the pinned repos in cache/<rover>-repo: official feature code vs adapter preprocessing, official projection vs
adapter projection_mat (on real OpenScene calibration), strict loaders on synthetic checkpoints.
With the checkpoints in cache/weights/<rover>: strict n/n load, forward, plan in the NAVSIM ego frame, determinism,
MeanFuser's dummy target ignored.
"""
from __future__ import annotations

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

import mars_scene as ms  # noqa: E402
import registry  # noqa: E402
from adapters.base import make_adapter  # noqa: E402
import adapters.meanfuser as M  # noqa: E402
import adapters.sparsedrive_v2 as S  # noqa: E402

CACHE = JOB / "cache"
LEFT, STRAIGHT, RIGHT = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]
EGO = {"command": RIGHT, "velocity": [4.2, -0.03], "acceleration": [0.31, 0.02]}
POISON = {"target": [9.0, 9.0], "goal": [1, 2], "route": [[1, 1]], "offset": 3.0, "target_point": [5, 5],
          "centerline": [[0, 0]]}
NEW = ("sparsedrive_v2", "meanfuser", "beyonddrive")


def frames_for(rover: str, seed: int = 3) -> list[dict]:
    g = np.random.default_rng(seed)
    return [{c.name: g.integers(0, 256, (c.height, c.width, 3), dtype=np.uint8) for c in ms.rover_cams(rover)}]


def have_repo(rover: str) -> bool:
    d = {"sparsedrive_v2": "sparsedrive-v2-repo"}.get(rover, f"{rover}-repo")
    return (CACHE / d / "navsim").is_dir()


def have_weights(rover: str) -> bool:
    w = registry.get(rover).weights[0]
    return all((CACHE / "weights" / w.subdir / f).is_file() for f in w.files)


def test_registry_entries():
    s = registry.get("sparsedrive_v2")
    assert s.adapter == "adapters.sparsedrive_v2:SparseDriveV2Adapter"
    assert (s.repo, s.repo_sha) == ("https://github.com/swc-17/SparseDriveV2.git",
                                    "696ef77924eb9e0a4b4047d013a50e9854bfa026")
    assert [c.name for c in s.cams] == ["cam_l0", "cam_f0", "cam_r0"]
    assert all((c.width, c.height, c.crop_top, c.crop_bottom) == (512, 256, 120, 0) for c in s.cams)
    w = s.weights[0]
    assert w.kind == "hf" and w.repo == "wenchaosun/SparseDriveV2"
    assert w.files == ("sparsedrive_navsimv1_92p2.ckpt", "path_1024.npy", "velocity_256.npy", "trajectory_1024_256.npz")
    assert dict(w.known_sha256)["sparsedrive_navsimv1_92p2.ckpt"].startswith("330072b1")
    for r, repo, sha, gid in (("meanfuser", "https://github.com/wjl2244/MeanFuser.git",
                               "8de8ba6244834645192e318dcc437d124cfd6872", "16989kIYhM3wQgxjSKvRFfK9cdKZfuU2P"),
                              ("beyonddrive", "https://github.com/wjl2244/BeyondDrive.git",
                               "f0c6abe74c77c114f6084e528f0fde3c0b79d0f5", "1yXXlCLWfywht1S1wGliNow5e56_0-9YN")):
        m, ltf = registry.get(r), registry.get("ltf")
        assert m.adapter == "adapters.meanfuser:MeanfuserAdapter"
        assert (m.repo, m.repo_sha) == (repo, sha)
        assert m.cams == ltf.cams and [c.name for c in m.cams] == ["cam_l0", "cam_f0", "cam_r0"]
        assert m.weights[0].kind == "gdrive_file" and gid in m.weights[0].url
    for r in NEW:
        s = registry.get(r)
        assert (s.history_frames, s.spawn_back, s.route, s.lidar, s.route_target, s.ego_can_bus) == \
               (1, 16.0, "navsim4", "", "", False), r
        assert (s.plan.poses, s.plan.dt, s.plan.fields, s.plan.frame) == (8, 0.5, "xyh", "navsim_ego"), r
    lines = {r: registry.fetch_lines(r) for r in NEW}
    assert lines["meanfuser"][0].startswith("gdrive_file\tmeanfuser\tmeanfuser\t")
    assert lines["sparsedrive_v2"][0].startswith("hf\tsparsedrive_v2\tsparsedrive_v2\twenchaosun/SparseDriveV2")
    print("  registry: 3 entries, repos + SHAs, weights + sha256, rigs, camera only, 8 x 0.5 s, download lines")


def test_preprocess_inputs_and_blindness():
    for r in ("meanfuser", "beyonddrive"):
        fr = frames_for(r)
        a, b = make_adapter(r, CACHE), make_adapter("ltf", CACHE)
        ia = a.preprocess(fr, EGO)
        assert set(ia) == {"camera_feature", "status_feature"}
        assert torch.equal(ia["camera_feature"], b.preprocess(fr, EGO)["camera_feature"])
        assert torch.equal(ia["status_feature"][0], torch.tensor(RIGHT + EGO["velocity"] + EGO["acceleration"]))
        ic = a.preprocess(fr, {**EGO, **POISON})
        assert all(torch.equal(ia[k], ic[k]) for k in ia)
    fr = frames_for("sparsedrive_v2")
    a = make_adapter("sparsedrive_v2", CACHE)
    ia = a.preprocess(fr, EGO)
    assert set(ia) == {"imgs", "projection_mat", "status_feature"}
    assert tuple(ia["imgs"].shape) == (1, 3, 3, 256, 512) and tuple(ia["projection_mat"].shape) == (3, 4, 4)
    for cmd in (LEFT, STRAIGHT, RIGHT):
        st = a.preprocess(fr, {**EGO, "command": cmd})["status_feature"]
        assert st[0, :4].tolist() == cmd
    ic = a.preprocess(fr, {**EGO, **POISON})
    assert all(torch.equal(ia[k], ic[k]) for k in ia)
    print("  preprocess: cameras + command/velocity/acceleration (+ calibration for sparsedrive_v2); target keys ignored")


def test_camera_only_guard_in_sources():
    import ast
    for f in ("meanfuser.py", "sparsedrive_v2.py"):
        tree = ast.parse((JOB / "adapters" / f).read_text())
        strings = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        assert ms.LIDAR_KEY not in strings and "lidar_feature" not in strings or f == "meanfuser.py", f
        keys = {n.slice.value for n in ast.walk(tree) if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant)
                and isinstance(n.slice.value, str)}
        assert not keys & {"target", "goal", "route", "target_point", "centerline", "offset", ms.LIDAR_KEY}, (f, keys)
    print("  sources: no LiDAR frame and no target / goal / route key is read")


def test_deformable_layout_matches_scalar_kernel():
    """SparseDriveV2's kernel layout mapped onto adapters/sparsedrive_ops: compare with a scalar port of the V2 kernel."""
    g = torch.Generator().manual_seed(0)
    bs, nc, c, groups = 1, 3, 16, 4
    shapes = [(8, 16), (4, 8), (2, 4)]
    nf = sum(h * w for h, w in shapes)
    feat = torch.randn(bs, nc, nf, c, generator=g)
    ss = torch.tensor(shapes)
    si = torch.tensor([0, 128, 160])
    a = 7
    loc = torch.rand(bs, a, nc, 2, generator=g) * 1.2 - 0.1
    wts = torch.rand(bs, a, nc, len(shapes), groups, generator=g)
    got = S.deformable_aggregation_v2(feat, ss, si, loc, wts)
    ref = torch.zeros(bs, a, c)
    for p in range(a):
        for cam in range(nc):
            lw, lh = float(loc[0, p, cam, 0]), float(loc[0, p, cam, 1])
            if not (0 < lw < 1 and 0 < lh < 1):
                continue
            for s_i, (h, w) in enumerate(shapes):
                h_im, w_im = lh * h - 0.5, lw * w - 0.5
                h0, w0 = int(np.floor(h_im)), int(np.floor(w_im))
                acc = torch.zeros(c)
                for dy in (0, 1):
                    for dx in (0, 1):
                        yy, xx = h0 + dy, w0 + dx
                        wy = (h_im - h0) if dy else (1 - (h_im - h0))
                        wx = (w_im - w0) if dx else (1 - (w_im - w0))
                        if 0 <= yy < h and 0 <= xx < w:
                            acc += wy * wx * feat[0, cam, int(si[s_i]) + yy * w + xx]
                gw = wts[0, p, cam, s_i].repeat_interleave(c // groups)
                ref[0, p] += acc * gw
    assert torch.allclose(got, ref, atol=1e-5), float((got - ref).abs().max())
    print("  deformable aggregation: SparseDriveV2 layout -> pure-torch op matches the scalar V2 kernel")


_PLACEHOLDERS = {
    "nuplan.common.maps.abstract_map": ("AbstractMap", "MapObject"),
    "nuplan.common.actor_state.oriented_box": ("OrientedBox",),
    "nuplan.common.actor_state.state_representation": ("StateSE2",),
}


def _stub_features_imports():
    # Keep the real nuplan stubs (SemanticMapLayer with LANE etc.): a later real-checkpoint load of MeanFuser imports
    # MeanfuserConfig, whose class body reads SemanticMapLayer.LANE. Only fill modules that are not loaded yet.
    import navsim_path
    navsim_path.stub_nuplan_for_pad()
    for n in ("omegaconf", "pyquaternion"):
        m = types.ModuleType(n)
        m.DictConfig = object
        m.Quaternion = object
        m.__file__ = "<stub>"
        sys.modules.setdefault(n, m)
    for mn in ("nuplan.common.maps.abstract_map", "nuplan.common.actor_state.oriented_box",
               "nuplan.common.actor_state.state_representation", "navsim.common.dataclasses",
               "navsim.planning.scenario_builder.navsim_scenario_utils",
               "navsim.planning.training.abstract_feature_target_builder",
               "navsim.planning.simulation.planner.pdm_planner.utils.pdm_geometry_utils"):
        if mn in sys.modules and mn != "nuplan.common.maps.abstract_map" and hasattr(sys.modules[mn], "SemanticMapLayer"):
            continue
        mm = types.ModuleType(mn)
        mm.__getattr__ = lambda name: type(name, (), {})
        mm.__file__ = "<stub>"
        if mn in sys.modules:
            # already loaded (e.g. the nuplan stub): add placeholder classes only for names it lacks, keep its real ones
            # (no module __getattr__: that would also answer dunders such as __file__ and break later imports)
            loaded = sys.modules[mn]
            for nm in _PLACEHOLDERS.get(mn, ()):
                if not hasattr(loaded, nm):
                    setattr(loaded, nm, type(nm, (), {}))
            continue
        sys.modules[mn] = mm

    class _B:
        pass

    sys.modules["navsim.planning.training.abstract_feature_target_builder"].AbstractFeatureBuilder = _B
    sys.modules["navsim.planning.training.abstract_feature_target_builder"].AbstractTargetBuilder = _B


def test_sparsedrive_v2_official_pipeline():
    if not have_repo("sparsedrive_v2"):
        print("  SKIP sparsedrive_v2 official pipeline: no cache/sparsedrive-v2-repo")
        return
    import pickle
    import navsim_path
    repo = CACHE / "sparsedrive-v2-repo"
    S.ensure_repo(repo)
    navsim_path.use_navsim(repo)
    navsim_path.stub_nuplan_for_pad()
    _stub_features_imports()
    from navsim.agents.sparsedrive.sparsedrive_config import SparseDriveConfig
    from navsim.agents.sparsedrive.sparsedrive_features import SparseDriveFeatureBuilder
    cfg = SparseDriveConfig()
    assert tuple(cfg.cams) == S.CAMS
    fb = SparseDriveFeatureBuilder(cfg)
    script = (repo / "scripts/evaluation/run_pdm_score_navtest_v1.sh").read_text()
    assert "agent.config.dataset_version=v1" in script and "velocity_filter_num=[64,20]" in script
    g = np.random.default_rng(1)
    full = {n: g.integers(0, 256, (1080, 1920, 3), dtype=np.uint8) for n in cfg.cams}
    logs = sorted(Path("/workspace/range-plans/navsim_meta/openscene-v1.1/meta_datas/mini").glob("*.pkl"))
    real = pickle.load(open(logs[0], "rb"))[5]["cams"] if logs else None
    info = {}
    for k in cfg.cams:
        if real is not None:
            c = real[k.upper()]
            info[k] = {"image_path": None, "sensor2lidar_rotation": np.asarray(c["sensor2lidar_rotation"]),
                       "sensor2lidar_translation": np.asarray(c["sensor2lidar_translation"]),
                       "intrinsics": np.asarray(c["cam_intrinsic"]), "distortion": np.asarray(c["distortion"])}
    res = fb.get_camera_params(info) if real is not None else None
    if res is None:
        print("  (no OpenScene mini metadata: projection check skipped)")
    from PIL import Image
    official = [np.array(Image.fromarray(full[n]).resize((512, 288))).astype(np.float32)[32:288] for n in cfg.cams]
    res2 = {"imgs": [x.copy() for x in official]}
    fb.normalize_img(res2)
    mine = S.image_tensor([np.clip(np.rint(x), 0, 255).astype(np.uint8) for x in official]).numpy()[0]
    assert np.abs(mine - np.stack(res2["imgs"]).transpose(0, 3, 1, 2)).max() < 1e-6
    msg = ""
    if res is not None:
        res["imgs"] = [full[n] for n in cfg.cams]
        res["img_shape"] = [(1080, 1920)] * 3
        res = fb.resize_crop_flip_img(res, True)
        assert max(np.abs(res["imgs"][i] - official[i]).max() for i in range(3)) == 0.0
        res = fb.normalize_img(res)
        res = fb.data_adapter(res)
        assert np.array_equal(np.asarray(res["image_wh"]), np.array([[512.0, 256.0]] * 3))
        # official projection from the real calibration vs ours from the rig medians: same convention, small rig spread
        diff = float(np.abs(res["projection_mat"].numpy() - S.projection_mat().numpy()).max())
        assert diff < 40.0, diff
        msg = f"; projection vs official on real calibration max diff {diff:.2f} (rig-median extrinsics)"
    print("  sparsedrive_v2: official resize 512x288 + crop rows 32..288 and normalisation reproduced" + msg)


def test_meanfuser_official_sources():
    for r in ("meanfuser", "beyonddrive"):
        if not have_repo(r):
            print(f"  SKIP {r} source check: no cache/{r}-repo")
            continue
        repo = CACHE / f"{r}-repo"
        M.ensure_repo(repo, registry.get(r))
        fb = (repo / "navsim/agents/meanfuser/meanfuser_features.py").read_text()
        assert "cv2.resize(stitched_image, (self._config.camera_width, self._config.camera_height))" in fb
        assert "lidar_pc=[]" in (repo / "navsim/agents/meanfuser/meanfuser_agent.py").read_text()
        assert "lidar_seq_len: 4" in (repo / "navsim/planning/script/config/common/agent/meanfuser_agent.yaml").read_text()
        model = (repo / "navsim/agents/meanfuser/meanfuser_model.py").read_text()
        assert "lidar_feature = None" in model
    print("  meanfuser / beyonddrive: official stitch resize, lidar_pc [], lidar_seq_len 4, latent (lidar_feature None)")


def test_real_checkpoints_cpu():
    torch.set_num_threads(int(os.environ.get("WAVE1_THREADS", "4")))
    ran = []
    for r in NEW:
        if not (have_repo(r) and have_weights(r)):
            print(f"  SKIP {r} real checkpoint (repo or weights absent)")
            continue
        ad = make_adapter(r, CACHE).open()
        exp = 400 if r == "sparsedrive_v2" else 752
        assert ad.info["weights_matched"] == f"{exp}/{exp}", ad.info
        fr = frames_for(r, seed=11)
        ends = {}
        for name, cmd in (("LEFT", LEFT), ("STRAIGHT", STRAIGHT), ("RIGHT", RIGHT)):
            inputs = ad.preprocess(fr, {**EGO, "command": cmd})
            plan, extra, rec = ad.step(fr, {**EGO, "command": cmd})
            t = plan.trajectory
            assert tuple(t.shape) == (1, 8, 3) and torch.isfinite(t).all()
            assert plan.frame == "navsim_ego" and plan.dt == 0.5
            t2, _ = ad.forward(inputs)
            assert torch.equal(t2, ad.forward(inputs)[0])
            ends[name] = [round(float(v), 3) for v in t[0, -1]]
            if r != "sparsedrive_v2":
                cam, st = inputs["camera_feature"], inputs["status_feature"]
                a0, _ = M.forward(ad.model, cam, st)
                a1, _ = M.forward(ad.model, cam, st, torch.randn(1, 8, 3) * 50)
                assert torch.equal(a0, a1), "MeanFuser read the dummy target"
        single = ad.single()
        assert single["state"] == "loaded" and single["poses"] == 8
        ran.append(r)
        print(f"  {r}: strict {exp}/{exp}, end poses {ends}, plan navsim_ego 8 x 0.5 s, deterministic")
    return ran


def main() -> None:
    tests = [test_registry_entries, test_preprocess_inputs_and_blindness, test_camera_only_guard_in_sources,
             test_deformable_layout_matches_scalar_kernel, test_sparsedrive_v2_official_pipeline,
             test_meanfuser_official_sources, test_real_checkpoints_cpu]
    for t in tests:
        t()
        print(f"OK {t.__name__}")
    print(f"OK {len(tests)} tests")


if __name__ == "__main__":
    main()
