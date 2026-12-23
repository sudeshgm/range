#!/usr/bin/env python3
"""CPU checks for the CLOVER and World4Scorer adapters (adapters/clover.py, adapters/world4scorer.py).

  PYTHONPATH=<einops dir> /workspace/rcb25-b2-data/bench-venv/bin/python gpu_jobs/mars-three/test_clover_world4scorer.py
  (real checkpoints too if present: cache/weights/..., or CLOVER_CKPT / WORLD4SCORER_CKPT pointing at a file)

Checks per rover: registry entry (pinned repo sha, checkpoint URL / digest / bytes, NAVSIM rig f0 b0 l0 r0 at 1148x672,
8 x 0.5 s xyh, no LiDAR, no route target); preprocess = only the four images + the 11-value status, ImageNet-normalised in
the f0 b0 l0 r0 order, status = pose 0, velocity, acceleration, command; target / goal / route keys in ego are ignored;
the command one-hot reaches the status unchanged; mock load: a checkpoint with a missing / wrong-shape / foreign tensor is
rejected, CLOVER's teacher half is skipped; output plan format: (1, 8, 3) -> plan.Plan, navsim_ego, dt 0.5; with the pinned
clone (cache/<Repo> or CLOVER_REPO / WORLD4SCORER_REPO): official camera order, resize, normalisation, status order,
lidar_pc [], model built from the repo has the expected tensor count and no LiDAR tensor; with the weights: strict load,
deterministic forward, command and images move the plan.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import mars_scene as ms  # noqa: E402
import registry  # noqa: E402
from adapters.base import make_adapter  # noqa: E402
import adapters.clover as cl  # noqa: E402
import adapters.world4scorer as w4  # noqa: E402

CACHE = JOB / "cache"
EGO = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [4.2, -0.03], "acceleration": [0.31, 0.02]}
COMMANDS = {"left": [1.0, 0.0, 0.0, 0.0], "straight": [0.0, 1.0, 0.0, 0.0], "right": [0.0, 0.0, 1.0, 0.0]}
ROVERS = {
    "clover": dict(mod=cl, adapter="adapters.clover:CloverAdapter", repo="https://github.com/WilliamXuanYu/CLOVER.git",
                   sha="6aba8b7b08a6b2cdba1ecee9325e51a544dd64c3", clone="CLOVER",
                   url="https://github.com/WilliamXuanYu/CLOVER/releases/download/ckpt/stage2.ckpt", kind="url_file",
                   digest="eb9469d4f615dee15075790d98c4a57883dc0799f4163a8800d19dd79e076b0a", bytes=420_452_435,
                   tensors=467, env_ckpt="CLOVER_CKPT", env_repo="CLOVER_REPO"),
    "world4scorer": dict(mod=w4, adapter="adapters.world4scorer:World4ScorerAdapter",
                         repo="https://github.com/World4Scorer/World4Scorer.git",
                         sha="1014600b0c007fc05908f3d6799d6a0642d6fd7c", clone="World4Scorer", url="", kind="hf",
                         digest="22604f83dda8a2bd2dd05356fca8457f0c7dc78439f47db396e5c85d74971a44", bytes=242_341_096,
                         tensors=431, env_ckpt="WORLD4SCORER_CKPT", env_repo="WORLD4SCORER_REPO"),
}


def frame(rover, seed=0):
    g = np.random.default_rng(seed)
    return {c.name: g.integers(1, 256, (c.height, c.width, 3), dtype=np.uint8) for c in ms.rover_cams(rover)}


def repo_of(rover) -> Path | None:
    r = ROVERS[rover]
    for p in (os.environ.get(r["env_repo"]), CACHE / r["clone"]):
        if p and (Path(p) / r["mod"].MODEL_FILE).exists():
            return Path(p)
    return None


def ckpt_of(rover) -> Path | None:
    r = ROVERS[rover]
    for p in (os.environ.get(r["env_ckpt"]), CACHE / "weights" / rover / r["mod"].CKPT_FILE):
        if p and Path(p).is_file() and Path(p).stat().st_size == r["bytes"]:
            return Path(p)
    return None


def test_registry_entries():
    for rover, r in ROVERS.items():
        s = registry.get(rover)
        assert s.adapter == r["adapter"] and s.repo == r["repo"] and s.repo_sha == r["sha"], rover
        assert (s.history_frames, s.spawn_back, s.route, s.route_target, s.ego_can_bus) == (1, 16.0, "navsim4", "", False)
        assert s.lidar == "" and (s.plan.poses, s.plan.dt, s.plan.fields, s.plan.frame) == (8, 0.5, "xyh", "navsim_ego")
        assert [(c.name, c.width, c.height) for c in s.cams] == [(n, 1148, 672) for n in ("cam_f0", "cam_b0", "cam_l0", "cam_r0")]
        assert all(c.crop_top == c.crop_bottom == c.crop_left == c.crop_right == 0 for c in s.cams)
        w = s.weights[0]
        assert w.kind == r["kind"] and dict(w.known_sha256) == {r["mod"].CKPT_FILE: r["digest"]}
        if r["url"]:
            assert w.url == r["url"]
        else:
            assert w.repo == "pei2333/World4Scorer" and w.files == ("weights/w4s_navsim_ep23.ckpt",)
        assert r["mod"].CKPT_BYTES == r["bytes"] and r["mod"].CAMS == ("cam_f0", "cam_b0", "cam_l0", "cam_r0")
    # drivor itself is untouched: same entry as before
    d = registry.get("drivor")
    assert d.repo_sha == "fc6e5aa144bbcb5a046e22c18f1bd5cf3af8634a" and d.adapter == "adapters.drivor:DrivorAdapter"
    print("  registry: clover 6aba8b7 stage2.ckpt 420,452,435 B; world4scorer 1014600 w4s_navsim_ep23.ckpt 242,341,096 B; "
          "NAVSIM f0 b0 l0 r0 at 1148x672, no LiDAR, 8 x 0.5 s xyh")


def test_preprocess_and_command_mapping():
    for rover, r in ROVERS.items():
        mod = r["mod"]
        ad = make_adapter(rover, CACHE)
        fr = [frame(rover, 5)]
        inp = ad.preprocess(fr, EGO)
        assert set(inp) == {"image", "ego_status"}, (rover, set(inp))  # no LiDAR, no target of any kind
        assert inp["image"].shape == (1, 4, 3, 672, 1148) and inp["ego_status"].shape == (1, 1, 11)
        for i, n in enumerate(("cam_f0", "cam_b0", "cam_l0", "cam_r0")):
            want = ((fr[0][n].astype(np.float32) / 255.0 - mod.MEAN) / mod.STD).transpose(2, 0, 1)
            assert np.array_equal(inp["image"][0, i].numpy(), want), (rover, n)
        f32 = lambda x: float(torch.tensor(x))
        assert inp["ego_status"][0, 0].tolist() == [0, 0, 0, f32(4.2), f32(-0.03), f32(0.31), f32(0.02), 0, 1, 0, 0]
        for name, cmd in COMMANDS.items():
            got = ad.preprocess(fr, {**EGO, "command": cmd})["ego_status"][0, 0, 7:11].tolist()
            assert got == cmd, (rover, name, got)
        ego2 = {**EGO, "target": [9.0, 9.0], "goal": [1, 2], "route": [[1, 1]], "target_point": [5, 5], "offset": 3.0,
                "history": [[1, 2, 3]], "map": "x"}
        assert all(torch.equal(ad.preprocess(fr, ego2)[k], inp[k]) for k in inp)
        older = frame(rover, 6)
        assert torch.equal(ad.preprocess([older, fr[0]], EGO)["image"], inp["image"])  # current frame only
        bad = dict(fr[0]); bad["cam_f0"] = bad["cam_f0"][:, :1000]
        try:
            ad.preprocess([bad], EGO)
            raise AssertionError("wrong image size accepted")
        except ValueError:
            pass
    print("  preprocess: image (1, 4, 3, 672, 1148) f0 b0 l0 r0 ImageNet-normalised; status = pose 0, velocity, "
          "acceleration, command (left/straight/right one-hot unchanged); target/goal/route/map ignored; current frame only")


def test_mock_load_guards():
    """Strict matching without the real weights: build the model from the pinned clone, save a mock checkpoint."""
    for rover, r in ROVERS.items():
        repo = repo_of(rover)
        if repo is None:
            print(f"  SKIP mock load {rover}: no pinned clone")
            continue
        mod = r["mod"]
        mod.ensure_deps()
        model, cfg = mod.build_model(repo)
        assert list(cfg.lidar_pc) == [] and [list(cfg[k]) for k in ("cam_f0", "cam_b0", "cam_l0", "cam_r0")] == [[3]] * 4
        own = model.state_dict()
        assert len(own) == r["tensors"] and not any("lidar" in k for k in own), (rover, len(own))
        good = {mod.CKPT_PREFIX + k: v.clone() for k, v in own.items()}
        if rover == "clover":
            good.update({"agent._teacher_model." + k: v.clone() for k, v in own.items()})
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mock.ckpt"
            torch.save({"state_dict": good, "epoch": 0}, p)
            m, info = mod.load_model(repo, p)
            assert info["weights_matched"] == f"{r['tensors']}/{r['tensors']}" and info["num_lidar"] == 0
            if rover == "clover":
                assert info["teacher_tensors_skipped"] == 467
            cases = {}
            miss = dict(good); miss.pop(next(k for k in good if k.startswith(mod.CKPT_PREFIX)))
            cases["missing"] = miss
            k0 = next(k for k in good if k.startswith(mod.CKPT_PREFIX) and good[k].dim() == 1)
            wrong = dict(good); wrong[k0] = torch.zeros(good[k0].shape[0] + 1)
            cases["wrong shape"] = wrong
            foreign = dict(good); foreign["agent._reranker.weight"] = torch.zeros(1)
            cases["foreign key"] = foreign
            for name, sd in cases.items():
                torch.save({"state_dict": sd}, p)
                try:
                    mod.load_model(repo, p)
                    raise AssertionError(f"{rover}: {name} mock checkpoint accepted")
                except RuntimeError as exc:
                    assert "matched badly" in str(exc) or "unexpected keys" in str(exc), str(exc)
        print(f"  mock load {rover}: {r['tensors']}/{r['tensors']} strict on a mock checkpoint; missing / wrong-shape / "
              f"foreign tensors rejected; no LiDAR tensor; lidar_pc []")


def test_plan_format_mock_forward():
    for rover in ROVERS:
        ad = make_adapter(rover, CACHE)

        class Mock(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.dummy = torch.nn.Parameter(torch.zeros(1))
            def forward(self, feats):
                assert set(feats) == {"image", "ego_status"}
                t = torch.arange(24, dtype=torch.float32).reshape(1, 8, 3) / 10
                return {"trajectory": t, "pdm_score": torch.linspace(0, 1, 64)[None]}

        ad.model = Mock()
        plan, extra, rec = ad.step([frame(rover, 1)], EGO)
        assert plan.trajectory.shape == (1, 8, 3) and plan.dt == 0.5 and plan.frame == "navsim_ego"
        assert extra["picked_proposal"] == 63 and rec["adapter"] == type(ad).__name__
    print("  plan: mock forward (1, 8, 3) -> Plan dt 0.5 navsim_ego (x forward, y left, heading), picked proposal logged")


def test_official_source():
    for rover, r in ROVERS.items():
        repo = repo_of(rover)
        if repo is None:
            print(f"  SKIP official source {rover}: no pinned clone")
            continue
        mod = r["mod"]
        feat = (repo / mod.FEATURES_FILE).read_text()
        for line in ("cameras = [cameras.cam_f0, cameras.cam_b0, cameras.cam_l0, cameras.cam_l1, cameras.cam_l2, cameras.cam_r0, cameras.cam_r1, cameras.cam_r2]",
                     "im = im.resize(self._config.image_size)", "np.asarray(im, dtype=np.float32) / 255.0",
                     "mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)",
                     "ego_feature=torch.cat([pose,velocity, acceleration, driving_command], dim=-1)"):
            assert line in feat, (rover, line)
        cfg = mod.read_config(repo)
        assert list(cfg["lidar_pc"]) == [] and cfg["image_size"] == [1148, 672] and cfg["full_history_status"] is False
        assert cfg["num_poses"] == 8 and cfg["proposal_num"] == 64
        assert cfg["image_backbone"]["model_name"] == "timm/vit_small_patch14_reg4_dinov2.lvd142m"
        model = (repo / mod.MODEL_FILE).read_text()
        assert 'features["ego_status"][:, -1]' in model
        body = model.split("    def forward(self, features", 1)[1].split("\n    def ", 1)[0]
        for banned in ("cam_K", "world_2_cam", "target", "goal", "route", "centerline"):
            assert banned not in body, (rover, banned)
        if "corridor" in body:  # CLOVER: corridors only behind use_region_consistency, off unless corridor_pkl is set
            assert 'if self.use_region_consistency and "corridors" in features:' in body
            assert not getattr(cfg, "corridor_pkl", "")
    print("  official: camera order f0 b0 l0 r0, resize 1148x672, ImageNet norm, status order, lidar_pc [], last status "
          "frame only, DINOv2 ViT-S/14-reg4, forward reads no cam_K / target / route / corridor")


def test_real_checkpoint():
    for rover, r in ROVERS.items():
        repo, ck = repo_of(rover), ckpt_of(rover)
        if repo is None or ck is None:
            print(f"  SKIP real checkpoint {rover}: clone or weights missing")
            continue
        torch.set_num_threads(int(os.environ.get("CLOVER_THREADS", "4")))
        mod = r["mod"]
        mod.ensure_deps()
        model, info = mod.load_model(repo, ck)
        assert info["weights_matched"] == f"{r['tensors']}/{r['tensors']}" and info["num_lidar"] == 0, info
        ad = make_adapter(rover, CACHE)
        ad.model, ad.device = model, "cpu"
        inp = ad.preprocess([frame(rover, 2)], EGO)
        t1, e1 = ad.forward(inp)
        t2, e2 = ad.forward(inp)
        assert t1.shape == (1, 8, 3) and torch.isfinite(t1).all() and torch.equal(t1, t2) and e1 == e2
        ends = {}
        for name, cmd in COMMANDS.items():
            t, _ = ad.forward(ad.preprocess([frame(rover, 2)], {**EGO, "command": cmd}))
            ends[name] = [round(v, 2) for v in t[0, -1].tolist()]
        assert ends["left"] != ends["right"]
        t_other, _ = ad.forward(ad.preprocess([frame(rover, 3)], EGO))
        assert not torch.equal(t1, t_other)
        print(f"  real {rover}: {info['weights_matched']} strict, {info['params'] / 1e6:.2f} M params (backbone "
              f"{info['backbone_params'] / 1e6:.2f} M), epoch {info['ckpt_epoch']}, deterministic; end pose {ends}")


def main() -> None:
    tests = [test_registry_entries, test_preprocess_and_command_mapping, test_mock_load_guards,
             test_plan_format_mock_forward, test_official_source, test_real_checkpoint]
    for t in tests:
        t()
        print(f"OK {t.__name__}")
    print(f"OK {len(tests)} tests")


if __name__ == "__main__":
    main()


def test_clover_world4scorer():
    """pytest entry point."""
    main()
