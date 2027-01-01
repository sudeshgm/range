#!/usr/bin/env python3
"""Stub lifecycle tests for the batch-4 adapters (ladrive_dinov2, ladrive_vjepa, actworld_jepa, bevad_m).

Drives infer.py's real entry points (MODE=single, and SETUP=v3 MODE=mars STEPS=2) with a tiny stub model injected at
each adapter's load_model boundary, so setup/open/load ordering, preprocess, to_plan, single()'s return format and the
Mars controller loop are checked without real weights or network. setup()'s fetches (repo clone, pip deps, weights,
the VAD lib) are replaced by recorders. The stub returns a straight plan in each model's own output convention.

  /workspace/range-venv/bin/python3 gpu_jobs/mars-three/test_batch4_lifecycle.py [rover ...]
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

JOB = Path(__file__).resolve().parent
ROVERS = ("ladrive_dinov2", "ladrive_vjepa", "actworld_jepa", "bevad_m", "diffad", "drivesta", "orion_lite", "retrandrive", "navidrive_nav8b", "scaledrive", "evodrivevla", "geocotdrive", "autodrive_p3", "epona", "dreamerad", "simvta", "meteor2", "meteor", "rnbencore", "autodrive_r2", "qwen_drive", "lecdrive", "reworld", "driveva", "coworld_vla", "drivedreamer_policy", "drivewam", "negwam", "suv", "ad_e2e_jepa", "amc_drive", "autovla", "augustus", "svwam", "traj_vlm", "care_drive", "coarse2refine", "auto_e2e", "lightwam_ad", "e2edriver", "dp_vla")
EVENTS: list[str] = []


def _straight(n: int, step: float, heading: bool):
    import torch
    rows = [[step * (i + 1), 0.0] + ([0.0] if heading else []) for i in range(n)]
    return torch.tensor([rows], dtype=torch.float32)


def stub_model():
    import torch

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def __call__(self, *a, **kw):
            return {"trajectory": _straight(8, 2.0, True)}
    return M().eval()


def install_stubs(rover: str) -> None:
    import importlib
    from pathlib import Path as P

    import torch

    import pinned_fetch

    mod = importlib.import_module("adapters.ladrive" if rover.startswith("ladrive") else f"adapters.{rover}")
    from adapters.base import Adapter as _Base
    adapter_cls = next(c for c in vars(mod).values() if isinstance(c, type) and issubclass(c, _Base)
                       and c is not _Base and c.__module__ == mod.__name__)

    real_setup, real_load = adapter_cls.setup, adapter_cls.load

    def setup(self):
        EVENTS.append("setup")
        return real_setup(self)

    def load(self):
        EVENTS.append("load")
        assert "setup" in EVENTS, "load() ran before setup()"
        return real_load(self)

    adapter_cls.setup = setup
    adapter_cls.load = load

    def fake_repo(dest, *a, **kw):
        EVENTS.append("ensure_repo")
        return P(dest)

    pinned_fetch.ensure_repo = fake_repo
    if hasattr(mod, "ensure_repo"):
        mod.ensure_repo = lambda dest, *a, **kw: (EVENTS.append("ensure_repo"), P(dest))[1]
    if hasattr(mod, "ensure_weights"):
        def fake_weights(folder, *a, **kw):
            EVENTS.append("ensure_weights")
            files = sorted(q for q in Path(folder).rglob("*") if q.is_file())
            if not files:
                raise FileNotFoundError(f"no stub weight under {folder}")
            return files[0]
        mod.ensure_weights = fake_weights
        if rover == "retrandrive":
            def fake_rw(folder, *a, **kw):
                EVENTS.append("ensure_weights")
                return Path(folder) / "retrandrive_stage3.ckpt", Path(folder) / "vlm"
            mod.ensure_weights = fake_rw
        if rover in ("diffad", "drivesta", "orion_lite", "retrandrive", "navidrive_nav8b", "scaledrive", "evodrivevla", "geocotdrive", "autodrive_p3", "epona", "dreamerad", "simvta", "meteor2", "meteor", "rnbencore", "autodrive_r2", "qwen_drive", "lecdrive", "reworld", "driveva", "coworld_vla", "drivedreamer_policy", "drivewam", "negwam", "suv"):
            mod._use_paths = lambda *a, **kw: None
    if rover == "qwen_drive":
        def fake_qd_load(*a, **kw):
            EVENTS.append("load_model")
            return object(), {"model": "stub-qwen_drive"}
        mod.load_model = fake_qd_load

        def fake_qd_preprocess(self, frames, ego):
            return {"scene": None, "nav": 0}
        mod.QwenDriveAdapter.preprocess = fake_qd_preprocess

        def fake_qd_forward(self, inputs):
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(8)]]), {"nav_command": 0}
        mod.QwenDriveAdapter.forward = fake_qd_forward
    if rover == "bevad_m":
            def fake_bw(folder, *a, **kw):
                EVENTS.append("ensure_weights")
                return Path(folder) / "model.ckpt", Path(folder) / "c-radio_v3-b_half.pth.tar"
            mod.ensure_weights = fake_bw
            mod._use_paths = lambda *a, **kw: None
    if hasattr(mod, "ensure_deps"):
        mod.ensure_deps = lambda deps_dir, *a, **kw: {}  # adapters store the returned dict in info, so it must be JSON-safe

    def fake_load_model(*a, **kw):
        EVENTS.append("load_model")

        class V:
            img_size = (224, 448) if rover == "ladrive_dinov2" else (256, 512)

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.p = torch.nn.Parameter(torch.zeros(1))
                self.vfm = V()

            def plan(self, past_frames, past_actions, velocity, acceleration, command, steps=1):
                assert past_frames.shape[1] == 4 and past_actions.shape[1:] == (4, 3), (past_frames.shape, past_actions.shape)
                return torch.tensor([[[2.0, 0.0, 0.0]] * 8], dtype=torch.float32)
        return M().eval(), {"model": f"stub-{rover}"}

    mod.load_model = fake_load_model
    if rover == "augustus":
        mod.ensure_side_files = lambda folder, *a, **kw: Path(folder)

        def fake_aug_load(*a, **kw):
            EVENTS.append("load_model")
            return object(), {"model": "stub-augustus"}
        mod.load_model = fake_aug_load
        mod.stitch = lambda by_cam: [object()] * 4
        mod.prompt_text = lambda *a, **kw: "stub"

        def fake_aug_forward(bundle, repo, video, prompt):
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(8)]]), {"finite": True}
        mod.forward = fake_aug_forward
    if rover == "svwam":
        mod.ensure_small = lambda folder, *a, **kw: Path(folder)

        def fake_sv_load(*a, **kw):
            EVENTS.append("load_model")
            return object(), {"model": "stub-svwam"}
        mod.load_model = fake_sv_load

        def fake_sv_forward(bundle, images, ego_state):
            assert len(images) == 6 and all(v.shape[0] == 4 for v in images.values()) and ego_state.shape == (4, 8)
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(12)]]), {"finite": True}
        mod.forward = fake_sv_forward
    if rover == "traj_vlm":
        mod.ensure_qwen_side = lambda folder, *a, **kw: Path(folder)

        def fake_tv_load(*a, **kw):
            EVENTS.append("load_model")
            return object(), {"model": "stub-traj_vlm"}
        mod.load_model = fake_tv_load
        mod.panorama_tiles = lambda cams: torch.zeros(13, 3, 128, 128)

        def fake_tv_forward(model, camera_feature, velocity, acceleration, command):
            assert tuple(camera_feature.shape) == (13, 3, 128, 128)
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(8)]]), {"finite": True}
        mod.forward = fake_tv_forward
    if rover == "care_drive":
        mod._fetch_assets = lambda folder, *a, **kw: Path(folder)

        def fake_cd_load(*a, **kw):
            EVENTS.append("load_model")
            return object(), {"model": "stub-care_drive"}
        mod.load_model = fake_cd_load

        def fake_cd_forward(bundle, frames, ego):
            assert len(frames) == 4 and all("cam_l1" in f and "cam_r1" in f for f in frames)
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(8)]]), {"finite": True}
        mod.forward = fake_cd_forward
    if rover == "coarse2refine":
        mod.fetch_assets = lambda folder, *a, **kw: Path(folder)

        def fake_c2r_load(*a, **kw):
            EVENTS.append("load_model")
            return {"tiny": True}, {"model": "stub-coarse2refine"}
        mod.load_model = fake_c2r_load

        def fake_c2r_forward(bundle, inputs):
            assert "cam_f0" not in inputs and inputs["image"] is not None
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(8)]]), {"parsed_ok": True}
        mod.forward = fake_c2r_forward
    if rover == "auto_e2e":
        def fake_ae_load(*a, **kw):
            EVENTS.append("load_model")
            return object(), {"model": "stub-auto_e2e", "tiny": True}
        mod.load_model = fake_ae_load

        def fake_ae_forward(model, frames, ego):
            assert len(frames) == 8 and all("cam_b0" in f and "cam_l2" in f for f in frames)
            return torch.tensor([[[0.1 * (i + 1), 0.0, 0.0] for i in range(64)]]), {"finite": True}
        mod.forward = fake_ae_forward
    if rover == "lightwam_ad":
        def fake_lw_load(*a, **kw):
            EVENTS.append("load_model")
            return {"tiny": True}, {"model": "stub-lightwam_ad"}
        mod.load_model = fake_lw_load

        def fake_lw_forward(bundle, inputs):
            assert tuple(inputs["image"].shape) == (1, 3, 384, 672) and tuple(inputs["proprio"].shape) == (1, 8)
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(8)]]), {"finite": True}
        mod.forward = fake_lw_forward
    if rover == "e2edriver":
        def fake_e2e_load(*a, **kw):
            EVENTS.append("load_model")
            return object(), {"model": "stub-e2edriver"}
        mod.load_model = fake_e2e_load

        def fake_e2e_forward(model, inputs):
            assert tuple(inputs["images"].shape[:2]) == (1, 8) and tuple(inputs["past"].shape) == (1, 3, 16, 2)
            return torch.tensor([[[0.5 * (i + 1), 0.0] for i in range(20)]]), {"finite": True}
        mod.forward = fake_e2e_forward
    if rover == "dp_vla":
        def fake_dp_load(*a, **kw):
            EVENTS.append("load_model")
            return object(), {"model": "stub-dp-vla"}
        mod.load_model = fake_dp_load

        def fake_dp_forward(model, inputs):
            assert tuple(inputs["image_obs"].shape) == (1, 3, 1, 3, 384, 384) and tuple(inputs["history"].shape) == (1, 12)
            return torch.tensor([[[0.5 * (i + 1), 0.0, 1.0, 0.0] for i in range(8)]]), {"finite": True}
        mod.forward = fake_dp_forward
    if rover == "autovla":
        mod.ensure_base = lambda folder, *a, **kw: Path(folder)

        def fake_av_load(*a, **kw):
            EVENTS.append("load_model")
            return object(), {"model": "stub-autovla"}
        mod.load_model = fake_av_load

        def fake_av_forward(bundle, videos, velocity, acceleration, command):
            assert set(videos) == {"cam_f0", "cam_l0", "cam_r0"} and all(len(v) == 4 for v in videos.values())
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(10)]]), {"finite": True}
        mod.forward = fake_av_forward
    if rover == "amc_drive":
        def fake_amc_load(*a, **kw):
            EVENTS.append("load_model")
            return object(), {"model": "stub-amc_drive"}
        mod.load_model = fake_amc_load

        def fake_amc_forward(model, camera_feature, front_prev, front_cur, img_shape, lidar2img, ego_status):
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(8)]]), {"finite": True}
        mod.forward = fake_amc_forward
        mod.bev_tensor = lambda images: torch.zeros(1, 4, 3, 448, 768)
        mod._front = lambda im: torch.zeros(3, 256, 512)
    if rover == "ad_e2e_jepa":
        def fake_jepa_load(*a, **kw):
            EVENTS.append("load_model")
            return object(), {"model": "stub-ad_e2e_jepa"}
        mod.load_model = fake_jepa_load

        def fake_jepa_forward(model, camera, status):
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(8)]]), {"finite": True}
        mod.forward = fake_jepa_forward
    if rover == "suv":
        def fake_suv_load(*a, **kw):
            EVENTS.append("load_model")
            return (object(), None, None, True), {"model": "stub-suv"}
        mod.load_model = fake_suv_load

        def fake_suv_preprocess(self, frames, ego):
            return {}
        mod.SUVAdapter.preprocess = fake_suv_preprocess

        def fake_suv_forward(self, inputs):
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(8)]]), {"finite": True}
        mod.SUVAdapter.forward = fake_suv_forward
    if rover == "negwam":
        def fake_nw_load(*a, **kw):
            EVENTS.append("load_model")
            return (object(), True), {"model": "stub-negwam"}
        mod.load_model = fake_nw_load

        def fake_nw_preprocess(self, frames, ego):
            return {}
        mod.NegWAMAdapter.preprocess = fake_nw_preprocess

        def fake_nw_forward(self, inputs):
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(8)]]), {"finite": True}
        mod.NegWAMAdapter.forward = fake_nw_forward
    if rover == "drivewam":
        def fake_dw_load(*a, **kw):
            EVENTS.append("load_model")
            return (object(), True), {"model": "stub-drivewam"}
        mod.load_model = fake_dw_load

        def fake_dw_preprocess(self, frames, ego):
            return {}
        mod.DriveWAMAdapter.preprocess = fake_dw_preprocess

        def fake_dw_forward(self, inputs):
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(8)]]), {"finite": True}
        mod.DriveWAMAdapter.forward = fake_dw_forward
    if rover == "drivedreamer_policy":
        def fake_ddp_load(*a, **kw):
            EVENTS.append("load_model")
            return (object(), True), {"model": "stub-drivedreamer_policy"}
        mod.load_model = fake_ddp_load

        def fake_ddp_preprocess(self, frames, ego):
            return {}
        mod.DriveDreamerPolicyAdapter.preprocess = fake_ddp_preprocess

        def fake_ddp_forward(self, inputs):
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(8)]]), {"finite": True}
        mod.DriveDreamerPolicyAdapter.forward = fake_ddp_forward
    if rover == "coworld_vla":
        def fake_cw_load(*a, **kw):
            EVENTS.append("load_model")
            return (object(), True), {"model": "stub-coworld_vla"}
        mod.load_model = fake_cw_load

        def fake_cw_preprocess(self, frames, ego):
            return {}
        mod.CoWorldVLAAdapter.preprocess = fake_cw_preprocess

        def fake_cw_forward(self, inputs):
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(8)]]), {"finite": True}
        mod.CoWorldVLAAdapter.forward = fake_cw_forward
    if rover == "driveva":
        def fake_dv_load(*a, **kw):
            EVENTS.append("load_model")
            return (object(), True), {"model": "stub-driveva"}
        mod.load_model = fake_dv_load

        def fake_dv_preprocess(self, frames, ego):
            return {"video": [], "prompt": "", "vel": None}
        mod.DriveVAAdapter.preprocess = fake_dv_preprocess

        def fake_dv_forward(self, inputs):
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(8)]]), {"finite": True, "prompt": ""}
        mod.DriveVAAdapter.forward = fake_dv_forward
    if rover == "reworld":
        def fake_rw_load(*a, **kw):
            EVENTS.append("load_model")
            return (object(), True), {"model": "stub-reworld"}
        mod.load_model = fake_rw_load

        def fake_rw_preprocess(self, frames, ego):
            return {"cond": None, "ctx": {}}
        mod.ReWorldAdapter.preprocess = fake_rw_preprocess

        def fake_rw_forward(self, inputs):
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(8)]]), {"finite": True}
        mod.ReWorldAdapter.forward = fake_rw_forward
    if rover == "lecdrive":
        def fake_lec_load(*a, **kw):
            EVENTS.append("load_model")
            return (torch.nn.Identity(), None, True), {"model": "stub-lecdrive"}
        mod.load_model = fake_lec_load

        def fake_lec_preprocess(self, frames, ego):
            return {"messages": [], "images": [], "nav": "Go Straight", "text": ""}
        mod.LECDriveAdapter.preprocess = fake_lec_preprocess

        def fake_lec_forward(self, inputs):
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(8)]]), {"text": "", "parsed": True}
        mod.LECDriveAdapter.forward = fake_lec_forward
    if rover == "diffad":
        def fake_da_load(*a, **kw):
            EVENTS.append("load_model")

            class D(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.p = torch.nn.Parameter(torch.zeros(1))

                def sample_single_step(self, img, l2i, l2g, ph, pc, px, z, mk):
                    assert set(img) == {"cam_front", "cam_front_left", "cam_front_right", "cam_back",
                                        "cam_back_left", "cam_back_right"}, sorted(img)
                    assert mk["command"].shape == (1, 6) and mk["ego_status"].shape == (1, 9)
                    t = torch.tensor([[[[0.0, 2.0 * i] for i in range(7)]]], dtype=torch.float32)  # t = 0 plus 6 future poses
                    return z, t, None, None
            return D().eval(), {"VAE": {"latent_channels": 4, "latent_size": [4, 64, 32]}}, {"model": "stub-diffad"}
        mod.load_model = fake_da_load
        import numpy as np
        mod._agent_matrices = lambda repo: {c: np.eye(4) for c in mod.CAMS}
    if rover == "drivesta":
        def fake_ds_load(*a, **kw):
            EVENTS.append("load_model")

            class S(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.p = torch.nn.Parameter(torch.zeros(1))

                def forward(self, feats):
                    assert feats["image"].shape == (1, 4, 3, 672, 1148), feats["image"].shape
                    assert feats["jepa_clip"].shape == (1, 3, 2, 256, 512), feats["jepa_clip"].shape
                    assert feats["ego_status"].shape == (1, 4, 11), feats["ego_status"].shape
                    assert feats["scenario_token"] == ["range"]
                    return {"trajectory": torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(8)]])}
            return S().eval(), {"model": "stub-drivesta"}
        mod.load_model = fake_ds_load
    if rover == "orion_lite":
        def fake_ol_load(*a, **kw):
            EVENTS.append("load_model")

            class O(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.p = torch.nn.Parameter(torch.zeros(1))
            return O().eval(), (lambda res: res), {"model": "stub-orion_lite"}
        mod.load_model = fake_ol_load
        import numpy as np
        import types as _t
        _bbox = _t.ModuleType("mmcv.core.bbox")
        _bbox.get_box_type = lambda name: (name, None)
        for _n in ("mmcv", "mmcv.core"):
            sys.modules.setdefault(_n, _t.ModuleType(_n))
        sys.modules["mmcv.core.bbox"] = _bbox
        mod._agent_matrices = lambda repo: {"lidar2img": {c: np.eye(4) for c in mod.CAMS},
                                            "lidar2cam": {c: np.eye(4) for c in mod.CAMS}}
        mod.OrionLiteAdapter.forward = lambda self, inputs: (
            torch.tensor([[[2.0 * (i + 1), 0.0, 0.0] for i in range(6)]]), {})
    if rover == "retrandrive":
        def fake_rt_load(*a, **kw):
            EVENTS.append("load_model")

            class T(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.p = torch.nn.Parameter(torch.zeros(1))

                def forward(self, feats):
                    assert feats["image"].shape == (1, 4, 3, 672, 1148), feats["image"].shape
                    assert feats["ego_status"].shape == (1, 1, 11), feats["ego_status"].shape
                    assert feats["vlm_hidden_state"].shape == (1, 2800, 1536)
                    return {"trajectory": torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(8)]])}
            return T().eval(), {"model": "stub-retrandrive"}
        mod.load_model = fake_rt_load
        mod.load_vlm = lambda vlm_dir: (torch.nn.Identity(), None, {})
        mod._system_message = lambda repo: ""
        mod.ReTranDriveAdapter._hidden = lambda self, png, history, command: torch.zeros(1, 2800, 1536)
    if rover == "navidrive_nav8b":
        def fake_nw(folder, *a, **kw):
            EVENTS.append("ensure_weights")
            return Path(folder) / "driver", Path(folder) / "navigator"
        mod.ensure_weights = fake_nw

        def fake_nav_load(*a, **kw):
            EVENTS.append("load_model")
            return torch.nn.Identity(), None, torch.nn.Identity(), None, {"model": "stub-navidrive_nav8b"}
        mod.load_models = fake_nav_load

        def fake_nav_forward(self, inputs):
            assert len(inputs["nav_images"]) == 6 and inputs["front"].size[0] > 0
            assert "High-level Command: <Keep_Straight>" in inputs["nav_user"], inputs["nav_user"]
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(12)]]), {"navigator_reason": "", "driver_text": ""}
        mod.NaviDriveNav8BAdapter.forward = fake_nav_forward
    if rover == "scaledrive":
        def fake_sw(folder, *a, **kw):
            EVENTS.append("ensure_weights")
            return Path(folder) / "scaledrive_navtrain85k.ckpt", Path(folder) / "scaledrive_encoder.pt"
        mod.ensure_weights = fake_sw

        def fake_sd_load(*a, **kw):
            EVENTS.append("load_model")

            class T(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.p = torch.nn.Parameter(torch.zeros(1))

                def forward(self, feats):
                    assert feats["video"].shape == (1, 4, 3, 256, 256), feats["video"].shape
                    assert feats["image"].shape == (1, 3, 3, 256, 256), feats["image"].shape
                    assert feats["ego_status"].shape == (1, 4, 11), feats["ego_status"].shape
                    return {"trajectory": torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(8)]])}
            return T().eval(), {"model": "stub-scaledrive"}
        mod.load_model = fake_sd_load
    if rover == "evodrivevla":
        def fake_ew(folder, *a, **kw):
            EVENTS.append("ensure_weights")
            return Path(folder) / "student_model"
        mod.ensure_weights = fake_ew

        def fake_evo_load(*a, **kw):
            EVENTS.append("load_model")
            return torch.nn.Identity(), None, {"model": "stub-evodrivevla"}
        mod.load_model = fake_evo_load

        def fake_evo_forward(self, inputs):
            assert len(inputs["images"]) == 6 and inputs["user"].count("<image>") == 6
            assert "Mission Goal: FORWARD" in inputs["user"], inputs["user"]
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(6)]]), {"text": ""}
        mod.EvoDriveVLAAdapter.forward = fake_evo_forward
    if rover == "autodrive_p3":
        def fake_p3_load(*a, **kw):
            EVENTS.append("load_model")
            return torch.nn.Identity(), None, {"model": "stub-autodrive_p3"}
        mod.load_model = fake_p3_load

        def fake_p3_forward(self, inputs):
            assert tuple(inputs["video"].shape) == (4, 3, 168, 672), tuple(inputs["video"].shape)
            assert "go straight" in inputs["prompt"], inputs["prompt"]
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(8)]]), {"text": "", "parsed": True}
        mod.AutoDriveP3Adapter.forward = fake_p3_forward
    if rover == "geocotdrive":
        def fake_geo_load(*a, **kw):
            EVENTS.append("load_model")
            return torch.nn.Identity(), None, {"model": "stub-geocotdrive"}
        mod.load_model = fake_geo_load

        def fake_geo_forward(self, inputs):
            assert "GO STRAIGHT" in inputs["question"], inputs["question"]
            assert "front camera view" in inputs["question"]
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(8)]]), {"stage1": "", "stage2": "",
                                                                                  "boxes": [], "parsed": True}
        mod.GeoCoTDriveAdapter.forward = fake_geo_forward
    if rover == "epona":
        def fake_epona_load(*a, **kw):
            EVENTS.append("load_model")
            return (torch.nn.Identity(), None, None), {"model": "stub-epona"}
        mod.load_model = fake_epona_load

        def fake_epona_forward(self, inputs):
            assert tuple(inputs["images"].shape) == (1, 10, 3, 512, 1024), tuple(inputs["images"].shape)
            assert tuple(inputs["poses"].shape) == (10, 3), tuple(inputs["poses"].shape)
            return torch.tensor([[[0.2 * (i + 1), 0.0, 0.0] for i in range(15)]]), {"command_free": True}
        mod.EponaAdapter.forward = fake_epona_forward
    if rover == "dreamerad":
        def fake_dreamerad_load(*a, **kw):
            EVENTS.append("load_model")
            return (torch.nn.Identity(), None, None), {"model": "stub-dreamerad"}
        mod.load_model = fake_dreamerad_load

        def fake_dreamerad_forward(self, inputs):
            assert tuple(inputs["images"].shape) == (1, 4, 3, 512, 1024), tuple(inputs["images"].shape)
            assert tuple(inputs["poses"].shape) == (4, 3), tuple(inputs["poses"].shape)
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(8)]]), {"command_free": True}
        mod.DreamerADAdapter.forward = fake_dreamerad_forward
    if rover == "simvta":
        def fake_simvta_load(*a, **kw):
            EVENTS.append("load_model")
            return (torch.nn.Identity(), None, None), {"model": "stub-simvta"}
        mod.load_model = fake_simvta_load

        def fake_simvta_forward(self, inputs):
            assert tuple(inputs["images"].shape) == (1, 4, 3, 512, 1024), tuple(inputs["images"].shape)
            assert tuple(inputs["poses"].shape) == (4, 3), tuple(inputs["poses"].shape)
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(8)]]), {"command_free": True}
        mod.SimVTAAdapter.forward = fake_simvta_forward
    if rover == "meteor2":
        def fake_meteor2_load(*a, **kw):
            EVENTS.append("load_model")
            return object(), {"model": "stub-meteor2"}
        mod.load_model = fake_meteor2_load

        def fake_meteor2_forward(self, inputs):
            assert tuple(inputs["imgs"].shape) == (1, 8, 3, 648, 1152), tuple(inputs["imgs"].shape)
            assert not inputs["route"].any()
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(12)]]), {"command_free": True, "candidate": 0, "scores": [0.0, 0.0, 0.0]}
        mod.Meteor2Adapter.forward = fake_meteor2_forward
    if rover == "meteor":
        def fake_meteor_load(*a, **kw):
            EVENTS.append("load_model")
            return object(), {"model": "stub-meteor"}
        mod.load_model = fake_meteor_load

        def fake_meteor_forward(self, inputs):
            assert tuple(inputs["imgs"].shape) == (1, 8, 3, 432, 768), tuple(inputs["imgs"].shape)
            assert set(inputs) == {"imgs", "K", "T_cam_ego", "v0"}, sorted(inputs)
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(6)]]), {"command_free": True, "candidate": 0, "scores": [0.0, 0.0, 0.0]}
        mod.MeteorAdapter.forward = fake_meteor_forward
    if rover == "rnbencore":
        def fake_rnb_load(*a, **kw):
            EVENTS.append("load_model")
            return (torch.nn.Identity(), None), {"model": "stub-rnbencore"}
        mod.load_model = fake_rnb_load

        def fake_rnb_forward(self, inputs):
            assert "Mission Goal" not in inputs["ego_text"], inputs["ego_text"]
            assert "Ego States" in inputs["ego_text"]
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(6)]]), {"text": "", "parsed": True}
        mod.RnBEnCoReAdapter.forward = fake_rnb_forward
    if rover == "autodrive_r2":
        def fake_r2_load(*a, **kw):
            EVENTS.append("load_model")
            return (torch.nn.Identity(), None, True), {"model": "stub-autodrive_r2"}
        mod.load_model = fake_r2_load

        def fake_r2_forward(self, inputs):
            assert "Past Vehicle Status" in inputs["text"]
            return torch.tensor([[[0.5 * (i + 1), 0.0, 0.0] for i in range(6)]]), {"text": "", "parsed": True}
        mod.AutoDriveR2Adapter.forward = fake_r2_forward
    if rover == "bevad_m":
        def fake_bv_load(*a, **kw):
            EVENTS.append("load_model")

            class B(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.p = torch.nn.Parameter(torch.zeros(1))

                def forward(self, **kw):
                    assert kw["img"].shape == (1, 6, 3, 448, 800), kw["img"].shape
                    assert kw["dynamics"].shape == (1, 9) and kw["img_tf_lidar"].shape == (1, 6, 4, 4)
                    t = torch.tensor([[[0.4 * (i + 1), 0.0] for i in range(15)]], dtype=torch.float32)
                    return {"planning": {"pred_trajectory": t}}, {}
            return B().eval(), {"model": "stub-bevad_m"}
        mod.load_model = fake_bv_load
    if rover == "actworld_jepa":
        def fake_aw_load(*a, **kw):
            EVENTS.append("load_model")

            class A(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.p = torch.nn.Parameter(torch.zeros(1))

                def forward(self, feats):
                    assert feats["ego_status"].shape == (1, 4, 11), feats["ego_status"].shape
                    assert feats["camera_feature_1"].shape == (1, 3, 256, 512)
                    return {"trajectory": _straight(8, 2.0, True), "selected_proposal": torch.tensor([0])}
            return A().eval(), {"model": "stub-actworld_jepa"}
        mod.load_model = fake_aw_load


def child(rover: str, mode: str) -> None:
    import atexit
    atexit.register(lambda: print("LIFECYCLE", " ".join(EVENTS), flush=True))
    sys.path.insert(0, str(Path.cwd().resolve()))
    install_stubs(rover)
    import infer
    infer.main()


def run_child(rover: str, mode: str, job: Path) -> tuple[int, str]:
    env = {k: v for k, v in os.environ.items() if k not in (
        "GOV", "MIRROR_AVG", "TOAD", "EGO_CF", "ORACLE_EDGES", "ROUTE_CMD", "SETUP", "STEPS")}
    env.update({"ROVER": rover, "MODE": mode, "CUDA_VISIBLE_DEVICES": ""})
    if mode == "mars":
        env.update({"STEPS": "2", "SETUP": "v3", "SAME_START": "1"})
    p = subprocess.run([sys.executable, str(job / Path(__file__).name), "--child", rover, mode], cwd=job,
                       env=env, capture_output=True, text=True, timeout=1800)
    return p.returncode, p.stdout + p.stderr


def main() -> None:
    rovers = sys.argv[1:] or list(ROVERS)
    sys.path.insert(0, str(JOB))
    import registry
    tmp = Path(tempfile.mkdtemp(prefix="batch4_lifecycle_", dir=str(JOB.parents[1])))
    (tmp / "public").symlink_to(JOB.parent.parent / "public")
    job = tmp / "mars-three"
    shutil.copytree(JOB, job, ignore=shutil.ignore_patterns("cache", "out", "__pycache__"))
    (job / "out").mkdir()
    src_grid = JOB / "cache" / "mars"
    if src_grid.is_dir():
        shutil.copytree(src_grid, job / "cache" / "mars")
    for rover in ROVERS:
        for rel in registry.expected_files(rover):
            f = job / "cache" / "weights" / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"stub")
    failures = []
    try:
        for rover in rovers:
            for mode in ("single", "mars"):
                rc, log = run_child(rover, mode, job)
                ok = rc == 0
                detail = ""
                entry = None
                man = job / "out" / "manifest.json"
                if man.is_file():
                    for k, v in json.loads(man.read_text()).get("rovers", {}).items():
                        if k.startswith(rover):
                            entry = v
                ok = ok and isinstance(entry, dict) and entry.get("state") == "loaded"
                if mode == "single":
                    cmds = None
                    for t in (job / "out").glob("trace*.json"):
                        cars = json.loads(t.read_text()).get("cars", {})
                        for k, v in cars.items():
                            if k.startswith(rover):
                                cmds = v
                    cmd = (entry or {}).get("command")
                    ok = ok and cmds is not None and isinstance(cmd, list) and len(cmd) == 3
                    ok = ok and isinstance((entry or {}).get("trajectory"), list)
                    detail = f"state={(entry or {}).get('state')} command={cmd} trace={cmds is not None}"
                else:
                    files = sorted(f for f in (job / "out").glob("mars_*.json") if f.name.startswith(f"mars_{rover}"))
                    if files:
                        d = json.loads(files[-1].read_text())
                        calls = d.get("calls")
                        ncalls = len(calls) if isinstance(calls, list) else calls
                        detail = f"{files[-1].name} state={d.get('state')} calls={ncalls}"
                        ok = ok and d.get("state", "loaded") != "blocked"
                    else:
                        detail = "no mars json"
                    ok = ok and bool(files)
                life = [e for e in log.splitlines() if e.startswith("LIFECYCLE ")]
                detail += " " + (life[-1] if life else "no lifecycle line")
                seq = life[-1].split()[1:] if life else []
                ok = ok and "setup" in seq and "load" in seq and "load_model" in seq and seq.index("setup") < seq.index("load")
                print(f"{'OK  ' if ok else 'FAIL'} {rover} MODE={mode} rc={rc} {detail}", flush=True)
                if not ok:
                    failures.append((rover, mode))
                    print(log[-3000:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if failures:
        raise SystemExit(f"FAILED: {failures}")
    print(f"OK lifecycle: {len(rovers)} adapters x MODE=single + MODE=mars STEPS=2")


def _pytest_stub_single(rover: str) -> None:
    """pytest entry: stub MODE=single lifecycle for one rover (the stub MODE=mars STEPS=2 path needs the slow CPU
    ray-march renderer and is only run by the script's main())."""
    import pytest
    tmp = Path(tempfile.mkdtemp(prefix="batch4_pytest_"))
    try:
        (tmp / "public").symlink_to(JOB.parent.parent / "public")
        job = tmp / "mars-three"
        shutil.copytree(JOB, job, ignore=shutil.ignore_patterns("cache", "out", "__pycache__"))
        (job / "out").mkdir()
        for rel in (f"{rover}/stub.bin",):
            f = job / "cache" / "weights" / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"stub")
        rc, log = run_child(rover, "single", job)
        entry = json.loads((job / "out" / "manifest.json").read_text()).get("rovers", {}).get(rover) if (job / "out" / "manifest.json").is_file() else None
        life = [e for e in log.splitlines() if e.startswith("LIFECYCLE ")]
        seq = life[-1].split()[1:] if life else []
        ok = (rc == 0 and isinstance(entry, dict) and entry.get("state") == "loaded"
              and isinstance(entry.get("command"), list) and len(entry["command"]) == 3
              and any(k.startswith(rover) for t in (job / "out").glob("trace*.json")
                      for k in json.loads(t.read_text()).get("cars", {}))
              and "setup" in seq and "load" in seq and "load_model" in seq and seq.index("setup") < seq.index("load"))
        if not ok:
            pytest.fail(f"{rover} stub MODE=single rc={rc} entry={entry} lifecycle={seq}\n{log[-3000:]}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_ladrive_dinov2_stub_single():
    _pytest_stub_single("ladrive_dinov2")


def test_ladrive_vjepa_stub_single():
    _pytest_stub_single("ladrive_vjepa")


def test_actworld_jepa_stub_single():
    _pytest_stub_single("actworld_jepa")


def test_bevad_m_stub_single():
    _pytest_stub_single("bevad_m")


def test_diffad_stub_single():
    _pytest_stub_single("diffad")


def test_drivesta_stub_single():
    _pytest_stub_single("drivesta")


def test_orion_lite_stub_single():
    _pytest_stub_single("orion_lite")


def test_retrandrive_stub_single():
    _pytest_stub_single("retrandrive")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3])
    else:
        main()


def test_navidrive_nav8b_stub_single():
    _pytest_stub_single("navidrive_nav8b")


def test_scaledrive_stub_single():
    _pytest_stub_single("scaledrive")


def test_evodrivevla_stub_single():
    _pytest_stub_single("evodrivevla")


def test_geocotdrive_stub_single():
    _pytest_stub_single("geocotdrive")


def test_autodrive_p3_stub_single():
    _pytest_stub_single("autodrive_p3")


def test_epona_stub_single():
    _pytest_stub_single("epona")


def test_dreamerad_stub_single():
    _pytest_stub_single("dreamerad")


def test_simvta_stub_single():
    _pytest_stub_single("simvta")


def test_coworld_vla_stub_single():
    _pytest_stub_single("coworld_vla")


def test_driveva_stub_single():
    _pytest_stub_single("driveva")


def test_reworld_stub_single():
    _pytest_stub_single("reworld")


def test_lecdrive_stub_single():
    _pytest_stub_single("lecdrive")


def test_qwen_drive_stub_single():
    _pytest_stub_single("qwen_drive")


def test_meteor2_stub_single():
    _pytest_stub_single("meteor2")


def test_meteor_stub_single():
    _pytest_stub_single("meteor")


def test_rnbencore_stub_single():
    _pytest_stub_single("rnbencore")


def test_autodrive_r2_stub_single():
    _pytest_stub_single("autodrive_r2")


def test_drivedreamer_policy_stub_single():
    _pytest_stub_single("drivedreamer_policy")


def test_drivewam_stub_single():
    _pytest_stub_single("drivewam")


def test_negwam_stub_single():
    _pytest_stub_single("negwam")


def test_suv_stub_single():
    _pytest_stub_single("suv")


def test_ad_e2e_jepa_stub_single():
    _pytest_stub_single("ad_e2e_jepa")


def test_autovla_stub_single():
    _pytest_stub_single("autovla")


def test_amc_drive_stub_single():
    _pytest_stub_single("amc_drive")


def test_augustus_stub_single():
    _pytest_stub_single("augustus")


def test_svwam_stub_single():
    _pytest_stub_single("svwam")


def test_traj_vlm_stub_single():
    _pytest_stub_single("traj_vlm")


def test_care_drive_stub_single():
    _pytest_stub_single("care_drive")


def test_coarse2refine_stub_single():
    _pytest_stub_single("coarse2refine")


def test_auto_e2e_stub_single():
    _pytest_stub_single("auto_e2e")


def test_lightwam_ad_stub_single():
    _pytest_stub_single("lightwam_ad")


def test_e2edriver_stub_single():
    _pytest_stub_single("e2edriver")


def test_dp_vla_stub_single():
    _pytest_stub_single("dp_vla")
