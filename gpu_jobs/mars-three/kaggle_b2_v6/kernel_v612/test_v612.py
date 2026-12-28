#!/usr/bin/env python3
"""CPU unit & integration tests for B2 v6.12 (kernel_v612, r18 GTRS-Dense distillation at Z = 1.00)."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
JOB = HERE.parent.parent
for p in (JOB, JOB / "kaggle_b2", JOB / "kaggle_b1", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import adapters.hydra_mdp as hydra_mdp
import train_b1 as B1
import visual_b2_model as B2


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_teacher_preprocessing_equivalence():
    """Verify gtrs_stitch_from_files + gtrs_camera_batch matches adapters/hydra_mdp.py bit-for-bit."""
    tv = _load_mod("train_v612_preproc_test", HERE / "train_v612.py")
    tmp = Path(tempfile.mkdtemp(prefix="v612_preproc_"))
    try:
        paths = {}
        for k, cam in enumerate(B1.CAMS):
            yy, xx = np.meshgrid(np.arange(1080, dtype=np.uint16), np.arange(1920, dtype=np.uint16), indexing="ij")
            img = np.stack([((xx + 40 * k) % 256).astype(np.uint8),
                            ((yy + 30 * k) % 256).astype(np.uint8),
                            (((xx + yy) // 8 + 70 * k) % 256).astype(np.uint8)], axis=2)
            p = tmp / f"{cam}.jpg"
            cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            paths[cam] = str(p)

        # Clean (dyaw = 0): must match adapters/hydra_mdp.camera_feature bit-for-bit
        st_clean = tv.gtrs_stitch_from_files(paths, dyaw=0.0)
        assert st_clean.shape == (512, 2048, 3) and st_clean.dtype == np.uint8
        ref_crops = []
        for cam in B1.CAMS:
            im = cv2.imread(paths[cam], cv2.IMREAD_REDUCED_COLOR_2)
            assert im.shape == (540, 960, 3)
            r0, r1, c0, c1 = tv.GTRS_CROP[cam]
            ref_crops.append(im[r0:r1, c0:c1, ::-1])
        cam_ref = hydra_mdp.camera_feature(ref_crops)
        cam_got = tv.gtrs_camera_batch([st_clean])
        assert cam_got.shape == (1, 3, 512, 2048) and cam_got.dtype == torch.float32
        assert torch.equal(cam_got, cam_ref), "gtrs_camera_batch != adapters/hydra_mdp.camera_feature"

        # Perturbed dyaw (+-5, +-10 deg) at scale=0.50 with BORDER_REPLICATE
        for deg in (-10.0, -5.0, 5.0, 10.0):
            st_p = tv.gtrs_stitch_from_files(paths, dyaw=math.radians(deg))
            assert st_p.shape == (512, 2048, 3) and st_p.dtype == np.uint8
            assert not np.array_equal(st_p, st_clean), f"dyaw={deg} did not warp stitch"

        # Status masking: ax = ay = 0, input not mutated
        u = torch.tensor([[0.0, 1.0, 0.0, 0.0, 5.0, 0.1, 1.2, -0.7]], dtype=torch.float32)
        u_orig = u.clone()
        um = B2.mask_status_accel(u, True)
        assert torch.equal(u, u_orig), "mask_status_accel mutated input"
        assert torch.equal(um[:, :6], u[:, :6]) and float(um[:, 6:8].abs().max()) == 0.0

        # Trajectory subsampling: out["trajectory"][:, 4::5] -> 8 poses at 0.5 s
        traj40 = torch.arange(2 * 40 * 3, dtype=torch.float32).reshape(2, 40, 3)
        sub8 = traj40[:, 4::5]
        assert sub8.shape == (2, 8, 3)
        assert torch.equal(sub8[:, 0, :], traj40[:, 4, :]) and torch.equal(sub8[:, 7, :], traj40[:, 39, :])
        print("PASS: test_teacher_preprocessing_equivalence")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _make_label_check_dict():
    """Synthetic clean train + held clean/dyaw dict for testing teacher_label_check."""
    n_tr = 20
    n_he = 10
    rows_u, rows_y, rows_yt, rows_f, rows_s, rows_c, rows_dy, rows_dl = [], [], [], [], [], [], [], []
    t_steps = torch.arange(1, 9, dtype=torch.float32) * 0.5  # 0.5 .. 4.0 s
    fid = 0
    for i in range(n_tr):
        cmd = [0, 1, 0, 0] if i % 2 == 0 else [0, 0, 1, 0]
        vx = 5.0
        kappa = 0.01 if i % 2 == 0 else -0.02
        h = kappa * vx * t_steps
        x = vx * t_steps
        y = 0.5 * kappa * (x ** 2)
        plan = torch.stack([x, y, h], dim=-1)
        rows_u.append(torch.tensor(cmd + [vx, 0.0, 0.0, 0.0]))
        rows_y.append(plan)
        rows_yt.append(plan * 1.05)
        rows_f.append(fid); rows_s.append(0); rows_c.append(0); rows_dy.append(0.0); rows_dl.append(0.0)
        fid += 1
    for i in range(n_he):
        vx = 5.0
        x = vx * t_steps
        plan0 = torch.stack([x, torch.zeros_like(x), torch.zeros_like(x)], dim=-1)
        rows_u.append(torch.tensor([0, 1, 0, 0, vx, 0.0, 0.0, 0.0]))
        rows_y.append(plan0); rows_yt.append(plan0)
        rows_f.append(fid); rows_s.append(1); rows_c.append(0); rows_dy.append(0.0); rows_dl.append(0.0)
        for deg in (-10.0, -5.0, 5.0, 10.0):
            dy = math.radians(deg)
            # Strong recovery: opposes dyaw by 0.5 deg/deg at 1s and 0.8 deg/deg at 4s
            rec_h = -dy * torch.linspace(0.25, 0.8, 8)
            rec_y = -0.25 * deg * torch.linspace(0.1, 1.0, 8)
            plan_p = torch.stack([x, rec_y, rec_h], dim=-1)
            rows_u.append(torch.tensor([0, 1, 0, 0, vx, 0.0, 0.0, 0.0]))
            rows_y.append(plan0); rows_yt.append(plan_p)
            rows_f.append(fid); rows_s.append(1); rows_c.append(1); rows_dy.append(dy); rows_dl.append(0.0)
        fid += 1
    return {
        "u": torch.stack(rows_u), "y": torch.stack(rows_y), "y_teacher": torch.stack(rows_yt),
        "frame": torch.tensor(rows_f), "split": torch.tensor(rows_s), "cond": torch.tensor(rows_c),
        "dyaw": torch.tensor(rows_dy, dtype=torch.float32), "dlat": torch.tensor(rows_dl, dtype=torch.float32),
    }


def test_teacher_label_check_guard():
    tv = _load_mod("train_v612_lc_test", HERE / "train_v612.py")
    d = _make_label_check_dict()
    lc = tv.teacher_label_check(d)
    req_keys = ("teacher_vs_gt_l1_xy", "teacher_vs_gt_l1_h_deg", "teacher_kink_STRAIGHT", "teacher_kink_RIGHT",
                "teacher_kap4_gain_vs_gt", "teacher_dyaw_sign_1s", "teacher_dyaw_recovery_1s",
                "teacher_dyaw_recovery_4s", "teacher_dyaw_dy4_per_deg")
    for k in req_keys:
        assert k in lc, f"missing key {k}"
    assert lc["passed"] is True and lc["all_finite"] is True and lc["abort_reasons"] == []
    assert lc["teacher_dyaw_sign_1s"] == 1.0 and lc["teacher_dyaw_recovery_1s"] > 0.3

    # Non-finite guard
    yt_nan = d["y_teacher"].clone()
    yt_nan[0, 0, 0] = float("nan")
    lc_nan = tv.teacher_label_check(d, yt_nan)
    assert lc_nan["passed"] is False and "non_finite_y_teacher" in lc_nan["abort_reasons"]

    # Sign < 0.70 guard
    yt_bad_sign = d["y_teacher"].clone()
    held_dy = torch.nonzero((d["split"] == 1) & (d["dyaw"] != 0)).flatten()
    yt_bad_sign[held_dy[:len(held_dy) // 2], :, 2] *= -1.0
    lc_sign = tv.teacher_label_check(d, yt_bad_sign)
    assert lc_sign["passed"] is False and lc_sign["teacher_dyaw_sign_1s"] < 0.70

    # Recovery < 0.10 guard
    yt_low_rec = d["y_teacher"].clone()
    yt_low_rec[held_dy, :, 2] *= 0.1
    lc_rec = tv.teacher_label_check(d, yt_low_rec)
    assert lc_rec["passed"] is False and lc_rec["teacher_dyaw_recovery_1s"] < 0.10
    print("PASS: test_teacher_label_check_guard")


class _MockTeacher(torch.nn.Module):
    """Returns deterministic (B, 40, 3) trajectories whose recovery responds to cam_f0 horizontal shift."""
    def __init__(self, fail_recovery: bool = False):
        super().__init__()
        self.fail_recovery = fail_recovery

    def forward(self, feats: dict) -> dict:
        cam = feats["camera_feature"][-1]  # (B, 3, 512, 2048)
        status = feats["status_feature"][-1]  # (B, 8)
        assert cam.ndim == 4 and cam.shape[1:] == (3, 512, 2048)
        assert status.ndim == 2 and status.shape[1] == 8
        assert float(status[:, 6:8].abs().max()) == 0.0, "teacher status ax/ay must be masked to 0"
        B = cam.shape[0]
        t = torch.arange(1, 41, dtype=torch.float32, device=cam.device) * 0.1  # 0.1..4.0 s
        vx = status[:, 4:5].clamp(min=2.0)
        x = vx * t[None, :]
        # Estimate horizontal image asymmetry (left half vs right half of front camera) to react to dyaw warp
        f0 = cam[:, 0, :, 544:1504]
        asym = (f0[:, :, :480].mean(dim=(1, 2)) - f0[:, :, 480:].mean(dim=(1, 2)))
        scale = 0.0 if self.fail_recovery else 5.0
        h = (scale * asym[:, None]) * (t[None, :] / 4.0)
        y = 0.5 * h * x
        return {"trajectory": torch.stack([x, y, h], dim=-1)}



def _populate_fake_openscene(tmp_dir: Path):
    """Create minimal synthetic OpenScene metadata pickles + 1920x1080 JPGs under tmp_dir/fake for V6_FAKE=1."""
    import pickle
    import train_b2_v5 as T5

    # Pick 1 train log and 1 held log from shard 146 (or across SHARD_LOGS)
    train_lg, held_lg = None, None
    train_sh, held_sh = None, None
    for sh, lgs in T5.SHARD_LOGS.items():
        for lg in lgs:
            if B1.is_held_out(lg) and held_lg is None:
                held_lg, held_sh = lg, sh
            elif (not B1.is_held_out(lg)) and train_lg is None:
                train_lg, train_sh = lg, sh
        if train_lg and held_lg:
            break
    assert train_lg and held_lg

    meta_dir = tmp_dir / "fake" / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    # Build 12 frames (0.5 s apart -> 4 usable samples with 8 future poses) per log
    # Create a tiny template 1920x1080 gradient JPG once and reuse via hardlink/copy for speed
    yy, xx = np.meshgrid(np.arange(1080, dtype=np.uint16), np.arange(1920, dtype=np.uint16), indexing="ij")
    tmpl = np.stack([(xx % 256).astype(np.uint8), (yy % 256).astype(np.uint8), (((xx + yy) // 8) % 256).astype(np.uint8)], axis=2)
    tmpl_jpg = tmp_dir / "tmpl.jpg"
    cv2.imwrite(str(tmpl_jpg), tmpl, [cv2.IMWRITE_JPEG_QUALITY, 75])
    tmpl_bytes = tmpl_jpg.read_bytes()

    for lg, sh, is_held in ((train_lg, train_sh, False), (held_lg, held_sh, True)):
        frames = []
        n_frames = 14
        for k in range(n_frames):
            tok = f"{lg}_f{k:03d}"
            cams = {}
            for cam in B1.CAMS:
                dst = tmp_dir / "fake" / f"shard_{sh}" / lg / cam / f"{tok}.jpg"
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(tmpl_bytes)
                cams[cam] = {"data_path": f"{lg}/{cam}/{tok}.jpg"}
            # Straight motion at 5 m/s so near_straight is True for held log & moving_filter keeps train frames
            x = 5.0 * 0.5 * k
            y = 0.0 if is_held else (0.02 * (k % 3))
            cmd = [0.0, 1.0, 0.0, 0.0] if (is_held or k % 2 == 0) else [0.0, 0.0, 1.0, 0.0]
            frames.append({
                "token": tok,
                "ego2global_translation": [x, y, 0.0],
                "ego2global_rotation": [1.0, 0.0, 0.0, 0.0],
                "driving_command": cmd,
                "ego_dynamic_state": [5.0, 0.0, 0.2, -0.1],
                "cams": cams,
            })
        with open(meta_dir / f"{lg}.pkl", "wb") as fh:
            pickle.dump(frames, fh)


def test_dry_run_training_and_abort():
    """Run train_v612.main() in V6_FAKE=1 mode: (1) abort on failing teacher, (2) 1-epoch synthetic training pass."""
    v611_head = Path("/workspace/gpubot/b2-v6-11/train/kout/head_B2v6_11.pt")
    assert v611_head.is_file(), f"missing {v611_head}"

    # Part A: ABORT_TEACHER_CHECK path
    tmp_abort = Path(tempfile.mkdtemp(prefix="v612_abort_"))
    _populate_fake_openscene(tmp_abort / "tmp")
    try:
        env = {"V612_OUT": str(tmp_abort / "out"), "V6_TMP": str(tmp_abort / "tmp"), "V6_FAKE": "1",
               "V612_EPOCHS": "1", "V6_MICRO": "8", "V6_ACCUM": "1", "V612_TEACHER_BS": "4",
               "V612_WARM_START_HEAD": str(v611_head), "V6_SKIP_STAGE1": "1"}
        with mock.patch.dict(os.environ, env, clear=False):
            tv = _load_mod("train_v612_abort_run", HERE / "train_v612.py")
            with mock.patch.object(tv, "load_gtrs_dense_teacher", return_value=(_MockTeacher(fail_recovery=True), {"teacher": "mock_fail"})):
                rc = tv.main()
        assert rc == 0, f"expected clean exit 0 on ABORT_TEACHER_CHECK, got {rc}"
        verdict = json.loads((tmp_abort / "out" / "verdict_B2v6_12.json").read_text())
        assert verdict["verdict"] == "ABORT_TEACHER_CHECK"
        assert not (tmp_abort / "out" / "head_B2v6_12.pt").exists(), "head must not be saved on abort"
        assert not (tmp_abort / "tmp" / "raw_jpgs").exists(), "RAW_FRAMES should be cleaned up"
    finally:
        shutil.rmtree(tmp_abort, ignore_errors=True)

    # Part B: Passing 1-epoch synthetic training pass
    tmp_ok = Path(tempfile.mkdtemp(prefix="v612_ok_"))
    _populate_fake_openscene(tmp_ok / "tmp")
    try:
        env = {"V612_OUT": str(tmp_ok / "out"), "V6_TMP": str(tmp_ok / "tmp"), "V6_FAKE": "1",
               "V612_EPOCHS": "1", "V6_MICRO": "8", "V6_ACCUM": "1", "V612_TEACHER_BS": "4",
               "V612_WARM_START_HEAD": str(v611_head), "V6_SKIP_STAGE1": "1"}
        with mock.patch.dict(os.environ, env, clear=False):
            tv = _load_mod("train_v612_ok_run", HERE / "train_v612.py")
            # Override run_teacher_prepass to return clean + strong-recovery teacher targets while still running real stitches
            orig_prepass = tv.run_teacher_prepass

            def _prepass_with_recovery(d, table, raw_store, device, **kw):
                yt, meta = orig_prepass(d, table, raw_store, device, teacher_model=_MockTeacher(fail_recovery=False), bs=4)
                # Inject deterministic recovery signal on dyaw != 0 rows (since fake_shard images are uniform grey)
                dy_m = d["dyaw"] != 0
                if dy_m.any():
                    deg = torch.rad2deg(d["dyaw"][dy_m].float())
                    t_ramp = torch.linspace(0.25, 0.8, 8)
                    yt[dy_m, :, 2] = yt[dy_m, :, 2] - d["dyaw"][dy_m].float()[:, None] * t_ramp[None, :]
                    yt[dy_m, :, 1] = yt[dy_m, :, 1] - 0.25 * deg[:, None] * torch.linspace(0.1, 1.0, 8)[None, :]
                return yt, meta

            with mock.patch.object(tv, "run_teacher_prepass", side_effect=_prepass_with_recovery):
                rc = tv.main()
        assert rc == 0, f"expected rc 0, got {rc}"
        out = tmp_ok / "out"
        assert (out / "head_B2v6_12.pt").is_file()
        assert (out / "verdict_B2v6_12.json").is_file()
        assert (out / "y_teacher_v612.pt").is_file()
        assert not (tmp_ok / "tmp" / "raw_jpgs").exists()
        ck = torch.load(out / "head_B2v6_12.pt", map_location="cpu", weights_only=True)
        assert ck["format"] == "visual_b2-v6" and ck["arm"] == "B2v6" and ck["ablation"] == "B2v6.12"
        assert ck["variant"] == "v6.12" and ck["train_target"] == "gtrs_dense_distill_v612"
        assert abs(float(ck["input_zoom"]) - 1.0) < 1e-9 and abs(float(ck["train_zoom"]) - 1.0) < 1e-9
        assert ck["mask_accel"] is True and ck["symmetric"] is True
        assert ck["source_head"]["sha256"] == tv.SOURCE_SHA256
        res = json.loads((out / "results.json").read_text())
        assert res["status"] == "complete"
        assert res["trunk_change"]["changed_tensors"] == 0 and res["trunk_change"]["max_abs_diff"] == 0.0
        assert res["head_change"]["head_tensors_changed_vs_warm_start"] > 0
        assert res["pure_dlat_drop"]["train_pure_dlat_rows_after"] == 0
        assert res["label_check"]["passed"] is True
        print("PASS: test_dry_run_training_and_abort")
    finally:
        shutil.rmtree(tmp_ok, ignore_errors=True)


def test_gates_and_build():
    """Verify Gate 1 audit, Gate 3 lap metrics on real v6.11 trace, and build_kernel_v612 determinism."""
    pre = _load_mod("cpu_precheck_v612_test", HERE / "cpu_precheck_v612.py")
    assert pre.V611_SHA == "750cd304f0cbb02eb54f72e46b522c5d1c263295d78d78be3fd51804f2a1dd46"
    assert pre.LOOKAHEAD_MIN == 0.90 and pre.LOOKAHEAD_MAX == 2.00
    assert pre.YAW_DY4_MIN == 0.150 and pre.YAW_DH1_MIN == 0.200
    assert pre.KAP_LIMIT == 1.45 and pre.SLOPE_LIMIT == -0.050 and pre.X4_V4_LIMIT == 23.0

    # Gate 3 lap metrics on real B2 v6.11 trace
    lap = _load_mod("lap_metrics_v612_test", HERE / "lap_metrics_v612.py")
    v611_trace = Path("/workspace/gpubot/b2-v6-11/eval-lap/out/out/mars_visual_b2_openscene_v3.json")
    if v611_trace.is_file():
        rep = lap.evaluate_lap(v611_trace)
        assert rep["finished"] is False and abs(rep["progress_m"] - 424.0) < 0.1
        assert abs(rep["off_road_s"] - 25.5) < 0.1 and rep["pathfinder_transfer"] is False
        for s_key in ("s60", "s100", "s370", "s410"):
            assert rep["laps"]["lap1"]["stations"][s_key] is not None

    # Build determinism & metadata
    bld = _load_mod("build_kernel_v612_test", HERE / "build_kernel_v612.py")
    built = bld.build()
    on_disk = (HERE / "train_v612_kernel.py").read_text()
    assert built == on_disk, "train_v612_kernel.py is stale; re-run build_kernel_v612.py"
    meta = json.loads((HERE / "kernel-metadata.json").read_text())
    assert meta["id"] == "KAGGLE_USER/b2-visual-v6-12"
    assert meta["code_file"] == "train_v612_kernel.py"
    assert meta["dataset_sources"] == ["hiddenslave/b2v611-head-private"]
    print("PASS: test_gates_and_build")


if __name__ == "__main__":
    test_teacher_preprocessing_equivalence()
    test_teacher_label_check_guard()
    test_dry_run_training_and_abort()
    test_gates_and_build()
    print("ALL v6.12 TESTS PASSED")
