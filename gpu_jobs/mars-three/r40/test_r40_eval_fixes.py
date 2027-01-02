"""Regression tests for the hash-verified Gate 1 comparator and loud Gate 2 mini failures."""

from __future__ import annotations

import io
import os
import pickle
import sys
import tarfile
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import comparator_r40 as CMP


class R40EvalFixes(unittest.TestCase):
    def test_comparator_and_tampering(self):
        ref = CMP.load_r39b_comparator()
        self.assertEqual(
            [f"{ref[k]:.4f}" for k in (
                "suite1_median_R_real", "suite2B_median_R_lat", "suite2B_delta_R_mask",
                "suite3_outside_median_R_comb", "suite3_outside_divergence", "kap4_gain")],
            ["0.3424", "0.6637", "0.3526", "0.4377", "0.5455", "0.4306"],
        )
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad"
            for arg, src in (("prereg", CMP.PREREG), ("offset_summary", CMP.OFFSET_SUMMARY), ("r39b_verdict", CMP.R39B_VERDICT)):
                bad.write_bytes(src.read_bytes() + b" ")
                with self.assertRaisesRegex(RuntimeError, "SHA256 mismatch"):
                    CMP.load_r39b_comparator(**{arg: bad})
            with self.assertRaises(FileNotFoundError):
                CMP.load_r39b_comparator(offset_summary=Path(td) / "missing")
        wrong = dict(ref)
        wrong["suite1_median_R_real"] = 0.24485400720092684
        with self.assertRaisesRegex(RuntimeError, "differs"):
            CMP.validate_r39b_comparator(wrong)

    def test_gate2_rejects_incomplete_mini(self):
        import eval_gates_r40 as EV

        with tempfile.TemporaryDirectory() as td:
            img = Path(td) / "frame.jpg"
            img.write_bytes(b"x")
            frames = [{"token": str(i)} for i in range(200)]
            files = {f["token"]: img for f in frames}
            EV.require_mini_frames(frames, files)
            cases = [
                (None, None),
                (frames[:199], files),
                (frames[:199] + frames[:1], files),
                (frames, {k: v for k, v in files.items() if k != "0"}),
            ]
            with mock.patch.object(EV, "build_held_eval_sets", side_effect=AssertionError("rollouts started")):
                for fr, fs in cases:
                    with self.assertRaisesRegex(RuntimeError, "Gate 2"):
                        EV.evaluate_gate2(None, None, Path(td), "cpu", fr, fs)

    def _environment(self, td: Path):
        base = td / "base"
        env = {
            "GB_W": str(td / "work"), "GB_RS": str(td / "src"),
            "GB_ZIP": str(td / "out.zip"), "GB_GCS_PREFIX": "",
        }
        return base, env

    def test_mini_builder_with_prefixed_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            base, env = self._environment(td)
            # The standalone wrapper creates its base directories at import time.
            env_ok = dict(env)
            sys.modules.pop("r40_bevkinrec_gcp", None)
            with mock.patch.dict(os.environ, env_ok):
                with mock.patch.object(Path, "mkdir", autospec=True):
                    import r40_bevkinrec_gcp as WR
            for d in (WR.W,):
                d.mkdir(parents=True, exist_ok=True)
            base.mkdir(parents=True, exist_ok=True)
            WR.BASE = base

            def make_archive(path, files):
                with tarfile.open(path, "w:gz") as tf:
                    for name, data in files.items():
                        info = tarfile.TarInfo(name)
                        info.size = len(data)
                        tf.addfile(info, io.BytesIO(data))

            ok, jpg = cv2.imencode(".jpg", np.full((27, 48, 3), 90, dtype=np.uint8))
            self.assertTrue(ok)

            def frames(n, log="mini-log"):
                out = []
                for i in range(n):
                    out.append({
                        "token": f"{log}-{i}", "log_name": log,
                        "ego2global_translation": [2.0 * i, 0.0, 0.0],
                        "ego2global_rotation": [1.0, 0.0, 0.0, 0.0],
                        "ego_dynamic_state": [4.0, 0.0, 0.0, 0.0],
                        "driving_command": [0, 1, 0, 0],
                        "cams": {c: {"data_path": f"{log}/{c}/{i}.jpg"} for c in WR.MINI_CAMS},
                    })
                return out

            class Q:
                def __init__(self, q): pass
                @property
                def inverse(self): return self
                def rotate(self, v): return v
                def __mul__(self, other): return self
                @property
                def yaw_pitch_roll(self): return (0.0, 0.0, 0.0)

            def run(n, wrong_names=False, download_error=False):
                fs = frames(n + 8)
                excluded = frames(9, "used-log")
                mini = td / "mini.tgz"
                make_archive(mini, {
                    "openscene-v1.1/meta_datas/mini/mini-log.pkl": pickle.dumps(fs),
                    "openscene-v1.1/meta_datas/mini/used-log.pkl": pickle.dumps(excluded),
                })
                hashes = {}
                # Four shards, each containing all three cameras for a disjoint set of frames.
                archives = []
                for shard in range(4):
                    images = {}
                    for f in fs[shard::4] + excluded:
                        for c in WR.MINI_CAMS:
                            rel = f["cams"][c]["data_path"]
                            if wrong_names:
                                rel = rel.replace("/", "_")
                            if f["log_name"] == "mini-log":
                                images["openscene-v1.1/sensor_blobs/mini/" + rel] = jpg.tobytes()
                    if not images:
                        images["openscene-v1.1/sensor_blobs/mini/other/CAM_B0/x.jpg"] = jpg.tobytes()
                    arc = td / f"shard{shard}.tgz"
                    make_archive(arc, images)
                    archives.append(arc)
                    hashes[shard] = WR.sha256_file(arc)

                def download(repo_id, repo_type, filename, local_dir):
                    if download_error:
                        raise OSError("download failed")
                    return str(archives[int(filename.rsplit("_", 1)[1].split(".")[0])])

                hub = types.ModuleType("huggingface_hub")
                hub.hf_hub_download = download
                pq = types.ModuleType("pyquaternion")
                pq.Quaternion = Q
                out = td / "out"
                out.mkdir(exist_ok=True)
                with mock.patch.dict(sys.modules, {"huggingface_hub": hub, "pyquaternion": pq}),                      mock.patch.object(WR, "MINI_SHARD_SHA256", hashes),                      mock.patch.object(WR, "log", lambda msg: None):
                    return WR.build_mini_prep(mini, {"used-log"}, out, max_frames=240), out

            ok, out = run(240)
            self.assertTrue(ok)
            with (out / "prep.pkl").open("rb") as f:
                data = pickle.load(f)
            self.assertEqual(len(data["rows"]), 240)
            self.assertEqual({r["log"] for r in data["rows"]}, {"mini-log"})
            np.testing.assert_allclose(data["rows"][0]["y"][7], [16.0, 0.0, 0.0], atol=1e-5)

            for kwargs in ({"n": 10}, {"n": 240, "wrong_names": True}, {"n": 240, "download_error": True}):
                with self.assertRaisesRegex(RuntimeError, "Gate 2 mini preparation failed"):
                    run(**kwargs)
                self.assertFalse((out / "prep.pkl").exists())


if __name__ == "__main__":
    unittest.main()
