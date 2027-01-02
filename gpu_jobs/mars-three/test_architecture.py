#!/usr/bin/env python3
"""architecture.py: every registry rover has architecture metadata, the queued ones are not in the registry, the field
values are in the allowed sets, and the generated table in NEXT10.md is current.

  python3 gpu_jobs/mars-three/test_architecture.py
"""
from __future__ import annotations

import sys
from pathlib import Path

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import architecture as ar  # noqa: E402
import registry  # noqa: E402

QUEUED = {"momad"}


def test_every_rover_has_metadata():
    assert not ar.problems(), ar.problems()
    built = {n for n, a in ar.ARCH.items() if a.state == "built"}
    assert built == set(registry.names()), (built ^ set(registry.names()))
    queued = {n for n, a in ar.ARCH.items() if a.state == "queued"}
    assert queued == QUEUED and not queued & set(registry.names())
    print(f"  {len(built)} built + {len(queued)} queued rovers, all fields in the allowed sets")


def test_known_facts():
    a = ar.ARCH
    # the NAVSIM navtrain group is the like-for-like comparison set
    group = {n for n, x in a.items() if x.training_data == "navsim_navtrain" and x.state == "built"}
    assert {"hydra_mdp", "gtrs_dense", "ltf", "diffusiondrive", "prix", "ego_mlp", "ipad", "djepa", "sgdrive", "recogdrive",
            "drivor", "gtrs_aug", "gtrs_dp", "ztrs", "drivesuprim", "simscale_dd", "clapad", "veteranad", "simscale_gtrs", "simscale_ltf", "ltfv7", "rapdino", "vira", "clover", "world4scorer", "wa_jepa", "da_wam", "dvgt2", "sparsedrive_v2", "meanfuser", "beyonddrive", "pwm", "worlddrive", "chainflow_vla", "curious_vla", "wam_flow", "latent_wam", "nord", "loopdrive", "hybriddrive_r50", "fpd_drive", "fastworld", "ladrive_dinov2", "ladrive_vjepa", "actworld_jepa", "drivesta", "retrandrive", "scaledrive", "geocotdrive", "autodrive_p3", "dreamerad", "simvta", "traj_vlm", "care_drive", "coarse2refine", "lightwam_ad", "e2edriver", "dp_vla", "jewam", "pace_dino", "lagym"} == group
    assert {n for n, x in a.items() if x.training_data == "nuscenes" and x.state == "built"} == {"vad", "uniad", "law", "ssr", "sparsedrive", "diffusiondrive_nusc", "genad", "impromptu_vla", "unidrivevla", "resworld", "uncad", "cordriver", "vavam_b", "minddriver", "momadv2", "distilldrive", "navidrive_nav8b", "evodrivevla", "rnbencore", "autodrive_r2"}
    assert a["tcp"].training_data == "bench2drive"
    # history frames in the registry agree with the temporal flag (a model reading more than one frame says yes);
    # recogdrive reads past ego poses only (4 poses in the prompt), vad / uniad / djepa / sgdrive read past camera frames
    for n in registry.names():
        frames = registry.get(n).history_frames
        if n in ("recogdrive", "openpilot", "alpamayo2_edge", "alpamayo15", "pwm", "chainflow_vla", "hybriddrive_r50", "vavam_b", "minddriver", "nord", "bevad_m", "diffad", "orion_lite", "retrandrive", "navidrive_nav8b", "evodrivevla", "geocotdrive"):  # bevad_m: streaming BEV memory inside the model; sub_hz rovers (10 / 20 Hz): one NAVSIM frame, the adapter keeps its own history
            assert frames == 1 and a[n].temporal == "yes"
        else:
            assert (frames > 1) == (a[n].temporal == "yes"), (n, frames, a[n].temporal)
    assert a["ego_mlp"].backbone.startswith("none") and not registry.get("ego_mlp").cams
    assert all(registry.get(n).lidar == "" or n == "diffusiondrive" for n in registry.names())
    print("  groups, camera-less ego_mlp and the temporal flags agree with registry.py")


def test_next10_table_is_current():
    text = (JOB / "NEXT10.md").read_text()
    block = text.split("<!-- arch-table:start -->\n", 1)[1].split("<!-- arch-table:end -->", 1)[0]
    assert block == ar.table(), "NEXT10.md architecture block is stale: python3 gpu_jobs/mars-three/architecture.py table"
    for data in ("navsim_navtrain", "nuscenes", "bench2drive"):
        assert f"### training_data = {data}" in block
    print("  NEXT10.md table equals architecture.table()")


def main() -> None:
    tests = [test_every_rover_has_metadata, test_known_facts, test_next10_table_is_current]
    for t in tests:
        t()
        print(f"OK {t.__name__}")
    print(f"OK {len(tests)} tests")


if __name__ == "__main__":
    main()
