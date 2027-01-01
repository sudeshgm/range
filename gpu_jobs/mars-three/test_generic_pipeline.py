#!/usr/bin/env python3
"""CPU sanity tests for the generic rover pipeline (registry.py, adapters/, plan.py, route.py, provenance.py).

  /workspace/range-prep/venv/bin/python gpu_jobs/mars-three/test_generic_pipeline.py

No weights, no GPU, no network. The FROZEN_* functions are verbatim copies of the pre-refactor infer.py / mars_scene.py
code (origin/main ca44752), so "behaviour unchanged" is checked against the old code itself, not against a re-derivation.
The loop tests (EgoTrack command, replay) build the Hellas World and need a fresh hellas.json, like test_mars_finish.py.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import random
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
import mars_scene as ms  # noqa: E402
import plan as plan_mod  # noqa: E402
import provenance  # noqa: E402
import registry  # noqa: E402
import replay  # noqa: E402
import route  # noqa: E402
import sanity  # noqa: E402
from adapters.base import Adapter, adapter_class, legacy_single_command, make_adapter  # noqa: E402

LEFT, STRAIGHT, RIGHT, UNKNOWN = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]


# ---------------------------------------------------------------- frozen pre-refactor code (ca44752)

def FROZEN_route_command(world, car) -> list[float]:
    i = world.project_index(car.x, car.z)
    j = (i + 10) % world.n
    lx, lz = -math.cos(car.yaw), math.sin(car.yaw)
    lateral = (world.sx[j] - car.x) * lx + (world.sz[j] - car.z) * lz
    if lateral > 2.0:
        return [1.0, 0.0, 0.0, 0.0]
    if lateral < -2.0:
        return [0.0, 0.0, 1.0, 0.0]
    return [0.0, 1.0, 0.0, 0.0]


def FROZEN_pose_at(trajectory: torch.Tensor, t: float) -> list[float]:
    traj = trajectory[0].double().tolist()
    times = [0.0] + [0.5 * (k + 1) for k in range(len(traj))]
    poses = [[0.0, 0.0, 0.0]] + traj
    t = min(max(t, 0.0), times[-1])
    for k in range(1, len(times)):
        if t <= times[k] + 1e-9:
            u = (t - times[k - 1]) / (times[k] - times[k - 1])
            return [a + (b - a) * u for a, b in zip(poses[k - 1], poses[k])]
    return poses[-1]


def FROZEN_basis(yaw):
    return -math.sin(yaw), -math.cos(yaw), -math.cos(yaw), math.sin(yaw)


def FROZEN_ego_to_world(anchor, pose):
    fx, fz, lx, lz = FROZEN_basis(anchor[2])
    return [anchor[0] + pose[0] * fx + pose[1] * lx, anchor[1] + pose[0] * fz + pose[1] * lz, anchor[2] + pose[2]]


def FROZEN_world_to_ego(car, target):
    fx, fz, lx, lz = FROZEN_basis(car.yaw)
    dx, dz = target[0] - car.x, target[1] - car.z
    return [dx * fx + dz * fz, dx * lx + dz * lz, math.remainder(target[2] - car.yaw, 2 * math.pi)]


def FROZEN_command(trajectory):
    pose = trajectory[0, 0]
    steer = float(max(-1.0, min(1.0, pose[2].item() / 0.4)))
    speed = float(torch.linalg.norm(pose[:2]).item() / 0.5)
    if speed < 0.4:
        return [round(steer, 3), 0.0, 1.0]
    throttle = float(max(0.0, min(1.0, speed / 6.0)))
    return [round(steer, 3), round(throttle, 3), 0.0]


FROZEN_SPAWN_BACK = {"djepa": 16.0, "ipad": 16.0, "sgdrive": 16.0, "ltf": 16.0, "recogdrive": 16.0,
                     "hydra_mdp": 16.0, "diffusiondrive": 16.0, "tcp": 16.0, "vad": 16.0, "uniad": 16.0,
                     "gtrs_dense": 16.0, "ego_mlp": 16.0, "prix": 16.0, "drivor": 16.0,
                     "gtrs_aug": 16.0, "gtrs_dp": 16.0, "law": 16.0, "ssr": 16.0, "sparsedrive": 16.0, "ztrs": 16.0, "drivesuprim": 16.0, "simscale_dd": 16.0, "diffusiondrive_nusc": 16.0, "clapad": 16.0, "veteranad": 16.0, "simscale_gtrs": 16.0, "simscale_ltf": 16.0, "ltfv7": 16.0, "openpilot": 16.0, "rapdino": 16.0, "rapdino_waymo": 16.0, "vira": 16.0, "argus_plus": 16.0, "alpamayo2_edge": 16.0, "mirror_tied": 16.0, "heading_mem_d1": 16.0, "heading_mem_d1v3": 16.0, "heading_mem_d1v31": 16.0, "alpamayo15": 16.0, "simwam_waymo_rl": 16.0, "simwam_waymo_il": 16.0, "visual_b2": 16.0, "visual_b2_mem": 16.0, "clover": 16.0, "world4scorer": 16.0, "wa_jepa": 16.0, "da_wam": 16.0, "dvgt2": 16.0, "sparsedrive_v2": 16.0, "meanfuser": 16.0, "beyonddrive": 16.0, "genad": 16.0, "pwm": 16.0, "worlddrive": 16.0, "impromptu_vla": 16.0, "unidrivevla": 16.0, "resworld": 16.0, "uncad": 16.0, "chainflow_vla": 16.0, "visual_afp": 16.0, "visual_pcr": 16.0, "visual_scr": 16.0, "visual_scr_cncb": 16.0, "visual_cncb63": 16.0, "visual_cncb63sn": 16.0, "visual_cncb63het": 16.0, "visual_cncb63kin": 16.0, "visual_v63bevkin": 16.0, "visual_v63bevkin11": 16.0, "visual_cnxbevkin": 16.0, "visual_ppr1": 16.0, "visual_v63bevkinlat1": 16.0, "visual_v63bevkinlat1s40": 16.0, "visual_v63bevkindec1": 16.0, "visual_elr": 16.0, "visual_elr_tw": 16.0, "visual_dels": 16.0, "visual_dels11": 16.0}  # plant.ts spawnCars since 57d4cb9
FROZEN_HISTORY_FRAMES = {"djepa": 2, "ipad": 1, "sgdrive": 4, "ltf": 1, "recogdrive": 1, "hydra_mdp": 1,
                         "diffusiondrive": 1, "tcp": 1, "vad": 4, "uniad": 3, "gtrs_dense": 1, "ego_mlp": 1, "prix": 1, "drivor": 1,
                         "gtrs_aug": 1, "gtrs_dp": 1, "law": 1, "ssr": 3, "sparsedrive": 4, "ztrs": 1, "drivesuprim": 1, "simscale_dd": 1, "diffusiondrive_nusc": 4, "clapad": 1, "veteranad": 1, "simscale_gtrs": 1, "simscale_ltf": 1, "ltfv7": 1, "openpilot": 1, "rapdino": 1, "rapdino_waymo": 1, "vira": 1, "argus_plus": 1, "alpamayo2_edge": 1, "mirror_tied": 1, "heading_mem_d1": 1, "heading_mem_d1v3": 1, "heading_mem_d1v31": 1, "alpamayo15": 1, "simwam_waymo_rl": 1, "simwam_waymo_il": 1, "visual_b2": 1, "visual_b2_mem": 1, "clover": 1, "world4scorer": 1, "wa_jepa": 4, "da_wam": 2, "dvgt2": 4, "sparsedrive_v2": 1, "meanfuser": 1, "beyonddrive": 1, "genad": 3, "pwm": 1, "worlddrive": 4, "impromptu_vla": 4, "unidrivevla": 4, "resworld": 3, "uncad": 4, "chainflow_vla": 1, "visual_afp": 1, "visual_pcr": 1, "visual_scr": 1, "visual_scr_cncb": 1, "visual_cncb63": 1, "visual_cncb63sn": 1, "visual_cncb63het": 1, "visual_cncb63kin": 1, "visual_v63bevkin": 1, "visual_v63bevkin11": 1, "visual_cnxbevkin": 1, "visual_ppr1": 1, "visual_v63bevkinlat1": 1, "visual_v63bevkinlat1s40": 1, "visual_v63bevkindec1": 1, "visual_elr": 1, "visual_elr_tw": 1, "visual_dels": 1, "visual_dels11": 1}
FROZEN_SHAS = {"djepa": "548bb8215e3aae18e162a0f12f1ba83b4d3eb57e", "ipad": "78f990a20cf07d4eebe301399c1161ce7fdb4b59",
               "sgdrive": "d25cdce3f12e2dc8828d5db6a6add2f5dcad87f8", "ltf": "0811876c274e8b058ab2be9b3dcd4d37bd23f177",
               "recogdrive": "cdf669afb02f0e04dd9c089f4ef5cf4c8d572842",
               "hydra_mdp": "92a740def80610e4096962d25cc837b21e72ef78",
               "diffusiondrive": "9b52ed0ec06b073d82d6f392ab084c7b301c8681",
               "tcp": "8a08b07883f10b7d83f6bf5dd475bda91a91c50a",
               "vad": "1688c4b1c3a9e2e7873ca9700ff8058170c0e3c8",
               "uniad": "532fc330151758c5e345aef74d2a1bf1042e50ab",
               "gtrs_dense": "92a740def80610e4096962d25cc837b21e72ef78",
               "ego_mlp": "0811876c274e8b058ab2be9b3dcd4d37bd23f177",
               "prix": "7e715459277549049714da999759107a680e066e",
               "drivor": "fc6e5aa144bbcb5a046e22c18f1bd5cf3af8634a",
               "gtrs_aug": "92a740def80610e4096962d25cc837b21e72ef78",
               "gtrs_dp": "92a740def80610e4096962d25cc837b21e72ef78",
               "law": "b2f6a784247072923c477ab92324d3aa5a9759bf",
               "ssr": "9b17910e1f86c6f324583efd71045b3b8eb1819e",
               "sparsedrive": "fbadea693cbef3f3daea7705e521c0dd3321605c",
               "ztrs": "50a52f2616641a254c18e1f54d23be6770e8fd9a",
               "drivesuprim": "80fe792d7654a596d92e20d030d1650f6f605c02",
               "simscale_dd": "07c3305c5cd4c4d517ce913749bb6f713b81e9b1",
               "diffusiondrive_nusc": "ae54fd87b32b3762f20e63ffd0af91d343cade85",
               "clapad": "207cc22af3b6bd0d8458672b7838aea3c2ee7e60",
               "veteranad": "5f4efb5d035c95fc00efd30aaf3567427282213c",
               "simscale_gtrs": "07c3305c5cd4c4d517ce913749bb6f713b81e9b1",
               "simscale_ltf": "07c3305c5cd4c4d517ce913749bb6f713b81e9b1",
               "ltfv7": "f0c6abe74c77c114f6084e528f0fde3c0b79d0f5",
               "openpilot": "64dce15d2592b306701995c1ab32ed09e2802be0",
               "rapdino": "5fd8630ae54442dd41827de4a9afe1690e3f02bb",
               "rapdino_waymo": "5fd8630ae54442dd41827de4a9afe1690e3f02bb",
               "vira": "1b8eb654a628e9b572077e71cbd1d9d7e9bc1c08",
               "argus_plus": "b85aed614e9731565ae64a8fe02f80a39b9bbb5b",
               "alpamayo2_edge": "02f55a7aeabc1a2b9f7a80445c08e40bddc89f5e",
               "mirror_tied": "4610ca143709d58a633b6397a74412c2c3842454",  # the DINOv2-S trunk (timm HF repo); the head is ours
               "heading_mem_d1": "4610ca143709d58a633b6397a74412c2c3842454",  # D1 v2: the same trunk; the head is ours
               "heading_mem_d1v3": "4610ca143709d58a633b6397a74412c2c3842454", "heading_mem_d1v31": "4610ca143709d58a633b6397a74412c2c3842454",  # D1 v3: the same trunk; the head is ours
               "visual_b2": "4610ca143709d58a633b6397a74412c2c3842454",  # B2: DINOv2 architecture pin; the trained trunk is in the checkpoint
               "visual_b2_mem": "4610ca143709d58a633b6397a74412c2c3842454",  # Stage 3: DINOv2 architecture pin; the frozen trunk is in the checkpoint
               "alpamayo15": "36aeb4c5938cbc2eb2aed33b22434773da4ab639",
               "simwam_waymo_rl": "1433ee7e06a62bd8b89da74455df0d82bda7b726",
               "simwam_waymo_il": "1433ee7e06a62bd8b89da74455df0d82bda7b726",
               "clover": "6aba8b7b08a6b2cdba1ecee9325e51a544dd64c3",
               "world4scorer": "1014600b0c007fc05908f3d6799d6a0642d6fd7c",
               "wa_jepa": "bec29660f5ea46ac73db8e2d0c33c8d1a72c23ad", "da_wam": "2a97cafde7d75f9d2e7642dc027e1432f3600cc1",
               "dvgt2": "51cf3f6d11fdff8bc7e2bbe1a88f71665ccb2236",
               "sparsedrive_v2": "696ef77924eb9e0a4b4047d013a50e9854bfa026",
               "meanfuser": "8de8ba6244834645192e318dcc437d124cfd6872",
               "beyonddrive": "f0c6abe74c77c114f6084e528f0fde3c0b79d0f5",
               "genad": "b16667f4a51612b577360c5df4fcdebc3e6f0d55",
               "pwm": "c67e4b90364d8e94ff54fba4905ea2550c8ea138",
               "worlddrive": "5885f8af5d0b4fe46c794953899257c9bf127d81",
               "impromptu_vla": "84f0f8516ea78f6dc0325c373fd90b7fdb07d029",
               "unidrivevla": "9ab5308c8146cd1124d11cbc315144852b56b5bb",
               "resworld": "a5ae973001dd6001d95b3389020a9e263d73a56e",
               "uncad": "50dd4b586a82d7ed235b3432dc5ce89e506bd162",
               "chainflow_vla": "0f3565f66546139a0183bc5807d5f7234ae2d4b0",
               "visual_afp": "4610ca143709d58a633b6397a74412c2c3842454", "visual_pcr": "4610ca143709d58a633b6397a74412c2c3842454", "visual_scr": "4610ca143709d58a633b6397a74412c2c3842454", "visual_scr_cncb": "4610ca143709d58a633b6397a74412c2c3842454", "visual_cncb63": "4610ca143709d58a633b6397a74412c2c3842454", "visual_cncb63sn": "4610ca143709d58a633b6397a74412c2c3842454", "visual_cncb63het": "4610ca143709d58a633b6397a74412c2c3842454", "visual_cncb63kin": "4610ca143709d58a633b6397a74412c2c3842454", "visual_v63bevkin": "4610ca143709d58a633b6397a74412c2c3842454", "visual_v63bevkin11": "4610ca143709d58a633b6397a74412c2c3842454", "visual_cnxbevkin": "bc48a87f119bae1b06418f5340bfa97ef75d4609", "visual_ppr1": "4610ca143709d58a633b6397a74412c2c3842454", "visual_v63bevkinlat1": "4610ca143709d58a633b6397a74412c2c3842454", "visual_v63bevkinlat1s40": "4610ca143709d58a633b6397a74412c2c3842454", "visual_v63bevkindec1": "4610ca143709d58a633b6397a74412c2c3842454", "visual_elr": "0e8757122c4c09b15fb9300c0fd09b3fe89e28bf", "visual_elr_tw": "0e8757122c4c09b15fb9300c0fd09b3fe89e28bf", "visual_dels": "4610ca143709d58a633b6397a74412c2c3842454", "visual_dels11": "4610ca143709d58a633b6397a74412c2c3842454", }
FROZEN_LIDAR = {"diffusiondrive": "navsim_merged"}  # every other rover: cameras only
FROZEN_PLANS = {"hydra_mdp": (40, 0.1), "gtrs_dense": (40, 0.1), "gtrs_aug": (40, 0.1), "tcp": (4, 0.5), "vad": (6, 0.5), "genad": (6, 0.5), "uniad": (6, 0.5), "law": (6, 0.5), "ssr": (6, 0.5), "sparsedrive": (6, 0.5), "ztrs": (40, 0.1), "drivesuprim": (40, 0.1), "diffusiondrive_nusc": (6, 0.5), "clapad": (8, 0.5), "simscale_gtrs": (40, 0.1), "rapdino": (10, 0.5), "rapdino_waymo": (10, 0.5), "argus_plus": (10, 0.3), "alpamayo2_edge": (64, 0.1), "alpamayo15": (64, 0.1), "simwam_waymo_rl": (20, 0.25), "simwam_waymo_il": (20, 0.25), "impromptu_vla": (6, 0.5), "unidrivevla": (6, 0.5), "resworld": (6, 0.5), "uncad": (6, 0.5)}  # (poses, dt); every other rover (8, 0.5)
FROZEN_FIELDS = {"tcp": "xy", "vad": "xy", "genad": "xy", "uniad": "xy", "law": "xy", "ssr": "xy", "sparsedrive": "xy", "diffusiondrive_nusc": "xy", "clapad": "xy", "simwam_waymo_rl": "xy", "simwam_waymo_il": "xy", "impromptu_vla": "xy", "unidrivevla": "xy", "resworld": "xy", "uncad": "xy"}  # every other rover "xyh"
FROZEN_ROUTE_TARGET = {"tcp": "carla"}  # every other rover ""
FROZEN_DIGESTS = {
    "ipad/navsim.ckpt": "aa0c6eb493c9641070829732df51da0ecfc7ace0b0dc974682f241d2594db82d",
    "sgdrive/stage1/model.safetensors": "0a483311eff40bd6f058c0d6c8d84f467d0faec31f1d2581e03f08f891c5a00f",
    "sgdrive/stage3_rl.ckpt": "028f1e0ba974a890214e3a820790fbb4ac2ebe304f989f14553aacbc6f6cfe98",
    "ltf/ltf/ltf_seed_0.ckpt": "d08e97ba6beb937412697d619171553041622859e026a06935a2e0e118e6309d",
    "toad/nav2_30_epochs_with_134k_simscale_85ktrain_54.6.pth": "fecabf4cecae5dee09387f242f139280b13facfea51ab3697af9dd07ae3a1b71",  # round-1 add-on
    "ztrs/ztrs_vov.ckpt": "26d45c0efc47f1823896ed9fe909d84e3c1f483f56ee49274c09de0838fa3415",
    "drivesuprim/model_ckpt/drivesuprim_vov.ckpt": "4be6312fc5d7a587ac5edd33723f3c9b3a4d5345196e0bdc7218251b36d59467",
    "simscale_dd/SimScale_ckpts/DiffusionDrive/diffusiondrive_sim_navtest.ckpt": "c8cdb6c5c26421a134a62754f0a122957699c2acad346d523c481192f2301d24",
    "diffusiondrive_nusc/diffusiondrive_nusc_stage2.pth": "632eb413f24548373f083ef99144467e03aef1d56bf618e90154887d8871f203",
    "clapad/model_0060.pth": "30bfab05de7c1b0cad79d07a83ed26bf0231da5aaaffddb9a19445e16e7903a1",
    "clapad/config.json": "000641828a6c0e3df0e229266caa35066235c16e34bc0e626e3619976503c322",
    "veteranad/VeteranAD.ckpt": "aedde4a2ed6e5e8a07b444bb9da19669644c1f9388222b82dc0d43e452c6e03d",
    "simscale_gtrs/SimScale_ckpts/GTRS_Dense/gtrs_dense_vov_sim_reward_navtest.ckpt": "df64a02c671acc0fef50c3f54976e4c2881df4d8de24d3e46515bd5919091288",
    "simscale_ltf/SimScale_ckpts/LTF/ltf_sim_navtest.ckpt": "9c1a17651bb2cd8e2edf006ea45634432c38554a8f44e0714f64d11ea31f2c69",
    "ltfv7/LTFv7-PDMS_89.841.ckpt": "ae772b368376e137318d0027df75ed3d12349efb2dec9c1854003e43832d3da7",
    "openpilot/driving_supercombo.onnx": "586696c9557db8523c1bf47d21e6dcb6bfd7a6076eab39e550dbaa21cf80840c",
    "rapdino/RAP_DINO_navsimv1.ckpt": "4823cc6c1dcb7801138eef2dd835287380817741d88d0c9e02b2b93cc4baf4da",
    "rapdino_waymo/RAP_DINO_waymo_seed1.ckpt": "3e8a884eed17353cf06ee466e33aba87c5c38b14d7c11ddfb1b2c242086a796f",
    "rapdino_waymo/RAP_DINO_waymo_seed2.ckpt": "b5e7ea0a5332ea039237c13f5e93fbd2a92d2d6a71a01b6f802d93491ea0f28e",
    "vira/ViRA_Diffusion.ckpt": "004aff8659782088729c5c89c64bd636a354ebf6161bdd089fafa6fff4dffd55",
    "argus_plus/argus_dinov2_vitb14.pth": "81553e07b58f8f40791c51191c2300a8bfc092fe20fc2b18365a7801538a30b8",
    "argus_plus/vit_base_patch14_reg4_dinov2.lvd142m.safetensors": "c24ecfb4a1d8ca79193f6b9efcffc461872a09ddac43a0931357e4802931a006",
    "alpamayo2_edge/00000.safetensors": "d13c1a427218baf7b7d365098c0f5496c0e5e6a6bf662836b8eebbe7eb7cfe7f",
    "alpamayo2_edge/00001.safetensors": "cfe424a7320ce729cd927b5ceaab4323a62443b50f461a2f5c0dd0b10634e0b5",
    "alpamayo2_edge/tokenizer.json": "06a854e66144d6675e604d22ccb5a39c35645d5caf651dee9ec78f5aa28ff615",
    "mirror_tied/vit_small_patch14_dinov2.lvd142m.safetensors": "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081",
    "alpamayo15/model-00001-of-00005.safetensors": "537259bb56815f9dfdcb028d5606e84dff5ab0c8e0e559782d63d91b6671d15c",
    "alpamayo15/model-00002-of-00005.safetensors": "18841e5049b7836c16c034123ae6d40b2ff0414f9f77008bc7ca72490302a47b",
    "alpamayo15/model-00003-of-00005.safetensors": "e8953b27fe827a60604a006b07ab1216fe766375f9926d1c3bd5ecee84ecef78",
    "alpamayo15/model-00004-of-00005.safetensors": "604f0c0f19986f363a23a1e0b5736eedadd231ca285beab28d5db968a1d37602",
    "alpamayo15/model-00005-of-00005.safetensors": "9d889c09634e5a21b4c957957ede2cdab4418c268ee1d870c1f942d04242adf6",
    "simwam_waymo_rl/weights/SimWAM-Waymo-RL.pt": "fbca08c1b2f08b723c5b65ff2ad1541935cac09e28b65354bb843c3c3e888aaf",
    "simwam_waymo_rl/data/waymo_dataset_stats.json": "122d88719ffb8b8b5f4b1ab2839e8a9c48605e68ea1ba23b8665dfd4912236ff",
    "simwam_waymo_il/weights/SimWAM-Waymo-IL.pt": "98a57522e546919a4810bcfbb00dc1dab62c289939c8531df923f738b31c8172",
    "simwam_waymo_il/data/waymo_dataset_stats.json": "122d88719ffb8b8b5f4b1ab2839e8a9c48605e68ea1ba23b8665dfd4912236ff",
    "simwam_base/DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors": "0e913a2ca571c75fcb63385a8edadcca73454af5842596cb1ad11e4142590996",  # shared by RL and IL
    "clover/stage2.ckpt": "eb9469d4f615dee15075790d98c4a57883dc0799f4163a8800d19dd79e076b0a",
    "world4scorer/weights/w4s_navsim_ep23.ckpt": "22604f83dda8a2bd2dd05356fca8457f0c7dc78439f47db396e5c85d74971a44",
    "wa_jepa/model_state_dict.pt": "e1d3be013de7dbaa5a6c30925a0d2f91e6ce1a6b17a75ca73fe01a1abe6d6408",
    "da_wam/checkpoints/navsim_final.ckpt": "7aa1d473c2a60a041c55bd4445a9c63726d53ef92afa20a9eb07f4ccd6a92de1",
    "dvgt2/dvgt2.pt": "a1dafdfbe022824f36fe379531d24b50398509375c06fef2aafb0008b0744af6",
    "sparsedrive_v2/sparsedrive_navsimv1_92p2.ckpt": "330072b133981f77b0b18b669216ad50b211552a82ea45ac52d507ec9021a735",
    "sparsedrive_v2/path_1024.npy": "97ff2e843c264fa15a38a6a3920985fd4bdb8f387ef409b2a97d44eb5c88f9c1",
    "sparsedrive_v2/velocity_256.npy": "acfaa8699401a20283c2744f7ea4beb4f8c734f3a3f145ca0366a3ba6abae2ee",
    "sparsedrive_v2/trajectory_1024_256.npz": "94868f922fcd7ac3a027057476ddf630948c908053fec483d8936e84b2ad8683",
    "meanfuser/meanfuser_pdms_89.0.ckpt": "023d3e7de4e5ed9bb2f7a00ac3e22e219ad8ef436883f390802a12aa759732bc",
    "beyonddrive/meanfuser_beyonddrive_pdms_90.3.ckpt": "32c4e72c996347f78769341fa2dfe7fd60c28c3f873d7ba440315776b8533e19",
    "genad/checkpoints.pth": "4db9c18fa4e8a3bafdbbb0b9476b9d8e9acbd1b8cc836951dfe684a451f66123",
    "pwm/ckpt_sft_navsim/unwrapped_model/config.json": "8ec11930aa521f0736b6b8380fcf38e020cdae8750697700829bc4b82be42383",
    "pwm/ckpt_sft_navsim/unwrapped_model/pytorch_model.bin": "d86bd78731a4a09691bf7c30c830638bc144f6db310d880bb3a0f69e5c6cd7e7",
    "pwm/tokenizer/unwrapped_model/config.json": "b8f4ce4075f64037cb74fb5253d97cec864bad01965012483fb3f7150cbe0ffd",
    "pwm/tokenizer/unwrapped_model/diffusion_pytorch_model.safetensors": "f2e857b787be90666409989b798349f81ec9f3a39979070c83d96a6d2e39bdd6",
    "worlddrive/worlddrive_stage2_train_89p2_pdms.ckpt": "a9facb540cc8a76641629dc768e99464961d4964e377841e227db78f534ee158",
    "worlddrive/trajectory_anchors_256.npy": "44f64a763473c3a80482aaa3f78669445f56af40a1c00741a351c6c0650e758b",
    "worlddrive/cogvideox_2b/vae/config.json": "fb212585242726f5d963271357731c78481da25cc29bdd5c2b9cb058c43f8688",
    "worlddrive/cogvideox_2b/vae/diffusion_pytorch_model.safetensors": "a410e48d988c8224cef392b68db0654485cfd41f345f4a3a81d3e6b765bb995e",
    "impromptu_vla/3B_AD_finetune/config.json": "b8c4db0026326e3e78c22a6774e0653721f79117db4bd3fe0b6204544449631b",
    "impromptu_vla/3B_AD_finetune/generation_config.json": "c685cb6ca7485922d0c1778c30da8102e0fbeeda9d1fbe58fc19c327ac79ea8c",
    "impromptu_vla/3B_AD_finetune/preprocessor_config.json": "59689b97e9256755ad0e19fd5211ac6678c0d800b138f060065da09b29ea0b96",
    "impromptu_vla/3B_AD_finetune/chat_template.json": "94174d7176c52a7192f96fc34eb2cf23c7c2059d63cdbfadca1586ba89731fb7",
    "impromptu_vla/3B_AD_finetune/added_tokens.json": "58b54bbe36fc752f79a24a271ef66a0a0830054b4dfad94bde757d851968060b",
    "impromptu_vla/3B_AD_finetune/special_tokens_map.json": "76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd",
    "impromptu_vla/3B_AD_finetune/tokenizer_config.json": "312cb79d501e0331c3b0afe78b26a4c5f771f0a6cab4f1d1dbc6664f7e9c2249",
    "impromptu_vla/3B_AD_finetune/tokenizer.json": "9c5ae00e602b8860cbd784ba82a8aa14e8feecec692e7076590d014d7b7fdafa",
    "impromptu_vla/3B_AD_finetune/vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "impromptu_vla/3B_AD_finetune/merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "impromptu_vla/3B_AD_finetune/model.safetensors.index.json": "eafcf7eb80f0e63f73ef902b792726372d9a5ac90f7c724898006882705360da",
    "impromptu_vla/3B_AD_finetune/model-00001-of-00002.safetensors": "063af7f80a3eb298868b2b1af623b3f46f377ad9c776b5b7e99e314c41c81d73",
    "impromptu_vla/3B_AD_finetune/model-00002-of-00002.safetensors": "63ffa61f324f181a2bd4c0045f82893eb95e0ababc64ea6edbbd15f2b106f9a2",
    "unidrivevla/UniDriveVLA_Stage3_Nuscenes_2B.pt": "3e0d8eeb662ae919bb989c2896d5653bc5068426e1e528ddd83fde7dd6dee0db",
    "unidrivevla_cfg/config.json": "bec4b3d446efa05807365c9e1cec03ac590836879d02f3a6da879971154bdd3b",
    "unidrivevla_cfg/generation_config.json": "1e241830b48b397cb0900101421df5450baddc7adf01e5fc86b5615865f3bae4",
    "unidrivevla_cfg/preprocessor_config.json": "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
    "unidrivevla_cfg/chat_template.json": "6f8a6a55027e3da5160105556cda5dd69f6423f1c32645f6730d32de7773d0c4",
    "unidrivevla_cfg/tokenizer_config.json": "c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399",
    "unidrivevla_cfg/tokenizer.json": "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7",
    "unidrivevla_cfg/vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "unidrivevla_cfg/merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
    "resworld/resworld.pth": "3a605c0d79baea5d4d6b5de6440c4b24be6d7ded90c2610b5503537e8cd05c34",
    "uncad/VAD_UncAD.pth": "15c59e18d1fb6dcdc4bc88a526204b343cf0db582a5909eb98f98e43bfa3ff2c",
    "chainflow_vla/weights/stage_2/stage2_navtrainval_9485.ckpt": "054df4273a7a78f4618fc2e12abb68344b3b7484cea6689bfb0cef3be4bad304",
    "chainflow_vla/vlm/model.safetensors": "79fb39297e322cd2d3dc68d4f23b86ff85806b336a4d5d0ed5db9b66e4034a3c",
    "chainflow_vla/vlm/config.json": "6c7249180e5312db63e2279d06232a920f077157d56491bb59de319ed37c8656",
    "chainflow_vla/vlm/configuration_intern_vit.py": "22dd687a5f142985407675fc6b1dc688c2ded93e54192543ecf28ef495a6efa8",
    "chainflow_vla/vlm/configuration_internvl_chat.py": "6524e6deae6c318543d1022a599f011120f5a970eaa25f1118e7f5d0e346710c",
    "chainflow_vla/vlm/conversation.py": "b1b9f280e9cb9211e519e2b8071002b57cc742aadb2f49b05fa674ee3c7d83ee",
    "chainflow_vla/vlm/modeling_intern_vit.py": "1978e330ea5533dda4d1379096aded271fc741347fc48cb4924846b56a2a6a4b",
    "chainflow_vla/vlm/modeling_internvl_chat.py": "5d8f26ccfeb8434c0bcc295050725add4b2f2b0ffb4d1ab550c877a648386597",
    "chainflow_vla/vlm/tokenizer_config.json": "23c362651f75758f131d4798dd8fe3afe2c376063f5c514c5df46c20919db82c",
    "chainflow_vla/vlm/vocab.json": "87a257b04b17642a0688c98cd1df89c398bda4fee532d6f88b38a659ecb4ac8d",
    "chainflow_vla/vlm/merges.txt": "455e0caaa06abffc663e9282dfe71dde07fd1991eaf24146bf08793c4dba4497",
    "chainflow_vla/vlm/added_tokens.json": "f2008ed2a42163fdfe6e1942bf8d1e901bb877384c5ad740a8ab7f31f857e91e",
    "chainflow_vla/vlm/special_tokens_map.json": "1f6bc2d8338493b8e0ad8da35655b592c0bc6d41e1deae60f3c57f21599045f2",
    "chainflow_vla/vlm/generation_config.json": "69d76e6b0a3b31f0de871f8f5b968957e0532fd9b17214aabf151da4bdbe1804",
}


def FROZEN_rover_cams(rover):
    nc = ms.navsim_cam
    if rover == "wa_jepa":  # NAVSIM rig l0 f0 r0 b0, whole frame stretched to 512x256
        rig = registry.NAVSIM_RIG
        return [nc(n, 512, 256, yaw_deg=rig[n][3], forward=rig[n][0], left=rig[n][1], up=rig[n][2] + 0.35,
                   pitch_deg=rig[n][4]) for n in ("cam_l0", "cam_f0", "cam_r0", "cam_b0")]
    if rover == "da_wam":  # djepa's front camera: NAVSIM rig, [28:-28] -> 512x256
        return [nc("cam_f0", 512, 256, crop_top=28, crop_bottom=28, yaw_deg=-0.02, forward=1.656, left=-0.012,
                   up=1.523 + 0.35, pitch_deg=1.45)]
    if rover == "dvgt2":  # NAVSIM rig f0 b0 l0 l2 r0 r2, whole frame resized to 512x288
        rig = registry.NAVSIM_RIG
        return [nc(n, 512, 288, yaw_deg=rig[n][3], forward=rig[n][0], left=rig[n][1], up=rig[n][2] + 0.35,
                   pitch_deg=rig[n][4]) for n in ("cam_f0", "cam_b0", "cam_l0", "cam_l2", "cam_r0", "cam_r2")]
    if rover == "argus_plus":  # NAVSIM rig (ipad's extrinsics), the full 1920x1080 image stretched to 1148x672
        return [ms.Cam(n, 1148, 672, 923.78125, 961.3333333333334, 574.0, 348.44444444444446, y, f, u, p, lt)
                for n, f, lt, u, y, p in (("cam_f0", 1.656, -0.012, 1.523 + 0.35, -0.02, 1.45),
                                          ("cam_b0", -0.487, 0.012, 1.478 + 0.35, 179.79, 0.04),
                                          ("cam_l0", 1.641, 0.146, 1.521 + 0.35, 54.90, 0.84),
                                          ("cam_r0", 1.626, -0.162, 1.525 + 0.35, -55.46, 0.41))]
    if rover in ("alpamayo2_edge", "alpamayo15"):  # approximate NVIDIA Hyperion rig (UNVERIFIED), 640x360 per camera
        wide = (("cam_cross_left", 184.7520861406803, 70.0, 1.5, 1.4, 0.8),
                ("cam_front_wide", 184.7520861406803, 0.0, 1.7, 1.45, 0.0),
                ("cam_cross_right", 184.7520861406803, -70.0, 1.5, 1.4, -0.8))
        rear = (("cam_rear_left", 457.0073621574767, 150.0, 1.0, 1.3, 1.0),
                ("cam_rear_right", 457.0073621574767, -150.0, 1.0, 1.3, -1.0))
        tele = (("cam_front_tele", 1194.2562584220407, 0.0, 1.7, 1.45, 0.0),)
        rows = wide + (rear if rover == "alpamayo2_edge" else ()) + tele
        return [ms.Cam(n, 640, 360, f, f, 320.0, 180.0, y, fw, u, 0.0, lt) for n, f, y, fw, u, lt in rows]
    if rover in ("simwam_waymo_rl", "simwam_waymo_il"):  # approximate Waymo FRONT (UNVERIFIED), 0.5 x 1920x1280
        return [ms.Cam("cam_front", 960, 640, 1029.3633218445882, 1029.3633218445882, 480.0, 320.0, 0.0, 1.6, 1.9, 0.0, 0.0)]
    if rover in ("mirror_tied", "heading_mem_d1", "heading_mem_d1v3", "heading_mem_d1v31", "visual_b2", "visual_b2_mem", "visual_afp", "visual_pcr", "visual_scr", "visual_scr_cncb"):  # ltfv7's cameras (B1 spec, D1 v2)
        return FROZEN_rover_cams("ltfv7")
    if rover == "ego_mlp":  # blind baseline: no sensor
        return []
    if rover == "djepa":
        return [nc("cam_f0", 512, 256, crop_top=28, crop_bottom=28, forward=1.05)]
    if rover == "ipad":  # step 3: real NAVSIM rig (OpenScene metadata medians), up above ground = ego z + 0.35
        return [nc(n, 768, 432, yaw_deg=y, forward=f, left=lt, up=u + 0.35, pitch_deg=p)
                for n, f, lt, u, y, p in (("cam_b0", -0.487, 0.012, 1.478, 179.79, 0.04),
                                          ("cam_f0", 1.656, -0.012, 1.523, -0.02, 1.45),
                                          ("cam_l0", 1.641, 0.146, 1.521, 54.90, 0.84),
                                          ("cam_r0", 1.626, -0.162, 1.525, -55.46, 0.41))]
    if rover == "sgdrive":
        return [nc("cam_f0", 960, 540, forward=1.05)]
    if rover in ("ltf", "diffusiondrive"):  # NAVSIM rig; l0/r0 [28:-28, 416:-416], f0 [28:-28], each 4x down
        return [nc("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416, yaw_deg=54.90,
                   forward=1.641, left=0.146, up=1.521 + 0.35, pitch_deg=0.84),
                nc("cam_f0", 480, 256, crop_top=28, crop_bottom=28, yaw_deg=-0.02, forward=1.656, left=-0.012,
                   up=1.523 + 0.35, pitch_deg=1.45),
                nc("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416, yaw_deg=-55.46,
                   forward=1.626, left=-0.162, up=1.525 + 0.35, pitch_deg=0.41)]
    if rover == "tcp":  # Bench2Drive TCP agent rig: CARLA 1600x900, fov 70 -> f = 800 / tan(35 deg), c = (800, 450)
        f = 800.0 / math.tan(math.radians(35.0))
        return [ms.Cam("cam_l0", 1600, 900, f, f, 800.0, 450.0, 55.0, 0.27, 1.60, 0.0, 0.55),
                ms.Cam("cam_f0", 1600, 900, f, f, 800.0, 450.0, 0.0, 0.80, 1.60, 0.0, 0.0),
                ms.Cam("cam_r0", 1600, 900, f, f, 800.0, 450.0, -55.0, 0.27, 1.60, 0.0, -0.55)]
    if rover in ("vad", "uncad"):  # real nuScenes rig (n015 sample fd842039...), 1600x900 x 0.8 = 1280x720, K x 0.8, VAD's order
        return [ms.Cam(n, 1280, 720, fx * 0.8, fx * 0.8, cx * 0.8, cy * 0.8, y, f, u, p, lt)
                for n, f, lt, u, y, p, fx, cx, cy in (
                    ("cam_f0", 1.7008, 0.0159, 1.5110, 0.325, 0.323, 1266.417, 816.267, 491.507),
                    ("cam_r0", 1.5508, -0.4934, 1.4957, -56.397, 0.782, 1260.847, 807.968, 495.334),
                    ("cam_l0", 1.5239, 0.4946, 1.5093, 55.161, -0.140, 1272.598, 826.615, 479.752),
                    ("cam_b0", 0.0283, 0.0035, 1.5791, 179.857, -0.959, 809.221, 829.220, 481.778),
                    ("cam_l2", 1.0357, 0.4848, 1.5910, 108.597, 0.917, 1256.741, 792.113, 492.776),
                    ("cam_r2", 1.0149, -0.4806, 1.5624, -110.789, 0.932, 1259.514, 807.253, 501.196))]
    if rover == "pwm":  # single NAVSIM cam_f0 at c_resolution 448x256
        return [nc("cam_f0", 448, 256, yaw_deg=-0.02, forward=1.656, left=-0.012, up=1.523 + 0.35, pitch_deg=1.45)]
    if rover == "worlddrive":  # NAVSIM cam_f0, [28:-28] -> 1024x512
        return [nc("cam_f0", 1024, 512, crop_top=28, crop_bottom=28, yaw_deg=-0.02, forward=1.656, left=-0.012, up=1.523 + 0.35, pitch_deg=1.45)]
    if rover == "impromptu_vla":  # nuScenes CAM_FRONT at 0.5x (800x450)
        name, fwd, left, up, yaw, pitch, fx, fy, cx, cy = registry.NUSCENES_RIG["CAM_FRONT"]
        return [ms.Cam(name, 800, 450, fx * 0.5, fy * 0.5, cx * 0.5, cy * 0.5, yaw, fwd, up, pitch, left)]
    if rover == "unidrivevla":  # 6 nuScenes cameras at 960x544 (scale 544/900, crop_left=3)
        s = 544.0 / 900.0
        return [ms.Cam(n, 960, 544, fx * s, fy * s, cx * s - 3, cy * s, y, f, u, p, lt)
                for n, f, lt, u, y, p, fx, fy, cx, cy in registry.NUSCENES_RIG.values()]
    if rover == "resworld":  # nuScenes rig in BEVDet order, resize 0.44 -> 704x396, crop top 140 -> 704x256
        rig = registry.NUSCENES_RIG
        return [ms.Cam(rig[ch][0], 704, 256, rig[ch][6] * 0.44, rig[ch][7] * 0.44, rig[ch][8] * 0.44,
                       rig[ch][9] * 0.44 - 140, rig[ch][4], rig[ch][1], rig[ch][3], rig[ch][5], rig[ch][2])
                for ch in ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK",
                           "CAM_BACK_RIGHT")]
    if rover == "genad":  # real nuScenes rig at RandomScale 0.4: 640x360, K x 0.4
        return [ms.Cam(c.name, 640, 360, c.fx * 0.5, c.fy * 0.5, c.cx * 0.5, c.cy * 0.5, c.yaw_deg, c.forward, c.up, c.pitch_deg, c.left)
                for c in FROZEN_rover_cams("vad")]
    if rover == "uniad":  # the same nuScenes rig at native 1600x900 (no resize in UniAD's test pipeline), K unscaled
        return [ms.Cam(n, 1600, 900, fx, fx, cx, cy, y, f, u, p, lt)
                for n, f, lt, u, y, p, fx, cx, cy in (
                    ("cam_f0", 1.7008, 0.0159, 1.5110, 0.325, 0.323, 1266.417, 816.267, 491.507),
                    ("cam_r0", 1.5508, -0.4934, 1.4957, -56.397, 0.782, 1260.847, 807.968, 495.334),
                    ("cam_l0", 1.5239, 0.4946, 1.5093, 55.161, -0.140, 1272.598, 826.615, 479.752),
                    ("cam_b0", 0.0283, 0.0035, 1.5791, 179.857, -0.959, 809.221, 829.220, 481.778),
                    ("cam_l2", 1.0357, 0.4848, 1.5910, 108.597, 0.917, 1256.741, 792.113, 492.776),
                    ("cam_r2", 1.0149, -0.4806, 1.5624, -110.789, 0.932, 1259.514, 807.253, 501.196))]
    if rover in ("law", "ssr"):  # the same nuScenes rig at LAW's / SSR's RandomScale 0.4: 640x360, K x 0.4, VAD's camera order
        return [ms.Cam(n, 640, 360, fx * 0.4, fx * 0.4, cx * 0.4, cy * 0.4, y, f, u, p, lt)
                for n, f, lt, u, y, p, fx, cx, cy in (
                    ("cam_f0", 1.7008, 0.0159, 1.5110, 0.325, 0.323, 1266.417, 816.267, 491.507),
                    ("cam_r0", 1.5508, -0.4934, 1.4957, -56.397, 0.782, 1260.847, 807.968, 495.334),
                    ("cam_l0", 1.5239, 0.4946, 1.5093, 55.161, -0.140, 1272.598, 826.615, 479.752),
                    ("cam_b0", 0.0283, 0.0035, 1.5791, 179.857, -0.959, 809.221, 829.220, 481.778),
                    ("cam_l2", 1.0357, 0.4848, 1.5910, 108.597, 0.917, 1256.741, 792.113, 492.776),
                    ("cam_r2", 1.0149, -0.4806, 1.5624, -110.789, 0.932, 1259.514, 807.253, 501.196))]
    if rover == "sparsedrive":  # the nuScenes rig at SparseDrive's test aug: resize 0.44 (1600x900 -> 704x396), crop the top 140 rows
        return [ms.Cam(n, 704, 256, fx * 0.44, fx * 0.44, cx * 0.44, cy * 0.44 - 140, y, f, u, p, lt)
                for n, f, lt, u, y, p, fx, cx, cy in (
                    ("cam_f0", 1.7008, 0.0159, 1.5110, 0.325, 0.323, 1266.417, 816.267, 491.507),
                    ("cam_r0", 1.5508, -0.4934, 1.4957, -56.397, 0.782, 1260.847, 807.968, 495.334),
                    ("cam_l0", 1.5239, 0.4946, 1.5093, 55.161, -0.140, 1272.598, 826.615, 479.752),
                    ("cam_b0", 0.0283, 0.0035, 1.5791, 179.857, -0.959, 809.221, 829.220, 481.778),
                    ("cam_l2", 1.0357, 0.4848, 1.5910, 108.597, 0.917, 1256.741, 792.113, 492.776),
                    ("cam_r2", 1.0149, -0.4806, 1.5624, -110.789, 0.932, 1259.514, 807.253, 501.196))]
    if rover == "chainflow_vla":  # NAVSIM rig f0, b0, l0, r0 at native 1920x1080 (VLM tiles); planner resize in adapter
        return [nc(n, 1920, 1080, yaw_deg=y, forward=f, left=lt, up=u + 0.35, pitch_deg=p)
                for n, f, lt, u, y, p in (("cam_f0", 1.656, -0.012, 1.523, -0.02, 1.45),
                                          ("cam_b0", -0.487, 0.012, 1.478, 179.79, 0.04),
                                          ("cam_l0", 1.641, 0.146, 1.521, 54.90, 0.84),
                                          ("cam_r0", 1.626, -0.162, 1.525, -55.46, 0.41))]
    if rover in ("drivor", "clover", "world4scorer"):  # NAVSIM rig f0, b0, l0, r0 (the model's camera order), whole frame resized to 1148x672
        return [nc(n, 1148, 672, yaw_deg=y, forward=f, left=lt, up=u + 0.35, pitch_deg=p)
                for n, f, lt, u, y, p in (("cam_f0", 1.656, -0.012, 1.523, -0.02, 1.45),
                                          ("cam_b0", -0.487, 0.012, 1.478, 179.79, 0.04),
                                          ("cam_l0", 1.641, 0.146, 1.521, 54.90, 0.84),
                                          ("cam_r0", 1.626, -0.162, 1.525, -55.46, 0.41))]
    if rover == "ztrs":  # hydra_mdp's NAVSIM rig and 2048x512 stitch
        return FROZEN_rover_cams("hydra_mdp")
    if rover == "drivesuprim":  # hydra_mdp's NAVSIM rig and 2048x512 stitch
        return FROZEN_rover_cams("hydra_mdp")
    if rover in ("simscale_dd", "vira"):  # hydra_mdp's NAVSIM rig and 2048x512 stitch (SimScale's feature builder)
        return FROZEN_rover_cams("hydra_mdp")
    if rover == "diffusiondrive_nusc":  # sparsedrive's rig
        return FROZEN_rover_cams("sparsedrive")
    if rover == "clapad":  # NAVSIM rig, l0 | f0 | r0 | b0 uncropped at 1920x1080 / 4
        return [nc(n, 480, 270, yaw_deg=y, forward=f, left=lt, up=u + 0.35, pitch_deg=p)
                for n, f, lt, u, y, p in (("cam_l0", 1.641, 0.146, 1.521, 54.90, 0.84),
                                          ("cam_f0", 1.656, -0.012, 1.523, -0.02, 1.45),
                                          ("cam_r0", 1.626, -0.162, 1.525, -55.46, 0.41),
                                          ("cam_b0", -0.487, 0.012, 1.478, 179.79, 0.04))]
    if rover == "veteranad":  # iPad's rig (b0 f0 l0 r0 at 768x432)
        return FROZEN_rover_cams("ipad")
    if rover == "simscale_gtrs":  # hydra_mdp's NAVSIM rig and 2048x512 stitch (SimScale's gtrs_dense feature builder)
        return FROZEN_rover_cams("hydra_mdp")
    if rover == "simscale_ltf":  # hydra_mdp's NAVSIM rig and 2048x512 stitch (SimScale's feature builder)
        return FROZEN_rover_cams("hydra_mdp")
    if rover == "rapdino":  # iPad's NAVSIM rig, 768x432 x4
        return FROZEN_rover_cams("ipad")
    if rover == "rapdino_waymo":  # approximate Waymo rig (UNVERIFIED), 0.4 x 1920x1280, rear 1920x886
        return [ms.Cam("cam_b0", 768, 354, 504.0, 504.0, 384.0, 177.0, 180.0, -0.9, 2.1, 0.0, 0.0),
                ms.Cam("cam_f0", 768, 512, 824.0, 824.0, 384.0, 256.0, 0.0, 1.54, 2.115, 0.0, 0.0),
                ms.Cam("cam_l0", 768, 512, 824.0, 824.0, 384.0, 256.0, 45.0, 1.49, 2.115, 0.0, 0.12),
                ms.Cam("cam_r0", 768, 512, 824.0, 824.0, 384.0, 256.0, -45.0, 1.49, 2.115, 0.0, -0.12)]
    if rover == "openpilot":  # the two virtual 512x256 pinholes of openpilot's model warp (model.py), level, 1.45 m up
        return [ms.Cam("cam_f0", 512, 256, 910.0, 910.0, 256.0, 47.6, 0.0, 1.656, 1.45, 0.0, 0.0),
                ms.Cam("cam_w0", 512, 256, 455.0, 455.0, 256.0, 151.8, 0.0, 1.656, 1.45, 0.0, 0.0)]
    if rover == "ltfv7":  # ltf's NAVSIM rig and 1024x256 stitch
        return FROZEN_rover_cams("ltf")
    if rover in ("meanfuser", "beyonddrive"):  # ltf's NAVSIM rig and 1024x256 stitch
        return FROZEN_rover_cams("ltf")
    if rover == "sparsedrive_v2":  # cam_l0, cam_f0, cam_r0 at 512x256, original rows 120..1080 (crop_top 120), NAVSIM rig
        rig = {"cam_l0": (54.90, 1.641, 0.146, 1.521, 0.84), "cam_f0": (-0.02, 1.656, -0.012, 1.523, 1.45),
               "cam_r0": (-55.46, 1.626, -0.162, 1.525, 0.41)}
        return [nc(n, 512, 256, crop_top=120, yaw_deg=rig[n][0], forward=rig[n][1], left=rig[n][2], up=rig[n][3] + 0.35,
                   pitch_deg=rig[n][4]) for n in ("cam_l0", "cam_f0", "cam_r0")]
    if rover == "prix":  # the ltf / diffusiondrive stitch at 1024x256, same NAVSIM rig
        return FROZEN_rover_cams("diffusiondrive")
    if rover == "recogdrive":  # NAVSIM rig cam_f0, native 1920x1080 (the InternVL tiles keep up to 1792 px)
        return [nc("cam_f0", 1920, 1080, yaw_deg=-0.02, forward=1.656, left=-0.012, up=1.523 + 0.35, pitch_deg=1.45)]
    if rover in ("hydra_mdp", "gtrs_dense", "gtrs_aug"):  # NAVSIM rig; the ltf stitch at 2048x512, each camera 2x down
        return [nc("cam_l0", 544, 512, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416, yaw_deg=54.90,
                   forward=1.641, left=0.146, up=1.521 + 0.35, pitch_deg=0.84),
                nc("cam_f0", 960, 512, crop_top=28, crop_bottom=28, yaw_deg=-0.02, forward=1.656, left=-0.012,
                   up=1.523 + 0.35, pitch_deg=1.45),
                nc("cam_r0", 544, 512, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416, yaw_deg=-55.46,
                   forward=1.626, left=-0.162, up=1.525 + 0.35, pitch_deg=0.41)]
    if rover == "gtrs_dp":  # the hydra front stitch + the rear stitch l2 | b0 | r2 (use_back_view), NAVSIM rig medians
        return FROZEN_rover_cams("hydra_mdp") + [
            nc("cam_l2", 544, 512, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416, yaw_deg=140.86,
               forward=-0.486, left=0.543, up=1.387 + 0.35, pitch_deg=0.87),
            nc("cam_b0", 960, 512, crop_top=28, crop_bottom=28, yaw_deg=179.79, forward=-0.487, left=0.012,
               up=1.478 + 0.35, pitch_deg=0.04),
            nc("cam_r2", 544, 512, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416, yaw_deg=-141.31,
               forward=-0.497, left=-0.514, up=1.391 + 0.35, pitch_deg=0.93)]
    raise ValueError(rover)


# Three real NAVSIM frames (first frame of three mini-split logs, three different vehicles), copied from the official
# OpenScene v1.1 metadata (HF OpenDriveLab/OpenScene, openscene_metadata_mini.tgz): cams[*].sensor2lidar_rotation
# (columns = camera right, down, forward in the lidar frame) and sensor2lidar_translation (m, x fwd, y left, z up).
NAVSIM_SAMPLE_FRAMES = {
    "veh-35 1a11259978a256cd": {
        "cam_b0": ([[0.0049, 0.00335, -0.99998], [0.99996, -0.00718, 0.00488], [-0.00716, -0.99997, -0.00339]], [-0.4866, -0.0006, 1.4863]),
        "cam_f0": ([[0.0031, -0.02527, 0.99968], [-0.99996, -0.00883, 0.00287], [0.00876, -0.99964, -0.0253]], [1.6701, -0.0259, 1.5226]),
        "cam_l0": ([[0.82089, 0.00592, 0.57105], [-0.57092, -0.01569, 0.82086], [0.01383, -0.99986, -0.0095]], [1.6464, 0.1434, 1.5215]),
        "cam_r0": ([[-0.82362, 0.01317, 0.56699], [-0.56703, 0.00069, -0.82369], [-0.01124, -0.99991, 0.0069]], [1.6262, -0.1615, 1.5263])},
    "veh-26 41747ea33d71539e": {
        "cam_b0": ([[-0.00668, -0.00823, -0.99994], [0.99989, -0.0134, -0.00657], [-0.01335, -0.99988, 0.00832]], [-0.4789, 0.0036, 1.4637]),
        "cam_f0": ([[-0.0058, -0.02527, 0.99966], [-0.99998, 0.00314, -0.00572], [-0.003, -0.99968, -0.02529]], [1.648, -0.0071, 1.5223]),
        "cam_l0": ([[0.81827, -0.00233, 0.57483], [-0.57473, -0.02207, 0.81804], [0.01078, -0.99975, -0.0194]], [1.6352, 0.146, 1.5234]),
        "cam_r0": ([[-0.81024, 0.03803, 0.58486], [-0.58442, 0.02292, -0.81113], [-0.04426, -0.99901, 0.00365]], [1.6193, -0.1631, 1.5236])},
    "veh-38 d3333f867ed556c4": {
        "cam_b0": ([[0.00803, 0.01047, -0.99991], [0.99989, -0.0125, 0.00789], [-0.01241, -0.99987, -0.01057]], [-0.4746, 0.0237, 1.4342]),
        "cam_f0": ([[-0.00786, -0.02272, 0.99971], [-0.99994, 0.00746, -0.00769], [-0.00728, -0.99971, -0.02278]], [1.6551, -0.0117, 1.4911]),
        "cam_l0": ([[0.81777, -0.00577, 0.57552], [-0.57554, -0.01378, 0.81766], [0.00321, -0.99989, -0.01459]], [1.6307, 0.1196, 1.4812]),
        "cam_r0": ([[-0.82455, 0.01166, 0.56567], [-0.56528, 0.02532, -0.82451], [-0.02394, -0.99961, -0.01429]], [1.6183, -0.1553, 1.4901])},
}


def FROZEN_ipad_rig(width=1024, height=256, shape=None):
    """The pre-step-3 iPad rig (yaw only, translation 0); now ipad_rig(rig="legacy")."""
    sx, sy = width / 1920.0, height / 1080.0
    k = torch.tensor([[1545.0 * sx, 0.0, 960.0 * sx, 0.0], [0.0, 1545.0 * sy, 560.0 * sy, 0.0],
                      [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
    mats = []
    for yaw_deg in (180.0, 0.0, 55.0, -55.0):
        yaw = math.radians(yaw_deg)
        fwd = torch.tensor([math.cos(yaw), math.sin(yaw), 0.0], dtype=torch.float64)
        right = torch.tensor([math.sin(yaw), -math.cos(yaw), 0.0], dtype=torch.float64)
        down = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float64)
        s2l = torch.eye(4, dtype=torch.float64)
        s2l[:3, 0], s2l[:3, 1], s2l[:3, 2] = right, down, fwd
        s2l[:3, 3] = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)
        mats.append(k @ torch.linalg.inv(s2l))
    lidar2img = torch.stack(mats).float()[None]
    img_h, img_w = shape or (height, width)
    return lidar2img, torch.tensor([[img_h, img_w, 3]] * 4, dtype=torch.float32)[None]


def FROZEN_djepa_inputs(frames, ego):
    cmd = torch.tensor(ego["command"], dtype=torch.float32)
    vel = torch.tensor(ego["velocity"], dtype=torch.float32)
    acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
    prev = torch.from_numpy(frames[-2]["cam_f0"].copy()).float().permute(2, 0, 1) / 255.0
    cur = torch.from_numpy(frames[-1]["cam_f0"].copy()).float().permute(2, 0, 1) / 255.0
    return torch.stack([prev, cur], dim=1)[None], torch.cat([cmd, vel, acc])[None]


def FROZEN_ipad_inputs(frames, ego):
    vel = torch.tensor(ego["velocity"], dtype=torch.float32)
    acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
    cmd = torch.tensor(ego["command"], dtype=torch.float32)
    mean = torch.tensor((123.675, 116.28, 103.53)).view(3, 1, 1)
    std = torch.tensor((58.395, 57.12, 57.375)).view(3, 1, 1)
    out = []
    for name in ("cam_b0", "cam_f0", "cam_l0", "cam_r0"):
        t = torch.from_numpy(frames[-1][name].copy()).float().permute(2, 0, 1).flip(0)
        t = (t - mean) / std
        h, w = t.shape[1:]
        t = torch.nn.functional.pad(t, (0, -(-w // 32) * 32 - w, 0, -(-h // 32) * 32 - h), value=0.0)
        out.append(t)
    return torch.stack(out)[None].contiguous(), torch.cat([torch.zeros(3), vel, acc, cmd])[None, None]


# ---------------------------------------------------------------- helpers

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


def rand_traj(rng: random.Random, n: int = 8) -> torch.Tensor:
    return torch.tensor([[[rng.uniform(-5, 20), rng.uniform(-6, 6), rng.uniform(-3.5, 3.5)] for _ in range(n)]],
                        dtype=torch.float32)


def rand_frames(rover: str, n: int, seed: int = 0) -> list[dict]:
    g = np.random.default_rng(seed)
    cams = ms.rover_cams(rover)
    return [{c.name: g.integers(0, 256, (c.height, c.width, 3), dtype=np.uint8) for c in cams} for _ in range(n)]


EGO = {"command": [0.0, 0.0, 1.0, 0.0], "velocity": [1.2345, -0.01], "acceleration": [0.3, 0.02],
       "history": [[-1.0, 0.0, 0.0], [-0.5, 0.0, 0.0], [-0.2, 0.0, 0.0], [0.0, 0.0, 0.0]]}


def car(x, z, yaw):
    return ms.Car(id="djepa", x=x, z=z, yaw=yaw)


# ---------------------------------------------------------------- frame conventions

def test_frame_conventions():
    rng = random.Random(1)
    for _ in range(2000):
        yaw = rng.uniform(-10, 10)
        assert plan_mod.basis(yaw) == FROZEN_basis(yaw) == infer._basis(yaw)
        fx, fz, lx, lz = plan_mod.basis(yaw)
        assert abs(fx * lx + fz * lz) < 1e-12 and abs(math.hypot(fx, fz) - 1) < 1e-12
        anchor = (rng.uniform(-300, 300), rng.uniform(-300, 300), yaw)
        pose = [rng.uniform(-20, 20), rng.uniform(-20, 20), rng.uniform(-3, 3)]
        w = plan_mod.ego_to_world(anchor, pose)
        assert w == FROZEN_ego_to_world(anchor, pose) == infer.ego_to_world(anchor, pose)
        c = car(*anchor)
        back = plan_mod.world_to_ego(c, w)
        assert back == FROZEN_world_to_ego(c, w) == infer.world_to_ego(c, w)
        assert all(abs(a - b) < 1e-9 for a, b in zip(back[:2], pose[:2]))
        assert abs(math.remainder(back[2] - pose[2], 2 * math.pi)) < 1e-9
    # NAVSIM ego frame: +x ahead, +y to the LEFT, heading left-positive. The plant turns left when yaw grows.
    c = car(0.0, 0.0, 0.0)  # yaw 0 faces world -z; ego left is world -x
    assert plan_mod.ego_to_world((0.0, 0.0, 0.0), [1.0, 0.0, 0.0])[:2] == [-0.0, -1.0]
    assert plan_mod.ego_to_world((0.0, 0.0, 0.0), [0.0, 1.0, 0.0])[:2] == [-1.0, 0.0]
    assert plan_mod.world_to_ego(c, [-1.0, 0.0, 0.3]) == [0.0, 1.0, 0.3]
    # nuScenes LiDAR planning frame (x right, y forward; VAD, UniAD) -> NAVSIM
    assert plan_mod.nusc_lidar_to_navsim([[0.0, 5.0], [1.0, 0.0], [-1.0, 2.0]]) == [[5.0, -0.0], [0.0, -1.0], [2.0, 1.0]]
    assert plan_mod.offsets_to_absolute([[1, 0], [1, 0.5], [0.5, -0.5]]) == [[1, 0], [2, 0.5], [2.5, 0.0]]
    h = plan_mod.derive_heading([[1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [2.0, 1.0]])
    assert [p[2] for p in h] == [0.0, 0.0, math.pi / 2, math.pi / 2]  # left turn = +; zero-length keeps the last


# ---------------------------------------------------------------- command mapping

def test_command_mapping():
    world = ms.World()
    s = world.s
    counts = {"left": 0, "straight": 0, "right": 0}
    for i in range(world.n):
        yaw0 = math.atan2(-s["tx"][i], -s["tz"][i])
        for lat in (-6.0, -2.5, -2.01, -1.99, 0.0, 1.99, 2.01, 2.5, 6.0):
            for dyaw in (0.0, 0.3, -0.3):
                c = ms.Car(id="djepa", x=float(s["x"][i] + s["lx"][i] * lat), z=float(s["z"][i] + s["lz"][i] * lat),
                           yaw=yaw0 + dyaw)
                want = FROZEN_route_command(world, c)
                assert route.navsim4(world, c) == want
                assert route.command("navsim4", world, c) == want
                assert infer.mars_route_command(world, c) == want
                assert infer.EgoTrack(c).status(world, c)["command"] == want
                counts[route.navsim4_name(want)] += 1
    assert all(counts.values()), counts  # the sweep reached every command
    assert route.mirror_navsim4(LEFT) == RIGHT and route.mirror_navsim4(RIGHT) == LEFT
    assert route.mirror_navsim4(STRAIGHT) == STRAIGHT and route.mirror_navsim4(UNKNOWN) == UNKNOWN
    # VAD / nuScenes order is (right, left, straight)
    assert route.navsim4_to_nusc3(RIGHT) == [1.0, 0.0, 0.0]
    assert route.navsim4_to_nusc3(LEFT) == [0.0, 1.0, 0.0]
    assert route.navsim4_to_nusc3(STRAIGHT) == [0.0, 0.0, 1.0] == route.navsim4_to_nusc3(UNKNOWN)
    try:
        route.command("bogus", world, car(0, 0, 0))
    except SystemExit:
        pass
    else:
        raise AssertionError("unknown route kind accepted")
    print(f"  command sweep: {counts}")


# ---------------------------------------------------------------- plan resampling

def test_plan_resampling():
    rng = random.Random(2)
    for _ in range(200):
        traj = rand_traj(rng)
        p = plan_mod.Plan(trajectory=traj, dt=0.5, frame="navsim_ego")
        for k in range(0, 121):
            t = k * 0.05 - 0.5  # includes t < 0 and t > 4 s
            want = FROZEN_pose_at(traj, t)
            assert plan_mod.pose_at(traj, t) == want == infer.pose_at(traj, t) == p.pose_at(t)
        poses = traj[0].double().tolist()
        for k in range(8):  # identity at the grid points, linear at midpoints, clamped beyond the horizon
            assert plan_mod.pose_at(traj, 0.5 * (k + 1)) == poses[k]
        mid = plan_mod.pose_at(traj, 0.75)
        assert all(abs(m - (a + b) / 2) < 1e-12 for m, a, b in zip(mid, poses[0], poses[1]))
        assert plan_mod.pose_at(traj, 9.0) == poses[-1] and plan_mod.pose_at(traj, -1.0) == [0.0, 0.0, 0.0]
    # resample: native grid is the identity; a 0.1 s plan lands on the 0.5 s grid; nothing beyond the last time
    times = [0.5 * (k + 1) for k in range(8)]
    poses = [[float(k), 0.1 * k, 0.05 * k] for k in range(1, 9)]
    t2, p2 = plan_mod.resample(times, poses, 0.5)
    assert t2 == times and all(max(abs(a - b) for a, b in zip(x, y)) < 1e-12 for x, y in zip(p2, poses))
    fine_t = [0.1 * (k + 1) for k in range(32)]  # 3.2 s
    fine_p = [[2.0 * t, 0.0, 0.0] for t in fine_t]
    t3, p3 = plan_mod.resample(fine_t, fine_p, 0.5)
    assert len(t3) == 6 and all(abs(p[0] - 2.0 * t) < 1e-9 for t, p in zip(t3, p3))
    _, p4 = plan_mod.resample([1.0, 2.0], [[1.0, 0.0, 3.0], [2.0, 0.0, -3.0]], 1.0)  # heading wraps through pi
    assert abs(p4[1][2] - (2 * math.pi - 3.0)) < 1e-12
    for bad in ([], [0.0, 1.0], [1.0, 1.0]):
        try:
            plan_mod.resample(bad, [[0, 0, 0]] * len(bad), 0.5)
        except ValueError:
            continue
        raise AssertionError(f"resample accepted times {bad}")


# ---------------------------------------------------------------- provenance

class StubAdapter(Adapter):
    """Adapter contract without a model: forward returns a fixed plan."""

    def __init__(self, traj):
        super().__init__(registry.get("djepa"), Path(tempfile.gettempdir()))
        self.traj = traj

    def setup(self):
        pass

    def load(self):
        pass

    def preprocess(self, frames, ego):
        return {"image": torch.zeros(1, 3, 2, 4, 4), "status": torch.tensor([ego["velocity"]])}

    def forward(self, inputs):
        return self.traj, {"note": "stub"}


def test_provenance():
    rng = random.Random(3)
    traj = rand_traj(rng)
    a = StubAdapter(traj).open()
    plan, extra, rec = a.step([], EGO)
    assert extra == {"note": "stub"} and torch.equal(plan.trajectory, traj)
    assert rec["adapter"] == "StubAdapter" and rec["repo_sha"] == FROZEN_SHAS["djepa"] and rec["forward_index"] == 1
    assert rec["raw"]["shape"] == [1, 8, 3] and rec["inputs"]["image"]["shape"] == [1, 3, 2, 4, 4]
    assert provenance.check_record(rec, a.to_plan) == []
    rt = json.loads(provenance.dumps(rec))  # JSON keeps float32 values exactly
    assert torch.equal(torch.tensor(rt["raw"]["values"], dtype=torch.float32), traj)
    assert provenance.check_record(rt, a.to_plan) == []
    edited = json.loads(json.dumps(rec))
    edited["raw"]["values"][0][3][1] += 1e-3
    assert "raw values do not match the raw sha256" in provenance.check_record(edited, a.to_plan)
    edited = json.loads(json.dumps(rec))
    edited["plan_sha256"] = "0" * 64
    assert "plan is not to_plan(raw)" in provenance.check_record(edited, a.to_plan)
    _, _, rec2 = a.step([], {**EGO, "velocity": [9.0, 0.0]})
    assert rec2["forward_index"] == 2 and rec2["inputs"]["status"] != rec["inputs"]["status"]
    assert rec2["raw"]["sha256"] == rec["raw"]["sha256"]


# ---------------------------------------------------------------- registry == old literals

def check_spawn_slots_vs_plant_ts():
    """registry spawn_back must equal the three-car slots written in src/range/plant.ts, and hellas.json's baked
    spawn must sit that far before the finish posts on the centreline."""
    import re

    text = (JOB.parents[1] / "src" / "range" / "plant.ts").read_text()
    block = re.search(r"order\.length === 3\s*\?\s*\[(.*?)\]\s*:", text, re.S).group(1)
    slots = [(float(b), float(l)) for b, l in re.findall(r"back:\s*([-\d.]+),\s*lat:\s*([-\d.]+)", block)]
    assert len(slots) == 3, slots
    order = list(ms.World().spawn)
    assert order == ["djepa", "ipad", "sgdrive"], order  # slot k is car k in baked order
    for rover, (back, lat) in zip(order, slots):
        assert registry.get(rover).spawn_back == back and lat == 0.0, (rover, back, lat)
    world = ms.World()
    for rover in order:
        with env(SAME_START=None):
            car_ = ms.Car.spawn(world, rover)
        assert abs(car_.prevS - (ms.FINISH_S - registry.get(rover).spawn_back)) < 2.0, (rover, car_.prevS)
        q = world.project(car_.x, car_.z)
        assert q["dist"] < 1.0, (rover, q["dist"])  # on the centreline


def test_registry_matches_old():
    assert registry.names() == ["djepa", "ipad", "sgdrive", "ltf", "recogdrive", "hydra_mdp", "diffusiondrive", "tcp",
                                "vad", "uniad", "gtrs_dense", "ego_mlp", "prix", "drivor", "gtrs_aug", "gtrs_dp", "law", "ssr", "sparsedrive", "ztrs", "drivesuprim", "simscale_dd", "diffusiondrive_nusc", "clapad", "veteranad", "simscale_gtrs", "simscale_ltf", "ltfv7", "openpilot", "rapdino", "rapdino_waymo", "vira", "argus_plus", "alpamayo2_edge", "mirror_tied", "heading_mem_d1", "heading_mem_d1v3", "heading_mem_d1v31", "visual_b2", "visual_b2_mem", "alpamayo15", "simwam_waymo_rl", "simwam_waymo_il", "clover", "world4scorer", "wa_jepa", "da_wam", "dvgt2", "sparsedrive_v2", "meanfuser", "beyonddrive", "genad", "pwm", "worlddrive", "impromptu_vla", "unidrivevla", "resworld", "uncad", "chainflow_vla", "visual_afp", "visual_pcr", "visual_scr", "visual_scr_cncb"]
    assert list(infer.DEFAULT_ROVERS) == ["djepa", "ipad", "sgdrive", "ltf", "recogdrive", "hydra_mdp", "diffusiondrive",
                                          "tcp", "vad", "uniad", "gtrs_dense", "ego_mlp", "prix", "drivor", "gtrs_aug", "gtrs_dp", "law", "ssr", "sparsedrive", "ztrs", "drivesuprim", "simscale_dd", "diffusiondrive_nusc", "clapad", "veteranad", "simscale_gtrs", "simscale_ltf", "ltfv7", "openpilot", "rapdino", "rapdino_waymo", "vira", "argus_plus", "alpamayo2_edge", "mirror_tied", "heading_mem_d1", "heading_mem_d1v3", "heading_mem_d1v31", "visual_b2", "visual_b2_mem", "alpamayo15", "simwam_waymo_rl", "simwam_waymo_il", "clover", "world4scorer", "wa_jepa", "da_wam", "dvgt2", "sparsedrive_v2", "meanfuser", "beyonddrive", "genad", "pwm", "worlddrive", "impromptu_vla", "unidrivevla", "resworld", "uncad", "chainflow_vla", "visual_afp", "visual_pcr", "visual_scr", "visual_scr_cncb"]
    assert ms.SPAWN_BACK == FROZEN_SPAWN_BACK
    check_spawn_slots_vs_plant_ts()
    assert infer.HISTORY_FRAMES == FROZEN_HISTORY_FRAMES
    for r in registry.names():
        assert ms.rover_cams(r) == FROZEN_rover_cams(r), r
        spec = registry.get(r)
        assert spec.repo_sha == FROZEN_SHAS[r], r
        assert (spec.plan.poses, spec.plan.dt) == FROZEN_PLANS.get(r, (8, 0.5)) and spec.route == "navsim4"
        assert spec.plan.frame == "navsim_ego" and spec.plan.fields == FROZEN_FIELDS.get(r, "xyh"), r
        assert spec.route_target == FROZEN_ROUTE_TARGET.get(r, ""), r
        assert spec.lidar == FROZEN_LIDAR.get(r, ""), r
        assert issubclass(adapter_class(r), Adapter)
        assert adapter_class(r).single is not Adapter.single, r  # MODE=single kept for every rover
    known = registry.known_digests()  # recogdrive's 14 digests are checked in test_recogdrive.py
    assert {k: v for k, v in known.items()
            if not k.startswith(("recogdrive/", "hydra_mdp/", "diffusiondrive/", "tcp/", "vad/", "uniad/", "gtrs_dense/", "ego_mlp/", "prix/", "drivor/", "gtrs_aug/", "gtrs_dp/"))} == FROZEN_DIGESTS
    assert sum(k.startswith("recogdrive/") for k in known) == 14
    assert {k: v for k, v in known.items() if k.startswith("hydra_mdp/")} == {
        "hydra_mdp/hydra_mdp_vov.ckpt": "118a158bd5831b482e72591664021b3961362d240c4081583240888833473e1e"}
    assert {k: v for k, v in known.items() if k.startswith("gtrs_dense/")} == {
        "gtrs_dense/gtrs_dense_vov.ckpt": "8bab5fb86fe9071365e53a18328d5fa1c91000515f9446bcb05eadc34ae5b95d"}
    assert {k: v for k, v in known.items() if k.startswith("ego_mlp/")} == {
        "ego_mlp/ego_status_mlp/ego_status_mlp_seed_0.ckpt":
            "87d75b0f43d077ac3531370d7cccac98656d4e9b5ce5fa6618e28b7358b3a86b"}
    assert {k: v for k, v in known.items() if k.startswith("prix/")} == {
        "prix/shared512.ckpt": "658e9067d387f7223f1fdd936ef17e9fa99f2049d4abc5fcb84ad976d245b928"}
    assert {k: v for k, v in known.items() if k.startswith("drivor/")} == {
        "drivor/drivor_Nav1_train_only_85k_25epochs.ckpt":
            "0c4d66b0022826972571ab5c7519c6b1b6f49d3257accd7f66bb119d14b3f89d"}
    assert {k: v for k, v in known.items() if k.startswith("gtrs_aug/")} == {
        "gtrs_aug/gtrs_aug_vov.ckpt": "c1c433be768781f98b16d946b41fae4c4cc31d7b1715ee6b8b683dcf637ddd26"}
    assert {k: v for k, v in known.items() if k.startswith("gtrs_dp/")} == {
        "gtrs_dp/gtrs_dp.ckpt": "c24aadb0341d8f45ce24b237c5468acac6aa80e5a9e01b09c0e8f66aa7cc05e9"}
    assert {k: v for k, v in known.items() if k.startswith("tcp/")} == {
        "tcp/tcp_b2d.ckpt": "e6573ff1f8ea910b9a53eddfb68f69cac469bf5bfa253a516578f6126110b4fe"}
    assert {k: v for k, v in known.items() if k.startswith("vad/")} == {
        "vad/VAD_base.pth": "4086547b921fee23139b09f0b79fd53a8b66dd02dd791ea80454d8237cefe4c4"}
    assert {k: v for k, v in known.items() if k.startswith("uniad/")} == {
        "uniad/motion_anchor_infos_mode6.pkl": "45761de4a965c590318987f43af7e7f50b8e043f9a2832a91246f4fd39bb57bb"}
    assert {k: v for k, v in known.items() if k.startswith("diffusiondrive/")} == {
        "diffusiondrive/diffusiondrive_navsim_88p1_PDMS":
            "008ffc39cc6c57ff9007025217e601f408818afa036c0bae4e543907993a005b"}
    import adapters.djepa as dj
    import adapters.ipad as ip
    import adapters.sgdrive as sg
    assert dj.REPO == "https://github.com/linhanwang/Drive-JEPA.git" and dj.HF_REPO == "LinhanWang/Drive-JEPA"
    assert (dj.CKPT_NAME, dj.VITL_NAME) == ("drive_jepa_perception_free_agent_vitl.ckpt", "vitl_merge_3dataset_e50.pt")
    assert ip.IPAD_REPO == "https://github.com/Kguo-cs/iPad.git" and ip.IPAD_CKPT_NAME == "navsim.ckpt"
    assert ip.IPAD_CAMS == ("cam_b0", "cam_f0", "cam_l0", "cam_r0")
    assert ip.IPAD_CAM_YAW_DEG == (179.79, -0.02, 54.90, -55.46) and ip.IPAD_LEGACY_CAM_YAW_DEG == (180.0, 0.0, 55.0, -55.0)
    assert sg.SG_REPO == "https://github.com/LogosIntelligenceLab/SGDrive.git"
    rng = random.Random(4)
    for _ in range(500):
        traj = rand_traj(rng) * rng.choice([1.0, 0.05])
        assert legacy_single_command(traj) == FROZEN_command(traj)


def test_ipad_rig_navsim():
    """Step 3: the iPad rig (model side) and the rendered iPad cameras are the real NAVSIM rig."""
    import adapters.ipad as ip

    # the legacy rig is the pre-step-3 rig, bit for bit
    for args in ((), (768, 432, (448, 768))):
        new = ip.ipad_rig(*args[:2], shape=args[2], rig="legacy") if args else ip.ipad_rig(rig="legacy")
        old = FROZEN_ipad_rig(*args[:2], shape=args[2]) if args else FROZEN_ipad_rig()
        assert torch.equal(new[0], old[0]) and torch.equal(new[1], old[1])
    adapter = make_adapter("ipad", Path(tempfile.gettempdir()))
    adapter.prepare_preprocess()
    assert torch.equal(adapter.rig[0], ip.ipad_rig(768, 432, shape=(448, 768))[0])
    assert not torch.equal(adapter.rig[0], FROZEN_ipad_rig(768, 432, shape=(448, 768))[0])
    # the rig's sensor2lidar matches real NAVSIM frames: rotation within 3 deg, translation within 6 cm. This is the
    # vehicle-to-vehicle spread, not a rig error: the worst case is veh-26 cam_r0, 2.9 deg, mostly its 2.5 deg roll
    # (the rig ignores roll); the other 11 camera-frames are within 1.5 deg.
    sx, sy = 768 / 1920.0, 432 / 1080.0
    k = torch.tensor([[1545.0 * sx, 0, 960.0 * sx, 0], [0, 1545.0 * sy, 560.0 * sy, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                     dtype=torch.float64)
    names = [c.name for c in registry.get("ipad").cams]
    worst_deg, worst_m = 0.0, 0.0
    for ci, name in enumerate(names):
        s2l = torch.linalg.inv(torch.linalg.inv(k) @ adapter.rig[0][0, ci].double())
        for frame in NAVSIM_SAMPLE_FRAMES.values():
            r_ref, t_ref = (torch.tensor(v, dtype=torch.float64) for v in frame[name])
            cos = ((r_ref.T @ s2l[:3, :3]).trace() - 1) / 2
            worst_deg = max(worst_deg, math.degrees(math.acos(max(-1.0, min(1.0, float(cos))))))
            worst_m = max(worst_m, float((s2l[:3, 3] - t_ref).norm()))
    assert worst_deg < 3.0 and worst_m < 0.06, (worst_deg, worst_m)
    # the renderer and the rig agree: a world point seen by a rendered camera projects to the same pixel through
    # mars_scene.cam_frame + the renderer pinhole and through the rig (ego frame, origin NAVSIM_EGO_ORIGIN_HEIGHT up)
    car = ms.Car("rig", x=3.0, z=-7.0, yaw=0.7, h=12.0)
    fx, fz, lx, lz = sanity.basis(car.yaw)
    for ci, cam in enumerate(ms.rover_cams("ipad")):
        origin, cf, cl, cu = ms.cam_frame(car, cam)
        for along, left, up in ((8.0, 1.0, -1.2), (25.0, -4.0, 0.5), (12.0, 3.0, 2.0)):
            pw = origin + cf * along + cl * left + cu * up
            u_r, v_r = sanity.renderer_pixel(cam, along, left, up)
            dx, dz = pw[0] - car.x, pw[2] - car.z
            ego = (dx * fx + dz * fz, dx * lx + dz * lz, pw[1] - car.h - registry.NAVSIM_EGO_ORIGIN_HEIGHT)
            m = adapter.rig[0][0, ci].double() @ torch.tensor([*ego, 1.0], dtype=torch.float64)
            u, v = float(m[0] / m[2]), float(m[1] / m[2])
            assert math.hypot(u - u_r, v - v_r) < 0.02, (cam.name, u, v, u_r, v_r)  # float32 rig
    for c in registry.get("ipad").cams:
        f, lt, u, y, p = registry.NAVSIM_RIG[c.name]
        assert (c.forward, c.left, c.up, c.yaw_deg, c.pitch_deg) == (f, lt, u + registry.NAVSIM_EGO_ORIGIN_HEIGHT, y, p)
    print(f"  ipad rig vs 3 real NAVSIM frames: worst rotation {worst_deg:.2f} deg, translation {worst_m * 100:.1f} cm")


def test_ltf_cams_and_spawn():
    cams = ms.rover_cams("ltf")
    assert [(c.name, c.width, c.height) for c in cams] == [("cam_l0", 272, 256), ("cam_f0", 480, 256), ("cam_r0", 272, 256)]
    l0, f0, _ = cams
    assert (l0.fx, l0.fy, l0.cx, l0.cy) == (1545 / 4, 1545 / 4, (960 - 416) / 4, (560 - 28) / 4)
    assert (f0.fx, f0.fy, f0.cx, f0.cy) == (1545 / 4, 1545 / 4, 960 / 4, (560 - 28) / 4)
    # no baked hellas.json slot: the centreline pose 16 m before the finish, the same as SAME_START=1
    world = ms.World()
    assert "ltf" not in world.spawn
    with env(SAME_START=None):
        a = ms.Car.spawn(world, "ltf")
    with env(SAME_START="1"):
        b = ms.Car.spawn(world, "ltf")
    assert (a.x, a.z, a.yaw, a.h, a.prevS) == (b.x, b.z, b.yaw, b.h, b.prevS)
    assert abs(a.prevS - (ms.FINISH_S - 16.0)) < 2.0 and world.project(a.x, a.z)["dist"] < 1.0


def test_ltf_preprocess_equals_official():
    """adapters/ltf.py camera_feature on the rendered 272/480/272 x 256 frames == the official v1.1
    TransfuserFeatureBuilder._get_camera_feature on the equivalent 1920x1080 frames (each rendered pixel a 4x4
    block, crop margins zero). Needs the pinned navsim clone (cache/navsim-ltf) and cv2; skipped without them."""
    import ast

    import adapters.ltf as lt

    repo = Path(__file__).resolve().parent / "cache" / "navsim-ltf"
    try:
        import cv2  # noqa: F401
        from torchvision import transforms  # noqa: F401
    except ImportError as exc:
        print(f"  SKIP ltf official preprocess check: {exc}")
        return
    if not (repo / lt.FEATURES_FILE).exists():
        print(f"  SKIP ltf official preprocess check: no {repo / lt.FEATURES_FILE}")
        return
    tree = ast.parse((repo / lt.FEATURES_FILE).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TransfuserFeatureBuilder")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_get_camera_feature")
    fn.returns = None
    for a in fn.args.args:
        a.annotation = None
    ns = {"np": np, "cv2": cv2, "transforms": transforms}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), "official", "exec"), ns)  # noqa: S102
    frames = rand_frames("ltf", 1, seed=21)
    ego = dict(EGO)
    mine = make_adapter("ltf", Path(tempfile.gettempdir())).preprocess(frames, ego)
    full = {}
    for c, sc in zip(ms.rover_cams("ltf"), registry.get("ltf").cams):
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        up4 = frames[0][c.name].repeat(4, 0).repeat(4, 1)
        img[sc.crop_top:1080 - sc.crop_bottom, sc.crop_left:1920 - sc.crop_right] = up4
        full[c.name] = types.SimpleNamespace(image=img)
    agent_input = types.SimpleNamespace(cameras=[types.SimpleNamespace(**full)])
    official = ns["_get_camera_feature"](None, agent_input)
    assert official.shape == (3, 256, 1024)
    assert torch.equal(mine["camera_feature"][0], official), float((mine["camera_feature"][0] - official).abs().max())
    assert torch.equal(mine["status_feature"], torch.tensor([ego["command"] + ego["velocity"] + ego["acceleration"]]))


# ---------------------------------------------------------------- adapter preprocess == old inline code

def test_adapter_preprocess_equals_old():
    dj = make_adapter("djepa", Path(tempfile.gettempdir()))
    frames = rand_frames("djepa", 2, seed=5)
    inp = dj.preprocess(frames, EGO)
    img, status = FROZEN_djepa_inputs(frames, EGO)
    assert torch.equal(inp["image"], img) and torch.equal(inp["status"], status) and img.shape == (1, 3, 2, 256, 512)

    ip = make_adapter("ipad", Path(tempfile.gettempdir()))
    ip.prepare_preprocess()
    frames = rand_frames("ipad", 1, seed=6)
    inp = ip.preprocess(frames, EGO)
    cam, ego_t = FROZEN_ipad_inputs(frames, EGO)
    assert torch.equal(inp["camera_feature"], cam) and torch.equal(inp["ego_status"], ego_t)
    assert cam.shape == (1, 4, 3, 448, 768)
    import adapters.ipad as ipm

    rig = ipm.ipad_rig(768, 432, shape=(448, 768))  # step 3: NAVSIM rig (test_ipad_rig_navsim); img_shape unchanged
    assert torch.equal(inp["lidar2img"], rig[0]) and torch.equal(inp["img_shape"], FROZEN_ipad_rig(768, 432, shape=(448, 768))[1])

    from PIL import Image

    with tempfile.TemporaryDirectory() as tmp:
        sg = make_adapter("sgdrive", Path(tmp))
        frames = rand_frames("sgdrive", 4, seed=7)
        inp = sg.preprocess(frames, EGO)
        assert inp["ego"] is EGO and [p.name for p in inp["frames"]] == [f"cam_f0_{k}.png" for k in range(4)]
        assert all(p.parent == Path(tmp) / "mars" / "sgdrive_frames" for p in inp["frames"])
        for k, path in enumerate(inp["frames"]):
            old = Path(tmp) / f"old_{k}.png"
            Image.fromarray(frames[k]["cam_f0"]).resize((1920, 1080), Image.BICUBIC).save(old)
            assert path.read_bytes() == old.read_bytes()


# ---------------------------------------------------------------- MODE=single still dispatches

def test_single_dispatch():
    calls = []
    saved = {}
    for r in registry.names():
        cls = adapter_class(r)
        saved[r] = cls.single

        def fake(self, _r=r):
            calls.append((self.rover, type(self).__name__, self.cache.name))  # rapdino and rapdino_waymo share a class
            return {"state": "loaded", "command": [0.0, 0.0, 1.0], "poses": 8}

        cls.single = fake
    old_job = infer.JOB
    try:
        with tempfile.TemporaryDirectory() as tmp:
            infer.JOB = Path(tmp)
            for r in registry.names():
                with env(ROVER=r, MODE="single"), contextlib.redirect_stdout(io.StringIO()):
                    infer.main()
                man = json.loads((Path(tmp) / "out" / "manifest.json").read_text())
                assert man["rovers"][r]["state"] == "loaded" and man["mode"] == "single"
                meta = (Path(tmp) / "out" / "run_meta.txt").read_text()
                assert f"sha={registry.get(r).repo_sha}" in meta
            trace = json.loads((Path(tmp) / "out" / "trace.json").read_text())
            assert set(trace["cars"]) == set(registry.names())
    finally:
        infer.JOB = old_job
        for r, fn in saved.items():
            adapter_class(r).single = fn
    assert [c[:2] for c in calls] == [("djepa", "DjepaAdapter"), ("ipad", "IpadAdapter"), ("sgdrive", "SgdriveAdapter"),
                                      ("ltf", "LtfAdapter"), ("recogdrive", "RecogdriveAdapter"),
                                      ("hydra_mdp", "HydraMdpAdapter"), ("diffusiondrive", "DiffusiondriveAdapter"),
                                      ("tcp", "TcpAdapter"), ("vad", "VadAdapter"), ("uniad", "UniadAdapter"), ("gtrs_dense", "GtrsDenseAdapter"),
                                      ("ego_mlp", "EgoMlpAdapter"), ("prix", "PrixAdapter"), ("drivor", "DrivorAdapter"),
                                      ("gtrs_aug", "GtrsAugAdapter"), ("gtrs_dp", "GtrsDpAdapter"), ("law", "LawAdapter"), ("ssr", "SsrAdapter"),
                                      ("sparsedrive", "SparseDriveAdapter"), ("ztrs", "ZtrsAdapter"), ("drivesuprim", "DriveSuprimAdapter"), ("simscale_dd", "SimscaleDdAdapter"), ("diffusiondrive_nusc", "DiffusionDriveNuscAdapter"), ("clapad", "ClapadAdapter"), ("veteranad", "VeteranadAdapter"), ("simscale_gtrs", "SimscaleGtrsAdapter"), ("simscale_ltf", "SimscaleLtfAdapter"), ("ltfv7", "Ltfv7Adapter"), ("openpilot", "OpenpilotAdapter"), ("rapdino", "RapdinoAdapter"), ("rapdino_waymo", "RapdinoAdapter"), ("vira", "ViraAdapter"), ("argus_plus", "ArgusPlusAdapter"), ("alpamayo2_edge", "Alpamayo2EdgeAdapter"), ("mirror_tied", "MirrorTiedAdapter"), ("heading_mem_d1", "HeadingMemAdapter"), ("heading_mem_d1v3", "HeadingMemV3Adapter"), ("heading_mem_d1v31", "HeadingMemV31Adapter"), ("visual_b2", "VisualB2Adapter"), ("visual_b2_mem", "VisualB2MemAdapter"), ("alpamayo15", "Alpamayo15Adapter"), ("simwam_waymo_rl", "SimWamWaymoAdapter"), ("simwam_waymo_il", "SimWamWaymoAdapter"), ("clover", "CloverAdapter"), ("world4scorer", "World4ScorerAdapter"), ("wa_jepa", "WaJepaAdapter"), ("da_wam", "DaWamAdapter"), ("dvgt2", "Dvgt2Adapter"), ("sparsedrive_v2", "SparseDriveV2Adapter"), ("meanfuser", "MeanfuserAdapter"), ("beyonddrive", "MeanfuserAdapter"), ("genad", "GenadAdapter"), ("pwm", "PwmAdapter"), ("worlddrive", "WorldDriveAdapter"), ("impromptu_vla", "ImpromptuVlaAdapter"), ("unidrivevla", "UniDriveVlaAdapter"), ("resworld", "ResworldAdapter"), ("uncad", "UncadAdapter"), ("chainflow_vla", "ChainflowVLAAdapter"), ("visual_afp", "VisualAfpAdapter"), ("visual_pcr", "VisualPcrAdapter"), ("visual_scr", "VisualScrAdapter"), ("visual_scr_cncb", "VisualScrCncbAdapter")]
    assert all(c[2] == "cache" for c in calls)


# ---------------------------------------------------------------- sanity job (CPU parts)

class FnAdapter(Adapter):
    """A made-up 'model' for the sanity metrics: plan = fn(frames, ego). Never a real model result."""

    def __init__(self, fn):
        super().__init__(registry.get("djepa"), Path(tempfile.gettempdir()))
        self.fn = fn

    def setup(self):
        pass

    def load(self):
        pass

    def preprocess(self, frames, ego):
        return {"frames": frames, "ego": ego}

    def forward(self, inputs):
        return self.fn(inputs["frames"], inputs["ego"]), {}


def y_plan(y_end: float, x_end: float = 16.0) -> torch.Tensor:
    t = torch.arange(1, 9, dtype=torch.float32) / 8.0
    return torch.stack([x_end * t, y_end * t * t, 0.1 * y_end * t], dim=1)[None]


def lr_signal(frames) -> float:
    img = frames[-1]["cam_f0"].astype(np.float64)
    return float(img[:, img.shape[1] // 2:].mean() - img[:, : img.shape[1] // 2].mean()) / 255.0


def test_sanity_helpers_and_verdicts():
    # mirror helpers are involutions; ipad swaps l0 / r0
    fr = rand_frames("ipad", 1, seed=11)
    twice = sanity.mirror_frames(sanity.mirror_frames(fr))
    assert all(np.array_equal(twice[0][k], fr[0][k]) for k in fr[0])
    once = sanity.mirror_frames(fr)
    assert np.array_equal(once[0]["cam_l0"], fr[0]["cam_r0"][:, ::-1]) and np.array_equal(once[0]["cam_f0"], fr[0]["cam_f0"][:, ::-1])
    ego = {"command": LEFT, "velocity": [4.0, 0.3], "acceleration": [0.1, -0.2], "history": [[-6.0, 0.2, 0.1], [-4.0, 0.1, 0.05], [-2.0, 0.0, 0.0], [0.0, 0.0, 0.0]]}
    assert sanity.mirror_ego(sanity.mirror_ego(ego)) == ego
    m = sanity.mirror_ego(ego)
    assert m["command"] == RIGHT and m["velocity"] == [4.0, -0.3] and m["history"][0] == [-6.0, -0.2, -0.1]
    traj = rand_traj(random.Random(12))
    assert torch.equal(sanity.mirror_traj(sanity.mirror_traj(traj)), traj)
    # independent pinhole formulas agree for every rover camera and marker point (renderer vs NAVSIM nominal)
    for rover in registry.names():
        for cam, sc in zip(ms.rover_cams(rover), registry.get(rover).cams):
            for pt in sanity.MARKER_POINTS:
                a, b = sanity.renderer_pixel(cam, *pt), sanity.navsim_pixel(cam, sc, *pt)
                assert abs(a[0] - b[0]) < 1e-9 and abs(a[1] - b[1]) < 1e-9, (rover, cam.name, pt)
    # verdicts: an equivariant, command-following, camera-aware model passes everything
    def good(frames, e):
        return y_plan(2.0 * lr_signal(frames) + 3.0 * (e["command"][0] - e["command"][2]))

    frames = rand_frames("djepa", 2, seed=13)
    st = {"route_command": STRAIGHT, "lookahead_lateral_m": 0.0, "name": "straight"}
    ego0 = {"command": STRAIGHT, "velocity": [4.0, 0.0], "acceleration": [0.0, 0.0], "history": [[0.0, 0.0, 0.0]] * 4}
    run = sanity.Runner(FnAdapter(good))
    base, prov = run.plan(frames, ego0)
    assert sanity.t_determinism(run, frames, ego0, base, prov)["status"] == "pass"
    assert sanity.t_blank(run, frames, ego0, base)["status"] == "pass"
    assert sanity.t_mirror(run, frames, ego0, base)["status"] == "pass"
    assert sanity.t_straight(base, st)["status"] in ("pass", "warn")
    # a model that ignores cameras and mirror: warns on blank, mirror; ignores the command: warns on flip
    blind = sanity.Runner(FnAdapter(lambda f, e: y_plan(5.0)))
    base2, _ = blind.plan(frames, ego0)
    assert sanity.t_blank(blind, frames, ego0, base2)["status"] == "warn"
    mr = sanity.t_mirror(blind, frames, ego0, base2)
    assert mr["status"] == "warn" and mr["turns_same_way"] is True, mr
    # non-deterministic forward fails; a non-finite plan fails blank
    noisy = sanity.Runner(FnAdapter(lambda f, e: y_plan(1.0) + 1e-3 * torch.randn(1, 8, 3)))
    nb, npv = noisy.plan(frames, ego0)
    assert sanity.t_determinism(noisy, frames, ego0, nb, npv)["status"] == "fail"
    nan = sanity.Runner(FnAdapter(lambda f, e: torch.full((1, 8, 3), float("nan"))))
    assert sanity.t_blank(nan, frames, ego0, base)["status"] == "fail"
    assert sanity.worst_status(["pass", "warn", "info"]) == "warn" and sanity.worst_status(["pass", "fail"]) == "fail"


def test_sanity_rig_sensitivity_and_rig_variants():
    import adapters.ipad as ip

    default = ip.ipad_rig(768, 432, shape=(448, 768))
    assert torch.equal(default[0], ip.ipad_rig(768, 432, shape=(448, 768), rig="navsim")[0])
    zero_t = ip.ipad_rig(768, 432, shape=(448, 768), translation=(0.0, 0.0, 0.0))[0]
    ground = ip.ipad_rig(768, 432, shape=(448, 768), ego_origin_height=0.0)[0]
    assert not torch.equal(default[0], zero_t) and not torch.equal(default[0], ground)
    # f0 sees a lidar-frame point straight down its optical axis at the principal point
    yaw, pitch, t = ip.ipad_cam_poses()[1]
    y, p = math.radians(yaw), math.radians(pitch)
    pt = [t[0] + 10 * math.cos(p) * math.cos(y), t[1] + 10 * math.cos(p) * math.sin(y), t[2] - 10 * math.sin(p), 1.0]
    f0 = default[0][0, 1].double() @ torch.tensor(pt, dtype=torch.float64)
    assert abs(float(f0[0] / f0[2]) - 960 * 768 / 1920) < 1e-3 and abs(float(f0[1] / f0[2]) - 560 * 432 / 1080) < 1e-3
    adapter = make_adapter("ipad", Path(tempfile.gettempdir()))
    adapter.prepare_preprocess()
    adapter.forward = lambda inp: (y_plan(float(inp["lidar2img"].abs().sum()) % 7.0), {})
    frames = rand_frames("ipad", 1, seed=14)
    ego0 = {"command": STRAIGHT, "velocity": [4.0, 0.0], "acceleration": [0.0, 0.0], "history": [[0.0, 0.0, 0.0]] * 4}
    run = sanity.Runner(adapter)
    base, _ = run.plan(frames, ego0)
    res = sanity.t_rig_sensitivity(run, adapter, frames, ego0, base)
    keys = {"legacy_rig_t0_yaw_only", "navsim_rotations_translation_0", "navsim_rig_ego_origin_on_ground"}
    assert res["status"] == "info" and set(res) >= keys
    assert all(res[k]["max_pose_diff_m"] > 0 for k in keys)
    assert torch.equal(adapter.rig[0], default[0])  # the adapter's own rig is untouched by the probe

def test_sanity_end_to_end_standin():
    """MODE=sanity SANITY_STANDIN=1 through infer.main() with the real CPU renderer and the Hellas world."""
    old_job = infer.JOB
    with tempfile.TemporaryDirectory() as tmp, env(SANITY_STANDIN="1", MODE="sanity", ROVER="djepa"):
        infer.JOB = Path(tmp)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                infer.main()
        finally:
            infer.JOB = old_job
        res = json.loads((Path(tmp) / "out" / "sanity" / "djepa.json").read_text())
        assert not (Path(tmp) / "out" / "manifest.json").exists() and not (Path(tmp) / "out" / "trace.json").exists()
    assert res["plan_source"] == "standin" and res["summary"]["overall"] == "pass", res["summary"]
    assert list(res["states"]) == ["spawn_rest", "straight", "right_bend"]  # Hellas has no left bend
    assert res["max_left_lookahead_lateral_m"] < route.NAVSIM_COMMAND_LATERAL_M
    mk = res["tests"]["markers"]
    assert mk["visible_markers"] == 3 and mk["worst_err_px"] < 0.5, mk["worst_err_px"]
    assert res["env"]["torch"] == torch.__version__ and res["env"]["paid"] == 0
    assert res["states"]["right_bend"]["route_command"] == "right" and res["states"]["straight"]["route_command"] == "straight"


# ---------------------------------------------------------------- replay reproducibility

def test_replay_reproducible():
    """A lap through the adapter path logs full-precision provenance; replaying that log reproduces it exactly."""
    rng = random.Random(8)
    plans = [torch.tensor([[[1.0 * (k + 1) + rng.uniform(-0.2, 0.2), rng.uniform(-0.6, 0.6) * (k + 1) / 8,
                             rng.uniform(-0.15, 0.15)] for k in range(8)]], dtype=torch.float32) for _ in range(8)]

    class LapPlanner(replay.AdapterReplayPlanner):
        def __init__(self, cache):
            super().__init__("djepa", [{"raw_plan": p[0].tolist(), "provenance": {"raw": {"values": p.tolist()}}}
                                       for p in plans], cache)

    with env(SAME_START="1", STEPS="32", PLAN_HOLD="8"), tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / "trace.json").write_text(json.dumps({"world": "hellas", "dt": 0.5, "cars": {}}))
        with contextlib.redirect_stdout(io.StringIO()):
            infer.run_mars("djepa", cache=out / "cache", out=out, planner=LapPlanner(out / "cache"),
                           renderer=replay.DummyRenderer())
        log = json.loads((out / "mars_djepa.json").read_text())
        rows = json.loads((out / "trace.json").read_text())["cars"]["djepa"]
    assert len(rows) == 32 and len(log["calls"]) == 4 and all("provenance" in c for c in log["calls"])
    assert log["calls"][0]["provenance"]["inputs"]["image"]["shape"] == [1, 3, 2, 256, 512]
    for c, p in zip(log["calls"], plans):
        assert torch.equal(torch.tensor(c["provenance"]["raw"]["values"], dtype=torch.float32), p)
    res = replay.closed_replay(infer, "djepa", log, rows)
    assert res["rows_exact"] == 32 and res["max_pose_diff_m"] == 0.0 and res["world_plan_exact"] == 4, res
    assert res["_steps"] == log["steps"]


def straight_plan(rover: str) -> torch.Tensor:
    """4 m/s straight ahead in the rover's own raw layout (8 x 0.5 s, hydra_mdp's 40 x 0.1 s, tcp's 4 x 0.5 s x, y;
    vad's 6 x 0.5 s in the LiDAR frame: x right, y forward)."""
    p = registry.get(rover).plan
    if rover == "openpilot":  # supercombo plan means: (33, 15), x (m) in col 0 at T_IDXS, yaw col 11 = 0
        from adapters.openpilot import T_IDXS
        raw = torch.zeros(1, len(T_IDXS), 15)
        raw[0, :, 0] = torch.tensor([4.0 * float(t) for t in T_IDXS])
        return raw
    if rover in ("vad", "uniad", "law", "ssr", "sparsedrive", "diffusiondrive_nusc", "genad", "unidrivevla", "resworld", "uncad"):
        return torch.tensor([[[0.0, 4.0 * p.dt * (k + 1)] for k in range(p.poses)]], dtype=torch.float32)
    return torch.tensor([[[4.0 * p.dt * (k + 1), 0.0, 0.0][:len(p.fields)] for k in range(p.poses)]],
                        dtype=torch.float32)


def tcp_command_as_navsim(inputs) -> list[float]:
    """tcp's 6-way CARLA one-hot (state[3:9]) read back as NAVSIM (left, straight, right, unknown): LEFT -> left,
    RIGHT -> right, LANEFOLLOW -> straight (adapters/tcp.py maps straight and unknown to LANEFOLLOW)."""
    six = inputs["state"][0, 3:9].tolist()
    assert sum(six) == 1.0 and six[2] == six[4] == six[5] == 0.0, six
    return [six[0], six[3], six[1], 0.0]


def vad_command_as_navsim(inputs) -> list[float]:
    """vad's (Right, Left, Straight) index read back as NAVSIM: Right -> right, Left -> left, Straight -> straight."""
    # uniad: (Right 0, Left 1, Forward 2); law: "command" (the same VAD index)
    key = next(k for k in ("vad_command", "uniad_command", "command") if k in inputs)
    return {0: [0.0, 0.0, 1.0, 0.0], 1: [1.0, 0.0, 0.0, 0.0], 2: [0.0, 1.0, 0.0, 0.0]}[int(inputs[key][0])]


def batch2_command(rover, inputs):
    """The command each batch-2 adapter's preprocess really hands on, as the NAVSIM one-hot (None: not a batch-2 rover).
    argus_plus: logged only (its goal is the constant straight-ahead point); alpamayo*: the index behind the fixed nav text
    (alpamayo15 sends it only with ALPAMAYO_NAV=command); mirror_tied: status[:4]; simwam: state[4:8]."""
    if rover == "argus_plus":
        return inputs["command"][0, :4].tolist()
    if rover in ("alpamayo2_edge", "alpamayo15"):
        return [1.0 if i == inputs["command_index"] else 0.0 for i in range(4)]
    if rover in ("mirror_tied", "heading_mem_d1", "heading_mem_d1v3", "heading_mem_d1v31", "visual_b2", "visual_b2_mem", "visual_afp", "visual_pcr", "visual_scr", "visual_scr_cncb"):
        return inputs["status"][0, :4].tolist()
    if rover in ("simwam_waymo_rl", "simwam_waymo_il"):
        return inputs["state"][4:8].tolist()
    if rover == "wa_jepa":  # ego_status [1, 8] = command one-hot (4) + velocity (2) + acceleration (2)
        return inputs["ego_status"][0, :4].tolist()
    if rover == "da_wam":  # ego_status [1, 1, 11] = pose (3) + velocity (2) + acceleration (2) + command (4)
        return inputs["ego_status"][0, 0, 7:11].tolist()
    return None


def hold_env(rover: str) -> str:
    """PLAN_HOLD for the loop tests: the full plan (8 poses; tcp's plan is 4 poses = 2 s)."""
    p = registry.get(rover).plan
    return str(int(min(8, round(p.poses * p.dt / 0.5))))


def test_route_cmd_straight_flag():
    """ROUTE_CMD=straight: every model call of every rover gets STRAIGHT [0,1,0,0] through its own adapter preprocess;
    unset: the route rule, unchanged. Straight-mode outputs use the "<rover>_straight" tag."""
    straight = [0.0, 1.0, 0.0, 0.0]
    def command_in_inputs(rover, inputs):
        if batch2_command(rover, inputs) is not None:
            return batch2_command(rover, inputs)
        if rover == "djepa":
            return inputs["status"][0, :4].tolist()
        if rover in ("ltf", "recogdrive", "hydra_mdp", "diffusiondrive", "gtrs_dense", "prix", "gtrs_aug", "gtrs_dp", "ztrs", "drivesuprim", "simscale_dd", "vira", "veteranad", "simscale_gtrs", "simscale_ltf", "ltfv7",
                                   "sparsedrive_v2", "meanfuser", "beyonddrive", "worlddrive"):
            return inputs["status_feature"][0, :4].tolist()
        if rover in ("clapad", "openpilot"):  # their own command input, the NAVSIM one-hot (openpilot: logged; sent as a desire pulse only with OPENPILOT_DESIRE=command)
            return inputs["command"][0, :4].tolist()
        if rover in ("ego_mlp", "pwm"):  # velocity (2), acceleration (2), command (4)
            return inputs["ego_status"][0, 4:8].tolist()
        if rover in ("ipad", "drivor", "rapdino", "rapdino_waymo", "clover", "world4scorer", "chainflow_vla"):  # pose (3), velocity (2), acceleration (2), command (4)
            return inputs["ego_status"][0, 0, 7:11].tolist()
        if rover == "sgdrive":
            return list(inputs["ego"]["command"])
        if rover == "tcp":
            return tcp_command_as_navsim(inputs)
        if rover in ("vad", "uniad", "law", "ssr", "sparsedrive", "diffusiondrive_nusc", "genad", "unidrivevla", "resworld", "uncad"):
            return vad_command_as_navsim(inputs)
        raise AssertionError(rover)

    def lap(rover, route_cmd, out):
        seen = []

        class Recorder(replay.AdapterReplayPlanner):
            def __init__(self, cache):
                super().__init__(rover, [{"raw_plan": straight_plan(rover)[0].tolist()}] * 20, cache)
                real = self.adapter.preprocess

                def preprocess(frames, ego):
                    inputs = real(frames, ego)
                    if rover in ("dvgt2", "impromptu_vla"):  # command-free models: the command fed to the adapter (never read by the model)
                        seen.append(list(ego["command"]))
                    else:
                        seen.append(command_in_inputs(rover, inputs))
                    return inputs

                self.adapter.preprocess = preprocess

        with env(SAME_START="1", STEPS="24", PLAN_HOLD=hold_env(rover), ROUTE_CMD=route_cmd):
            with contextlib.redirect_stdout(io.StringIO()):
                res = infer.run_mars(rover, cache=out / "cache", out=out, planner=Recorder(out / "cache"),
                                     renderer=replay.DummyRenderer())
        return seen, res

    with env(ROUTE_CMD=None):
        assert route.route_cmd_mode() == "route"
    with env(ROUTE_CMD="straight"):
        assert route.route_cmd_mode() == "straight"
    for bad in ("left", "fixed"):
        with env(ROUTE_CMD=bad):
            try:
                route.route_cmd_mode()
            except SystemExit:
                pass
            else:
                raise AssertionError(f"ROUTE_CMD={bad} accepted")

    for rover in registry.names():
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            base, _ = lap(rover, None, out)
            (out / "mars_sentinel.json").write_text("x")
            fixed, res = lap(rover, "straight", out)
        n_calls = 24 // int(hold_env(rover))
        assert len(base) == n_calls and len(fixed) == n_calls, (rover, len(base), len(fixed))
        assert all(c == straight for c in fixed), (rover, fixed)
        # the default (route rule) at the same-start spawn is RIGHT, so the flag really changes something
        assert base[0] == [0.0, 0.0, 1.0, 0.0], (rover, base)
        tag = f"{rover}_straight"
        assert res["route_cmd_mode"] == "straight" and res["output_tag"] == tag, res.get("route_cmd_mode")
        assert res["commands_fed"] == [straight] * n_calls, res["commands_fed"]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            lap(rover, None, out)
            default_files = sorted(p.name for p in out.glob("mars_*.json"))
            default_cars = sorted(json.loads((out / "trace.json").read_text())["cars"])
            default_log = json.loads((out / f"mars_{rover}.json").read_text())
            lap(rover, "straight", out)
            both_files = sorted(p.name for p in out.glob("mars_*.json"))
            both_cars = sorted(json.loads((out / "trace.json").read_text())["cars"])
            slog = json.loads((out / f"mars_{tag}.json").read_text())
        assert default_files == [f"mars_{rover}.json"] and default_cars == [rover]
        assert both_files == sorted([f"mars_{rover}.json", f"mars_{tag}.json"]) and both_cars == sorted([rover, tag])
        assert "route_cmd_mode" not in default_log and all("command_fed" not in c for c in default_log["calls"])
        assert slog["route_cmd_mode"] == "straight"
        assert [c["command_fed"] for c in slog["calls"]] == [straight] * n_calls
        assert all(c["ego"]["command"] == straight for c in slog["calls"])
        assert all(("target_point" in c["ego"]) == (rover == "tcp") for c in slog["calls"]), rover
        assert all(("can_bus_frames" in c["ego"]) == (rover in ("vad", "uniad", "ssr", "sparsedrive", "diffusiondrive_nusc", "genad", "heading_mem_d1", "heading_mem_d1v3", "heading_mem_d1v31", "impromptu_vla", "unidrivevla", "resworld", "uncad")) for c in slog["calls"]), rover
        assert slog["call0_command"] == straight
    print("  route_cmd: straight flag feeds STRAIGHT to all adapters; default unchanged; separate output names")


def test_route_cmd_turn_profile():
    """ROUTE_CMD=turn: turn-level command from the centreline heading change over 30 m (threshold 8 deg), independent of
    the ego's lateral offset and heading; Hellas profile = 5 long RIGHT/STRAIGHT segments; separate "_turn" outputs."""
    left, straight, right = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]
    with env(ROUTE_CMD="turn"):
        assert route.route_cmd_mode() == "turn"
    world = ms.World()
    start = ms.Car.spawn(world, "ltf")
    i0 = world.project_index(start.x, start.z)
    n = world.n

    def at(i, lat=0.0, yaw=0.0):
        lx, lz = float(world.s["lx"][i]), float(world.s["lz"][i])
        return types.SimpleNamespace(x=float(world.s["x"][i]) + lat * lx, z=float(world.s["z"][i]) + lat * lz, yaw=yaw)

    cmds, changes = [], []
    for k in range(n):
        i = (i0 + k) % n
        c = route.turn_command(world, at(i))
        cmds.append(route.navsim4_name(c))
        changes.append(route.turn_heading_change_deg(world, at(i)))
        for lat in (-6.0, -3.0, 3.0, 6.0):
            for yaw in (0.0, 0.6, -0.6, 2.5):
                assert route.turn_command(world, at(i, lat, yaw)) == c, (k, lat, yaw)
    # the Hellas loop turns right everywhere: total heading change -360 deg, so no LEFT anywhere
    assert sum(changes) < 0 and left not in [route.turn_command(world, at((i0 + k) % n)) for k in range(n)]
    segs = []
    for k, c in enumerate(cmds):
        if not segs or segs[-1][0] != c:
            segs.append([c, 2.0 * k])
        segs[-1].append(2.0 * k)
    assert [g[0] for g in segs] == ["right", "straight", "right", "straight", "right"], segs
    bounds = [g[1] for g in segs[1:]]
    assert bounds == [98.0, 264.0, 574.0, 738.0], bounds
    lengths = [b - a for a, b in zip([0.0] + bounds, bounds + [world.length])]
    assert min(lengths) > 90.0, lengths  # no short flip-flops, so no hysteresis needed

    # through the lap loop: the adapter receives the turn command, outputs use the _turn tag, logged per call
    for rover in registry.names():
        seen = []

        class Recorder(replay.AdapterReplayPlanner):
            def __init__(self, cache):
                super().__init__(rover, [{"raw_plan": straight_plan(rover)[0].tolist()}] * 20, cache)
                real = self.adapter.preprocess

                def preprocess(frames, ego):
                    inputs = real(frames, ego)
                    if rover in ("dvgt2", "impromptu_vla"):  # command-free models: the command fed to the adapter (never read by the model)
                        seen.append(list(ego["command"]))
                    elif batch2_command(rover, inputs) is not None:
                        seen.append(batch2_command(rover, inputs))
                    elif rover == "djepa":
                        seen.append(inputs["status"][0, :4].tolist())
                    elif rover in ("ltf", "recogdrive", "hydra_mdp", "diffusiondrive", "gtrs_dense", "prix", "gtrs_aug", "gtrs_dp", "ztrs", "drivesuprim", "simscale_dd", "vira", "veteranad", "simscale_gtrs", "simscale_ltf", "ltfv7",
                                   "sparsedrive_v2", "meanfuser", "beyonddrive", "worlddrive"):
                        seen.append(inputs["status_feature"][0, :4].tolist())
                    elif rover in ("clapad", "openpilot"):
                        seen.append(inputs["command"][0, :4].tolist())
                    elif rover in ("ego_mlp", "pwm"):
                        seen.append(inputs["ego_status"][0, 4:8].tolist())
                    elif rover in ("ipad", "drivor", "rapdino", "rapdino_waymo", "clover", "world4scorer", "chainflow_vla"):
                        seen.append(inputs["ego_status"][0, 0, 7:11].tolist())
                    elif rover == "tcp":
                        seen.append(tcp_command_as_navsim(inputs))
                    elif rover in ("vad", "uniad", "law", "ssr", "sparsedrive", "diffusiondrive_nusc", "genad", "unidrivevla", "resworld", "uncad"):
                        seen.append(vad_command_as_navsim(inputs))
                    else:
                        seen.append(list(inputs["ego"]["command"]))
                    return inputs

                self.adapter.preprocess = preprocess

        n_calls = 24 // int(hold_env(rover))
        with tempfile.TemporaryDirectory() as tmp, env(SAME_START="1", STEPS="24", PLAN_HOLD=hold_env(rover),
                                                       ROUTE_CMD="turn"):
            out = Path(tmp)
            with contextlib.redirect_stdout(io.StringIO()):
                res = infer.run_mars(rover, cache=out / "cache", out=out, planner=Recorder(out / "cache"),
                                     renderer=replay.DummyRenderer())
            tag = f"{rover}_turn"
            assert sorted(p.name for p in out.glob("mars_*.json")) == [f"mars_{tag}.json"]
            assert sorted(json.loads((out / "trace.json").read_text())["cars"]) == [tag]
            log = json.loads((out / f"mars_{tag}.json").read_text())
        assert len(seen) == n_calls and all(c == right for c in seen), (rover, seen)  # spawn: right bend ahead
        assert res["route_cmd_mode"] == "turn" and res["output_tag"] == tag
        assert res["commands_fed"] == [right] * n_calls and log["route_cmd_mode"] == "turn"
        assert [c["command_fed"] for c in log["calls"]] == [right] * n_calls
    print("  route_cmd turn: 30 m / 8 deg, 5 segments, lateral/heading independent, _turn outputs")


def main() -> None:
    tests = [test_frame_conventions, test_command_mapping, test_plan_resampling, test_provenance,
             test_registry_matches_old, test_ipad_rig_navsim, test_ltf_cams_and_spawn,
             test_ltf_preprocess_equals_official, test_adapter_preprocess_equals_old, test_single_dispatch,
             test_replay_reproducible, test_sanity_helpers_and_verdicts, test_sanity_rig_sensitivity_and_rig_variants,
             test_route_cmd_straight_flag, test_route_cmd_turn_profile,
             test_sanity_end_to_end_standin]
    for t in tests:
        t()
        print(f"OK {t.__name__}")
    print(f"OK {len(tests)} tests")


if __name__ == "__main__":
    main()
