#!/usr/bin/env python3
"""One place that says what each rover is. Data only: no torch, no model code (download_weights.sh calls this).

Every per-rover fact the job used to hard-code in several files lives here:
  repo + pinned SHA, weight files (+ known sha256), adapter class, camera rig, NAVSIM history frames, spawn slot,
  route-command kind and plan layout, and the MODE=single input text.
infer.py, mars_scene.py, adapters/ and download_weights.sh read it. A new model is a new entry plus an adapter.

  python3 gpu_jobs/mars-three/registry.py names              # djepa ipad sgdrive ltf recogdrive hydra_mdp diffusiondrive tcp vad uniad gtrs_dense ego_mlp prix drivor gtrs_aug gtrs_dp
  python3 gpu_jobs/mars-three/registry.py expect ROVER|all    # weight paths that must exist (relative to cache/weights)
  python3 gpu_jobs/mars-three/registry.py known               # path<TAB>sha256 of every pinned digest
  python3 gpu_jobs/mars-three/registry.py fetch ROVER|all     # one download line per weight source (see download_weights.sh)
  python3 gpu_jobs/mars-three/registry.py addons              # weight sets that are no rover (toad), for ROVER=<addon>
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field


@dataclass(frozen=True)
class CamSpec:
    """A rover camera as mars_scene.navsim_cam builds it: NAVSIM-like 1920x1080 (f=1545 px, principal point 960,560),
    cropped then resized to width x height; yaw left-positive about body up; forward/up in metres on the body (up is
    above the ground under the car pose). pitch_deg is down-positive about the camera's own right axis (applied after
    yaw); left is a lateral offset in metres. pitch_deg=0 and left=0 render exactly as before they existed.
    crop_left/crop_right cut 1920-wide columns like crop_top/crop_bottom cut rows (0 = unchanged).
    fov_deg > 0 replaces the NAVSIM intrinsics with a CARLA camera: width x height rendered natively, horizontal FOV
    fov_deg, square pixels, principal point at the image centre (CARLA's K: f = width / (2 tan(fov / 2)),
    c = (width / 2, height / 2)); the crops must then be 0 (the adapter crops, as the model's own code does).
    intrinsics = (fx, fy, cx, cy) replaces both with an explicit pinhole at width x height (nuScenes cameras, vad);
    the crops must be 0 and fov_deg 0."""
    name: str
    width: int
    height: int
    crop_top: int = 0
    crop_bottom: int = 0
    yaw_deg: float = 0.0
    forward: float = 0.0
    up: float = 1.45
    pitch_deg: float = 0.0
    left: float = 0.0
    crop_left: int = 0
    crop_right: int = 0
    fov_deg: float = 0.0
    intrinsics: tuple[float, ...] = ()  # (fx, fy, cx, cy) in output pixels at width x height; rendered natively, no crops


# ---------------------------------------------------------------- NAVSIM camera rig
# Source: official OpenScene v1.1 metadata on Hugging Face (OpenDriveLab/OpenScene, which NAVSIM loads):
#   openscene-v1.1/openscene_metadata_private_test_e2e.tgz (sha256 f208b011...c011, = LFS oid; 8000 frames, 2000 logs)
#   cross-checked on openscene_metadata_mini.tgz (64 logs, 13 vehicles, 5213 sampled frames): medians agree to
#   <=4 mm and <=0.7 deg (largest: R0 pitch 0.41 vs -0.21 deg, F0 yaw -0.02 vs -0.15 deg).
# Per frame, cams[CAM_*].sensor2lidar_{translation,rotation}; lidar2ego is identity/zero in every frame, so these
# are camera poses in the NAVSIM ego frame. Ego frame = centre of the rear axle, x forward, y left, z up
# (NAVSIM issue #16, D. Dauner). The table holds per-camera medians over the 8000 frames; spread p5..p95 is
# about +-4 cm and +-2 deg. Roll (<1 deg) is ignored. They match the NuPlanQA sample (F0 1.6425,-0.026,1.5227).
# Intrinsics: [fx, cx, fy, cy] = [1545, 960, 1545, 560] on 1920x1080 in 7980/8000 frames (= navsim_cam).
#   name     forward  left    up(ego) yaw_deg(left+) pitch_deg(down+)
NAVSIM_RIG = {
    "cam_f0": (1.656, -0.012, 1.523, -0.02, 1.45),
    "cam_l0": (1.641, 0.146, 1.521, 54.90, 0.84),
    "cam_r0": (1.626, -0.162, 1.525, -55.46, 0.41),
    "cam_b0": (-0.487, 0.012, 1.478, 179.79, 0.04),
    # Back-left / back-right (GTRS-DP's rear stitch l2 | b0 | r2). Same private_test_e2e medians over the 8000 frames
    # (mini, 64 logs, agrees to <=3 mm and <=0.1 deg on position/yaw, 0.13 deg on pitch); intrinsics identical to the rest.
    "cam_l2": (-0.486, 0.543, 1.387, 140.86, 0.87),
    "cam_r2": (-0.497, -0.514, 1.391, -141.31, 0.93),
    # Side cameras used by the trajectory-aware VLM planner's panorama rear row (R1, B0, L1). Same
    # private_test_e2e medians over the 8000 frames; pitch is down-positive.
    "cam_l1": (1.299, 0.650, 1.407, 111.50, 1.15),
    "cam_r1": (1.269, -0.640, 1.414, -111.85, 1.04),
}
# Height of the ego origin (rear-axle centre) above the ground. Not in the metadata directly: estimated as minus the
# median bottom z of annotated vehicle boxes within 20 m (gt_boxes z - h/2, mini split, n=29425): -0.348 m
# (p10..p90 -0.51..-0.24). That fits a rear-axle centre at wheel-radius height on the Pacifica. Medium confidence;
# the renderer puts cameras at NAVSIM up + this, and the model-side lidar frame is this far above the ground.
NAVSIM_EGO_ORIGIN_HEIGHT = 0.35


def navsim_rig_cam(name: str, width: int, height: int, **kw) -> CamSpec:
    """CamSpec at the real NAVSIM pose of `name` (NAVSIM_RIG), with up measured from the ground."""
    fwd, left, up, yaw, pitch = NAVSIM_RIG[name]
    return CamSpec(name, width, height, yaw_deg=yaw, forward=fwd, up=up + NAVSIM_EGO_ORIGIN_HEIGHT, pitch_deg=pitch,
                   left=left, **kw)


# ---------------------------------------------------------------- nuScenes camera rig (vad)
# Source: a real nuScenes keyframe, the calibration in open-mmlab/mmdetection3d tests/data/nuscenes/nus_info.pkl
# (sample fd8420396768425eabec9bdddf7e64b6, log n015-2018-08-02-17-16-37+0800; the n015 car's calibrated_sensor
# records, CAM_FRONT translation 1.70079, 0.01595, 1.51096 as in the nuScenes devkit issue #691 printout). nuScenes ego
# frame = centre of the rear axle projected to the ground, x forward, y left, z up, so "up" is the height above the
# ground directly. Rotations from cam2ego: yaw (left+) and pitch (down+) of the optical axis; roll is ignored (all six
# |roll| < 0.7 deg). Intrinsics [fx, fy, cx, cy] on the native 1600x900 image.
#   name (VAD/nuScenes order)    ours     forward  left    up      yaw_deg  pitch_deg  fx        fy        cx       cy
NUSCENES_RIG = {
    "CAM_FRONT":       ("cam_f0", 1.7008, 0.0159, 1.5110, 0.325, 0.323, 1266.417, 1266.417, 816.267, 491.507),
    "CAM_FRONT_RIGHT": ("cam_r0", 1.5508, -0.4934, 1.4957, -56.397, 0.782, 1260.847, 1260.847, 807.968, 495.334),
    "CAM_FRONT_LEFT":  ("cam_l0", 1.5239, 0.4946, 1.5093, 55.161, -0.140, 1272.598, 1272.598, 826.615, 479.752),
    "CAM_BACK":        ("cam_b0", 0.0283, 0.0035, 1.5791, 179.857, -0.959, 809.221, 809.221, 829.220, 481.778),
    "CAM_BACK_LEFT":   ("cam_l2", 1.0357, 0.4848, 1.5910, 108.597, 0.917, 1256.741, 1256.741, 792.113, 492.776),
    "CAM_BACK_RIGHT":  ("cam_r2", 1.0149, -0.4806, 1.5624, -110.789, 0.932, 1259.514, 1259.514, 807.253, 501.196),
}
# LIDAR_TOP -> ego of the same sample (VAD's BEV, boxes and plan are in this LiDAR frame: x right, y forward, z up)
NUSCENES_LIDAR2EGO = ((0.002033, 0.999704, 0.024242, 0.943713),
                      (-0.999981, 0.002176, -0.005849, 0.0),
                      (-0.0059, -0.024229, 0.999689, 1.84023),
                      (0.0, 0.0, 0.0, 1.0))


def nuscenes_rig_cam(channel: str, scale: float) -> CamSpec:
    """CamSpec at the real nuScenes pose of `channel`, rendered at scale x 1600x900 with the intrinsics scaled the same
    way (= mmcv RandomScaleImageMultiViewImage on the lidar2img and the image)."""
    name, fwd, left, up, yaw, pitch, fx, fy, cx, cy = NUSCENES_RIG[channel]
    w, h = int(1600 * scale), int(900 * scale)
    return CamSpec(name, w, h, yaw_deg=yaw, forward=fwd, up=up, pitch_deg=pitch, left=left,
                   intrinsics=(fx * scale, fy * scale, cx * scale, cy * scale))


def nuscenes_rig_crop_cam(channel: str, scale: float, width: int, height: int, crop_top: int, crop_left: int = 0) -> CamSpec:
    """CamSpec at the real nuScenes pose of `channel`, rendered as the PIL resize (x scale) + crop of a 1600x900 image:
    K x scale, then the principal point shifted by (crop_left, crop_top) (SparseDrive / UniDriveVLA test ResizeCropFlipImage)."""
    name, fwd, left, up, yaw, pitch, fx, fy, cx, cy = NUSCENES_RIG[channel]
    return CamSpec(name, width, height, yaw_deg=yaw, forward=fwd, up=up, pitch_deg=pitch, left=left,
                   intrinsics=(fx * scale, fy * scale, cx * scale - crop_left, cy * scale - crop_top))


@dataclass(frozen=True)
class WeightSource:
    """kind 'hf': `hf download repo files --repo-type repo_type --local-dir cache/weights/<subdir>`.
    kind 'gdrive_folder': `gdown --folder <url> -O cache/weights/<subdir>` unless `sentinel` is already non-empty.
    kind 'gdrive_file': `gdown <url> -O cache/weights/<subdir>/<files[0]>` unless that file is already non-empty.
    kind 'url_file': `curl -fL --retry 3 <url> -o cache/weights/<subdir>/<files[0]>` unless that file is already
    non-empty (a public https file, e.g. a GitHub release asset)."""
    kind: str
    subdir: str
    files: tuple[str, ...]
    repo: str = ""
    repo_type: str = "model"
    url: str = ""
    sentinel: str = ""
    known_sha256: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class PlanSpec:
    """What the model's planner returns: `poses` poses `dt` seconds apart (first one at dt), in `frame`, with `fields`.
    fields "xyh" = x, y and heading from the model; "xy" = positions only (the adapter adds a path-tangent heading,
    plan.derive_heading, marked heading_source='derived_tangent')."""
    frame: str = "navsim_ego"  # x forward, y left, heading left-positive (radians), metres
    poses: int = 8
    dt: float = 0.5
    fields: str = "xyh"


@dataclass(frozen=True)
class RoverSpec:
    name: str
    adapter: str                     # "module:Class" under gpu_jobs/mars-three
    repo: str
    repo_sha: str
    weights: tuple[WeightSource, ...]
    cams: tuple[CamSpec, ...]
    history_frames: int              # NAVSIM frames the model reads (0.5 s apart, current last)
    spawn_back: float                # metres before the finish posts in the baked slot (plant.ts spawnCars, 3 rovers: all 16 m, lat 0)
    route: str = "navsim4"           # route.py command kind
    plan: PlanSpec = field(default_factory=PlanSpec)
    single_input: str = ""           # MODE=single input description (kept for the manifest)
    lidar: str = ""                  # "" = cameras only; "navsim_merged" = lidar.py's ray-cast NAVSIM merged LiDAR
    route_target: str = ""           # "" = none; "carla" = the model reads ego["target_point"] (route.carla_target_point)
    ego_can_bus: bool = False        # True = ego["can_bus_frames"]: pose + motion per history frame (vad's nuScenes CAN bus)
    # SETUP=v2 only (setup_v2.py, fix 3): cameras that replace `cams` under v2; () = the same cams in v1 and v2.
    # djepa and sgdrive: cam_f0 at the real NAVSIM rig (navsim_rig_cam) like every other NAVSIM rover, instead of the
    # legacy forward 1.05 / up 1.45 / pitch 0 pose. Same size and crops, so the adapters see the same image layout.
    cams_v2: tuple[CamSpec, ...] = ()
    # Streaming models (openpilot): > 0 = the adapter steps at this camera rate, so infer.py hands it every frame at
    # sub_hz rendered since the previous call (history = those frames, oldest first, the current one last) instead of
    # history_frames NAVSIM frames. 0 (every other rover) = this field changes nothing.
    sub_hz: int = 0


ROVERS: dict[str, RoverSpec] = {
    "djepa": RoverSpec(
        name="djepa",
        adapter="adapters.djepa:DjepaAdapter",
        repo="https://github.com/linhanwang/Drive-JEPA.git",
        repo_sha="548bb8215e3aae18e162a0f12f1ba83b4d3eb57e",
        weights=(WeightSource(kind="hf", subdir="djepa", repo="LinhanWang/Drive-JEPA", repo_type="dataset",
                              files=("drive_jepa_perception_free_agent_vitl.ckpt", "vitl_merge_3dataset_e50.pt")),),
        # drive_jepa_features: cam_f0.image[28:-28] -> cv2.resize (512, 256); current and previous frame
        cams=(CamSpec("cam_f0", 512, 256, crop_top=28, crop_bottom=28, forward=1.05),),
        cams_v2=(navsim_rig_cam("cam_f0", 512, 256, crop_top=28, crop_bottom=28),),
        history_frames=2,
        spawn_back=16.0,
    ),
    "ipad": RoverSpec(
        name="ipad",
        adapter="adapters.ipad:IpadAdapter",
        repo="https://github.com/Kguo-cs/iPad.git",
        repo_sha="78f990a20cf07d4eebe301399c1161ce7fdb4b59",
        weights=(WeightSource(kind="gdrive_folder", subdir="ipad", files=("navsim.ckpt",),
                              url="https://drive.google.com/drive/folders/1b8HwN4v4mpM-3T7bUYPwvA9jaMTHCEAu",
                              sentinel="navsim.ckpt",
                              # Known digest (from Kaggle weights.json, 74b6c90). A gdown quota page would not match.
                              known_sha256=(("navsim.ckpt",
                                             "aa0c6eb493c9641070829732df51da0ecfc7ace0b0dc974682f241d2594db82d"),)),),
        # pad bev_feature_build: cam_b0, cam_f0, cam_l0, cam_r0 at 1920x1080, RandomScale 0.4 -> 768x432 (pad to 448).
        # Rendered and fed to the model (adapters/ipad.py ipad_rig) at the real NAVSIM rig (NAVSIM_RIG above).
        cams=tuple(navsim_rig_cam(n, 768, 432) for n in ("cam_b0", "cam_f0", "cam_l0", "cam_r0")),
        history_frames=1,
        spawn_back=16.0,
        single_input="",
    ),
    "sgdrive": RoverSpec(
        name="sgdrive",
        adapter="adapters.sgdrive:SgdriveAdapter",
        repo="https://github.com/LogosIntelligenceLab/SGDrive.git",
        repo_sha="d25cdce3f12e2dc8828d5db6a6add2f5dcad87f8",
        # SII-Whaleice/SGDrive is public (not gated, checked 2026-12-05). Inference needs the stage-1 VLM dir and the
        # final RL planner; stage2_h20_171.ckpt is not used.
        weights=(WeightSource(kind="hf", subdir="sgdrive", repo="SII-Whaleice/SGDrive",
                              files=("stage1/model.safetensors", "stage1/config.json", "stage1/tokenizer_config.json",
                                     "stage1/vocab.json", "stage1/merges.txt", "stage1/added_tokens.json",
                                     "stage1/special_tokens_map.json", "stage1/generation_config.json",
                                     "stage3_rl.ckpt"),
                              # LFS sha256 from the Hugging Face API for SII-Whaleice/SGDrive (main)
                              known_sha256=(("stage1/model.safetensors",
                                             "0a483311eff40bd6f058c0d6c8d84f467d0faec31f1d2581e03f08f891c5a00f"),
                                            ("stage3_rl.ckpt",
                                             "028f1e0ba974a890214e3a820790fbb4ac2ebe304f989f14553aacbc6f6cfe98"))),),
        # sgdrive_features: cam_f0 1920x1080 file per history frame -> internvl load_image. Rendered at half size and
        # upsampled to 1920x1080 (InternVL tiles at 448 px, so detail above 960x540 never reaches the model).
        cams=(CamSpec("cam_f0", 960, 540, forward=1.05),),
        cams_v2=(navsim_rig_cam("cam_f0", 960, 540),),
        history_frames=4,
        spawn_back=16.0,
    ),
    # Latent TransFuser (LTF): TransFuser with a learned latent in place of the LiDAR BEV, camera only. Official
    # NAVSIM baseline checkpoint (autonomousvision/navsim_baselines, released with NAVSIM v1.1 on 2024-09-03; the
    # checkpoint's ModelCheckpoint path says training_ltf_agent/2024.08.26, epoch 99, step 88700, PL 2.2.1). Code: the
    # devkit-v1.1 tag (0811876c), TransfuserConfig defaults + latent=True (docs/agents.md: agent.config.latent=True).
    "ltf": RoverSpec(
        name="ltf",
        adapter="adapters.ltf:LtfAdapter",
        repo="https://github.com/autonomousvision/navsim.git",
        repo_sha="0811876c274e8b058ab2be9b3dcd4d37bd23f177",
        weights=(WeightSource(kind="hf", subdir="ltf", repo="autonomousvision/navsim_baselines",
                              files=("ltf/ltf_seed_0.ckpt",),
                              # LFS sha256 from the Hugging Face API (main a0680685), verified on a full download
                              known_sha256=(("ltf/ltf_seed_0.ckpt",
                                             "d08e97ba6beb937412697d619171553041622859e026a06935a2e0e118e6309d"),)),),
        # TransfuserFeatureBuilder._get_camera_feature: l0[28:-28, 416:-416], f0[28:-28], r0[28:-28, 416:-416],
        # concatenated (4096x1024) -> cv2.resize (1024, 256). Each camera is rendered directly at its share of the
        # 1024x256 stitch (l0 272, f0 480, r0 272 wide; all 4x down), at the real NAVSIM rig (NAVSIM_RIG).
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        # Not in plant.ts's three-car grid (no baked hellas.json slot): mars_scene.spawn_fields puts it on the
        # centreline 16 m before the finish posts, the same pose as SAME_START=1 (and as the three baked slots).
        spawn_back=16.0,
    ),
    # ReCogDrive-2B-RL (xiaomi-research/recogdrive, ICLR 2026; arXiv 2506.08052): ReCogDrive-VLM-2B (InternVL3-2B,
    # driving-pretrained) + the DiffGRPO diffusion planner, NAVSIM v1 PDMS 90.8. Both HF repos are public, Apache-2.0,
    # not gated (checked 2026-12-08). VLM revision 16873acc (2,088,982,016 BF16 params, 4.18 GB), planner revision
    # 7346ede7 (550 MB: 34.3M planner + the GRPO reference policy). Every file's sha256 is pinned, so a changed
    # remote-code .py fails the download check.
    "recogdrive": RoverSpec(
        name="recogdrive",
        adapter="adapters.recogdrive:RecogdriveAdapter",
        repo="https://github.com/xiaomi-research/recogdrive.git",
        repo_sha="cdf669afb02f0e04dd9c089f4ef5cf4c8d572842",
        weights=(WeightSource(kind="hf", subdir="recogdrive/vlm", repo="owl10/ReCogDrive-VLM-2B",
                              files=("model.safetensors", "config.json", "configuration_intern_vit.py",
                                     "configuration_internvl_chat.py", "conversation.py", "modeling_intern_vit.py",
                                     "modeling_internvl_chat.py", "tokenizer_config.json", "vocab.json", "merges.txt",
                                     "added_tokens.json", "special_tokens_map.json", "generation_config.json"),
                              # model.safetensors: LFS sha256 from the HF API; the rest: files at revision 16873acc
                              known_sha256=(
                                  ("model.safetensors", "79fb39297e322cd2d3dc68d4f23b86ff85806b336a4d5d0ed5db9b66e4034a3c"),
                                  ("config.json", "6c7249180e5312db63e2279d06232a920f077157d56491bb59de319ed37c8656"),
                                  ("configuration_intern_vit.py",
                                   "22dd687a5f142985407675fc6b1dc688c2ded93e54192543ecf28ef495a6efa8"),
                                  ("configuration_internvl_chat.py",
                                   "6524e6deae6c318543d1022a599f011120f5a970eaa25f1118e7f5d0e346710c"),
                                  ("conversation.py", "b1b9f280e9cb9211e519e2b8071002b57cc742aadb2f49b05fa674ee3c7d83ee"),
                                  ("modeling_intern_vit.py",
                                   "1978e330ea5533dda4d1379096aded271fc741347fc48cb4924846b56a2a6a4b"),
                                  ("modeling_internvl_chat.py",
                                   "5d8f26ccfeb8434c0bcc295050725add4b2f2b0ffb4d1ab550c877a648386597"),
                                  ("tokenizer_config.json",
                                   "23c362651f75758f131d4798dd8fe3afe2c376063f5c514c5df46c20919db82c"),
                                  ("vocab.json", "87a257b04b17642a0688c98cd1df89c398bda4fee532d6f88b38a659ecb4ac8d"),
                                  ("merges.txt", "455e0caaa06abffc663e9282dfe71dde07fd1991eaf24146bf08793c4dba4497"),
                                  ("added_tokens.json", "f2008ed2a42163fdfe6e1942bf8d1e901bb877384c5ad740a8ab7f31f857e91e"),
                                  ("special_tokens_map.json",
                                   "1f6bc2d8338493b8e0ad8da35655b592c0bc6d41e1deae60f3c57f21599045f2"),
                                  ("generation_config.json",
                                   "69d76e6b0a3b31f0de871f8f5b968957e0532fd9b17214aabf151da4bdbe1804"))),
                 WeightSource(kind="hf", subdir="recogdrive", repo="owl10/ReCogDrive-2B-RL",
                              files=("ReCogDrive_Diffusion_Planner_2B_RL.ckpt",),
                              # LFS sha256 from the HF API, verified on a full download (2026-12-08)
                              known_sha256=(("ReCogDrive_Diffusion_Planner_2B_RL.ckpt",
                                             "23fb949b10387efeff87e093703d5faf41b61b9e5ead16d4076661e3c7c08a20"),))),
        # recogdrive_features (cam_type=single): cameras[-1].cam_f0 1920x1080 file -> internvl load_image (448 tiles,
        # max 12: 16:9 gives 4x2 tiles of a 1792x896 resize + a thumbnail). Rendered natively at 1920x1080 (the tiles
        # keep detail up to 1792 px, so a half-size render would lose it) at the real NAVSIM cam_f0 pose.
        cams=(navsim_rig_cam("cam_f0", 1920, 1080),),
        history_frames=1,  # only cameras[-1] is read; the 4 history poses come from ego status
        # No baked hellas.json slot: starts on the centreline 16 m before the finish posts (= SAME_START=1), like ltf.
        spawn_back=16.0,
    ),
    # Hydra-MDP (img only), the official NVlabs release inside NVlabs/GTRS (Apache-2.0; NVlabs/Hydra-MDP has only a
    # README). Checkpoint hydra_mdp_vov.ckpt from HF Zzxxxxxxxx/gtrs (linked from the GTRS README; revision ee629749,
    # 953 MB, no licence on the HF card): V2-99 backbone, 16384-trajectory vocabulary, NAVSIM v2 sub-score heads,
    # README EPDMS 37.5 (navhard). epoch 19, step 3920, 83.0M FP32 params, 797 tensors. Camera only (lidar_pc=[]).
    # Not stepankonev/Hydra-MDP: a third-party re-implementation whose HF repo is missing/private (plan file).
    "hydra_mdp": RoverSpec(
        name="hydra_mdp",
        adapter="adapters.hydra_mdp:HydraMdpAdapter",
        repo="https://github.com/NVlabs/GTRS.git",
        repo_sha="92a740def80610e4096962d25cc837b21e72ef78",
        weights=(WeightSource(kind="hf", subdir="hydra_mdp", repo="Zzxxxxxxxx/gtrs",
                              files=("hydra_mdp_vov.ckpt",),
                              # LFS sha256 from the HF API (revision ee629749), verified on a full download
                              known_sha256=(("hydra_mdp_vov.ckpt",
                                             "118a158bd5831b482e72591664021b3961362d240c4081583240888833473e1e"),)),),
        # HydraFeatureBuilder._get_camera_feature: l0[28:-28, 416:-416], f0[28:-28], r0[28:-28, 416:-416],
        # concatenated (4096x1024) -> cv2.resize (2048, 512). Each camera is rendered directly at its share of the
        # 2048x512 stitch (l0 544, f0 960, r0 544 wide; all 2x down), at the real NAVSIM rig (NAVSIM_RIG).
        cams=(navsim_rig_cam("cam_l0", 544, 512, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 960, 512, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 544, 512, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,  # the builder stacks 2 frames, HydraModel.forward reads camera_feature[-1] only
        spawn_back=16.0,  # no baked hellas.json slot, like ltf
        # vocab trajectories: 40 poses, 0.1 s apart (TrajectorySampling(time_horizon=4, interval_length=0.1))
        plan=PlanSpec(poses=40, dt=0.1),
    ),
    # DiffusionDrive (hustvl/DiffusionDrive, CVPR 2025; MIT code): TransFuser camera + LiDAR backbone (latent=False)
    # + truncated-diffusion head (20 anchors, 2 DDIM steps), NAVSIM navtest PDMS 88.1 (README). HF hustvl/DiffusionDrive
    # revision 8e3cc29c, not gated; the HF card says "Non-commercial license". 60.7M params, 763 tensors, epoch 99,
    # step 16700. The LiDAR is required (no lidar_latent): lidar.py ray-casts the five NAVSIM LiDARs into the scene.
    "diffusiondrive": RoverSpec(
        name="diffusiondrive",
        adapter="adapters.diffusiondrive:DiffusiondriveAdapter",
        repo="https://github.com/hustvl/DiffusionDrive.git",
        repo_sha="9b52ed0ec06b073d82d6f392ab084c7b301c8681",
        weights=(WeightSource(kind="hf", subdir="diffusiondrive", repo="hustvl/DiffusionDrive",
                              files=("diffusiondrive_navsim_88p1_PDMS",),
                              # HF x-linked-etag (sha256) at revision 8e3cc29c, verified on a full download
                              known_sha256=(("diffusiondrive_navsim_88p1_PDMS",
                                             "008ffc39cc6c57ff9007025217e601f408818afa036c0bae4e543907993a005b"),)),),
        # TransfuserFeatureBuilder._get_camera_feature: the LTF stitch (1024x256, each camera 4x down), NAVSIM rig.
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,  # cameras[-1] and lidars[-1] only
        spawn_back=16.0,  # no baked hellas.json slot, like ltf
        lidar="navsim_merged",
    ),
    # TCP (Trajectory-guided Control Prediction, Wu, Jia et al., NeurIPS 2022), the Bench2Drive release by the TCP
    # authors' lab (Thinklab-SJTU/Bench2DriveZoo branch tcp/admlp; Xiaosong Jia is a TCP co-first author). The original
    # OpenDriveLab/TCP never published weights (issue #11). tcp_b2d.ckpt (HF rethinklab/Bench2DriveZoo @140aea58,
    # card apache-2.0; the GitHub repo LICENSE is CC BY-NC-ND 4.0): ResNet-34 + measurement MLP, GRU waypoint decoder
    # conditioned on the target point, and a 39-way discrete control head. 288/288 tensors, 26.6M params, epoch 59.
    "tcp": RoverSpec(
        name="tcp",
        adapter="adapters.tcp:TcpAdapter",
        repo="https://github.com/Thinklab-SJTU/Bench2DriveZoo.git",
        repo_sha="8a08b07883f10b7d83f6bf5dd475bda91a91c50a",  # branch tcp/admlp (2024-11-02)
        weights=(WeightSource(kind="hf", subdir="tcp", repo="rethinklab/Bench2DriveZoo", files=("tcp_b2d.ckpt",),
                              # HF LFS sha256 at revision 140aea58, verified on a full download (319,450,037 bytes)
                              known_sha256=(("tcp_b2d.ckpt",
                                             "e6573ff1f8ea910b9a53eddfb68f69cac469bf5bfa253a516578f6126110b4fe"),)),),
        # tcp_b2d_agent.sensors(): CAM_FRONT x 0.80, CAM_FRONT_LEFT / RIGHT x 0.27 y -/+0.55 yaw -/+55 deg (CARLA: y
        # right, yaw clockwise), all z 1.60, 1600x900, fov 70, pitch 0. CARLA's vehicle origin is the centre of the car on
        # the ground, so forward/left/up are taken from the rover pose and the ground under it. Rendered natively;
        # adapters/tcp.py applies the agent's JPEG q20 round trip, crops (l [:, :1400], f [:, 200:1400], r [:, 200:]),
        # stitch (4000x900) and bilinear resize to 900x256.
        cams=(CamSpec("cam_l0", 1600, 900, yaw_deg=55.0, forward=0.27, left=0.55, up=1.60, fov_deg=70.0),
              CamSpec("cam_f0", 1600, 900, yaw_deg=0.0, forward=0.80, left=0.0, up=1.60, fov_deg=70.0),
              CamSpec("cam_r0", 1600, 900, yaw_deg=-55.0, forward=0.27, left=-0.55, up=1.60, fov_deg=70.0)),
        history_frames=1,  # config.seq_len = 1
        spawn_back=16.0,  # no baked hellas.json slot, like ltf
        # pred_wp: 4 waypoints 0.5 s apart (Bench2Drive 10 Hz, every 5th frame; gen_tcp_data.py), no heading
        plan=PlanSpec(poses=4, dt=0.5, fields="xy"),
        route_target="carla",
    ),
    # VAD (Vectorized scene representation for Autonomous Driving, Jiang, Chen et al., ICCV 2023), the official
    # nuScenes VAD-Base (hustvl/VAD README: R50, L2 0.72 m, collision 0.22 %). Config projects/configs/VAD/
    # VAD_base_stage_2.py from hustvl/VAD (Apache-2.0) at the pinned SHA; checkpoint VAD_base.pth from the README's Google
    # Drive link (707,221,363 bytes). The model code runs from Bench2DriveZoo's merged mmcv/mmdet/mmdet3d library (branch
    # uniad/vad, CC BY-NC-ND 4.0), whose VAD head / transformer / BEVFormer modules are line-identical to hustvl/VAD's
    # (adapters/vad.py). Cameras + CAN bus + the 3-way driving command only: ego_his_encoder None, ego_lcf_feat_idx None
    # in the config, and the command only picks one of the three planned trajectories.
    "vad": RoverSpec(
        name="vad",
        adapter="adapters.vad:VadAdapter",
        repo="https://github.com/hustvl/VAD.git",
        repo_sha="1688c4b1c3a9e2e7873ca9700ff8058170c0e3c8",
        weights=(WeightSource(kind="gdrive_file", subdir="vad", files=("VAD_base.pth",),
                              url="https://drive.google.com/uc?id=1FLX-4LVm4z-RskghFbxGuYlcYOQmV5bS",
                              # verified on a full download (707,221,363 bytes)
                              known_sha256=(("VAD_base.pth",
                                             "4086547b921fee23139b09f0b79fd53a8b66dd02dd791ea80454d8237cefe4c4"),)),),
        # The six nuScenes cameras in VAD's order (CAM_FRONT, FRONT_RIGHT, FRONT_LEFT, BACK, BACK_LEFT, BACK_RIGHT) at
        # the real nuScenes poses (NUSCENES_RIG), rendered at the test pipeline's RandomScale 0.8: 1280x720, K x 0.8.
        cams=tuple(nuscenes_rig_cam(ch, 0.8) for ch in NUSCENES_RIG),
        # queue_length 4 (3 previous keyframes + the current one, 0.5 s apart): see adapters/vad.py
        history_frames=4,
        spawn_back=16.0,  # no baked hellas.json slot, like ltf
        route="navsim4",  # adapters/vad.py maps the NAVSIM one-hot onto VAD's (Right, Left, Straight)
        # ego_fut_preds: 6 offsets 0.5 s apart (3 s), x right / y forward in the LiDAR frame, no heading
        plan=PlanSpec(poses=6, dt=0.5, fields="xy"),
        ego_can_bus=True,
    ),
    # UniAD (Planning-oriented Autonomous Driving, Hu et al., CVPR 2023 best-paper candidate), the official nuScenes
    # UniAD-B stage-2 end-to-end checkpoint (README: R101, L2 avg 0.90 m, collision avg 0.29 %, tracking AMOTA 0.380).
    # Config projects/configs/stage2_e2e/base_e2e.py from OpenDriveLab/UniAD `main` (v1.0 code, Apache-2.0) at the
    # pinned SHA; weights uniad_base_e2e.pth from the v1.0.1 GitHub release (996,345,538 bytes) and the 5 KB
    # motion_anchor_infos_mode6.pkl from the v1.0 release (the motion head's anchors). The model code runs from the same
    # Bench2DriveZoo merged mmcv as vad (branch uniad/vad, CC BY-NC-ND 4.0), which carries UniAD's heads. Cameras +
    # the rover's own pose/motion (CAN bus, ego-to-global pose, timestamps) + the 3-way driving command only: the planner
    # reads the BEV, the ego (SDC) track query and a learned embedding of the command (adapters/uniad.py).
    "uniad": RoverSpec(
        name="uniad",
        adapter="adapters.uniad:UniadAdapter",
        repo="https://github.com/OpenDriveLab/UniAD.git",
        repo_sha="532fc330151758c5e345aef74d2a1bf1042e50ab",
        weights=(WeightSource(kind="url_file", subdir="uniad", files=("uniad_base_e2e.pth",),
                              url="https://github.com/OpenDriveLab/UniAD/releases/download/v1.0.1/uniad_base_e2e.pth"),
                 WeightSource(kind="url_file", subdir="uniad", files=("motion_anchor_infos_mode6.pkl",),
                              url="https://github.com/OpenDriveLab/UniAD/releases/download/v1.0/"
                                  "motion_anchor_infos_mode6.pkl",
                              known_sha256=(("motion_anchor_infos_mode6.pkl",
                                             "45761de4a965c590318987f43af7e7f50b8e043f9a2832a91246f4fd39bb57bb"),))),
        # the six nuScenes cameras at the real nuScenes poses (NUSCENES_RIG), native 1600x900 (the test pipeline has no
        # resize), UniAD's own camera order = VAD's: CAM_FRONT, FRONT_RIGHT, FRONT_LEFT, BACK, BACK_LEFT, BACK_RIGHT
        cams=tuple(nuscenes_rig_cam(ch, 1.0) for ch in NUSCENES_RIG),
        # stage-2 queue_length 3 (the training clip: 2 previous keyframes + the current one, 0.5 s apart)
        history_frames=3,
        spawn_back=16.0,  # no baked hellas.json slot, like ltf
        route="navsim4",  # adapters/uniad.py maps the NAVSIM one-hot onto UniAD's (Right, Left, Forward)
        # sdc_traj: 6 absolute positions 0.5 s apart (3 s), x right / y forward in the current LiDAR frame, no heading
        plan=PlanSpec(poses=6, dt=0.5, fields="xy"),
        ego_can_bus=True,
    ),
    # GTRS-Dense (NVlabs/GTRS, "Generalized Trajectory Scoring"; Apache-2.0 code), the same V2-99 HydraModel and 16384
    # vocabulary as hydra_mdp, trained with the GTRS-Dense recipe (README EPDMS 41.7 on navhard vs 37.5 for Hydra-MDP img only).
    # gtrs_dense_vov.ckpt from HF Zzxxxxxxxx/gtrs (revision ee629749, 945,297,414 bytes, no licence on the HF card):
    # 796 tensors = hydra_mdp's 797 minus the stored vocabulary buffer (read from traj_final/16384.npy, as the official
    # GTRSAgent.initialize does). Camera only (lidar_pc=[]); same inputs, plan and rig as hydra_mdp.
    "gtrs_dense": RoverSpec(
        name="gtrs_dense",
        adapter="adapters.gtrs_dense:GtrsDenseAdapter",
        repo="https://github.com/NVlabs/GTRS.git",
        repo_sha="92a740def80610e4096962d25cc837b21e72ef78",
        weights=(WeightSource(kind="hf", subdir="gtrs_dense", repo="Zzxxxxxxxx/gtrs",
                              files=("gtrs_dense_vov.ckpt",),
                              # LFS sha256 from the HF API (revision ee629749)
                              known_sha256=(("gtrs_dense_vov.ckpt",
                                             "8bab5fb86fe9071365e53a18328d5fa1c91000515f9446bcb05eadc34ae5b95d"),)),),
        cams=(navsim_rig_cam("cam_l0", 544, 512, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 960, 512, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 544, 512, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
        plan=PlanSpec(poses=40, dt=0.1),
    ),
    # NAVSIM EgoStatusMLP, the official blind baseline (navsim devkit-v1.1 0811876c, MIT; weights autonomousvision/
    # navsim_baselines, Apache-2.0, revision a0680685): a 4-layer MLP (8 -> 512 -> 512 -> 512 -> 24) on velocity (2),
    # acceleration (2) and the driving command (4). NO sensor at all (SensorConfig.build_no_sensors), so cams=(): it
    # is the control that shows what the ego status + turn command alone score. ego_status_mlp_seed_0.ckpt, 6,518,594 B,
    # epoch 49, step 133000, trained on navtrain. Output 8 poses x 0.5 s (x, y, heading), NAVSIM ego frame.
    "ego_mlp": RoverSpec(
        name="ego_mlp",
        adapter="adapters.ego_mlp:EgoMlpAdapter",
        repo="https://github.com/autonomousvision/navsim.git",
        repo_sha="0811876c274e8b058ab2be9b3dcd4d37bd23f177",
        weights=(WeightSource(kind="hf", subdir="ego_mlp", repo="autonomousvision/navsim_baselines",
                              files=("ego_status_mlp/ego_status_mlp_seed_0.ckpt",),
                              # LFS sha256 from the Hugging Face API (main a0680685)
                              known_sha256=(("ego_status_mlp/ego_status_mlp_seed_0.ckpt",
                                             "87d75b0f43d077ac3531370d7cccac98656d4e9b5ce5fa6618e28b7358b3a86b"),)),),
        cams=(),
        history_frames=1,
        spawn_back=16.0,
    ),
    # PRIX (KTH-RPL/prix branch `prix`, MIT; "Plan from Raw pIXels", RA-L 2026): camera-only DiffusionDrive-style planner,
    # ResNet-34 + shared CaRT transformer backbone, truncated-diffusion head (20 anchors, 2 DDIM steps), NAVSIM-v1 PDMS 87.8
    # (README). The code's TransfuserFeatureBuilder still lists a lidar_feature, but TransfuserBackboneShared.forward(img, *_)
    # discards it (the checkpoint has no LiDAR tensor), so no LiDAR is built or faked. shared512.ckpt from HF
    # maciejw94/prix512 (revision 4adf1dc7, MIT card, 448,338,133 B): 442 tensors that match the repo's default model
    # (CaRT dim 512) one for one; the shared256.ckpt (384,932,053 B) needs shared_cart_dim=256 and is not used.
    "prix": RoverSpec(
        name="prix",
        adapter="adapters.prix:PrixAdapter",
        repo="https://github.com/KTH-RPL/prix.git",
        repo_sha="7e715459277549049714da999759107a680e066e",
        weights=(WeightSource(kind="hf", subdir="prix", repo="maciejw94/prix512",
                              files=("shared512.ckpt",),
                              # LFS sha256 from the HF API (revision 4adf1dc7)
                              known_sha256=(("shared512.ckpt",
                                             "658e9067d387f7223f1fdd936ef17e9fa99f2049d4abc5fcb84ad976d245b928"),)),),
        # TransfuserFeatureBuilder._get_camera_feature: the LTF stitch (1024x256, each camera 4x down), NAVSIM rig.
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    # DrivoR (valeoai/DrivoR @fc6e5aa, Apache-2.0; Kirby, Vu, Gidaris et al., "Driving on Registers", 2026): a DINOv2
    # ViT-S/14-reg4 + LoRA (rank 32) per camera compresses each image into 16 learned register tokens, a transformer
    # decoder turns 64 learned queries into 64 trajectory proposals (8 poses, 0.5 s apart) and a scorer head picks the
    # best by predicted PDM sub-scores. Camera-only config (drivoR.yaml: lidar_pc: []), no BEV. Checkpoint
    # drivor_Nav1_train_only_85k_25epochs.ckpt = NAVSIM v1, trained on the 85k navtrain samples only, 25 epochs (README
    # PDMS 93.1); the same navtrain split as every other navtrain rover here. 467 tensors, 305,525,829 B. Cameras in the
    # builder's order cam_f0, cam_b0, cam_l0, cam_r0, each the whole 1920x1080 frame resized to 1148x672 (the config's
    # image_size [1148, 672]; non-uniform resize, no crop). The status vector is the last frame's ego_pose (0 in its own
    # frame), velocity, acceleration, command (11 values).
    "drivor": RoverSpec(
        name="drivor",
        adapter="adapters.drivor:DrivorAdapter",
        repo="https://github.com/valeoai/DrivoR.git",
        repo_sha="fc6e5aa144bbcb5a046e22c18f1bd5cf3af8634a",
        weights=(WeightSource(kind="url_file", subdir="drivor", files=("drivor_Nav1_train_only_85k_25epochs.ckpt",),
                              url="https://github.com/valeoai/DrivoR/releases/download/model_weights/"
                                  "drivor_Nav1_train_only_85k_25epochs.ckpt",
                              # GitHub release asset digest (API), checked against the bytes by download_weights.sh
                              known_sha256=(("drivor_Nav1_train_only_85k_25epochs.ckpt",
                                             "0c4d66b0022826972571ab5c7519c6b1b6f49d3257accd7f66bb119d14b3f89d"),)),),
        cams=tuple(navsim_rig_cam(n, 1148, 672) for n in ("cam_f0", "cam_b0", "cam_l0", "cam_r0")),
        history_frames=1,  # ego_status[:, -1] and cameras[-1] only (full_history_status false)
        spawn_back=16.0,
    ),
    # GTRS-Aug (NVlabs/GTRS, the same pinned commit as hydra_mdp / gtrs_dense; arXiv 2506.06659 DriveSuprim family): the
    # same `HydraModel` family but the DINO-style student / EMA-teacher release gtrs_aug_vov.ckpt (HF Zzxxxxxxxx/gtrs
    # revision ee629749, 692,722,574 B). 8192-trajectory vocabulary, V2-99 backbone, plus the offset-refinement decoder.
    # Inputs: the 3-camera 2048x512 stitch (n_camera=3, ToTensor only) and status_feature = command + velocity +
    # acceleration. No LiDAR, no target point. Output: 40 poses, 0.1 s. Weights are NOT downloaded by the build.
    "gtrs_aug": RoverSpec(
        name="gtrs_aug",
        adapter="adapters.gtrs_aug:GtrsAugAdapter",
        repo="https://github.com/NVlabs/GTRS.git",
        repo_sha="92a740def80610e4096962d25cc837b21e72ef78",
        weights=(WeightSource(kind="hf", subdir="gtrs_aug", repo="Zzxxxxxxxx/gtrs",
                              files=("gtrs_aug_vov.ckpt",),
                              # LFS sha256 from the HF API (revision ee629749)
                              known_sha256=(("gtrs_aug_vov.ckpt",
                                             "c1c433be768781f98b16d946b41fae4c4cc31d7b1715ee6b8b683dcf637ddd26"),)),),
        cams=(navsim_rig_cam("cam_l0", 544, 512, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 960, 512, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 544, 512, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
        plan=PlanSpec(poses=40, dt=0.1),
    ),
    # GTRS-DP (NVlabs/GTRS navsim/agents/dp, gtrs_diffusion_policy.yaml): a camera-conditioned diffusion policy that
    # samples N=100 trajectory proposals (100 DDPM steps, 8 poses x 0.5 s). Conditioned on the 3-camera front stitch AND
    # the 3-camera rear stitch (use_back_view: l2 | b0 | r2) plus status_feature; no LiDAR, no target point. gtrs_dp.ckpt,
    # 1,390,685,430 B. Standalone (the repo's "Diffusion Policy" step) the plan is proposals[0], one i.i.d. sample.
    "gtrs_dp": RoverSpec(
        name="gtrs_dp",
        adapter="adapters.gtrs_dp:GtrsDpAdapter",
        repo="https://github.com/NVlabs/GTRS.git",
        repo_sha="92a740def80610e4096962d25cc837b21e72ef78",
        weights=(WeightSource(kind="hf", subdir="gtrs_dp", repo="Zzxxxxxxxx/gtrs",
                              files=("gtrs_dp.ckpt",),
                              # LFS sha256 from the HF API (revision ee629749)
                              known_sha256=(("gtrs_dp.ckpt",
                                             "c24aadb0341d8f45ce24b237c5468acac6aa80e5a9e01b09c0e8f66aa7cc05e9"),)),),
        cams=(navsim_rig_cam("cam_l0", 544, 512, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 960, 512, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 544, 512, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_l2", 544, 512, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_b0", 960, 512, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r2", 544, 512, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,  # DPModel.forward reads camera_feature[-1] / camera_feature_back[-1] and status_feature[0]
        spawn_back=16.0,
        plan=PlanSpec(poses=8, dt=0.5),
    ),
    # LAW (Enhancing End-to-End Autonomous Driving with Latent World Model, Li et al., ICLR 2025), the official nuScenes
    # checkpoint: BraveGroup/LAW (Apache-2.0) @b2f6a784, projects/configs/law/default.py (Swin-T, one-layer decoder),
    # LAW.pth from the README's Google Drive link (475,149,415 bytes; no published digest: the adapter checks the exact
    # size and logs the sha256 on the GPU). 368 tensors = SwinTransformer3D (183) + swin_img_mlp (2) + WaypointHead (183).
    # The head reads only the six camera features, lidar2img, pad_shape and the 3-way command; the ego history, the CAN-bus
    # state and every target point stay out (adapters/law.py). Single frame, no temporal state at test time.
    "law": RoverSpec(
        name="law",
        adapter="adapters.law:LawAdapter",
        repo="https://github.com/BraveGroup/LAW.git",
        repo_sha="b2f6a784247072923c477ab92324d3aa5a9759bf",
        weights=(WeightSource(kind="gdrive_file", subdir="law", files=("LAW.pth",),
                              url="https://drive.google.com/uc?id=1lpSDtBv79SeDOOK2xwZ7vNeWXGyhcwqA"),),
        # the six nuScenes cameras in VAD's order at the real nuScenes poses (NUSCENES_RIG), rendered at LAW's
        # RandomScaleImageMultiViewImage 0.4: 640x360, K x 0.4 (padded to 640x384 in the adapter)
        cams=tuple(nuscenes_rig_cam(ch, 0.4) for ch in NUSCENES_RIG),
        history_frames=1,
        spawn_back=16.0,
        route="navsim4",  # adapters/law.py maps the NAVSIM one-hot onto the VAD (Right, Left, Straight) command
        # cur_waypoint: 6 offsets 0.5 s apart (3 s), x right / y forward in the LiDAR frame, no heading
        plan=PlanSpec(poses=6, dt=0.5, fields="xy"),
        ego_can_bus=False,
    ),
    # SSR (Navigation-Guided Sparse Scene Representation for End-to-End Autonomous Driving, Li et al., ICLR 2025): the
    # official nuScenes checkpoint. PeidongLi/SSR (Apache-2.0) @9b17910e, projects/configs/SSR/SSR_e2e.py; ssr.pth from
    # the README's Google Drive folder (401,048,428 bytes, 583 tensors; no published digest: the adapter checks the exact
    # size and logs the sha256 on the GPU). ResNet-50 + FPN on six cameras, a BEVFormer-style 100x100 BEV (temporal self
    # attention on the previous BEV + spatial cross attention, the VAD CAN-bus shift and can_bus_mlp), the navigation
    # command embedding, a 16-token TokenLearner, a latent decoder and a waypoint decoder (3 command modes x 6 offsets).
    # The test path never decodes agents or map vectors. Inputs: six cameras, calibration, the 18-value CAN bus
    # (the rover's own pose / motion, exactly as vad) and the 3-way command (adapters/ssr.py).
    "ssr": RoverSpec(
        name="ssr",
        adapter="adapters.ssr:SsrAdapter",
        repo="https://github.com/PeidongLi/SSR.git",
        repo_sha="9b17910e1f86c6f324583efd71045b3b8eb1819e",
        weights=(WeightSource(kind="gdrive_file", subdir="ssr", files=("ssr.pth",),
                              url="https://drive.google.com/uc?id=190YmrH4A8EpJphTTgOkj718Hw9lcxR2-"),),
        # the six nuScenes cameras in VAD's order at the real poses, rendered at SSR's RandomScale 0.4: 640x360, K x 0.4
        cams=tuple(nuscenes_rig_cam(ch, 0.4) for ch in NUSCENES_RIG),
        history_frames=3,  # queue_length 3: 2 previous keyframes + the current one, 0.5 s apart (see adapters/ssr.py)
        spawn_back=16.0,
        route="navsim4",  # adapters/ssr.py maps the NAVSIM one-hot onto the VAD (Right, Left, Straight) command
        plan=PlanSpec(poses=6, dt=0.5, fields="xy"),  # ego_fut_preds: 6 offsets, LiDAR frame (x right / y forward)
        ego_can_bus=True,
    ),
    # SparseDrive (Sun et al., arXiv 2405.19620): the official nuScenes stage-2 checkpoint. swc-17/SparseDrive (MIT)
    # @fbadea69, projects/configs/sparsedrive_small_stage2.py; GitHub release v1.0 sparsedrive_stage2.pth (1,033,678,905
    # bytes, 1324 tensors + optimizer state; no published digest: the adapter checks the exact size and logs the sha256).
    # ResNet-50 + FPN (4 levels) on six cameras at 704x256, sparse instance banks for 900 boxes and 100 map polylines
    # (deformable aggregation, temporal instances), a motion / planning head with an ego instance (3 commands x 6 modes
    # x 6 waypoints, collision rescoring against the model's own detections + motion). Inputs: six cameras, calibration,
    # the rover's own pose (T_global) + timestamps for the temporal banks, and the 3-way command (adapters/sparsedrive.py).
    "sparsedrive": RoverSpec(
        name="sparsedrive",
        adapter="adapters.sparsedrive:SparseDriveAdapter",
        repo="https://github.com/swc-17/SparseDrive.git",
        repo_sha="fbadea693cbef3f3daea7705e521c0dd3321605c",
        weights=(WeightSource(kind="url_file", subdir="sparsedrive", files=("sparsedrive_stage2.pth",),
                              url="https://github.com/swc-17/SparseDrive/releases/download/v1.0/sparsedrive_stage2.pth"),),
        # the six nuScenes cameras in VAD's order at the real poses; the test pipeline resizes 1600x900 by 0.44 (704x396)
        # and keeps the bottom 256 rows (crop top 140): rendered directly at 704x256 with K x 0.44, cy - 140
        cams=tuple(nuscenes_rig_crop_cam(ch, 0.44, 704, 256, 140) for ch in NUSCENES_RIG),
        history_frames=4,  # queue_length 4: one call replays 3 previous keyframes + the current one, 0.5 s apart
        spawn_back=16.0,
        route="navsim4",  # adapters/sparsedrive.py maps the NAVSIM one-hot onto (Right, Left, Straight)
        plan=PlanSpec(poses=6, dt=0.5, fields="xy"),  # final_planning: 6 positions, LiDAR frame (x right / y forward)
        ego_can_bus=True,  # only the pose fields (pos / yaw / pitch / roll) of the snapshots are read, for T_global
    ),
    # ZTRS (woxihuanjiangguo/ZTRS @50a52f26, Apache-2.0; Li, Yao, Wang et al., ECCV 2026, arXiv 2510.24108): the Hydra /
    # GTRS trunk (V2-99, 16384-trajectory vocabulary, 2048x512 l0 | f0 | r0 stitch) trained by reinforcement learning only
    # (Exhaustive Policy Optimization, no imitation target). ztrs_vov.ckpt from HF Zzxxxxxxxx/ZTRS (linked from the README;
    # revision ec9216f1, 958,286,509 B; epoch 12, step 3120): 801 tensors incl. the 16384 vocabulary. README EPDMS 45.5
    # (navhard). Inputs = hydra_mdp's: the stitch + command(4) + velocity(2) + acceleration(2); lidar_pc=[], no target point.
    "ztrs": RoverSpec(
        name="ztrs",
        adapter="adapters.ztrs:ZtrsAdapter",
        repo="https://github.com/woxihuanjiangguo/ZTRS.git",
        repo_sha="50a52f2616641a254c18e1f54d23be6770e8fd9a",
        weights=(WeightSource(kind="hf", subdir="ztrs", repo="Zzxxxxxxxx/ZTRS", files=("ztrs_vov.ckpt",),
                              # HF x-linked-etag (sha256) at revision ec9216f1, verified on a full download (2026-12-12)
                              known_sha256=(("ztrs_vov.ckpt",
                                             "26d45c0efc47f1823896ed9fe909d84e3c1f483f56ee49274c09de0838fa3415"),)),),
        cams=(navsim_rig_cam("cam_l0", 544, 512, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 960, 512, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 544, 512, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,  # ec_target's previous-frame pass is unused at inference with no_cond=True (adapters/ztrs.py)
        spawn_back=16.0,
        plan=PlanSpec(poses=40, dt=0.1),
    ),
    # DriveSuprim (Yao, Li, Lan et al., AAAI 2026, arXiv 2506.06659; William-Yao-2000/DriveSuprim @80fe792d, Apache-2.0):
    # Hydra trunk (V2-99, 2048x512 l0 | f0 | r0 stitch) scoring an 8192-trajectory vocabulary, then a coarse-to-fine
    # refinement head re-scores the top 256. drivesuprim_vov.ckpt from HF alkaid-2000/DriveSuprim model_ckpt/ (linked from
    # the README; revision bd58ece0, 1,370,514,646 B; epoch 9, step 13300): SSLMetaArch student + teacher, 846 tensors each;
    # the official inference runs the teacher (adapters/drivesuprim.py). README EPDMS 86.0 (NAVSIM v2 navhard two-stage).
    # Inputs = hydra_mdp's: the stitch + command(4) + velocity(2) + acceleration(2); no lidar, no target point.
    "drivesuprim": RoverSpec(
        name="drivesuprim",
        adapter="adapters.drivesuprim:DriveSuprimAdapter",
        repo="https://github.com/William-Yao-2000/DriveSuprim.git",
        repo_sha="80fe792d7654a596d92e20d030d1650f6f605c02",
        weights=(WeightSource(kind="hf", subdir="drivesuprim", repo="alkaid-2000/DriveSuprim",
                              files=("model_ckpt/drivesuprim_vov.ckpt",),
                              # HF x-linked-etag (sha256) at revision bd58ece0, verified on a full download (2026-12-12)
                              known_sha256=(("model_ckpt/drivesuprim_vov.ckpt",
                                             "4be6312fc5d7a587ac5edd33723f3c9b3a4d5345196e0bdc7218251b36d59467"),)),),
        cams=(navsim_rig_cam("cam_l0", 544, 512, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 960, 512, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 544, 512, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
        plan=PlanSpec(poses=40, dt=0.1),
    ),
    # SimScale DiffusionDrive, camera only (Tian, Yang, Li et al., SimScale, arXiv 2511.23369; OpenDriveLab/SimScale
    # @07c3305c, Apache-2.0): hustvl's DiffusionDrive re-trained on NAVSIM navtrain + SimScale's simulated pseudo-expert
    # scenes with latent=True (a learned constant in place of the LiDAR BEV: no LiDAR input) and SimScale's 2048x512
    # stitch. diffusiondrive_sim_navtest.ckpt from the HF dataset OpenDriveLab/SimScale (linked from the README;
    # 243,596,717 B): 764 tensors (hustvl's 763 + lidar_latent). README EPDMS 85.9 (NAVSIM v2 navtest).
    # Inputs = hydra_mdp's rig + command(4) + velocity(2) + acceleration(2); no target point. Plan 8 x 0.5 s.
    "simscale_dd": RoverSpec(
        name="simscale_dd",
        adapter="adapters.simscale_dd:SimscaleDdAdapter",
        repo="https://github.com/OpenDriveLab/SimScale.git",
        repo_sha="07c3305c5cd4c4d517ce913749bb6f713b81e9b1",
        weights=(WeightSource(kind="hf", subdir="simscale_dd", repo="OpenDriveLab/SimScale", repo_type="dataset",
                              files=("SimScale_ckpts/DiffusionDrive/diffusiondrive_sim_navtest.ckpt",),
                              # HF LFS sha256 from the dataset tree API, verified on a full download (2026-12-12)
                              known_sha256=(("SimScale_ckpts/DiffusionDrive/diffusiondrive_sim_navtest.ckpt",
                                             "c8cdb6c5c26421a134a62754f0a122957699c2acad346d523c481192f2301d24"),)),),
        cams=(navsim_rig_cam("cam_l0", 544, 512, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 960, 512, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 544, 512, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    # DiffusionDrive on nuScenes (Liao, Chen, Yin et al., CVPR 2025, arXiv 2411.15139): hustvl/DiffusionDrive branch nusc
    # @ae54fd87 (MIT), projects/configs/diffusiondrive_configs/diffusiondrive_small_stage2.py; HF hustvl/DiffusionDrive
    # diffusiondrive_nusc_stage2.pth (1,104,646,785 bytes, 1434 tensors + optimizer state). SparseDrive's trunk (ResNet-50
    # + FPN, sparse detection / map instance banks, six cameras at 704x256) with a truncated-diffusion planning head (the
    # command's 6 plan anchors noised to t=8, 2 DDIM steps, collision rescoring). Camera only, same inputs as sparsedrive:
    # six cameras, calibration, the rover's own pose + timestamps and the 3-way command (adapters/diffusiondrive_nusc.py).
    "diffusiondrive_nusc": RoverSpec(
        name="diffusiondrive_nusc",
        adapter="adapters.diffusiondrive_nusc:DiffusionDriveNuscAdapter",
        repo="https://github.com/hustvl/DiffusionDrive.git",
        repo_sha="ae54fd87b32b3762f20e63ffd0af91d343cade85",  # branch nusc
        weights=(WeightSource(kind="hf", subdir="diffusiondrive_nusc", repo="hustvl/DiffusionDrive",
                              files=("diffusiondrive_nusc_stage2.pth",),
                              # HF LFS sha256 from the model tree API, verified on a full download (2026-12-12)
                              known_sha256=(("diffusiondrive_nusc_stage2.pth",
                                             "632eb413f24548373f083ef99144467e03aef1d56bf618e90154887d8871f203"),)),),
        cams=tuple(nuscenes_rig_crop_cam(ch, 0.44, 704, 256, 140) for ch in NUSCENES_RIG),  # = sparsedrive's
        history_frames=4,
        spawn_back=16.0,
        route="navsim4",
        plan=PlanSpec(poses=6, dt=0.5, fields="xy"),
        ego_can_bus=True,  # pose fields only (T_global), as sparsedrive
    ),
    # CLAP-AD on LTFv6 (Aghajanzadeh et al., "Closed-Loop Aware Planning via Imitation-Free Speed Scoring", WACV 2027,
    # arXiv 2610.36079; clap-ad/clap-ad @207cc22a, MIT): LEAD's TransFuser v6 in LTF mode (no LiDAR: a fixed positional
    # grid in the LiDAR branch), RegNetY-032, CLAP-AD head = arc-length path + speed-bin safety scores. Trained on NAVSIM
    # navtrain only (config use_navsim_data, not CARLA). HF clap-ad/clap-ad-ltfv6-navsim model_0060.pth (475,697,248 B,
    # 1349 tensors) + config.json. Inputs: l0|f0|r0|b0 uncropped at 1/4 (480x270 each), JPEG q30 round trip, the
    # command(4), |velocity| and |acceleration|; no target point. CARLA y-right path -> NAVSIM y-left (the agent's flip).
    # Plan 8 x 0.5 s positions (adapters/clapad.py; heading from the path tangent).
    "clapad": RoverSpec(
        name="clapad",
        adapter="adapters.clapad:ClapadAdapter",
        repo="https://github.com/clap-ad/clap-ad.git",
        repo_sha="207cc22af3b6bd0d8458672b7838aea3c2ee7e60",
        weights=(WeightSource(kind="hf", subdir="clapad", repo="clap-ad/clap-ad-ltfv6-navsim",
                              files=("model_0060.pth", "config.json"),
                              # sha256 of the files downloaded 2026-12-12 (model = HF LFS oid)
                              known_sha256=(("model_0060.pth",
                                             "30bfab05de7c1b0cad79d07a83ed26bf0231da5aaaffddb9a19445e16e7903a1"),
                                            ("config.json",
                                             "000641828a6c0e3df0e229266caa35066235c16e34bc0e626e3619976503c322"))),),
        cams=tuple(navsim_rig_cam(n, 480, 270) for n in ("cam_l0", "cam_f0", "cam_r0", "cam_b0")),
        history_frames=1,
        spawn_back=16.0,
        plan=PlanSpec(poses=8, dt=0.5, fields="xy"),
    ),
    # VeteranAD+ (Zhang et al., "Perception in Plan", AAAI 2026, arXiv 2508.11488; the 2025-12 "+" release on iPad's code: LogosIntelligenceLab/
    # VeteranAD @5f4efb5d, navsim/agents/pad): iPad's PadModel (ResNet-34, 4 proposal refiners, 20 proposals, PDM-score
    # scorer) + VeteranAD's lift-splat BEV from f0, l0, r0 and its autoregressive perceive-plan decoder that refines the
    # proposals. NAVSIM navtrain, camera only (README PDMS 91.1 navtest). VeteranAD.ckpt from Google Drive (README link,
    # 502,575,236 B, 771 tensors). Inputs = iPad's 4-camera rig and ego status (+ the LSS rig of 3 of those cameras);
    # no target point. Plan 8 x 0.5 s x, y, heading (adapters/veteranad.py).
    "veteranad": RoverSpec(
        name="veteranad",
        adapter="adapters.veteranad:VeteranadAdapter",
        repo="https://github.com/LogosIntelligenceLab/VeteranAD.git",
        repo_sha="5f4efb5d035c95fc00efd30aaf3567427282213c",
        weights=(WeightSource(kind="gdrive_file", subdir="veteranad", files=("VeteranAD.ckpt",),
                              url="https://drive.google.com/uc?id=1yCTnnkZeF1oCxNSL8fjV2zcDMCYflLEA",
                              # sha256 of the file downloaded 2026-12-12 (a quota page would not match)
                              known_sha256=(("VeteranAD.ckpt",
                                             "aedde4a2ed6e5e8a07b444bb9da19669644c1f9388222b82dc0d43e452c6e03d"),)),),
        cams=tuple(navsim_rig_cam(n, 768, 432) for n in ("cam_b0", "cam_f0", "cam_l0", "cam_r0")),
        history_frames=1,
        spawn_back=16.0,
    ),
    # SimScale GTRS-Dense, V2-99 (Tian, Yang, Li et al., SimScale, arXiv 2511.23369; OpenDriveLab/SimScale @07c3305c
    # navsim/agents/gtrs_dense, Apache-2.0): NVlabs' GTRS-Dense Hydra scorer (V2-99-eSE, 16384-trajectory vocabulary)
    # re-trained on NAVSIM navtrain + SimScale's simulated scenes with reward-model pseudo-labels.
    # gtrs_dense_vov_sim_reward_navtest.ckpt from the HF dataset OpenDriveLab/SimScale (332,348,155 B, 796 tensors incl.
    # the vocabulary). README EPDMS 84.8 (NAVSIM v2 navtest). Inputs = hydra_mdp's rig + command(4) + velocity(2) +
    # acceleration(2); no target point. Plan 40 x 0.1 s (adapters/simscale_gtrs.py).
    "simscale_gtrs": RoverSpec(
        name="simscale_gtrs",
        adapter="adapters.simscale_gtrs:SimscaleGtrsAdapter",
        repo="https://github.com/OpenDriveLab/SimScale.git",
        repo_sha="07c3305c5cd4c4d517ce913749bb6f713b81e9b1",
        weights=(WeightSource(kind="hf", subdir="simscale_gtrs", repo="OpenDriveLab/SimScale", repo_type="dataset",
                              files=("SimScale_ckpts/GTRS_Dense/gtrs_dense_vov_sim_reward_navtest.ckpt",),
                              # HF LFS sha256 (x-linked-etag), verified on a full download (2026-12-12)
                              known_sha256=(("SimScale_ckpts/GTRS_Dense/gtrs_dense_vov_sim_reward_navtest.ckpt",
                                             "df64a02c671acc0fef50c3f54976e4c2881df4d8de24d3e46515bd5919091288"),)),),
        cams=(navsim_rig_cam("cam_l0", 544, 512, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 960, 512, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 544, 512, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
        plan=PlanSpec(poses=40, dt=0.1),
    ),
    # SimScale LTF, camera only (Tian, Yang, Li et al., SimScale, arXiv 2511.23369; OpenDriveLab/SimScale @07c3305c
    # navsim/agents/transfuser, Apache-2.0): NAVSIM's Latent TransFuser (latent=True: a learned constant in place of the
    # LiDAR BEV, no LiDAR input) re-trained on NAVSIM navtrain + SimScale's simulated pseudo-expert scenes on SimScale's
    # 2048x512 stitch. ltf_sim_navtest.ckpt from the HF dataset OpenDriveLab/SimScale (224,560,669 B, 669 tensors).
    # README EPDMS 84.4 (NAVSIM v2 navtest). Inputs = hydra_mdp's rig + command(4) + velocity(2) + acceleration(2); no
    # target point. Plan 8 x 0.5 s (adapters/simscale_ltf.py).
    "simscale_ltf": RoverSpec(
        name="simscale_ltf",
        adapter="adapters.simscale_ltf:SimscaleLtfAdapter",
        repo="https://github.com/OpenDriveLab/SimScale.git",
        repo_sha="07c3305c5cd4c4d517ce913749bb6f713b81e9b1",
        weights=(WeightSource(kind="hf", subdir="simscale_ltf", repo="OpenDriveLab/SimScale", repo_type="dataset",
                              files=("SimScale_ckpts/LTF/ltf_sim_navtest.ckpt",),
                              # HF LFS sha256 (x-linked-etag), verified on a full download (2026-12-12)
                              known_sha256=(("SimScale_ckpts/LTF/ltf_sim_navtest.ckpt",
                                             "9c1a17651bb2cd8e2edf006ea45634432c38554a8f44e0714f64d11ea31f2c69"),)),),
        cams=(navsim_rig_cam("cam_l0", 544, 512, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 960, 512, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 544, 512, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    # LTFv7 (BeyondDrive, wjl2244/BeyondDrive @f0c6abe7 navsim/agents/transfuser, Apache-2.0): NAVSIM's Latent
    # TransFuser (latent=True: a learned constant in place of the LiDAR BEV, no LiDAR input) with BeyondDrive's delta
    # trajectory head and negative-sample training, NAVSIM navtrain, camera only (README PDMS 89.8 navtest).
    # LTFv7-PDMS_89.841.ckpt from Google Drive (README link, 223,716,515 B, 669 tensors). Inputs = ltf's rig and
    # 1024x256 stitch + command(4) + velocity(2) + acceleration(2); no target point. Plan 8 x 0.5 s (adapters/ltfv7.py).
    "ltfv7": RoverSpec(
        name="ltfv7",
        adapter="adapters.ltfv7:Ltfv7Adapter",
        repo="https://github.com/wjl2244/BeyondDrive.git",
        repo_sha="f0c6abe74c77c114f6084e528f0fde3c0b79d0f5",
        weights=(WeightSource(kind="gdrive_file", subdir="ltfv7", files=("LTFv7-PDMS_89.841.ckpt",),
                              url="https://drive.google.com/uc?id=1ctVDgZf5yAr0oHiUKUe0CSOWWv3fRdZA",
                              # sha256 of the file downloaded 2026-12-12 (a quota page would not match)
                              known_sha256=(("LTFv7-PDMS_89.841.ckpt",
                                             "ae772b368376e137318d0027df75ed3d12349efb2dec9c1854003e43832d3da7"),)),),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    # openpilot driving model (commaai/openpilot @64dce15d, MIT; openpilot/selfdrive/modeld/models/driving_supercombo.onnx,
    # git-LFS, 69,699,274 B, sha256 586696c9...; its metadata checkpoint id is 22843c35-.../40960/b387361f-.../1).
    # A fleet-scale driving-model release that is NOT trained on NAVSIM. Cameras only: the road camera and the wide road
    # camera as the model sees them after openpilot's warp, i.e. two virtual 512x256 pinholes (model.py: medmodel
    # focal 910 px, principal point (256, 47.6); sbigmodel focal 455 px, principal point (256, 151.8)), level, no
    # resampling. No ego speed, no route, no goal. Runs at 20 Hz (sub_hz), plan 33 points over 10 s resampled to 8 x 0.5 s
    # xyh (adapters/openpilot.py). The camera is 1.45 m above the ground and 1.656 m ahead of the rear axle (the NAVSIM f0 spot).
    "openpilot": RoverSpec(
        name="openpilot",
        adapter="adapters.openpilot:OpenpilotAdapter",
        repo="https://github.com/commaai/openpilot.git",
        repo_sha="64dce15d2592b306701995c1ab32ed09e2802be0",
        weights=(WeightSource(kind="url_file", subdir="openpilot", files=("driving_supercombo.onnx",),
                              url="https://media.githubusercontent.com/media/commaai/openpilot/"
                                  "64dce15d2592b306701995c1ab32ed09e2802be0/openpilot/selfdrive/modeld/models/"
                                  "driving_supercombo.onnx",
                              # LFS oid = sha256 (the git-lfs pointer in the repo), verified on a full download 2026-12-15
                              known_sha256=(("driving_supercombo.onnx",
                                             "586696c9557db8523c1bf47d21e6dcb6bfd7a6076eab39e550dbaa21cf80840c"),)),),
        cams=(CamSpec("cam_f0", 512, 256, forward=1.656, up=1.45, intrinsics=(910.0, 910.0, 256.0, 47.6)),
              CamSpec("cam_w0", 512, 256, forward=1.656, up=1.45, intrinsics=(455.0, 455.0, 256.0, 151.8))),
        history_frames=1,
        spawn_back=16.0,
        sub_hz=20,
    ),
    # RAP-DINO (vita-epfl/RAP): DINOv3-H+ x 4 cameras -> 64 proposals x 10 poses -> learned PDM scorer. Same NAVSIM
    # camera pipeline as iPad (b0 f0 l0 r0, 0.4 x 1920x1080 = 768x432, padded to 448) and ego status (pose 0, velocity,
    # acceleration, command one-hot). Checkpoints: Lanl11/RAP_ckpts (Apache-2.0, not gated).
    "rapdino": RoverSpec(
        name="rapdino",
        adapter="adapters.rapdino:RapdinoAdapter",
        repo="https://github.com/vita-epfl/RAP.git",
        repo_sha="5fd8630ae54442dd41827de4a9afe1690e3f02bb",
        weights=(WeightSource(kind="hf", subdir="rapdino", repo="Lanl11/RAP_ckpts", files=("RAP_DINO_navsimv1.ckpt",),
                              known_sha256=(("RAP_DINO_navsimv1.ckpt",
                                             "4823cc6c1dcb7801138eef2dd835287380817741d88d0c9e02b2b93cc4baf4da"),)),),
        cams=tuple(navsim_rig_cam(n, 768, 432) for n in ("cam_b0", "cam_f0", "cam_l0", "cam_r0")),
        history_frames=1,
        spawn_back=16.0,
        plan=PlanSpec(poses=10, dt=0.5),
        single_input="uniform grey 768x432 x4 cams (b0 f0 l0 r0), straight command, zero speed",
    ),
    # Same architecture, the Waymo Open Dataset end-to-end checkpoint (NAVSIM-pretrained RAP fine-tuned on Waymo E2E).
    # Waymo's cameras are FRONT_LEFT (l0), FRONT (f0), FRONT_RIGHT (r0) and REAR (b0): 1920x1280 (rear 1920x886 padded
    # to 1280), scaled 0.4 -> 768x512. Rig numbers are approximate and UNVERIFIED (Waymo calibration is licence-gated).
    "rapdino_waymo": RoverSpec(
        name="rapdino_waymo",
        adapter="adapters.rapdino:RapdinoAdapter",
        repo="https://github.com/vita-epfl/RAP.git",
        repo_sha="5fd8630ae54442dd41827de4a9afe1690e3f02bb",
        weights=(WeightSource(kind="hf", subdir="rapdino_waymo", repo="Lanl11/RAP_ckpts",
                              # both released Waymo seeds: upstream run_waymo_submission.py ensembles every *.ckpt in the folder
                              files=("RAP_DINO_waymo_seed1.ckpt", "RAP_DINO_waymo_seed2.ckpt"),
                              # LFS sha256 from the Hugging Face API tree of Lanl11/RAP_ckpts
                              known_sha256=(("RAP_DINO_waymo_seed1.ckpt",
                                             "3e8a884eed17353cf06ee466e33aba87c5c38b14d7c11ddfb1b2c242086a796f"),
                                            ("RAP_DINO_waymo_seed2.ckpt",
                                             "b5e7ea0a5332ea039237c13f5e93fbd2a92d2d6a71a01b6f802d93491ea0f28e"))),),
        cams=(CamSpec("cam_b0", 768, 354, yaw_deg=180.0, forward=-0.9, up=2.1, intrinsics=(504.0, 504.0, 384.0, 177.0)),
              CamSpec("cam_f0", 768, 512, forward=1.54, up=2.115, intrinsics=(824.0, 824.0, 384.0, 256.0)),
              CamSpec("cam_l0", 768, 512, yaw_deg=45.0, forward=1.49, left=0.12, up=2.115,
                      intrinsics=(824.0, 824.0, 384.0, 256.0)),
              CamSpec("cam_r0", 768, 512, yaw_deg=-45.0, forward=1.49, left=-0.12, up=2.115,
                      intrinsics=(824.0, 824.0, 384.0, 256.0))),
        history_frames=1,
        spawn_back=16.0,
        plan=PlanSpec(poses=10, dt=0.5),
        single_input="uniform grey Waymo-rig images x4 cams (b0 f0 l0 r0), straight command, zero speed",
    ),
    # ViRA-Diffusion (OpenDriveLab/ViRA): DiffusionDrive trained with a DINOv3 alignment loss (training only). Its
    # navsim/agents/diffusiondrive code is byte-identical to SimScale's, so rig, inputs and plan are simscale_dd's.
    "vira": RoverSpec(
        name="vira",
        adapter="adapters.vira:ViraAdapter",
        repo="https://github.com/OpenDriveLab/ViRA.git",
        repo_sha="1b8eb654a628e9b572077e71cbd1d9d7e9bc1c08",
        weights=(WeightSource(kind="hf", subdir="vira", repo="OpenDriveLab-org/ViRA", files=("ViRA_Diffusion.ckpt",),
                              known_sha256=(("ViRA_Diffusion.ckpt",
                                             "004aff8659782088729c5c89c64bd636a354ebf6161bdd089fafa6fff4dffd55"),)),),
        cams=(navsim_rig_cam("cam_l0", 544, 512, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 960, 512, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 544, 512, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    # Argus+ (valeoai/Argus @b85aed61, Apache-2.0; release argus_dinov2_vitb14 = the paper's Argus+): a DINOv2-B/14 (reg4)
    # camera policy whose driving head was trained by self-play RL in simulation (5M h) and whose image encoder was aligned
    # on PhysicalAI-AV / NuRec reconstructions and nuPlan (25 h of camera views). Reads the "nuplan" rig: CAM_F0, CAM_B0,
    # CAM_L0, CAM_R0 = the NAVSIM rig, whole 1920x1080 frames stretched to 1148x672. ego block + a CONSTANT straight-ahead
    # goal (40, 60, 80 m ahead; Sudesh 16 Dec 00:31 IST). No command input, no route. Plan 10 poses at 0.3 s.
    # Weights: GitHub release v1.0.0 asset (93,230,101 B) + timm's DINOv2-B reg4 safetensors (346,344,168 B, pinned revision).
    "argus_plus": RoverSpec(
        name="argus_plus",
        adapter="adapters.argus_plus:ArgusPlusAdapter",
        repo="https://github.com/valeoai/Argus.git",
        repo_sha="b85aed614e9731565ae64a8fe02f80a39b9bbb5b",
        weights=(WeightSource(kind="url_file", subdir="argus_plus", files=("argus_dinov2_vitb14.pth",),
                              url="https://github.com/valeoai/Argus/releases/download/v1.0.0/argus_dinov2_vitb14.pth",
                              known_sha256=(("argus_dinov2_vitb14.pth",
                                             "81553e07b58f8f40791c51191c2300a8bfc092fe20fc2b18365a7801538a30b8"),)),
                 WeightSource(kind="url_file", subdir="argus_plus", files=("vit_base_patch14_reg4_dinov2.lvd142m.safetensors",),
                              url="https://huggingface.co/timm/vit_base_patch14_reg4_dinov2.lvd142m/resolve/"
                                  "3b06466a5548c52b8b98822e1390987695fcbf82/model.safetensors",
                              known_sha256=(("vit_base_patch14_reg4_dinov2.lvd142m.safetensors",
                                             "c24ecfb4a1d8ca79193f6b9efcffc461872a09ddac43a0931357e4802931a006"),))),
        cams=tuple(navsim_rig_cam(n, 1148, 672) for n in ("cam_f0", "cam_b0", "cam_l0", "cam_r0")),
        history_frames=1,
        spawn_back=16.0,
        plan=PlanSpec(poses=10, dt=0.3),
        single_input="uniform grey x4 cams (f0 b0 l0 r0) at 1148x672, zero speed, constant straight-ahead goal",
    ),
    # Alpamayo 2 Edge (NVlabs/alpamayo2-edge @02f55a7a, Apache-2.0; nvidia/Alpamayo2-Edge, OpenMDW-1.1, not gated, 2.65 B,
    # 5.3 GB bf16; README revision f8951d09 has the same LFS files as main). Six cameras x 22 frames at 10 Hz (sub_hz=10: the
    # adapter keeps the 2 s buffer), 20 ego poses, a REQUIRED navigation text that adapters/nav_text.py fills from the turn-level
    # command only ("Turn left" / "Go straight" / "Turn right"). Plan 64 poses at 0.1 s (6.4 s). The PhysicalAI-AV camera rig
    # is gated, so the six pinholes below use the camera names' fields of view and GUESSED mounting yaws (unverified);
    # one common 640x360 render that the official code resizes into each camera's pixel budget.
    "alpamayo2_edge": RoverSpec(
        name="alpamayo2_edge",
        adapter="adapters.alpamayo2_edge:Alpamayo2EdgeAdapter",
        repo="https://github.com/NVlabs/alpamayo2-edge.git",
        repo_sha="02f55a7aeabc1a2b9f7a80445c08e40bddc89f5e",
        weights=(WeightSource(kind="hf", subdir="alpamayo2_edge", repo="nvidia/Alpamayo2-Edge",
                              files=("00000.safetensors", "00001.safetensors", "config.json", "model.safetensors.index.json",
                                     "tokenizer.json", "tokenizer_config.json", "processor_config.json", "chat_template.jinja",
                                     "generation_config.json"),
                              known_sha256=(("00000.safetensors",
                                             "d13c1a427218baf7b7d365098c0f5496c0e5e6a6bf662836b8eebbe7eb7cfe7f"),
                                            ("00001.safetensors",
                                             "cfe424a7320ce729cd927b5ceaab4323a62443b50f461a2f5c0dd0b10634e0b5"),
                                            ("tokenizer.json",
                                             "06a854e66144d6675e604d22ccb5a39c35645d5caf651dee9ec78f5aa28ff615"))),),
        cams=(CamSpec("cam_cross_left", 640, 360, yaw_deg=70.0, forward=1.5, left=0.8, up=1.4, fov_deg=120.0),
              CamSpec("cam_front_wide", 640, 360, yaw_deg=0.0, forward=1.7, up=1.45, fov_deg=120.0),
              CamSpec("cam_cross_right", 640, 360, yaw_deg=-70.0, forward=1.5, left=-0.8, up=1.4, fov_deg=120.0),
              CamSpec("cam_rear_left", 640, 360, yaw_deg=150.0, forward=1.0, left=1.0, up=1.3, fov_deg=70.0),
              CamSpec("cam_rear_right", 640, 360, yaw_deg=-150.0, forward=1.0, left=-1.0, up=1.3, fov_deg=70.0),
              CamSpec("cam_front_tele", 640, 360, yaw_deg=0.0, forward=1.7, up=1.45, fov_deg=30.0)),
        history_frames=1,
        spawn_back=16.0,
        plan=PlanSpec(poses=64, dt=0.1),
        sub_hz=10,
        single_input="uniform grey x6 cams (22 frames), 'Go straight', zero speed",
    ),
    # B1 mirror-tied planner (Idea Creator, range_iter/r4_b1_mirror_spec_20261216.md; Sudesh 16 Dec 00:31 IST: a mirror-symmetric
    # architecture counts as in the model). Frozen DINOv2 ViT-S/14 (timm/vit_small_patch14_dinov2.lvd142m @4610ca14, Apache-2.0,
    # not gated, 88,240,510 B) on the ltfv7 stitch and its flip + ONE shared trainable head, symmetrised inside forward(). The head is
    # trained on public OpenScene mini (kaggle_b1/train_b1.py) and put in cache/weights/mirror_tied/head.pt by hand (no download
    # source). ltfv7's cameras, 8 poses at 0.5 s. Not in run_all_local.py's automatic laps until a head exists.
    "mirror_tied": RoverSpec(
        name="mirror_tied",
        adapter="adapters.mirror_tied:MirrorTiedAdapter",
        repo="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m",  # the only external part; the model code is mirror_tied_model.py
        repo_sha="4610ca143709d58a633b6397a74412c2c3842454",
        weights=(WeightSource(kind="url_file", subdir="mirror_tied", files=("vit_small_patch14_dinov2.lvd142m.safetensors",),
                              url="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/resolve/"
                                  "4610ca143709d58a633b6397a74412c2c3842454/model.safetensors",
                              known_sha256=(("vit_small_patch14_dinov2.lvd142m.safetensors",
                                             "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"),)),),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    # D1 v2 heading-memory planner (Idea Creator, range_iter/r5_designs_20261216.md REVISION v2). B1's frozen DINOv2 ViT-S/14 trunk and
    # mirror tie + a heading-memory token (ego yaw rate and speed integrated since the last command change, bounded turn prior), fed from
    # ego["can_bus_frames"] (ego_can_bus). The head is trained on public OpenScene mini (kaggle_d1/train_d1.py) and put in
    # cache/weights/heading_mem_d1/head.pt by hand (no download source). ltfv7's cameras, 8 poses at 0.5 s.
    "heading_mem_d1": RoverSpec(
        name="heading_mem_d1",
        adapter="adapters.heading_mem:HeadingMemAdapter",
        repo="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m",
        repo_sha="4610ca143709d58a633b6397a74412c2c3842454",
        weights=(WeightSource(kind="url_file", subdir="mirror_tied", files=("vit_small_patch14_dinov2.lvd142m.safetensors",),
                              url="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/resolve/"
                                  "4610ca143709d58a633b6397a74412c2c3842454/model.safetensors",
                              known_sha256=(("vit_small_patch14_dinov2.lvd142m.safetensors",
                                             "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"),)),),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
        ego_can_bus=True,  # yaw rate per frame for the heading memory (ego motion only)
    ),
    # D1 v3 heading-memory planner (Idea Creator, range_iter/r6_d1_v3_20261217.md): heading_mem_d1 with the memory fed by FiLM into the
    # 8 pose queries (no memory key), 30 % memory-only training rows, the bounded v3 reference and the command as onset intent only.
    # Head from kaggle_d1v3 (head_D1v3.pt, format heading_mem_d1v3-v1), placed by hand at cache/weights/heading_mem_d1v3/head.pt.
    "heading_mem_d1v3": RoverSpec(
        name="heading_mem_d1v3",
        adapter="adapters.heading_mem_v3:HeadingMemV3Adapter",
        repo="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m",
        repo_sha="4610ca143709d58a633b6397a74412c2c3842454",
        weights=(WeightSource(kind="url_file", subdir="mirror_tied", files=("vit_small_patch14_dinov2.lvd142m.safetensors",),
                              url="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/resolve/"
                                  "4610ca143709d58a633b6397a74412c2c3842454/model.safetensors",
                              known_sha256=(("vit_small_patch14_dinov2.lvd142m.safetensors",
                                             "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"),)),),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
        ego_can_bus=True,  # yaw rate per frame for the heading memory (ego motion only)
    ),
    # Head from kaggle_d1v31 (head_D1v31.pt, format heading_mem_d1v31-v1), placed by hand at cache/weights/heading_mem_d1v31/head.pt.
    # D1 v3.1 = D1 v3 FiLM head with the v3.1 memory dynamics (onset-anchored ref_lat, no lateral leak, slow clamped reference).
    "heading_mem_d1v31": RoverSpec(
        name="heading_mem_d1v31",
        adapter="adapters.heading_mem_v31:HeadingMemV31Adapter",
        repo="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m",
        repo_sha="4610ca143709d58a633b6397a74412c2c3842454",
        weights=(WeightSource(kind="url_file", subdir="mirror_tied", files=("vit_small_patch14_dinov2.lvd142m.safetensors",),
                              url="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/resolve/"
                                  "4610ca143709d58a633b6397a74412c2c3842454/model.safetensors",
                              known_sha256=(("vit_small_patch14_dinov2.lvd142m.safetensors",
                                             "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"),)),),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
        ego_can_bus=True,  # yaw rate per frame for the heading memory (ego motion only)
    ),
    # Visual-First B2 (Idea Creator, range_iter/r7_visual_b2_20261219.md): memory-free mirror-tied planner, DINOv2 ViT-S/14 trunk with
    # the top K (4, fallback 2) blocks + final LayerNorm trained on public OpenScene trainval (8 smallest camera shards, 49 logs) with
    # domain-general appearance randomization, + the B1 head. The checkpoint head_B2.pt (format visual_b2-v1, arm B2, symmetric true)
    # carries the head AND the full trained trunk, placed by hand at cache/weights/visual_b2/head.pt (or VISUAL_B2_HEAD); no download.
    # ltfv7's cameras, 8 poses at 0.5 s. Stateless, so probe_grid (PROBE_MEM_MODE unset or zero) works.
    "visual_b2": RoverSpec(
        name="visual_b2",
        adapter="adapters.visual_b2:VisualB2Adapter",
        repo="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m",  # architecture only; the trained trunk is in the checkpoint
        repo_sha="4610ca143709d58a633b6397a74412c2c3842454",
        weights=(),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    # Stage 3 (Idea Creator, range_iter/r8_b2v5_film_stage3_20261220.md): Visual-First B2 v5 seeing trunk (frozen) + B2 v5 kinematic
    # head with D1 v4's FiLM heading + lateral memory (HeadingMemoryV31). Checkpoint head_B2v5_mem.pt (format visual_b2_mem-v1, arm
    # B2v5mem, input_zoom 1.30, mask_accel True) carries head + FiLM AND the full frozen trunk, placed by hand at
    # cache/weights/visual_b2_mem/head.pt (or VISUAL_B2_MEM_HEAD); no download. Yaw change from ego history (no CAN bus needed).
    # ltfv7's cameras, 8 poses at 0.5 s. Stateful: probe_grid PROBE_MEM_MODE zero | injected.
    "visual_b2_mem": RoverSpec(
        name="visual_b2_mem",
        adapter="adapters.visual_b2_mem:VisualB2MemAdapter",
        repo="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m",  # architecture only; the frozen trunk is in the checkpoint
        repo_sha="4610ca143709d58a633b6397a74412c2c3842454",
        weights=(),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    # Alpamayo 1.5 (NVlabs/alpamayo1.5 @36aeb4c5, Apache-2.0; nvidia/Alpamayo-1.5-10B @b12f9671, OpenMDW-1.1, not gated, 10 B parameters,
    # 22.2 GB bf16 in 5 shards; the model code also reads the GATED nvidia/Cosmos-Reason2-8B config/tokenizer (auto-approved licence)).
    # A100 job. Four cameras x four frames at 10 Hz (sub_hz=10), 16 ego poses; navigation text empty unless ALPAMAYO_NAV=command
    # (adapters/nav_text.py strings). Plan 64 poses at 0.1 s. Same unverified pinhole stand-ins as alpamayo2_edge for the four cameras.
    "alpamayo15": RoverSpec(
        name="alpamayo15",
        adapter="adapters.alpamayo15:Alpamayo15Adapter",
        repo="https://github.com/NVlabs/alpamayo1.5.git",
        repo_sha="36aeb4c5938cbc2eb2aed33b22434773da4ab639",
        weights=(WeightSource(kind="hf", subdir="alpamayo15", repo="nvidia/Alpamayo-1.5-10B",
                              files=("model-00001-of-00005.safetensors", "model-00002-of-00005.safetensors", "model-00003-of-00005.safetensors",
                                     "model-00004-of-00005.safetensors", "model-00005-of-00005.safetensors", "model.safetensors.index.json", "config.json"),
                              known_sha256=(("model-00001-of-00005.safetensors",
                                             "537259bb56815f9dfdcb028d5606e84dff5ab0c8e0e559782d63d91b6671d15c"),
                                            ("model-00002-of-00005.safetensors",
                                             "18841e5049b7836c16c034123ae6d40b2ff0414f9f77008bc7ca72490302a47b"),
                                            ("model-00003-of-00005.safetensors",
                                             "e8953b27fe827a60604a006b07ab1216fe766375f9926d1c3bd5ecee84ecef78"),
                                            ("model-00004-of-00005.safetensors",
                                             "604f0c0f19986f363a23a1e0b5736eedadd231ca285beab28d5db968a1d37602"),
                                            ("model-00005-of-00005.safetensors",
                                             "9d889c09634e5a21b4c957957ede2cdab4418c268ee1d870c1f942d04242adf6"))),),
        cams=(CamSpec("cam_cross_left", 640, 360, yaw_deg=70.0, forward=1.5, left=0.8, up=1.4, fov_deg=120.0),
              CamSpec("cam_front_wide", 640, 360, yaw_deg=0.0, forward=1.7, up=1.45, fov_deg=120.0),
              CamSpec("cam_cross_right", 640, 360, yaw_deg=-70.0, forward=1.5, left=-0.8, up=1.4, fov_deg=120.0),
              CamSpec("cam_front_tele", 640, 360, yaw_deg=0.0, forward=1.7, up=1.45, fov_deg=30.0)),
        history_frames=1,
        spawn_back=16.0,
        plan=PlanSpec(poses=64, dt=0.1),
        sub_hz=10,
        single_input="uniform grey x4 cams (16 frames), empty navigation text, zero speed",
    ),
    # SimWAM on Waymo E2E (H-EmbodVis/SimWAM @1433ee7e, MIT code; weights card "other"; base Wan2.2-TI2V-5B). One front camera, 480 x 512
    # after a plain squash of a 3:2 image, [vx, vy, ax, ay, command(4)], fixed-prompt T5 context, 20 XY points at 0.25 s (no heading:
    # derived_tangent). A100 job. Each checkpoint is 12.04 GB; the Wan2.2 VAE (safetensors, 1.41 GB) comes from ModelScope.
    # The front camera is a stand-in: Waymo's FRONT is 1920 x 1280 at roughly 50 deg horizontal field of view (unverified here), mount guessed.
    "simwam_waymo_rl": RoverSpec(
        name="simwam_waymo_rl",
        adapter="adapters.simwam:SimWamWaymoAdapter",
        repo="https://github.com/H-EmbodVis/SimWAM.git",
        repo_sha="1433ee7e06a62bd8b89da74455df0d82bda7b726",
        weights=(WeightSource(kind="hf", subdir="simwam_waymo_rl", repo="H-EmbodVis/SimWAM",
                              files=("weights/SimWAM-Waymo-RL.pt", "data/waymo_dataset_stats.json"),
                              known_sha256=(("weights/SimWAM-Waymo-RL.pt",
                                             "fbca08c1b2f08b723c5b65ff2ad1541935cac09e28b65354bb843c3c3e888aaf"),
                                            ("data/waymo_dataset_stats.json",
                                             "122d88719ffb8b8b5f4b1ab2839e8a9c48605e68ea1ba23b8665dfd4912236ff"))),
                 WeightSource(kind="url_file", subdir="simwam_base/DiffSynth-Studio/Wan-Series-Converted-Safetensors",
                              files=("Wan2.2_VAE.safetensors",),
                              url="https://modelscope.cn/models/DiffSynth-Studio/Wan-Series-Converted-Safetensors/resolve/master/Wan2.2_VAE.safetensors",
                              known_sha256=(("Wan2.2_VAE.safetensors",
                                             "0e913a2ca571c75fcb63385a8edadcca73454af5842596cb1ad11e4142590996"),))),
        cams=(CamSpec("cam_front", 960, 640, yaw_deg=0.0, forward=1.6, up=1.9, fov_deg=50.0),),
        history_frames=1,
        spawn_back=16.0,
        plan=PlanSpec(poses=20, dt=0.25, fields="xy"),
        single_input="uniform grey front camera 960x640, straight command, zero speed",
    ),
    # The imitation-learning control of simwam_waymo_rl: same code, camera, input and plan; weights/SimWAM-Waymo-IL.pt (supervised, step 52140).
    "simwam_waymo_il": RoverSpec(
        name="simwam_waymo_il",
        adapter="adapters.simwam:SimWamWaymoAdapter",
        repo="https://github.com/H-EmbodVis/SimWAM.git",
        repo_sha="1433ee7e06a62bd8b89da74455df0d82bda7b726",
        weights=(WeightSource(kind="hf", subdir="simwam_waymo_il", repo="H-EmbodVis/SimWAM",
                              files=("weights/SimWAM-Waymo-IL.pt", "data/waymo_dataset_stats.json"),
                              known_sha256=(("weights/SimWAM-Waymo-IL.pt",
                                             "98a57522e546919a4810bcfbb00dc1dab62c289939c8531df923f738b31c8172"),
                                            ("data/waymo_dataset_stats.json",
                                             "122d88719ffb8b8b5f4b1ab2839e8a9c48605e68ea1ba23b8665dfd4912236ff"))),
                 WeightSource(kind="url_file", subdir="simwam_base/DiffSynth-Studio/Wan-Series-Converted-Safetensors",
                              files=("Wan2.2_VAE.safetensors",),
                              url="https://modelscope.cn/models/DiffSynth-Studio/Wan-Series-Converted-Safetensors/resolve/master/Wan2.2_VAE.safetensors",
                              known_sha256=(("Wan2.2_VAE.safetensors",
                                             "0e913a2ca571c75fcb63385a8edadcca73454af5842596cb1ad11e4142590996"),))),
        cams=(CamSpec("cam_front", 960, 640, yaw_deg=0.0, forward=1.6, up=1.9, fov_deg=50.0),),
        history_frames=1,
        spawn_back=16.0,
        plan=PlanSpec(poses=20, dt=0.25, fields="xy"),
        single_input="uniform grey front camera 960x640, straight command, zero speed",
    ),
    # CLOVER (WilliamXuanYu/CLOVER @6aba8b7, Apache-2.0; arXiv 2605.15120): DrivoR-based proposal scoring. DINOv2
    # ViT-S/14-reg4 + LoRA (rank 32) -> 16 register tokens per camera, 64 proposals (8 poses, 0.5 s), PDM sub-score scorer,
    # argmax proposal. Checkpoint stage2.ckpt (release `ckpt`, 420,452,435 B): student 467 tensors loaded strictly +
    # training-only teacher 467 tensors skipped. Camera-only (clover.yaml lidar_pc: []), NAVSIM rig f0, b0, l0, r0 at
    # 1148x672, status = pose 0, velocity, acceleration, command.
    "clover": RoverSpec(
        name="clover",
        adapter="adapters.clover:CloverAdapter",
        repo="https://github.com/WilliamXuanYu/CLOVER.git",
        repo_sha="6aba8b7b08a6b2cdba1ecee9325e51a544dd64c3",
        weights=(WeightSource(kind="url_file", subdir="clover", files=("stage2.ckpt",),
                              url="https://github.com/WilliamXuanYu/CLOVER/releases/download/ckpt/stage2.ckpt",
                              # GitHub release asset digest (API), checked against the downloaded bytes on 2026-12-23
                              known_sha256=(("stage2.ckpt",
                                             "eb9469d4f615dee15075790d98c4a57883dc0799f4163a8800d19dd79e076b0a"),)),),
        cams=tuple(navsim_rig_cam(n, 1148, 672) for n in ("cam_f0", "cam_b0", "cam_l0", "cam_r0")),
        history_frames=1,
        spawn_back=16.0,
        single_input="gradient 1148x672 x4 cameras (f0 b0 l0 r0), straight command, zero speed",
    ),
    # World4Scorer (World4Scorer/World4Scorer @1014600, Apache-2.0; arXiv 2609.36438): DrivoR-based proposal scoring whose
    # scorer is one shared future predictor giving every candidate a predicted state. DINOv2 ViT-S/14-reg4 + LoRA (rank 32),
    # 16 register tokens per camera, 64 proposals (8 poses, 0.5 s). Checkpoint weights/w4s_navsim_ep23.ckpt (HF
    # pei2333/World4Scorer, 242,341,096 B, seed 3 epoch 23): 431 tensors loaded strictly. Camera-only (drivoR.yaml
    # lidar_pc: []), NAVSIM rig f0, b0, l0, r0 at 1148x672, status = pose 0, velocity, acceleration, command. The
    # NAVSIM-v2 inertial re-ranking is not used.
    "world4scorer": RoverSpec(
        name="world4scorer",
        adapter="adapters.world4scorer:World4ScorerAdapter",
        repo="https://github.com/World4Scorer/World4Scorer.git",
        repo_sha="1014600b0c007fc05908f3d6799d6a0642d6fd7c",
        weights=(WeightSource(kind="hf", subdir="world4scorer", repo="pei2333/World4Scorer",
                              files=("weights/w4s_navsim_ep23.ckpt",),
                              # LFS sha256 from the HF API (revision 593ead34), = the README digest, checked on 2026-12-23
                              known_sha256=(("weights/w4s_navsim_ep23.ckpt",
                                             "22604f83dda8a2bd2dd05356fca8457f0c7dc78439f47db396e5c85d74971a44"),)),),
        cams=tuple(navsim_rig_cam(n, 1148, 672) for n in ("cam_f0", "cam_b0", "cam_l0", "cam_r0")),
        history_frames=1,
        spawn_back=16.0,
        single_input="gradient 1148x672 x4 cameras (f0 b0 l0 r0), straight command, zero speed",
    ),
    # WA-JEPA (AFARI-Research/WA-JEPA): V-JEPA 2.1 ViT-L world-action model, 4 cameras (l0 f0 r0 b0) x 4 history frames
    # at 256x512 (cv2.resize, no crop) + 4 past ego poses + command/velocity/acceleration. HF AFARI-Research/WA-JEPA.
    "wa_jepa": RoverSpec(
        name="wa_jepa",
        adapter="adapters.wa_jepa:WaJepaAdapter",
        repo="https://github.com/AFARI-Research/WA-JEPA.git",
        repo_sha="bec29660f5ea46ac73db8e2d0c33c8d1a72c23ad",
        weights=(WeightSource(kind="hf", subdir="wa_jepa", repo="AFARI-Research/WA-JEPA",
                              files=("model_state_dict.pt",),
                              known_sha256=(("model_state_dict.pt",
                                             "e1d3be013de7dbaa5a6c30925a0d2f91e6ce1a6b17a75ca73fe01a1abe6d6408"),)),),
        cams=tuple(navsim_rig_cam(n, 512, 256) for n in ("cam_l0", "cam_f0", "cam_r0", "cam_b0")),
        history_frames=4,
        spawn_back=16.0,
        single_input="uniform grey 512x256 x4 cams x4 frames, straight command, zero speed",
    ),
    # DA-WAM (LeapWM/da-wam): V-JEPA 2.1 ViT-L, front camera current + previous frame, [28:-28] crop -> 512x256,
    # 32 proposals scored with candidate future latents. HF Ruiguo1/DA-WAM checkpoints/navsim_final.ckpt.
    "da_wam": RoverSpec(
        name="da_wam",
        adapter="adapters.da_wam:DaWamAdapter",
        repo="https://github.com/LeapWM/da-wam.git",
        repo_sha="2a97cafde7d75f9d2e7642dc027e1432f3600cc1",
        weights=(WeightSource(kind="hf", subdir="da_wam", repo="Ruiguo1/DA-WAM",
                              files=("checkpoints/navsim_final.ckpt",),
                              known_sha256=(("checkpoints/navsim_final.ckpt",
                                             "7aa1d473c2a60a041c55bd4445a9c63726d53ef92afa20a9eb07f4ccd6a92de1"),)),),
        cams=(navsim_rig_cam("cam_f0", 512, 256, crop_top=28, crop_bottom=28),),
        history_frames=2,
        spawn_back=16.0,
        single_input="uniform grey front camera 512x256, two frames, straight command, zero speed",
    ),
    # DVGT-2 (wzzheng/DVGT): DINOv3 ViT-L/16 streaming geometry + diffusion trajectory head, 6 of DVGT's 8 OpenScene
    # views (l1 / r1 have no Range rig pose) at 512x288, 4 frames; cameras only (enable_ego_status False).
    "dvgt2": RoverSpec(
        name="dvgt2",
        adapter="adapters.dvgt2:Dvgt2Adapter",
        repo="https://github.com/wzzheng/DVGT.git",
        repo_sha="51cf3f6d11fdff8bc7e2bbe1a88f71665ccb2236",
        weights=(WeightSource(kind="hf", subdir="dvgt2", repo="RainyNight/DVGT-2", files=("dvgt2.pt",),
                              known_sha256=(("dvgt2.pt",
                                             "a1dafdfbe022824f36fe379531d24b50398509375c06fef2aafb0008b0744af6"),)),),
        cams=tuple(navsim_rig_cam(n, 512, 288) for n in ("cam_f0", "cam_b0", "cam_l0", "cam_l2", "cam_r0", "cam_r2")),
        history_frames=4,
        spawn_back=16.0,
        single_input="uniform grey 512x288 x6 cams (f0 b0 l0 l2 r0 r2) x4 frames",
    ),
    # SparseDriveV2 (swc-17/SparseDriveV2 @696ef779, ECCV 2026): factorized path x velocity vocabulary scoring,
    # ResNet-34. HF wenchaosun/SparseDriveV2 sparsedrive_navsimv1_92p2.ckpt (536,373,288 B) + the 3 vocabulary files.
    # cams config order cam_l0, cam_f0, cam_r0, each 1920x1080 -> 512x288, crop rows 32..288 (= crop_top 120 of the
    # original). Camera only (lidar_pc: []); status = command + velocity + acceleration (adapters/sparsedrive_v2.py).
    "sparsedrive_v2": RoverSpec(
        name="sparsedrive_v2",
        adapter="adapters.sparsedrive_v2:SparseDriveV2Adapter",
        repo="https://github.com/swc-17/SparseDriveV2.git",
        repo_sha="696ef77924eb9e0a4b4047d013a50e9854bfa026",
        weights=(WeightSource(kind="hf", subdir="sparsedrive_v2", repo="wenchaosun/SparseDriveV2",
                              files=("sparsedrive_navsimv1_92p2.ckpt", "path_1024.npy", "velocity_256.npy",
                                     "trajectory_1024_256.npz"),
                              # LFS sha256 from the HF API (revision 42c15531), verified on a full download 2026-12-23
                              known_sha256=(("sparsedrive_navsimv1_92p2.ckpt",
                                             "330072b133981f77b0b18b669216ad50b211552a82ea45ac52d507ec9021a735"),
                                            ("path_1024.npy",
                                             "97ff2e843c264fa15a38a6a3920985fd4bdb8f387ef409b2a97d44eb5c88f9c1"),
                                            ("velocity_256.npy",
                                             "acfaa8699401a20283c2744f7ea4beb4f8c734f3a3f145ca0366a3ba6abae2ee"),
                                            ("trajectory_1024_256.npz",
                                             "94868f922fcd7ac3a027057476ddf630948c908053fec483d8936e84b2ad8683"))),),
        cams=(navsim_rig_cam("cam_l0", 512, 256, crop_top=120),
              navsim_rig_cam("cam_f0", 512, 256, crop_top=120),
              navsim_rig_cam("cam_r0", 512, 256, crop_top=120)),
        history_frames=1,
        spawn_back=16.0,
    ),
    # MeanFuser (wjl2244/MeanFuser @8de8ba62, CVPR 2026): one-step MeanFlow proposals + ARM reconstruction, ResNet-34,
    # latent (camera only). Google Drive meanfuser_pdms_89.0.ckpt (222,791,999 B). ltf's 1024x256 stitch +
    # command + velocity + acceleration (adapters/meanfuser.py).
    "meanfuser": RoverSpec(
        name="meanfuser",
        adapter="adapters.meanfuser:MeanfuserAdapter",
        repo="https://github.com/wjl2244/MeanFuser.git",
        repo_sha="8de8ba6244834645192e318dcc437d124cfd6872",
        weights=(WeightSource(kind="gdrive_file", subdir="meanfuser", files=("meanfuser_pdms_89.0.ckpt",),
                              url="https://drive.google.com/uc?id=16989kIYhM3wQgxjSKvRFfK9cdKZfuU2P",
                              known_sha256=(("meanfuser_pdms_89.0.ckpt",
                                             "023d3e7de4e5ed9bb2f7a00ac3e22e219ad8ef436883f390802a12aa759732bc"),)),),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    # BeyondDrive = MeanFuser + BeyondDrive (wjl2244/BeyondDrive @f0c6abe7, ECCV 2026): MeanFuser trained with
    # BeyondDrive's negative-sample loss (training only). Google Drive id 1yXXlCLWfywht1S1wGliNow5e56_0-9YN
    # (222,797,305 B). Same inputs as meanfuser (adapters/meanfuser.py). BeyondDrive's FlowPolicy checkpoint is a
    # LiDAR model (no lidar_latent; eval script latent=False) and is not a rover.
    "beyonddrive": RoverSpec(
        name="beyonddrive",
        adapter="adapters.meanfuser:MeanfuserAdapter",
        repo="https://github.com/wjl2244/BeyondDrive.git",
        repo_sha="f0c6abe74c77c114f6084e528f0fde3c0b79d0f5",
        weights=(WeightSource(kind="gdrive_file", subdir="beyonddrive",
                              files=("meanfuser_beyonddrive_pdms_90.3.ckpt",),
                              url="https://drive.google.com/uc?id=1yXXlCLWfywht1S1wGliNow5e56_0-9YN",
                              known_sha256=(("meanfuser_beyonddrive_pdms_90.3.ckpt",
                                             "32c4e72c996347f78769341fa2dfe7fd60c28c3f873d7ba440315776b8533e19"),)),),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    # GenAD (Generative End-to-End Autonomous Driving; Zheng, Song, Guo et al., ECCV 2024, arXiv 2402.11502),
    # official nuScenes checkpoint from wzzheng/GenAD (Apache-2.0) @b16667f4. Checkpoint checkpoints.pth from the
    # official Google Drive link (826,573,385 B; meta: VADCustomNuScenesDataset, epoch 58, iter 203986, use_lidar=False).
    # Runs on wzzheng/GenAD's own merged pure-Python closed-loop/mmcv/ library (adapters/genad.py). Cameras (0.4 scale:
    # 640x360 -> pad 640x384) + CAN bus + 3-way driving command only (ego_his_encoder=None, ego_lcf_feat_idx=None).
    "genad": RoverSpec(
        name="genad",
        adapter="adapters.genad:GenadAdapter",
        repo="https://github.com/wzzheng/GenAD.git",
        repo_sha="b16667f4a51612b577360c5df4fcdebc3e6f0d55",
        weights=(WeightSource(kind="gdrive_file", subdir="genad", files=("checkpoints.pth",),
                              url="https://drive.google.com/uc?id=1F-2riER160-3pFMXF2KdiINwOWPSbcdG",
                              known_sha256=(("checkpoints.pth",
                                             "4db9c18fa4e8a3bafdbbb0b9476b9d8e9acbd1b8cc836951dfe684a451f66123"),)),),
        cams=tuple(nuscenes_rig_cam(ch, 0.4) for ch in NUSCENES_RIG),
        history_frames=3,  # queue_length = 3 (2 previous keyframes + current, 0.5 s apart)
        spawn_back=16.0,
        route="navsim4",  # adapters/genad.py maps NAVSIM one-hot onto nuScenes (Right, Left, Straight); auto -> nusc3s
        plan=PlanSpec(poses=6, dt=0.5, fields="xy"),
        ego_can_bus=True,
    ),
    # PWM (Policy World Model; Zhao, Fu, Wang, Wang, Lu, NeurIPS 2025, arXiv 2510.19654), official NAVSIM checkpoint
    # from 6550Zhao/Policy-World-Model @c67e4b90 and zzzz12334/Policy_World_Model (Hugging Face). Single front camera
    # cam_f0 at 10 Hz (sub_hz=10, 20-frame / 2 s history -> 448x256 context + 224x128 dynamic) + NAVSIM ego status
    # (vx, vy, ax, ay, 4-way driving command). Compressive_magvit_v2 VQ (904/904 tensors, 207.8M, FP32) + Showo Phi-1.5
    # (452/452 tensors, 1,493.3M, FP16 on CUDA T4 / FP32 on CPU, no BF16, no FlashAttention) -> 8 NAVSIM xyh poses at 0.5 s.
    "pwm": RoverSpec(
        name="pwm",
        adapter="adapters.pwm:PwmAdapter",
        repo="https://github.com/6550Zhao/Policy-World-Model.git",
        repo_sha="c67e4b90364d8e94ff54fba4905ea2550c8ea138",
        weights=(
            WeightSource(
                kind="hf",
                subdir="pwm",
                repo="zzzz12334/Policy_World_Model",
                files=(
                    "ckpt_sft_navsim/unwrapped_model/config.json",
                    "ckpt_sft_navsim/unwrapped_model/pytorch_model.bin",
                    "tokenizer/unwrapped_model/config.json",
                    "tokenizer/unwrapped_model/diffusion_pytorch_model.safetensors",
                ),
                known_sha256=(
                    ("ckpt_sft_navsim/unwrapped_model/config.json",
                     "8ec11930aa521f0736b6b8380fcf38e020cdae8750697700829bc4b82be42383"),
                    ("ckpt_sft_navsim/unwrapped_model/pytorch_model.bin",
                     "d86bd78731a4a09691bf7c30c830638bc144f6db310d880bb3a0f69e5c6cd7e7"),
                    ("tokenizer/unwrapped_model/config.json",
                     "b8f4ce4075f64037cb74fb5253d97cec864bad01965012483fb3f7150cbe0ffd"),
                    ("tokenizer/unwrapped_model/diffusion_pytorch_model.safetensors",
                     "f2e857b787be90666409989b798349f81ec9f3a39979070c83d96a6d2e39bdd6"),
                ),
            ),
            WeightSource(
                kind="hf",
                subdir="pwm/phi-1_5",
                repo="microsoft/phi-1_5",
                files=(
                    "config.json",
                    "tokenizer_config.json",
                    "vocab.json",
                    "merges.txt",
                    "tokenizer.json",
                    "added_tokens.json",
                    "special_tokens_map.json",
                ),
            ),
        ),
        cams=(navsim_rig_cam("cam_f0", 448, 256),),
        history_frames=1,
        spawn_back=16.0,
        sub_hz=10,
    ),
    "worlddrive": RoverSpec(
        name="worlddrive",
        adapter="adapters.worlddrive:WorldDriveAdapter",
        repo="https://github.com/TabGuigui/WorldDrive.git",
        repo_sha="5885f8af5d0b4fe46c794953899257c9bf127d81",
        weights=(
            WeightSource(
                kind="hf",
                subdir="worlddrive",
                repo="tabguigui/WorldDrive",
                files=(
                    "worlddrive_stage2_train_89p2_pdms.ckpt",
                    "trajectory_anchors_256.npy",
                ),
                known_sha256=(
                    ("worlddrive_stage2_train_89p2_pdms.ckpt",
                     "a9facb540cc8a76641629dc768e99464961d4964e377841e227db78f534ee158"),
                    ("trajectory_anchors_256.npy",
                     "44f64a763473c3a80482aaa3f78669445f56af40a1c00741a351c6c0650e758b"),
                ),
            ),
            WeightSource(
                kind="hf",
                subdir="worlddrive/cogvideox_2b",
                repo="zai-org/CogVideoX-2b",
                files=(
                    "vae/config.json",
                    "vae/diffusion_pytorch_model.safetensors",
                ),
                known_sha256=(
                    ("vae/config.json",
                     "fb212585242726f5d963271357731c78481da25cc29bdd5c2b9cb058c43f8688"),
                    ("vae/diffusion_pytorch_model.safetensors",
                     "a410e48d988c8224cef392b68db0654485cfd41f345f4a3a81d3e6b765bb995e"),
                ),
            ),
        ),
        cams=(navsim_rig_cam("cam_f0", 1024, 512, crop_top=28, crop_bottom=28),),
        history_frames=4,
        spawn_back=16.0,
    ),
    "impromptu_vla": RoverSpec(
        name="impromptu_vla",
        adapter="adapters.impromptu_vla:ImpromptuVlaAdapter",
        repo="https://github.com/ahydchh/Impromptu-VLA.git",
        repo_sha="84f0f8516ea78f6dc0325c373fd90b7fdb07d029",
        weights=(
            WeightSource(
                kind="hf",
                subdir="impromptu_vla",
                repo="aaaaaap/ImpromptuVLAModel",
                files=(
                    "3B_AD_finetune/config.json",
                    "3B_AD_finetune/generation_config.json",
                    "3B_AD_finetune/preprocessor_config.json",
                    "3B_AD_finetune/chat_template.json",
                    "3B_AD_finetune/added_tokens.json",
                    "3B_AD_finetune/special_tokens_map.json",
                    "3B_AD_finetune/tokenizer_config.json",
                    "3B_AD_finetune/tokenizer.json",
                    "3B_AD_finetune/vocab.json",
                    "3B_AD_finetune/merges.txt",
                    "3B_AD_finetune/model.safetensors.index.json",
                    "3B_AD_finetune/model-00001-of-00002.safetensors",
                    "3B_AD_finetune/model-00002-of-00002.safetensors",
                ),
                known_sha256=(
                    ("3B_AD_finetune/config.json",
                     "b8c4db0026326e3e78c22a6774e0653721f79117db4bd3fe0b6204544449631b"),
                    ("3B_AD_finetune/generation_config.json",
                     "c685cb6ca7485922d0c1778c30da8102e0fbeeda9d1fbe58fc19c327ac79ea8c"),
                    ("3B_AD_finetune/preprocessor_config.json",
                     "59689b97e9256755ad0e19fd5211ac6678c0d800b138f060065da09b29ea0b96"),
                    ("3B_AD_finetune/chat_template.json",
                     "94174d7176c52a7192f96fc34eb2cf23c7c2059d63cdbfadca1586ba89731fb7"),
                    ("3B_AD_finetune/added_tokens.json",
                     "58b54bbe36fc752f79a24a271ef66a0a0830054b4dfad94bde757d851968060b"),
                    ("3B_AD_finetune/special_tokens_map.json",
                     "76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd"),
                    ("3B_AD_finetune/tokenizer_config.json",
                     "312cb79d501e0331c3b0afe78b26a4c5f771f0a6cab4f1d1dbc6664f7e9c2249"),
                    ("3B_AD_finetune/tokenizer.json",
                     "9c5ae00e602b8860cbd784ba82a8aa14e8feecec692e7076590d014d7b7fdafa"),
                    ("3B_AD_finetune/vocab.json",
                     "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
                    ("3B_AD_finetune/merges.txt",
                     "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"),
                    ("3B_AD_finetune/model.safetensors.index.json",
                     "eafcf7eb80f0e63f73ef902b792726372d9a5ac90f7c724898006882705360da"),
                    ("3B_AD_finetune/model-00001-of-00002.safetensors",
                     "063af7f80a3eb298868b2b1af623b3f46f377ad9c776b5b7e99e314c41c81d73"),
                    ("3B_AD_finetune/model-00002-of-00002.safetensors",
                     "63ffa61f324f181a2bd4c0045f82893eb95e0ababc64ea6edbbd15f2b106f9a2"),
                ),
            ),
        ),
        # nuScenes CAM_FRONT at 0.5x (800x450); Qwen2VLImageProcessor(max_pixels=262144) resizes to 672x364 (identical to 1600x900)
        cams=(nuscenes_rig_cam("CAM_FRONT", 0.5),),
        history_frames=4,
        spawn_back=16.0,
        route="navsim4",  # command-free model; auto resolves to nusc3s
        plan=PlanSpec(frame="navsim_ego", poses=6, dt=0.5, fields="xy"),
        ego_can_bus=True,
    ),
    # UniDriveVLA (Xiaomi Research, arXiv 2604.02190; xiaomi-research/unidrivevla @9ab5308c, Apache-2.0):
    # Unified perception + planning driving VLA built on Qwen3-VL-2B-Instruct (with 196 LoRA layers r=64, alpha=128) +
    # Qwen3 perception & action experts + SparseDrive-style UnifiedPerceptionDecoder (6 layers: 3 stage1 + VLM + 3 stage2)
    # + 10-step Euler flow-matching trajectory decoder. Official nuScenes Stage-3 2B checkpoint from HF
    # owl10/UniDriveVLA_Nusc_Base_Stage3 (UniDriveVLA_Stage3_Nuscenes_2B.pt: 6,119,289,574 B, sha256 3e0d8eeb...,
    # 3,069 tensors, 3,369.5M params) + Qwen/Qwen3-VL-2B-Instruct tokenizer/processor configs (8 files, ~11.3 MB,
    # all sha256-pinned). 6 nuScenes cameras at 960x544 (scale 544/900, crop_left=3) + 4-step ego history (1.5 s at
    # 0.5 s) + 3-way nuScenes turn command (no LiDAR, no target point, no GT ego_status at test time). Pure FP16 +
    # PyTorch SDPA (action_out_proj & RoPE inv_freq FP32; no BF16, no FlashAttention; 9.20 GB peak RSS on CPU,
    # ~7.5-8.5 GB expected VRAM on 16 GB T4). Plan: 6 x 0.5 s LiDAR (x right, y forward) -> NAVSIM ego FLU (xy).
    "unidrivevla": RoverSpec(
        name="unidrivevla",
        adapter="adapters.unidrivevla:UniDriveVlaAdapter",
        repo="https://github.com/xiaomi-research/unidrivevla.git",
        repo_sha="9ab5308c8146cd1124d11cbc315144852b56b5bb",
        weights=(
            WeightSource(
                kind="hf",
                subdir="unidrivevla",
                repo="owl10/UniDriveVLA_Nusc_Base_Stage3",
                files=("UniDriveVLA_Stage3_Nuscenes_2B.pt",),
                known_sha256=(
                    ("UniDriveVLA_Stage3_Nuscenes_2B.pt",
                     "3e0d8eeb662ae919bb989c2896d5653bc5068426e1e528ddd83fde7dd6dee0db"),
                ),
            ),
            WeightSource(
                kind="hf",
                subdir="unidrivevla_cfg",
                repo="Qwen/Qwen3-VL-2B-Instruct",
                files=(
                    "config.json",
                    "generation_config.json",
                    "preprocessor_config.json",
                    "chat_template.json",
                    "tokenizer_config.json",
                    "tokenizer.json",
                    "vocab.json",
                    "merges.txt",
                ),
                known_sha256=(
                    ("config.json", "bec4b3d446efa05807365c9e1cec03ac590836879d02f3a6da879971154bdd3b"),
                    ("generation_config.json", "1e241830b48b397cb0900101421df5450baddc7adf01e5fc86b5615865f3bae4"),
                    ("preprocessor_config.json", "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516"),
                    ("chat_template.json", "6f8a6a55027e3da5160105556cda5dd69f6423f1c32645f6730d32de7773d0c4"),
                    ("tokenizer_config.json", "c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399"),
                    ("tokenizer.json", "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7"),
                    ("vocab.json", "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
                    ("merges.txt", "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"),
                ),
            ),
        ),
        # 6 nuScenes cameras in VAD/SparseDrive order at ResizeCropFlipImage test geometry:
        # resize = max(544/900, 960/1600) = 544/900 -> 967x544, center-cropped crop_w = 3 -> 960x544
        cams=tuple(nuscenes_rig_crop_cam(ch, 544.0 / 900.0, 960, 544, 0, crop_left=3) for ch in NUSCENES_RIG),
        history_frames=4,  # 1.5 s ego history at 0.5 s intervals (hist_steps=4 in LoadAnnotations3D_E2E)
        spawn_back=16.0,
        route="navsim4",  # mapped to nuScenes 3-way [Right, Left, Straight] via adapters.vad.vad_command
        plan=PlanSpec(poses=6, dt=0.5, fields="xy"),  # 6 x 0.5 s LiDAR (x right, y forward) -> NAVSIM ego FLU
        ego_can_bus=True,  # pose snapshot for T_global / T_global_inv and timestamp
    ),
    # ResWorld (Temporal Residual World Model for End-to-End Autonomous Driving; Zhang et al., ICLR 2026,
    # arXiv 2602.10884), official nuScenes checkpoint: mengtan00/ResWorld @a5ae9730, resworld.pth from the README's
    # Google Drive link (323,621,057 B, sha256 3a605c0d..., 704 tensors, 80.8M params, FP32). BEVDet-style ResNet-50 +
    # RCSample view transform on 3 keyframes, temporal-residual scene tokens, 3 command modes x 6 offsets.
    # Runs on ResWorld's own modules over the Bench2DriveZoo merged pure-Python mmcv (adapters/resworld.py).
    # 6 nuScenes cameras (704x256) + the rover's own pose / CAN bus + 3-way command (ego_lcf_feat_idx=None).
    "resworld": RoverSpec(
        name="resworld",
        adapter="adapters.resworld:ResworldAdapter",
        repo="https://github.com/mengtan00/ResWorld.git",
        repo_sha="a5ae973001dd6001d95b3389020a9e263d73a56e",
        weights=(WeightSource(kind="gdrive_file", subdir="resworld", files=("resworld.pth",),
                              url="https://drive.google.com/uc?id=12mlspkNBLhMrwpRZJGlC4hfWU07Yt9V9",
                              known_sha256=(("resworld.pth",
                                             "3a605c0d79baea5d4d6b5de6440c4b24be6d7ded90c2610b5503537e8cd05c34"),)),),
        # BEVDet camera order; test aug resize 704/1600 = 0.44 (1600x900 -> 704x396), crop the top 140 rows -> 704x256
        cams=tuple(nuscenes_rig_crop_cam(ch, 0.44, 704, 256, 140)
                   for ch in ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK",
                              "CAM_BACK_RIGHT")),
        history_frames=3,  # multi_adj_frame_id_cfg (1, 3, 1): current + 2 previous keyframes, 0.5 s apart
        spawn_back=16.0,
        route="navsim4",  # adapters/resworld.py maps the NAVSIM one-hot onto nuScenes (Right, Left, Straight)
        plan=PlanSpec(poses=6, dt=0.5, fields="xy"),  # ego_fut_preds: 6 offsets, LiDAR frame (x right / y forward)
        ego_can_bus=True,
    ),
    # UncAD (Towards Safe End-to-end Autonomous Driving via Online Map Uncertainty; Yang et al., ICRA 2025),
    # official nuScenes VAD_unc checkpoint: pengxuanyang/UncAD @50dd4b58, VAD_UncAD.pth from the README's Google
    # Drive link (711,151,988 B, sha256 15c59e18..., 1133 tensors). Camera-only VAD with a Laplace map head and
    # 3 command modes x 6 motion modes; the official uncertainty-aware select picks the planned trajectory.
    "uncad": RoverSpec(
        name="uncad",
        adapter="adapters.uncad:UncadAdapter",
        repo="https://github.com/pengxuanyang/UncAD.git",
        repo_sha="50dd4b586a82d7ed235b3432dc5ce89e506bd162",
        weights=(WeightSource(kind="gdrive_file", subdir="uncad", files=("VAD_UncAD.pth",),
                              url="https://drive.google.com/uc?id=1v8ckftOywZe4r6rzp7WwifRR3KpMH8os",
                              known_sha256=(("VAD_UncAD.pth",
                                             "15c59e18d1fb6dcdc4bc88a526204b343cf0db582a5909eb98f98e43bfa3ff2c"),)),),
        cams=tuple(nuscenes_rig_cam(ch, 0.8) for ch in NUSCENES_RIG),
        history_frames=4,
        spawn_back=16.0,
        route="navsim4",
        plan=PlanSpec(poses=6, dt=0.5, fields="xy"),
        ego_can_bus=True,
    ),
    # ChainFlow-VLA (AFARI-Research/ChainFlow-VLA @0f3565f6, NeurIPS 2026; arXiv 2605.23270): DrivoR-style DINOv2
    # ViT-S/14-reg4 + LoRA scene encoder on 4 NAVSIM cameras, autoregressive Chain proposals, a residual DDIM Flow
    # refiner conditioned on InternVL (ReCogDrive-VLM-2B) last hidden states, and a PDM sub-score scorer that picks the
    # plan. Stage 2 trainval checkpoint weights/stage_2/stage2_navtrainval_9485.ckpt (569,006,258 B, 843 tensors, PDMS
    # 94.85). The released eval reads cached VLM hidden states per NAVSIM token; the adapter runs the same official
    # InternVL forward online on the native cam_f0 frame. Cameras rendered at native 1920x1080 (VLM tiles); the planner
    # images are PIL-resized to 1148x672 in the adapter as the official feature builder does.
    "chainflow_vla": RoverSpec(
        name="chainflow_vla",
        adapter="adapters.chainflow_vla:ChainflowVLAAdapter",
        repo="https://github.com/AFARI-Research/ChainFlow-VLA.git",
        repo_sha="0f3565f66546139a0183bc5807d5f7234ae2d4b0",
        weights=(WeightSource(kind="hf", subdir="chainflow_vla", repo="AFARI-Research/ChainFlow-VLA",
                              files=("weights/stage_2/stage2_navtrainval_9485.ckpt",),
                              known_sha256=(("weights/stage_2/stage2_navtrainval_9485.ckpt",
                                             "054df4273a7a78f4618fc2e12abb68344b3b7484cea6689bfb0cef3be4bad304"),)),
                 WeightSource(kind="hf", subdir="chainflow_vla/vlm", repo="owl10/ReCogDrive-VLM-2B",
                              files=("model.safetensors", "config.json", "configuration_intern_vit.py",
                                     "configuration_internvl_chat.py", "conversation.py", "modeling_intern_vit.py",
                                     "modeling_internvl_chat.py", "tokenizer_config.json", "vocab.json", "merges.txt",
                                     "added_tokens.json", "special_tokens_map.json", "generation_config.json"),
                              known_sha256=(
                                  ("model.safetensors", "79fb39297e322cd2d3dc68d4f23b86ff85806b336a4d5d0ed5db9b66e4034a3c"),
                                  ("config.json", "6c7249180e5312db63e2279d06232a920f077157d56491bb59de319ed37c8656"),
                                  ("configuration_intern_vit.py",
                                   "22dd687a5f142985407675fc6b1dc688c2ded93e54192543ecf28ef495a6efa8"),
                                  ("configuration_internvl_chat.py",
                                   "6524e6deae6c318543d1022a599f011120f5a970eaa25f1118e7f5d0e346710c"),
                                  ("conversation.py", "b1b9f280e9cb9211e519e2b8071002b57cc742aadb2f49b05fa674ee3c7d83ee"),
                                  ("modeling_intern_vit.py",
                                   "1978e330ea5533dda4d1379096aded271fc741347fc48cb4924846b56a2a6a4b"),
                                  ("modeling_internvl_chat.py",
                                   "5d8f26ccfeb8434c0bcc295050725add4b2f2b0ffb4d1ab550c877a648386597"),
                                  ("tokenizer_config.json",
                                   "23c362651f75758f131d4798dd8fe3afe2c376063f5c514c5df46c20919db82c"),
                                  ("vocab.json", "87a257b04b17642a0688c98cd1df89c398bda4fee532d6f88b38a659ecb4ac8d"),
                                  ("merges.txt", "455e0caaa06abffc663e9282dfe71dde07fd1991eaf24146bf08793c4dba4497"),
                                  ("added_tokens.json", "f2008ed2a42163fdfe6e1942bf8d1e901bb877384c5ad740a8ab7f31f857e91e"),
                                  ("special_tokens_map.json",
                                   "1f6bc2d8338493b8e0ad8da35655b592c0bc6d41e1deae60f3c57f21599045f2"),
                                  ("generation_config.json",
                                   "69d76e6b0a3b31f0de871f8f5b968957e0532fd9b17214aabf151da4bdbe1804")))),
        cams=tuple(navsim_rig_cam(n, 1920, 1080) for n in ("cam_f0", "cam_b0", "cam_l0", "cam_r0")),
        history_frames=1,  # cameras[-1] and ego_status[:, -1]; the 4 history poses come from ego status
        spawn_back=16.0,
    ),
    # Azimuth-Field Planner (AFP) v1 (Idea Creator, range_iter/r19_azimuth_field_planner_20261229.md): new polar
    # azimuth-field head on the unchanged frozen B2 v6.3 DINOv2 ViT-S/14 trunk (train_zoom = input_zoom = 1.00,
    # mask_accel True, exact mirror tie). Predicts 72-bin azimuth logits per future time via a shift-equivariant
    # 1-D transformer (relative bin-offset bias only, command via FiLM only) + local soft-argmax (+-3 bins) readout
    # + polar range MLP. Trained on public OpenScene trainval (8 smallest shards, human labels only, no teacher).
    # Checkpoint head_AFPv1.pt (format visual_afp-v1, arm AFPv1, symmetric true) placed at
    # cache/weights/visual_afp/head.pt (or VISUAL_AFP_HEAD); no download. Stateless.
    "visual_afp": RoverSpec(
        name="visual_afp",
        adapter="adapters.visual_afp:VisualAfpAdapter",
        repo="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m",
        repo_sha="4610ca143709d58a633b6397a74412c2c3842454",
        weights=(),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    # Projected Curve Refiner (PCR) v1 (Idea Creator r20_projected_curve_refiner_v1_20261229.md): memory-free
    # mirror-tied visual planner (frozen v6.3 DINOv2 ViT-S/14 trunk with full 9x36 token grid, train_zoom = input_zoom = 1.00,
    # mask_accel True, exact mirror tie). Predicts one smooth two-curvature unicycle curve and refines it twice by
    # projecting 10 arc-length points (+-2 m lateral normals) into the token grid. Trained on public OpenScene trainval
    # (8 smallest shards, human labels only, no teacher). Checkpoint head_PCRv1.pt (format visual_pcr-v1, arm PCRv1,
    # symmetric true) placed at cache/weights/visual_pcr/head.pt (or VISUAL_PCR_HEAD); no download. Stateless.
    "visual_pcr": RoverSpec(
        name="visual_pcr",
        adapter="adapters.visual_pcr:VisualPcrAdapter",
        repo="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m",
        repo_sha="4610ca143709d58a633b6397a74412c2c3842454",
        weights=(),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    # Split Curve-Recovery Planner (SCR) v1 (Idea Creator r21_split_curve_recovery_planner_v1_20261229.md): memory-free
    # mirror-tied visual planner (frozen v6.3 DINOv2 ViT-S/14 trunk with full 9x36 token grid, train_zoom = input_zoom = 1.00,
    # mask_accel True, exact mirror tie). One pass: sustained curve (kap, ramp) plus a bounded heading correction off.
    # Trained on public OpenScene trainval (8 smallest shards, human labels only, no teacher). Checkpoint head_SCRv1.pt
    # (format visual_scr-v1, arm SCRv1, symmetric true) placed at cache/weights/visual_scr/head.pt (or VISUAL_SCR_HEAD);
    # no download. Stateless.
    "visual_scr": RoverSpec(
        name="visual_scr",
        adapter="adapters.visual_scr:VisualScrAdapter",
        repo="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m",
        repo_sha="4610ca143709d58a633b6397a74412c2c3842454",
        weights=(),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    # SCR-CNCB v1 (Idea Creator r22_scr_command_neutral_bias_20261230.md): SCR v1 with the four command slots zeroed
    # before the status MLP (command-neutral ds, kap, ramp, off) and the command added back only as a bounded,
    # scene-independent odd curvature bias b(command, vx) on kap, |b| < 0.02 rad/m. Frozen v6.3 DINOv2 ViT-S/14 trunk,
    # full 9x36 token grid, train_zoom = input_zoom = 1.00, mask_accel True, exact mirror tie.
    # Trained on public OpenScene trainval (8 smallest shards, human labels only, no teacher). Checkpoint head_CNCBv1.pt
    # (format visual_scr_cncb-v1, arm CNCBv1, symmetric true) placed at cache/weights/visual_scr_cncb/head.pt
    # (or VISUAL_SCR_CNCB_HEAD); no download. Stateless.
    "visual_scr_cncb": RoverSpec(
        name="visual_scr_cncb",
        adapter="adapters.visual_scr_cncb:VisualScrCncbAdapter",
        repo="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m",
        repo_sha="4610ca143709d58a633b6397a74412c2c3842454",
        weights=(),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    # CNCB63 v1 (Idea Creator r27_cncb_v63_clean_curve_20261231.md): CNCB head on the frozen B2 v6.3 trunk,
    # curve loss only on clean rows. Same command-neutral visual path and odd command bias as SCR-CNCB v1.
    # Checkpoint head_CNCB63v1.pt (format visual_cncb63-v1, arm CNCB63v1, symmetric true) at cache/weights/visual_cncb63/head.pt
    # (or VISUAL_CNCB63_HEAD). The checkpoint contains the frozen v6.3 trunk. Stateless.
    "visual_cncb63": RoverSpec(
        name="visual_cncb63",
        adapter="adapters.visual_scr_cncb:VisualCncb63Adapter",
        repo="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m",
        repo_sha="4610ca143709d58a633b6397a74412c2c3842454",
        weights=(),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    # CNCB63-SN v1 (Idea Creator r28b_cncb63_speed_neutral_kap_20261231.md): CNCB63 v1 with speed-neutral visual
    # curvature: the curve readout (kap, ramp, offset) sees vx = frozen median vx of the public training split;
    # the ds branch sees the true vx. Same NAVSIM rig as visual_cncb63.
    # Checkpoint head_CNCB63SNv1.pt (format visual_cncb63sn-v1, arm CNCB63SNv1, symmetric true, curve_vx_constant)
    # at cache/weights/visual_cncb63sn/head.pt (or VISUAL_CNCB63SN_HEAD). Contains the frozen v6.3 trunk. Stateless.
    "visual_cncb63sn": RoverSpec(
        name="visual_cncb63sn",
        adapter="adapters.visual_scr_cncb:VisualCncb63snAdapter",
        repo="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m",
        repo_sha="4610ca143709d58a633b6397a74412c2c3842454",
        weights=(),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    # CNCB63-HET v1 (Idea Creator r29b_cncb63_het_ensemble_20261231.md): K=4 heteroscedastic speed-neutral curve
    # ensemble on the frozen B2 v6.3 trunk with command-neutral public-prior shrinkage of the visual curvature.
    # Checkpoint head_CNCB63HETv1.pt (format visual_cncb63het-v1, arm CNCB63HETv1, symmetric true, curve_vx_constant,
    # s2_prior) at cache/weights/visual_cncb63het/head.pt (or VISUAL_CNCB63HET_HEAD). Contains the frozen trunk. Stateless.
    "visual_cncb63het": RoverSpec(
        name="visual_cncb63het",
        adapter="adapters.visual_scr_cncb:VisualCncb63hetAdapter",
        repo="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m",
        repo_sha="4610ca143709d58a633b6397a74412c2c3842454",
        weights=(),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    # CNCB63-HET-CAL v1 (Idea Creator r30_cncb63_het_nll_cal_20261231.md): r29b K=4 heteroscedastic ensemble with a
    # frozen public-held Gaussian NLL temperature tau_cal on s2_ale: w = s2_prior / (s2_prior + tau_cal * s2_ale + s2_epi).
    # Checkpoint head_CNCB63HETCALv1.pt (format visual_cncb63hetcal-v1, arm CNCB63HETCALv1, symmetric true,
    # curve_vx_constant, s2_prior, tau_cal) at cache/weights/visual_cncb63hetcal/head.pt (or VISUAL_CNCB63HETCAL_HEAD).
    # Contains the frozen trunk. Stateless.
    "visual_cncb63hetcal": RoverSpec(
        name="visual_cncb63hetcal",
        adapter="adapters.visual_scr_cncb:VisualCncb63hetcalAdapter",
        repo="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m",
        repo_sha="4610ca143709d58a633b6397a74412c2c3842454",
        weights=(),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    # CNCB63-KIN v1 (Idea Creator r31_cncb63_kin_20261231.md, amended train_zoom=input_zoom=1.00):
    # Command-neutral time-step kinematic head (ds_t, dpsi_vis_t + dpsi_bias_t, 2,359,498 params, no shrinkage)
    # on the frozen B2 v6.3 trunk, integrated with B2.unicycle_integrate.
    # Checkpoint head_CNCB63KINv1.pt (format visual_cncb63kin-v1, arm CNCB63KINv1, symmetric true) at
    # cache/weights/visual_cncb63kin/head.pt (or VISUAL_CNCB63KIN_HEAD). Contains the frozen trunk. Stateless. FP32 only.
    "visual_cncb63kin": RoverSpec(
        name="visual_cncb63kin",
        adapter="adapters.visual_scr_cncb:VisualCncb63kinAdapter",
        repo="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m",
        repo_sha="4610ca143709d58a633b6397a74412c2c3842454",
        weights=(),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    # V63-BEV-KIN v1 (Idea Creator r33_v63_bev_kin_v1_20260101.md):
    # Frozen B2 v6.3 DINOv2 ViT-S/14 trunk (18x72 patch tokens) + vehicle-camera-calibrated ELR.SAMPLE_GRID
    # metric ground-plane lift (33x25, X 0..32 m, Y +-12 m, 0 learnable lift params) + BEV tokeniser (99 tokens +
    # analytic metric coords) + command-neutral mirror-tied 2-layer cross-attention decoder (d=128, 4 heads, status
    # vx/vy only, 893,450 trainable params) -> unicycle (ds, kap, ramp; offset 0, w=1). Same deploy cams as ELR.
    # Checkpoint head_V63BEVKINv1.pt (format visual_v63bevkin-v1, arm V63BEVKINv1, symmetric true) at
    # cache/weights/visual_v63bevkin/head.pt (or VISUAL_V63BEVKIN_HEAD). Stateless. FP32 only.
    "visual_v63bevkin": RoverSpec(
        name="visual_v63bevkin",
        adapter="adapters.visual_v63bevkin:VisualV63BevKinAdapter",
        repo="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m",
        repo_sha="4610ca143709d58a633b6397a74412c2c3842454",
        weights=(),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    # V63-BEV-KIN v1.1 (r33b; spec copy range_iter/r33b_v63_bev_kin_v1_1_20270101.md, base r33_v63_bev_kin_v1_20260101.md):
    # Frozen B2 v6.3 DINOv2 ViT-S/14 trunk (18x72 patch tokens) + vehicle-camera-calibrated ELR.SAMPLE_GRID
    # metric ground-plane lift (33x25, X 0..32 m, Y +-12 m, 0 learnable lift params) + BEV tokeniser (99 tokens +
    # analytic metric coords) + command-neutral mirror-tied 2-layer cross-attention decoder (d=128, 4 heads, status
    # vx/vy only) + r31 456-param command-odd heading bias dpsi_bias(cmd, vx) + SCR/CNCB offset
    # off*smoothstep(t/2 s) (894,035 trainable params) -> unicycle (ds, kap, ramp, off, dpsi_bias; w=1). Same deploy cams as ELR.
    # Checkpoint head_V63BEVKINv1_1.pt (format visual_v63bevkin11-v1.1, arm V63BEVKINv1_1, symmetric true) at
    # cache/weights/visual_v63bevkin11/head.pt (or VISUAL_V63BEVKIN11_HEAD). Stateless. FP32 only.
    "visual_v63bevkin11": RoverSpec(
        name="visual_v63bevkin11",
        adapter="adapters.visual_v63bevkin11:VisualV63BevKin11Adapter",
        repo="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m",
        repo_sha="4610ca143709d58a633b6397a74412c2c3842454",
        weights=(),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    # CNX-BEV-KIN v1 (Idea Creator r35_cnx_bev_kin_v1_20270101.md):
    # End-to-end trained local ConvNeXt-Tiny (timm convnext_tiny.fb_in22k_ft_in1k, MIT) stages 0-1 encoder
    # (stride 8, 192 ch, 32x128 on the 256x1024 stitch, no resize) + vehicle-camera-calibrated ELR.SAMPLE_GRID
    # metric ground-plane lift + the r33b V63BevKin11Head(in_dim=192) (offset term, CNCB odd cmd_bias, w=1).
    # Checkpoint head_CNXBEVKINv1.pt (format visual_cnxbevkin-v1, arm CNXBEVKINv1, symmetric true; includes
    # encoder_state_dict) at cache/weights/visual_cnxbevkin/head.pt (or VISUAL_CNXBEVKIN_HEAD). Stateless. FP32 only.
    "visual_v63bevkindec1": RoverSpec(
        name="visual_v63bevkindec1",
        adapter="adapters.visual_v63bevkindec1:VisualV63BevKinDec1Adapter",
        repo="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m",
        repo_sha="4610ca143709d58a633b6397a74412c2c3842454",
        weights=(),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    "visual_v63bevkinlat1": RoverSpec(
        name="visual_v63bevkinlat1",
        adapter="adapters.visual_v63bevkinlat1:VisualV63BevKinLat1Adapter",
        repo="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m",
        repo_sha="4610ca143709d58a633b6397a74412c2c3842454",
        weights=(),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    "visual_v63bevkinlat1s40": RoverSpec(
        name="visual_v63bevkinlat1s40",
        adapter="adapters.visual_v63bevkinlat1:VisualV63BevKinLat1S40Adapter",
        repo="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m",
        repo_sha="4610ca143709d58a633b6397a74412c2c3842454",
        weights=(),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    "visual_r40bevkinrec": RoverSpec(
        name="visual_r40bevkinrec",
        adapter="adapters.visual_r40bevkinrec:VisualR40BevKinRecAdapter",
        repo="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m",
        repo_sha="4610ca143709d58a633b6397a74412c2c3842454",
        weights=(),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    "visual_ppr1": RoverSpec(
        name="visual_ppr1",
        adapter="adapters.visual_ppr1:VisualPPR1Adapter",
        repo="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m",
        repo_sha="4610ca143709d58a633b6397a74412c2c3842454",
        weights=(),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    "visual_cnxbevkin": RoverSpec(
        name="visual_cnxbevkin",
        adapter="adapters.visual_cnxbevkin:VisualCnxBevKinAdapter",
        repo="https://huggingface.co/timm/convnext_tiny.fb_in22k_ft_in1k",
        repo_sha="bc48a87f119bae1b06418f5340bfa97ef75d4609",
        weights=(),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    # ELR v1 (Idea Creator r23_ego_lifted_resnet_planner_v1_20261230.md): Ego-Lifted ResNet planner.
    # End-to-end timm resnet34.a1_in1k (public, apache-2.0, stride 8, 128 ch) lifted onto a 32 m x 24 m ego ground
    # grid at 1 m using camera geometry only (no road edges, markings or boundary targets), curve-only readout
    # (ds, kap, ramp; no correction offset), scene-independent odd command curvature bias on kap, exact mirror tie.
    # Trained on public OpenScene trainval (8 smallest shards, human labels only, no teacher, no B2/DINOv2 trunk).
    # Checkpoint head_ELRv1.pt (format visual_elr-v1, arm ELRv1, symmetric true) at cache/weights/visual_elr/head.pt
    # (or VISUAL_ELR_HEAD); no download. Stateless.
    "visual_elr": RoverSpec(
        name="visual_elr",
        adapter="adapters.visual_elr:VisualElrAdapter",
        repo="https://huggingface.co/timm/resnet34.a1_in1k",
        repo_sha="0e8757122c4c09b15fb9300c0fd09b3fe89e28bf",
        weights=(),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    # ELR-TW v1 (Idea Creator r24_elr_turn_weighted_curve_20261230.md): turn-weighted curve loss and held-only selection; same architecture as ELR v1. Ego-Lifted ResNet planner.
    # End-to-end timm resnet34.a1_in1k (public, apache-2.0, stride 8, 128 ch) lifted onto a 32 m x 24 m ego ground
    # grid at 1 m using camera geometry only (no road edges, markings or boundary targets), curve-only readout
    # (ds, kap, ramp; no correction offset), scene-independent odd command curvature bias on kap, exact mirror tie.
    # Trained on public OpenScene trainval (8 smallest shards, human labels only, no teacher, no B2/DINOv2 trunk).
    # Checkpoint head_ELRTWv1.pt (format visual_elr_tw-v1, arm ELRTWv1, symmetric true) at cache/weights/visual_elr_tw/head.pt
    # (or VISUAL_ELR_TW_HEAD); no download. Stateless.
    "visual_elr_tw": RoverSpec(
        name="visual_elr_tw",
        adapter="adapters.visual_elr:VisualElrTwAdapter",
        repo="https://huggingface.co/timm/resnet34.a1_in1k",
        repo_sha="0e8757122c4c09b15fb9300c0fd09b3fe89e28bf",
        weights=(),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    # DEL-S v1 (Idea Creator r25_dino_ego_lift_spatial_readout_20261231.md): frozen public DINOv2 ViT-S/14
    # (timm vit_small_patch14_dinov2.lvd142m, Apache-2.0) patch tokens lifted onto the ELR ego ground grid,
    # 5x4 spatial readout, curve-only outputs (ds, kap, ramp), bounded odd command bias, exact mirror tie.
    # Public OpenScene human labels only; no teacher, no distillation.
    # Checkpoint head_DELSv1.pt (format visual_dels-v1, arm DELSv1, symmetric true) at cache/weights/visual_dels/head.pt
    # (or VISUAL_DELS_HEAD); the checkpoint contains the frozen backbone. Stateless.
    "visual_dels": RoverSpec(
        name="visual_dels",
        adapter="adapters.visual_elr:VisualDelsAdapter",
        repo="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m",
        repo_sha="4610ca143709d58a633b6397a74412c2c3842454",
        weights=(),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    # DEL-S v1.1 (Idea Creator r26_dels_dyaw_curve_exemption_20261231.md): same architecture as DEL-S v1; frozen public DINOv2 ViT-S/14
    # (timm vit_small_patch14_dinov2.lvd142m, Apache-2.0) patch tokens lifted onto the ELR ego ground grid,
    # 5x4 spatial readout, curve-only outputs (ds, kap, ramp), bounded odd command bias, exact mirror tie.
    # Public OpenScene human labels only; no teacher, no distillation.
    # Checkpoint head_DELSv1_1.pt (format visual_dels11-v1, arm DELSv1_1, symmetric true) at cache/weights/visual_dels11/head.pt
    # (or VISUAL_DELS11_HEAD); the checkpoint contains the frozen backbone. Stateless.
    "visual_dels11": RoverSpec(
        name="visual_dels11",
        adapter="adapters.visual_elr:VisualDels11Adapter",
        repo="https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m",
        repo_sha="4610ca143709d58a633b6397a74412c2c3842454",
        weights=(),
        cams=(navsim_rig_cam("cam_l0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416),
              navsim_rig_cam("cam_f0", 480, 256, crop_top=28, crop_bottom=28),
              navsim_rig_cam("cam_r0", 272, 256, crop_top=28, crop_bottom=28, crop_left=416, crop_right=416)),
        history_frames=1,
        spawn_back=16.0,
    ),
    # Curious-VLA (Chen et al., CVPR 2026 Findings, arXiv:2603.06049): Qwen2.5-VL-3B NAVSIM planner with 4-task CoT
    # JSON output and normalized 8-pose (x, y, heading) trajectory denormalized by navtrain stats.
    "curious_vla": RoverSpec(
        name="curious_vla",
        adapter="adapters.curious_vla:CuriousVlaAdapter",
        repo="https://github.com/Mashiroln/curious_vla.git",
        repo_sha="692a6bb5934cc9b970e3cf2b5ecb2b30ac41b171",
        weights=(
            WeightSource(
                kind="hf",
                subdir="curious_vla",
                repo="MashiroLn/Curious-VLA",
                files=(
                    "config.json",
                    "generation_config.json",
                    "preprocessor_config.json",
                    "video_preprocessor_config.json",
                    "chat_template.jinja",
                    "added_tokens.json",
                    "special_tokens_map.json",
                    "tokenizer_config.json",
                    "tokenizer.json",
                    "vocab.json",
                    "merges.txt",
                    "model.safetensors.index.json",
                    "model-00001-of-00002.safetensors",
                    "model-00002-of-00002.safetensors",
                ),
            ),
        ),
        cams=(navsim_rig_cam("cam_f0", 1024, 576),),
        history_frames=4,
        spawn_back=16.0,
        route="navsim4",
        plan=PlanSpec(poses=8, dt=0.5, fields="xyh"),
    ),
    # WAM-Flow (Xu, Cui, Cai et al., CVPR 2026, arXiv:2512.06112): Parallel Coarse-to-Fine Motion Planning via
    # Discrete Flow Matching on FUDOKI / Janus-Pro + TrajectoryHeadingMLP.
    "wam_flow": RoverSpec(
        name="wam_flow",
        adapter="adapters.wam_flow:WamFlowAdapter",
        repo="https://github.com/fudan-generative-vision/WAM-Flow.git",
        repo_sha="747dad929a419e11c7fb2fcbd57fec90e9e31a55",
        weights=(
            WeightSource(
                kind="hf",
                subdir="wam_flow/ckpt",
                repo="fudan-generative-ai/WAM-Flow",
                files=(
                    "config.json",
                    "model.safetensors",
                    "best_model_epoch95.pt",
                ),
            ),
            WeightSource(
                kind="hf",
                subdir="wam_flow/fudoki",
                repo="LucasJinWang/FUDOKI",
                files=(
                    "config.json",
                    "preprocessor_config.json",
                    "processor_config.json",
                    "special_tokens_map.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "image_embedding.pt",
                    "text_embedding.pt",
                ),
            ),
        ),
        cams=(navsim_rig_cam("cam_f0", 1024, 576),),
        history_frames=1,
        spawn_back=16.0,
        route="navsim4",
        plan=PlanSpec(poses=8, dt=0.5, fields="xyh"),
    ),
    # DriveMA-2B (Zheng, Huang, Sun, Li, Zhao, arXiv:2605.31271): Qwen3.5-2B two-turn VLA with verifiable
    # meta-actions (Turn 1: longitudinal/lateral action; Turn 2: 5 waypoints at 1 Hz).
    "drivema_2b": RoverSpec(
        name="drivema_2b",
        adapter="adapters.drivema_2b:DriveMa2bAdapter",
        repo="https://github.com/Tsinghua-MARS-Lab/DriveMA.git",
        repo_sha="de20e6c64878bc3413d26d69362c3be9b3a91533",
        weights=(
            WeightSource(
                kind="hf",
                subdir="drivema_2b",
                repo="zwc2003/DriveMA-2B",
                files=(
                    "config.json",
                    "generation_config.json",
                    "preprocessor_config.json",
                    "processor_config.json",
                    "chat_template.jinja",
                    "tokenizer_config.json",
                    "tokenizer.json",
                    "model.safetensors",
                ),
            ),
        ),
        cams=(
            navsim_rig_cam("cam_l0", 672, 384),
            navsim_rig_cam("cam_f0", 672, 384),
            navsim_rig_cam("cam_r0", 672, 384),
        ),
        history_frames=4,
        spawn_back=16.0,
        route="navsim4",
        plan=PlanSpec(poses=5, dt=1.0, fields="xy"),
    ),
    # CorDriver (Zhang et al., arXiv:2504.07507): VAD-R50 + corridor decoder + differentiable corridor QP
    # (pure-PyTorch qpth) on 6 nuScenes cameras at 0.8 scale.
    "cordriver": RoverSpec(
        name="cordriver",
        adapter="adapters.cordriver:CorDriverAdapter",
        repo="https://github.com/Fudan-MAGIC-Lab/Drive-in-Corridors.git",
        repo_sha="5a0ef06cb84156f6fa8510f5bf584403bf91c3dc",
        weights=(
            WeightSource(
                kind="gdrive_file",
                subdir="cordriver",
                files=("CorDriver_stage2.pth",),
                url="https://drive.google.com/uc?id=1rVqycviJQOsJP3FYJLqNwsIEZ34lex5B",
            ),
        ),
        cams=tuple(nuscenes_rig_cam(ch, 0.8) for ch in NUSCENES_RIG),
        ego_can_bus=True,  # the rover's own pose and motion history only
        history_frames=4,
        spawn_back=16.0,
        route="navsim4",
        plan=PlanSpec(poses=6, dt=0.5, fields="xy"),
    ),
    # MindDrive-0.5B (Fu, Zhang, Zhao et al., ECCV 2026, arXiv:2512.13636): Qwen2-0.5B + EVA02-PETR VLA trained
    # via online RL on Bench2Drive (6 surround cameras, CAN bus, 6-way command; no target point passed to model).
    "minddrive_05b": RoverSpec(
        name="minddrive_05b",
        adapter="adapters.minddrive_05b:MindDrive05bAdapter",
        repo="https://github.com/xiaomi-mlab/MindDrive.git",
        repo_sha="1a4085dab1c20895a0c8d2b67b4f8e65712fa8de",
        weights=(
            WeightSource(
                kind="hf",
                subdir="minddrive_05b",
                repo="poleyzdk/Minddrive",
                files=(
                    "minddrive_rltrain.pth",
                    "llava-qwen2-0.5b/config.json",
                    "llava-qwen2-0.5b/generation_config.json",
                    "llava-qwen2-0.5b/added_tokens.json",
                    "llava-qwen2-0.5b/special_tokens_map.json",
                    "llava-qwen2-0.5b/tokenizer_config.json",
                    "llava-qwen2-0.5b/tokenizer.json",
                    "llava-qwen2-0.5b/vocab.json",
                    "llava-qwen2-0.5b/merges.txt",
                    "llava-qwen2-0.5b/model.safetensors",
                ),
            ),
        ),
        cams=(
            CamSpec("cam_f0", 1600, 900, yaw_deg=0.0, forward=0.80, left=0.0, up=1.60, fov_deg=70.0),
            CamSpec("cam_r0", 1600, 900, yaw_deg=-55.0, forward=0.27, left=-0.55, up=1.60, fov_deg=70.0),
            CamSpec("cam_l0", 1600, 900, yaw_deg=55.0, forward=0.27, left=0.55, up=1.60, fov_deg=70.0),
            CamSpec("cam_b0", 1600, 900, yaw_deg=180.0, forward=-2.00, left=0.0, up=1.60, fov_deg=110.0),
            CamSpec("cam_l2", 1600, 900, yaw_deg=110.0, forward=-0.32, left=0.55, up=1.60, fov_deg=70.0),
            CamSpec("cam_r2", 1600, 900, yaw_deg=-110.0, forward=-0.32, left=-0.55, up=1.60, fov_deg=70.0),
        ),
        ego_can_bus=True,  # the rover's own pose and motion history only
        history_frames=1,
        spawn_back=16.0,
        route="navsim4",
        plan=PlanSpec(poses=6, dt=0.5, fields="xy"),
    ),
    # Latent-WAM (arXiv:2603.24581): DINOv2-Base + 16 scene queries/view + 4-layer Transformer trajectory decoder
    # on 3 front NAVSIM cameras and 8-D ego status (command + vel + acc).
    "latent_wam": RoverSpec(
        name="latent_wam",
        adapter="adapters.latent_wam:LatentWamAdapter",
        repo="https://github.com/yukki555/Latent-WAM.git",
        repo_sha="504508a73e92f846a099fae11bcfd97d41278d55",
        weights=(
            WeightSource(
                kind="url_file",
                subdir="latent_wam",
                files=("config.json",),
                url="https://modelscope.cn/models/Jinhsi555/Latent-WAM/resolve/master/config.json",
                known_sha256=(("config.json",
                               "97c403a5f0911997517a47c3a1c7712c2ec5b685714e9c5b8ac3ce57c3f45279"),),
            ),
            WeightSource(
                kind="url_file",
                subdir="latent_wam",
                files=("model.safetensors",),
                url="https://modelscope.cn/models/Jinhsi555/Latent-WAM/resolve/master/model.safetensors",
                known_sha256=(("model.safetensors",
                               "b25a52e3d96b7d92faf99e6d9a61eccabb07137ca93c10d83bc1422ef0c17bb1"),),
            ),
        ),
        cams=(
            navsim_rig_cam("cam_l0", 512, 288),
            navsim_rig_cam("cam_f0", 512, 288),
            navsim_rig_cam("cam_r0", 512, 288),
        ),
        history_frames=1,
        spawn_back=16.0,
        route="navsim4",
        plan=PlanSpec(poses=8, dt=0.5, fields="xyh"),
    ),
    # VaVAM-B (Bartoccioni et al., arXiv:2502.15672): Video Action Model (width 1024 GPT2 + flow-matching
    # ActionExpert) on front nuScenes camera tokens (LlamaGen VQ-ds16) + high-level command.
    "vavam_b": RoverSpec(
        name="vavam_b",
        adapter="adapters.vavam_b:VavamBAdapter",
        repo="https://github.com/valeoai/VideoActionModel.git",
        repo_sha="738050ec7000fc23b7af0c3ca14693d75abb056e",
        weights=(
            WeightSource(
                kind="url_file",
                subdir="vavam_b",
                files=("VQ_ds16_16384_llamagen_encoder.jit",),
                url="https://github.com/valeoai/VideoActionModel/releases/download/v1.0.0/"
                    "VQ_ds16_16384_llamagen_encoder.jit",
            ),
            WeightSource(
                kind="url_file",
                subdir="vavam_b",
                files=("VAM_width_1024_pretrained_139k.pt",),
                url="https://github.com/valeoai/VideoActionModel/releases/download/v1.0.0/"
                    "VAM_width_1024_pretrained_139k.pt",
            ),
        ),
        cams=(nuscenes_rig_cam("CAM_FRONT", 0.32),),
        history_frames=1,
        spawn_back=16.0,
        route="navsim4",
        plan=PlanSpec(poses=6, dt=0.5, fields="xy"),
    ),
    # NoRD (Applied Intuition, CVPR 2026, arXiv:2602.21172): Qwen2.5-VL-3B VLA without reasoning predicting
    # 8 K-Disc trajectory tokens (40 x 0.1 s poses) from 3 front NAVSIM cameras + ego vel/acc + command.
    "nord": RoverSpec(
        name="nord",
        adapter="adapters.nord:NordAdapter",
        repo="https://github.com/Applied-Intuition-Open-Source/nord.git",
        repo_sha="a41506e4ed89906e1e5866d6c8c85d813abe2698",
        weights=(
            WeightSource(
                kind="hf",
                subdir="nord",
                repo="AppliedIntuitionResearch/nord",
                files=(
                    "config.json",
                    "generation_config.json",
                    "preprocessor_config.json",
                    "video_preprocessor_config.json",
                    "chat_template.jinja",
                    "added_tokens.json",
                    "special_tokens_map.json",
                    "tokenizer_config.json",
                    "tokenizer.json",
                    "vocab.json",
                    "merges.txt",
                    "vocab.pkl",
                    "model.safetensors.index.json",
                    "model-00001-of-00002.safetensors",
                    "model-00002-of-00002.safetensors",
                ),
            ),
        ),
        cams=(
            navsim_rig_cam("cam_l0", 672, 384),
            navsim_rig_cam("cam_f0", 672, 384),
            navsim_rig_cam("cam_r0", 672, 384),
        ),
        history_frames=1,
        spawn_back=16.0,
        route="navsim4",
        plan=PlanSpec(poses=40, dt=0.1, fields="xyh"),
    ),
    # MindDriver (CVPR 2026, arXiv:2602.21952): Qwen2.5-VL-3B progressive multimodal reasoning VLA on 4 past
    # CAM_FRONT + 6 current nuScenes surround cameras + 2 s ego history + vel/acc + mission goal.
    "minddriver": RoverSpec(
        name="minddriver",
        adapter="adapters.minddriver:MindDriverAdapter",
        repo="https://github.com/hotdogcheesewhite/MindDriver.git",
        repo_sha="24e5d5aa7e1f22a58587ac55c8c655dc587574e5",
        weights=(
            WeightSource(
                kind="hf",
                subdir="minddriver",
                repo="zhangthu/minddrive",
                files=(
                    "config.json",
                    "generation_config.json",
                    "preprocessor_config.json",
                    "chat_template.json",
                    "added_tokens.json",
                    "special_tokens_map.json",
                    "tokenizer_config.json",
                    "tokenizer.json",
                    "vocab.json",
                    "merges.txt",
                    "model.safetensors.index.json",
                    "model-00001-of-00002.safetensors",
                    "model-00002-of-00002.safetensors",
                ),
            ),
        ),
        cams=(
            nuscenes_rig_cam("CAM_FRONT", 0.35),
            nuscenes_rig_cam("CAM_FRONT_LEFT", 0.35),
            nuscenes_rig_cam("CAM_FRONT_RIGHT", 0.35),
            nuscenes_rig_cam("CAM_BACK", 0.35),
            nuscenes_rig_cam("CAM_BACK_LEFT", 0.35),
            nuscenes_rig_cam("CAM_BACK_RIGHT", 0.35),
        ),
        history_frames=1,
        spawn_back=16.0,
        route="navsim4",
        plan=PlanSpec(poses=6, dt=0.5, fields="xy"),
    ),
    # LoopDrive (AFARI-Research/LoopDrive @26262553, arXiv 2612.06316): selectively looped DINOv2 ViT-S + LoRA
    # planner built on DrivoR. Self-contained checkpoint navtest-simscale134k-max-best.ckpt (85,044,070 B).
    "loopdrive": RoverSpec(
        name="loopdrive",
        adapter="adapters.loopdrive:LoopDriveAdapter",
        repo="https://github.com/AFARI-Research/LoopDrive.git",
        repo_sha="2626255371cb87053c79132b44a6f7cb38551e4d",
        weights=(WeightSource(
            kind="hf",
            subdir="loopdrive",
            repo="AFARI-Research/LoopDrive",
            files=("weights/navtest-simscale134k-max-best.ckpt",),
            known_sha256=(("weights/navtest-simscale134k-max-best.ckpt",
                           "db40579fbdcc65f6995985c52f6068b904822b6ae5da6ccd1396d52fb51425a4"),),
        ),),
        cams=tuple(navsim_rig_cam(n, 1148, 672) for n in ("cam_f0", "cam_b0", "cam_l0", "cam_r0")),
        history_frames=1,
        spawn_back=16.0,
    ),
    # HybridDriveVLA ResNet-50 vision policy (WilliamXuanYu/HybridDriveVLA @374c7c26, NeurIPS 2026, arXiv 2602.10719):
    # ReCogDrive-based ResNet-50 + small DiT DDIM diffusion planner (GRPO). Front camera only + ego status + 4-pose history.
    "hybriddrive_r50": RoverSpec(
        name="hybriddrive_r50",
        adapter="adapters.hybriddrive_r50:HybridDriveR50Adapter",
        repo="https://github.com/WilliamXuanYu/HybridDriveVLA.git",
        repo_sha="374c7c26a939e3d7212ab709a22baeb39dcd1bf5",
        weights=(WeightSource(
            kind="hf",
            subdir="hybriddrive_r50",
            repo="XuanYuer/HybridDriveVLA",
            files=("checkpoints/resnet50_grpo_8602.ckpt",),
            known_sha256=(("checkpoints/resnet50_grpo_8602.ckpt",
                           "a84bee30af94cbd74ccd829559637a437d89997ba6a2388ec99d5f669666b407"),),
        ),),
        cams=(navsim_rig_cam("cam_f0", 1024, 576),),
        history_frames=1,
        spawn_back=16.0,
    ),
    # FPD-Drive base_v1 (CountNemoChan/FPD-Drive @2c41d8e7, arXiv 2610.13232): DINOv2 ViT-S FPDplanner + 12-layer
    # DDIM Refiner + native scorer. 4 NAVSIM cameras (1148x672), FP32 (no BF16).
    "fpd_drive": RoverSpec(
        name="fpd_drive",
        adapter="adapters.fpd_drive:FPDDriveAdapter",
        repo="https://github.com/CountNemoChan/FPD-Drive.git",
        repo_sha="2c41d8e7ca1b11305da13c137eef7e03fac881d7",
        weights=(WeightSource(
            kind="hf",
            subdir="fpd_drive",
            repo="countnemochan/FPD-Drive-ckpt",
            files=("base_v1.pt",),
            known_sha256=(("base_v1.pt",
                           "110d173f55ac20a9e274ce344e39a7a1b7fa1b1a2fe15d0531698e0ceed03761"),),
        ),),
        cams=tuple(navsim_rig_cam(n, 1148, 672) for n in ("cam_f0", "cam_b0", "cam_l0", "cam_r0")),
        history_frames=1,
        spawn_back=16.0,
    ),
    # FastWorld NAVSIM v1 (MoyangSensei/FastWorld @79bd0f4d, arXiv 2611.28779): ResNet-34 + BEVFormer + selective
    # trajectory core + ActionFutureWorld calibrated scorer. 4 NAVSIM cameras at 0.4x (768x432, padded 768x448).
    "fastworld": RoverSpec(
        name="fastworld",
        adapter="adapters.fastworld:FastWorldAdapter",
        repo="https://github.com/MoyangSensei/FastWorld.git",
        repo_sha="79bd0f4db745ec1194a4e6c8e7850e026397d544",
        weights=(WeightSource(
            kind="gdrive_file",
            subdir="fastworld",
            files=("fastworld_navsim_v1_92p2.pt",),
            url="https://drive.google.com/uc?id=17ajsxTVtJBcGohSmCtlDpiOhUfYgV_Aq",
            known_sha256=(("fastworld_navsim_v1_92p2.pt",
                           "fbf8caa54e3f6a4a0770b51233a33b64bdeea7afe6241adac2eadab17d5f0a11"),),
        ),),
        cams=tuple(navsim_rig_cam(n, 768, 432) for n in ("cam_b0", "cam_f0", "cam_l0", "cam_r0")),
        history_frames=1,
        spawn_back=16.0,
    ),
    # MomADv2 small_stage2_6s (ADEPT-ORG/MomADv2 @84e67af1, arXiv 2608.23405): SparseDrive + PureTorchSelectiveSSM +
    # 12 poses x 0.5 s (6 s horizon). Confirmed NextTokenPredictor is never instantiated.
    "momadv2": RoverSpec(
        name="momadv2",
        adapter="adapters.momadv2:MomADv2Adapter",
        repo="https://github.com/ADEPT-ORG/MomADv2.git",
        repo_sha="84e67af15e1db50d83cc115851fc432424eba08b",
        weights=(WeightSource(
            kind="url_file",
            subdir="momadv2",
            files=("MomADv2_small_stage2_6s.pth",),
            url="https://github.com/ADEPT-ORG/MomADv2/raw/main/checkpoints/MomADv2_small_stage2_6s.pth",
            known_sha256=(("MomADv2_small_stage2_6s.pth",
                           "f3564059f4b4807d213a4e71be897937f9a1b4579bb50a18468b43c6d6709e05"),),
        ),),
        cams=tuple(nuscenes_rig_crop_cam(ch, 0.44, 704, 256, 140) for ch in NUSCENES_RIG),
        history_frames=4,
        spawn_back=16.0,
        route="navsim4",
        plan=PlanSpec(poses=12, dt=0.5, fields="xy"),
        ego_can_bus=True,
    ),
    # DistillDrive Stage 2 Student (YuruiAI/DistillDrive @461f0722, ICCV 2025, arXiv 2508.05402): camera-only
    # SparseDrive-based Student trained with distribution distillation (GT teacher disabled at inference).
    "distilldrive": RoverSpec(
        name="distilldrive",
        adapter="adapters.distilldrive:DistillDriveAdapter",
        repo="https://github.com/YuruiAI/DistillDrive.git",
        repo_sha="461f0722ffac5df7c5a2247bfda67ecdcb8b7952",
        weights=(WeightSource(
            kind="hf",
            subdir="distilldrive",
            repo="RuiYuStudying/DistillDrive",
            files=("distilldrive_stage2_distribution.pth",),
            known_sha256=(("distilldrive_stage2_distribution.pth",
                           "13467f2fe799b11b341d4f9ba94465b5dc34c2a927fdf79cdfb22ae80a6032f8"),),
        ),),
        cams=tuple(nuscenes_rig_crop_cam(ch, 0.44, 704, 256, 140) for ch in NUSCENES_RIG),
        history_frames=4,
        spawn_back=16.0,
        route="navsim4",
        plan=PlanSpec(poses=6, dt=0.5, fields="xy"),
        ego_can_bus=True,
    ),
    # LaDrive (Sta8is/LaDrive @4cd56d5f, arXiv 2612.25437): frozen VFM + tokenizer + world-action transformer with
    # flow matching (1 Euler step). Front camera only, 4 history frames, past ego-motion deltas + vel/acc + command.
    # Self-contained checkpoints include the frozen VFM. FP32 (official bf16 autocast not used).
    "ladrive_dinov2": RoverSpec(
        name="ladrive_dinov2",
        adapter="adapters.ladrive:LaDriveDinov2Adapter",
        repo="https://github.com/Sta8is/LaDrive.git",
        repo_sha="4cd56d5fcbd7191a66002e8d1bb687ba21091087",
        weights=(WeightSource(
            kind="hf",
            subdir="ladrive_dinov2",
            repo="Sta8is/LaDrive_dinov2",
            files=("model.ckpt",),
            known_sha256=(("model.ckpt",
                           "297b408f3c46d75c1090a8372b5a359e36389d58ca8bcf8a1f2b601508202f79"),),
        ),),
        cams=(navsim_rig_cam("cam_f0", 1920, 1080),),
        history_frames=4,
        spawn_back=16.0,
    ),
    "ladrive_vjepa": RoverSpec(
        name="ladrive_vjepa",
        adapter="adapters.ladrive:LaDriveVjepaAdapter",
        repo="https://github.com/Sta8is/LaDrive.git",
        repo_sha="4cd56d5fcbd7191a66002e8d1bb687ba21091087",
        weights=(WeightSource(
            kind="hf",
            subdir="ladrive_vjepa",
            repo="Sta8is/LaDrive_vjepa2.1",
            files=("model.ckpt",),
            known_sha256=(("model.ckpt",
                           "fc0039d7bebdbb1bc55675267e1030b99ebca02fb4c1aa92c522916390718398"),),
        ),),
        cams=(navsim_rig_cam("cam_f0", 1920, 1080),),
        history_frames=4,
        spawn_back=16.0,
    ),
    # ActWorld-JEPA NAVSIM v1 R383 (adept-thu/ActWorld-JEPA @a62f3f6d, arXiv 2611.16579): Drive-JEPA V-JEPA 2 ViT-L
    # planner + action-conditioned latent rollout selectors. Front camera previous + current frame, current ego status.
    "actworld_jepa": RoverSpec(
        name="actworld_jepa",
        adapter="adapters.actworld_jepa:ActWorldJepaAdapter",
        repo="https://github.com/adept-thu/ActWorld-JEPA.git",
        repo_sha="a62f3f6d76faf60430a4b006676bfccd8c0ab329",
        weights=(
            WeightSource(
                kind="hf",
                subdir="actworld_jepa",
                repo="shengkaizhang/ActWorld-JEPA",
                files=("actworld_jepa_navsim_v1_r383_bundle.tar.gz",),
                known_sha256=(("actworld_jepa_navsim_v1_r383_bundle.tar.gz",
                               "996774c139f550cac4d4207b6f4b6c56ad29e31eeab5357595459b460bf4a581"),),
            ),
            WeightSource(
                kind="hf",
                subdir="actworld_jepa",
                repo="LinhanWang/Drive-JEPA",
                repo_type="dataset",
                files=("vitl_merge_3dataset_e50.pt",),
                known_sha256=(("vitl_merge_3dataset_e50.pt",
                               "4649182770ef68f84a001780c6579435345948fd80f186fa3616ab078ced668f"),),
            ),
        ),
        cams=(navsim_rig_cam("cam_f0", 1920, 1080),),
        history_frames=2,
        spawn_back=16.0,
    ),
    # BevAD-M Bench2Drive (dmholtz/bevad @9cd597f1, scaling_diffusion): streaming BEV (RADIO c-radio_v3-b) +
    # disentangled diffusion planner. Six Bench2Drive cameras, ego dynamics, CARLA turn command.
    "bevad_m": RoverSpec(
        name="bevad_m",
        adapter="adapters.bevad_m:BevADMAdapter",
        repo="https://github.com/dmholtz/bevad.git",
        repo_sha="9cd597f1f143cb0bcd973e9cc39b3d9d0f153c89",
        weights=(
            WeightSource(
                kind="hf",
                subdir="bevad_m",
                repo="dmhol/BevAD",
                files=("model.ckpt",),
                known_sha256=(("model.ckpt",
                               "19c94adb9864255e7e3d8c9e7c0fc9e08c9d6a6c27822e45b123298ce8c8a1ba"),),
            ),
            WeightSource(
                kind="url_file",
                subdir="bevad_m",
                url="https://huggingface.co/nvidia/C-RADIOv3-B/resolve/main/c-radio_v3-b_half.pth.tar",
                files=("c-radio_v3-b_half.pth.tar",),
                known_sha256=(("c-radio_v3-b_half.pth.tar",
                               "530b0e827b1d409ca3b175466e11062885baedd823ec5dae3a88348e76d4c398"),),
            ),
        ),
        cams=(
            CamSpec("cam_b0", 1600, 900, yaw_deg=180.0, forward=-2.0, left=0.0, up=1.60, pitch_deg=5.0, fov_deg=90.0),
            CamSpec("cam_l2", 1600, 900, yaw_deg=110.0, forward=-0.32, left=0.55, up=1.60, pitch_deg=5.0, fov_deg=90.0),
            CamSpec("cam_r2", 1600, 900, yaw_deg=-110.0, forward=-0.32, left=-0.55, up=1.60, pitch_deg=5.0, fov_deg=90.0),
            CamSpec("cam_f0", 1600, 900, yaw_deg=0.0, forward=0.6, left=0.0, up=1.60, pitch_deg=-5.0, fov_deg=90.0),
            CamSpec("cam_l0", 1600, 900, yaw_deg=55.0, forward=0.27, left=0.55, up=1.60, pitch_deg=0.0, fov_deg=90.0),
            CamSpec("cam_r0", 1600, 900, yaw_deg=-55.0, forward=0.27, left=-0.55, up=1.60, pitch_deg=0.0, fov_deg=90.0),
        ),
        ego_can_bus=True,
        history_frames=1,
        plan=PlanSpec(poses=15, dt=0.2, fields="xy"),  # 15 poses at 5 Hz (0.2 .. 3.0 s); adapter derives headings
        spawn_back=16.0,
    ),
    # DiffAD Bench2Drive (wantsu/DiffAD @816c4f13, arXiv 2503.12170): latent diffusion (DPM 10 steps) over BEV +
    # planning maps, trajectory read from the latent. Six Bench2Drive cameras, ego status, command one-hot.
    "diffad": RoverSpec(
        name="diffad",
        adapter="adapters.diffad:DiffADAdapter",
        repo="https://github.com/wantsu/DiffAD.git",
        repo_sha="816c4f13e37659802d16602a24edeecb84096130",
        weights=(WeightSource(
            kind="hf",
            subdir="diffad",
            repo="want95/DiffAD",
            files=("b2d-dpm-29k.pt",),
            known_sha256=(("b2d-dpm-29k.pt",
                           "58b24dcf962ca2f8f03387148d01efe16ef459fe2e6ffbf6110de5bf2c043421"),),
        ),),
        cams=(
            CamSpec("cam_f0", 1600, 900, yaw_deg=0.0, forward=0.80, left=0.0, up=1.60, fov_deg=70.0),
            CamSpec("cam_l0", 1600, 900, yaw_deg=55.0, forward=0.27, left=0.55, up=1.60, fov_deg=70.0),
            CamSpec("cam_r0", 1600, 900, yaw_deg=-55.0, forward=0.27, left=-0.55, up=1.60, fov_deg=70.0),
            CamSpec("cam_b0", 1600, 900, yaw_deg=180.0, forward=-2.0, left=0.0, up=1.60, fov_deg=110.0),
            CamSpec("cam_l2", 1600, 900, yaw_deg=110.0, forward=-0.32, left=0.55, up=1.60, fov_deg=70.0),
            CamSpec("cam_r2", 1600, 900, yaw_deg=-110.0, forward=-0.32, left=-0.55, up=1.60, fov_deg=70.0),
        ),
        ego_can_bus=True,
        history_frames=1,
        plan=PlanSpec(poses=6, dt=0.5, fields="xy"),  # 6 future poses at 0.5 s; adapter derives headings
        spawn_back=16.0,
    ),
    "drivesta": RoverSpec(
        name="drivesta",
        adapter="adapters.drivesta:DriveSTAAdapter",
        repo="https://github.com/Rtwotwo/DriveSTA.git",
        repo_sha="1bddf45b6e9f9d445717269bdfc762ba27065dd1",
        weights=(WeightSource(
            kind="hf",
            subdir="drivesta",
            repo="Rtwotwo/DriveSTA",
            files=("weights/Checkpoints/base_s2.ckpt",),
            known_sha256=(("weights/Checkpoints/base_s2.ckpt",
                           "f2a82752e53d616c145521007319006bd68aead14153e11bee5b46332e568fab"),),
        ),),
        cams=tuple(navsim_rig_cam(n, 1920, 1080) for n in ("cam_f0", "cam_b0", "cam_l0", "cam_r0")),
        ego_can_bus=True,
        history_frames=2,
        spawn_back=16.0,
    ),
    "orion_lite": RoverSpec(
        name="orion_lite",
        adapter="adapters.orion_lite:OrionLiteAdapter",
        repo="https://github.com/tue-mps/Orion-Lite.git",
        repo_sha="3c5794133ec55346fdd1249f121f80bb7d603013",
        weights=(WeightSource(
            kind="hf",
            subdir="orion_lite",
            repo="JG-GJ/Orion-Lite",
            files=("fused_ckpts/orion_lite.pth",),
            known_sha256=(("fused_ckpts/orion_lite.pth",
                           "9c90711ca0038c7e32c4962e4e633378749cd406e981641da02f56a372ba2392"),),
        ),),
        cams=(
            CamSpec("cam_f0", 1600, 900, yaw_deg=0.0, forward=0.80, left=0.0, up=1.60, fov_deg=70.0),
            CamSpec("cam_l0", 1600, 900, yaw_deg=55.0, forward=0.27, left=0.55, up=1.60, fov_deg=70.0),
            CamSpec("cam_r0", 1600, 900, yaw_deg=-55.0, forward=0.27, left=-0.55, up=1.60, fov_deg=70.0),
            CamSpec("cam_b0", 1600, 900, yaw_deg=180.0, forward=-2.0, left=0.0, up=1.60, fov_deg=110.0),
            CamSpec("cam_l2", 1600, 900, yaw_deg=110.0, forward=-0.32, left=0.55, up=1.60, fov_deg=70.0),
            CamSpec("cam_r2", 1600, 900, yaw_deg=-110.0, forward=-0.32, left=-0.55, up=1.60, fov_deg=70.0),
        ),
        ego_can_bus=True,
        history_frames=1,
        plan=PlanSpec(poses=6, dt=0.5, fields="xy"),  # 6 future poses at 0.5 s; adapter derives headings
        spawn_back=16.0,
    ),
    "retrandrive": RoverSpec(
        name="retrandrive",
        adapter="adapters.retrandrive:ReTranDriveAdapter",
        repo="https://github.com/AFARI-Research/ReTranDrive.git",
        repo_sha="5e8aa3cc35b9cff91c90bc4f5b9ef9a7e93a9e21",
        weights=(WeightSource(
            kind="hf",
            subdir="retrandrive",
            repo="AFARI-Research/ReTranDrive",
            files=("retrandrive_stage3.ckpt",),
            known_sha256=(("retrandrive_stage3.ckpt",
                           "5e303fa5e33d7fa59121529aecc42b7d7457aaf5f5fd2b537095acc16387afad"),),
        ),
                 WeightSource(kind="hf", subdir="retrandrive/vlm", repo="owl10/ReCogDrive-VLM-2B",
                              files=("model.safetensors", "config.json", "configuration_intern_vit.py",
                                     "configuration_internvl_chat.py", "conversation.py", "modeling_intern_vit.py",
                                     "modeling_internvl_chat.py", "tokenizer_config.json", "vocab.json", "merges.txt",
                                     "added_tokens.json", "special_tokens_map.json", "generation_config.json"),
                              known_sha256=(
                                  ("model.safetensors", "79fb39297e322cd2d3dc68d4f23b86ff85806b336a4d5d0ed5db9b66e4034a3c"),
                                  ("config.json", "6c7249180e5312db63e2279d06232a920f077157d56491bb59de319ed37c8656"),
                                  ("configuration_intern_vit.py",
                                   "22dd687a5f142985407675fc6b1dc688c2ded93e54192543ecf28ef495a6efa8"),
                                  ("configuration_internvl_chat.py",
                                   "6524e6deae6c318543d1022a599f011120f5a970eaa25f1118e7f5d0e346710c"),
                                  ("conversation.py", "b1b9f280e9cb9211e519e2b8071002b57cc742aadb2f49b05fa674ee3c7d83ee"),
                                  ("modeling_intern_vit.py",
                                   "1978e330ea5533dda4d1379096aded271fc741347fc48cb4924846b56a2a6a4b"),
                                  ("modeling_internvl_chat.py",
                                   "5d8f26ccfeb8434c0bcc295050725add4b2f2b0ffb4d1ab550c877a648386597"),
                                  ("tokenizer_config.json",
                                   "23c362651f75758f131d4798dd8fe3afe2c376063f5c514c5df46c20919db82c"),
                                  ("vocab.json", "87a257b04b17642a0688c98cd1df89c398bda4fee532d6f88b38a659ecb4ac8d"),
                                  ("merges.txt", "455e0caaa06abffc663e9282dfe71dde07fd1991eaf24146bf08793c4dba4497"),
                                  ("added_tokens.json", "f2008ed2a42163fdfe6e1942bf8d1e901bb877384c5ad740a8ab7f31f857e91e"),
                                  ("special_tokens_map.json",
                                   "1f6bc2d8338493b8e0ad8da35655b592c0bc6d41e1deae60f3c57f21599045f2"),
                                  ("generation_config.json",
                                   "69d76e6b0a3b31f0de871f8f5b968957e0532fd9b17214aabf151da4bdbe1804")))),
        cams=tuple(navsim_rig_cam(n, 1920, 1080) for n in ("cam_f0", "cam_b0", "cam_l0", "cam_r0")),
        history_frames=1,
        spawn_back=16.0,
    ),
    # navidrive_nav8b: released 8B Navigator (Qwen3-VL-8B-Instruct, writer of the released Qwen_8B reasoning set) +
    # NaviDrive-Qwen3-VL-2B-SFT driver. The paper default reasoning set is the 32B Navigator (Qwen3-VL-32B-Instruct).
    # FP16, ~17.6 GB Navigator + ~5 GB driver: L4 24 GB.
    "navidrive_nav8b": RoverSpec(
        name="navidrive_nav8b",
        adapter="adapters.navidrive_nav8b:NaviDriveNav8BAdapter",
        repo="https://github.com/TAMU-CVRL/NaviDrive.git",
        repo_sha="f1065381686728f1168026ad9d2fc13c3df1f2e5",
        weights=(
        WeightSource(
            kind="hf",
            subdir="navidrive_nav8b/driver",
            repo="Ximeng0831/NaviDrive-Qwen3-VL-2B-SFT",
            files=('model.safetensors', 'config.json', 'generation_config.json', 'chat_template.json', 'preprocessor_config.json', 'tokenizer.json', 'tokenizer_config.json',),
            known_sha256=(
                                  ("model.safetensors", "c58e6b8e559cae8c3cf7c5a4bda1966f942056c6088efdb28cb19d6049f4f96a"),
                                  ("config.json", "6f918cdc9d181372fe82e36c39133d85351d6bd387883deb9553e2134f56650c"),
                                  ("generation_config.json", "907e9dfb991feab6b81d712e2ebb45ab829b6993b1781938498fd8f51b7513b9"),
                                  ("chat_template.json", "6f8a6a55027e3da5160105556cda5dd69f6423f1c32645f6730d32de7773d0c4"),
                                  ("preprocessor_config.json", "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516"),
                                  ("tokenizer.json", "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7"),
                                  ("tokenizer_config.json", "c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399"),
            ),
        ),
        WeightSource(
            kind="hf",
            subdir="navidrive_nav8b/navigator",
            repo="Qwen/Qwen3-VL-8B-Instruct",
            files=('config.json', 'generation_config.json', 'chat_template.json', 'preprocessor_config.json', 'video_preprocessor_config.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt', 'model.safetensors.index.json', 'model-00001-of-00004.safetensors', 'model-00002-of-00004.safetensors', 'model-00003-of-00004.safetensors', 'model-00004-of-00004.safetensors',),
            known_sha256=(
                                  ("config.json", "5cd452860dc1e9c29dd71cc3cef7f39b338b7a40793f7a260655c2d3568f3661"),
                                  ("generation_config.json", "8469742d1fce0de951c8909b26a2c0c0d8490837ce476efb114da9e0cefc4d44"),
                                  ("chat_template.json", "5c72a170d2a4a1a3bc5adad2e689ae28138a9700e5b8c96c0266331e86c0acce"),
                                  ("preprocessor_config.json", "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516"),
                                  ("video_preprocessor_config.json", "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13"),
                                  ("tokenizer.json", "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7"),
                                  ("tokenizer_config.json", "c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399"),
                                  ("vocab.json", "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
                                  ("merges.txt", "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"),
                                  ("model.safetensors.index.json", "520b2e05079402e9468a8701d03d1154d14b2599593afb6effa7fb60c1bff070"),
                                  ("model-00001-of-00004.safetensors", "d5d0aef0eb170fc7453a296c43c0849a56f510555d3588e4fd662bb35490aefa"),
                                  ("model-00002-of-00004.safetensors", "8be88fb5501e4d5719a6d4cc212e6a13480330e74f3e8c77daa1a68f199106b5"),
                                  ("model-00003-of-00004.safetensors", "83de00eafe6e0d57ccd009dbcf71c9974d74df2f016c27afb7e95aafd16b2192"),
                                  ("model-00004-of-00004.safetensors", "0a88b98e9f96270973f567e6a2c103ede6ccdf915ca3075e21c755604d0377a5"),
            ),
        ),
        ),
        cams=tuple(nuscenes_rig_cam(ch, 1.0) for ch in NUSCENES_RIG),
        history_frames=1,
        plan=PlanSpec(poses=12, dt=0.5, fields="xy"),  # 12 future poses at 0.5 s; adapter derives headings
        spawn_back=16.0,
        ego_can_bus=True,
    ),
    "scaledrive": RoverSpec(
        name="scaledrive",
        adapter="adapters.scaledrive:ScaleDriveAdapter",
        repo="https://github.com/TabGuigui/ScaleDrive.git",
        repo_sha="949f7ae4706c6233b9e6bd3e978a983289fdcd60",
        weights=(WeightSource(
            kind="hf",
            subdir="scaledrive",
            repo="tabguigui/ScaleDrive",
            files=("scaledrive_navtrain85k.ckpt", "scaledrive_encoder.pt"),
            known_sha256=(("scaledrive_navtrain85k.ckpt",
                           "5bcb1bf8db85a2a3f30cb52564ed6abd8d82502fee634aa60462691ede750894"),
                          ("scaledrive_encoder.pt",
                           "ff4a461efc94aad5073e1f6a4611bff87cb3daae597bcc9ac55c611cbcc00f12")),
        ),),
        cams=tuple(navsim_rig_cam(n, 1920, 1080) for n in ("cam_f0", "cam_b0", "cam_l0", "cam_r0")),
        ego_can_bus=True,
        history_frames=4,
        spawn_back=16.0,
    ),
    "evodrivevla": RoverSpec(
        name="evodrivevla",
        adapter="adapters.evodrivevla:EvoDriveVLAAdapter",
        repo="https://github.com/hey-cjj/EvoDriveVLA.git",
        repo_sha="23d3018f42f424302f4726b53e985757750b4b2a",
        weights=(WeightSource(
            kind="hf",
            subdir="evodrivevla",
            repo="Paipai-zxa/EvoDriveVLA",
            files=('student_model/added_tokens.json', 'student_model/config.json', 'student_model/generation_config.json', 'student_model/merges.txt', 'student_model/preprocessor_config.json', 'student_model/pytorch_model-00001-of-00003.bin', 'student_model/pytorch_model-00002-of-00003.bin', 'student_model/pytorch_model-00003-of-00003.bin', 'student_model/pytorch_model.bin.index.json', 'student_model/special_tokens_map.json', 'student_model/tokenizer_config.json', 'student_model/vocab.json',),
            known_sha256=(
                           ("student_model/added_tokens.json", "58b54bbe36fc752f79a24a271ef66a0a0830054b4dfad94bde757d851968060b"),
                           ("student_model/config.json", "bd2edfbba9e983e2850689a0c4d15fe4591878549c3e3a95da81f61e3726e862"),
                           ("student_model/generation_config.json", "b92938c73052fa8999e84a4ece590e5ee34ad2f8a4b21a6c8dfcbe8062d03e1c"),
                           ("student_model/merges.txt", "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"),
                           ("student_model/preprocessor_config.json", "6aa5d51910b385586b32526bed9bcf2b63802cd06c5a7ca149ecf524681ba3b4"),
                           ("student_model/pytorch_model-00001-of-00003.bin", "cc4dd39977c9691c33da2b32778033110069e4ddbf1a6c22d3c6d6a8e53805bf"),
                           ("student_model/pytorch_model-00002-of-00003.bin", "20ed3b3dd8248273af4730fb6b9ee2b8d1dc5f541d49035eb232764e0f4cec5f"),
                           ("student_model/pytorch_model-00003-of-00003.bin", "467bb1d6ef24c9529646720e5004ef7c5dadad6f118817f2e1f9ea3c3c538f54"),
                           ("student_model/pytorch_model.bin.index.json", "81d638ab2a383ae046ecdec7bc83408203aebfc93d195dafaf8edc013bb3a9f3"),
                           ("student_model/special_tokens_map.json", "76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd"),
                           ("student_model/tokenizer_config.json", "f5860f01bee3305f00152dcd618860b9ca1a6d21d656f64bb0e7c88877d775bc"),
                           ("student_model/vocab.json", "87a257b04b17642a0688c98cd1df89c398bda4fee532d6f88b38a659ecb4ac8d"),
            ),
        ),),
        cams=tuple(nuscenes_rig_cam(ch, 1.0) for ch in NUSCENES_RIG),
        ego_can_bus=True,
        history_frames=1,
        plan=PlanSpec(poses=6, dt=0.5, fields="xy"),  # 6 future poses at 0.5 s; adapter derives headings
        spawn_back=16.0,
    ),
    "geocotdrive": RoverSpec(
        name="geocotdrive",
        adapter="adapters.geocotdrive:GeoCoTDriveAdapter",
        repo="https://github.com/TabGuigui/GeoCoTDrive.git",
        repo_sha="fe1eda4043e54b90fd3267e7fc0a3e472704d686",
        weights=(WeightSource(
            kind="hf",
            subdir="geocotdrive",
            repo="tabguigui/geocotdrive_stage2",
            files=('checkpoint-1606/added_tokens.json', 'checkpoint-1606/chat_template.jinja', 'checkpoint-1606/config.json', 'checkpoint-1606/generation_config.json', 'checkpoint-1606/merges.txt', 'checkpoint-1606/model-00001-of-00002.safetensors', 'checkpoint-1606/model-00002-of-00002.safetensors', 'checkpoint-1606/model.safetensors.index.json', 'checkpoint-1606/preprocessor_config.json', 'checkpoint-1606/special_tokens_map.json', 'checkpoint-1606/tokenizer.json', 'checkpoint-1606/tokenizer_config.json', 'checkpoint-1606/video_preprocessor_config.json', 'checkpoint-1606/vocab.json',),
            known_sha256=(
                           ("checkpoint-1606/added_tokens.json", "c28eb22ea88694efa2ffa266c3dd6fa794e4db08a79e9034aa9e4be3a4d3a163"),
                           ("checkpoint-1606/chat_template.jinja", "a0bc6f6fc7a29a80017a433e8f03a1cc1236e838a944a2d034295a60c4f2fddb"),
                           ("checkpoint-1606/config.json", "d0a6d8db6902bf05768eb8ed415eadbec99305067e2cfe09d0088427ba0f4662"),
                           ("checkpoint-1606/generation_config.json", "f0946902da9a52ef1b646efaa4510ed960e6b6a47619e644ce549ac28a1e041d"),
                           ("checkpoint-1606/merges.txt", "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"),
                           ("checkpoint-1606/model-00001-of-00002.safetensors", "ce1c5b0b745a921736749e6c88e8e967b560b83cc06cd092785b596bf2125b9a"),
                           ("checkpoint-1606/model-00002-of-00002.safetensors", "662c46758dcdae92d79f00e20145b7cb38909a2fc28fe8d0d04bd690d447b72e"),
                           ("checkpoint-1606/model.safetensors.index.json", "599499147f32dae7420675107298a22d1ab9c73b2fc79cca965ff8712de45051"),
                           ("checkpoint-1606/preprocessor_config.json", "f2058c716eef96ccaed1cc1e2d0c08306b62586d535b28d9d08e691b2fab7ca0"),
                           ("checkpoint-1606/special_tokens_map.json", "4d7c728327de81ad62e0096dc0917861744480b482741a6e9b3db2fdd67bcc90"),
                           ("checkpoint-1606/tokenizer.json", "59c13d32e79b5f9a029ba83e61f7b92168efdcdd9236ec580de185ce690076d9"),
                           ("checkpoint-1606/tokenizer_config.json", "f971a9c367a58708ae30627ee1009dc225db27148327910e47b388b8e3053848"),
                           ("checkpoint-1606/video_preprocessor_config.json", "09e98526bcd1b8584217418253badf2824ecf2815933b0583cdceb2e8f79ebb0"),
                           ("checkpoint-1606/vocab.json", "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
            ),
        ),),
        cams=(navsim_rig_cam("cam_f0", 1920, 1080),),
        history_frames=1,
        spawn_back=16.0,
    ),
    "autodrive_p3": RoverSpec(
        name="autodrive_p3",
        adapter="adapters.autodrive_p3:AutoDriveP3Adapter",
        repo="https://github.com/haha-yuki-haha/AutoDrive-P3_with_Run-then-walk.git",
        repo_sha="2f99d85782995f175d5a117eb45356bff34e343a",
        weights=(WeightSource(
            kind="hf",
            subdir="autodrive_p3",
            repo="yuki-hahaha/AutoDrive-P3_with_Run-then-walk",
            files=('RL_stage2_walk/added_tokens.json', 'RL_stage2_walk/chat_template.json', 'RL_stage2_walk/config.json', 'RL_stage2_walk/generation_config.json', 'RL_stage2_walk/merges.txt', 'RL_stage2_walk/model-00001-of-00002.safetensors', 'RL_stage2_walk/model-00002-of-00002.safetensors', 'RL_stage2_walk/model.safetensors.index.json', 'RL_stage2_walk/preprocessor_config.json', 'RL_stage2_walk/special_tokens_map.json', 'RL_stage2_walk/tokenizer.json', 'RL_stage2_walk/tokenizer_config.json', 'RL_stage2_walk/vocab.json',),
            known_sha256=(
                           ("RL_stage2_walk/added_tokens.json", "58b54bbe36fc752f79a24a271ef66a0a0830054b4dfad94bde757d851968060b"),
                           ("RL_stage2_walk/chat_template.json", "94174d7176c52a7192f96fc34eb2cf23c7c2059d63cdbfadca1586ba89731fb7"),
                           ("RL_stage2_walk/config.json", "34e9c54cec910a7eb6bec67ec20dd0d4e8712f278a0a86339a399785e2b32af9"),
                           ("RL_stage2_walk/generation_config.json", "81864f5bf08f4ffb95de1c787348d6804ae5e96af6942969e2bca5503edb5908"),
                           ("RL_stage2_walk/merges.txt", "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"),
                           ("RL_stage2_walk/model-00001-of-00002.safetensors", "159570979abfbcdd68fc0107d446c1b91283838ceb436a6b85400a1fda266366"),
                           ("RL_stage2_walk/model-00002-of-00002.safetensors", "f2c689338624df567d10768085148f2df2380685429510185e3e7418e4e801ba"),
                           ("RL_stage2_walk/model.safetensors.index.json", "aa28900f07bcd3b72f7634288b6c0a9d5eaae24cd420d40cd424e91195337db4"),
                           ("RL_stage2_walk/preprocessor_config.json", "c1c9d43adb750cc52f317b130734fefa8edba78a5814066f6c10ecc1826e98af"),
                           ("RL_stage2_walk/special_tokens_map.json", "76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd"),
                           ("RL_stage2_walk/tokenizer.json", "ba0c439f7be467bf47d12a7e6f9adc6116201056fc60c67f431c679b7c16afc8"),
                           ("RL_stage2_walk/tokenizer_config.json", "8b1501d748bffdacd35a26049e805681e18220abdf97adf48b6d7b320dcfdf86"),
                           ("RL_stage2_walk/vocab.json", "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
            ),
        ),),
        cams=tuple(navsim_rig_cam(n, 1920, 1080) for n in ("cam_l0", "cam_f0", "cam_r0")),
        history_frames=4,
        spawn_back=16.0,
    ),
    # command_free: true (approved 31 Dec 2026): front camera + past ego poses only, no turn command.
    "epona": RoverSpec(
        name="epona",
        adapter="adapters.epona:EponaAdapter",
        repo="https://github.com/Kevin-thu/Epona.git",
        repo_sha="69b24c55f5ab8b3ffde8fa55e9f833bfe64d2c68",
        weights=(WeightSource(
            kind="hf",
            subdir="epona",
            repo="Kevin-thu/Epona",
            files=("epona_nuplan.pkl", "dcae_td_20000.pkl"),
            known_sha256=(
                ("epona_nuplan.pkl", "49a3f228634690320970f3a31092381cd41bedc3c392502bd19ba7b455d6bed9"),
                ("dcae_td_20000.pkl", "aa3bda2db0c8aed2da4bc1d2e1c6ca5c2d28cdbf84dab79c6b899660d0741258"),
            ),
        ),),
        cams=(navsim_rig_cam("cam_f0", 1920, 1080),),
        history_frames=4,
        spawn_back=16.0,
        plan=PlanSpec(poses=15, dt=0.2),
    ),
    # command_free: true (approved 31 Dec 2026): front camera + past ego poses only, no turn command.
    "dreamerad": RoverSpec(
        name="dreamerad",
        adapter="adapters.dreamerad:DreamerADAdapter",
        repo="https://github.com/pengxuanyang/DreamerAD.git",
        repo_sha="9109b5ed2aa2b86cf73f3fb29826525f0674c59f",
        weights=(WeightSource(
            kind="hf",
            subdir="dreamerad",
            repo="pengxuanyang/DreamerAD",
            files=("best_rl",),
            known_sha256=(
                ("best_rl", "28889fd8cf97f76e6b98d68422b6c3f191b80f930864a3ba9fbaa65c7f8b5289"),
            ),
        ), WeightSource(
            kind="hf",
            subdir="dreamerad",
            repo="Kevin-thu/Epona",
            files=("dcae_td_20000.pkl",),
            known_sha256=(
                ("dcae_td_20000.pkl", "aa3bda2db0c8aed2da4bc1d2e1c6ca5c2d28cdbf84dab79c6b899660d0741258"),
            ),
        ),),
        cams=(navsim_rig_cam("cam_f0", 1920, 1080),),
        history_frames=4,
        spawn_back=16.0,
    ),
    # command_free: true (approved 31 Dec 2026): front camera + past ego poses only, no turn command.
    "simvta": RoverSpec(
        name="simvta",
        adapter="adapters.simvta:SimVTAAdapter",
        repo="https://github.com/OpenDriveLab/SimVTA.git",
        repo_sha="0b211367dfa13e34fb74ed907ff49255294958ca",
        weights=(WeightSource(
            kind="hf",
            subdir="simvta",
            repo="OpenDriveLab-org/SimVTA",
            files=("simvta.pkl",),
            known_sha256=(
                ("simvta.pkl", "4b47953454bb8c36657eabba1f2397f826b88f823bc98686dc8a67c7d6e8ebb1"),
            ),
        ), WeightSource(
            kind="hf",
            subdir="simvta",
            repo="Kevin-thu/Epona",
            files=("dcae_td_20000.pkl",),
            known_sha256=(
                ("dcae_td_20000.pkl", "aa3bda2db0c8aed2da4bc1d2e1c6ca5c2d28cdbf84dab79c6b899660d0741258"),
            ),
        ),),
        cams=(navsim_rig_cam("cam_f0", 1920, 1080),),
        history_frames=4,
        spawn_back=16.0,
    ),
    # command_free: true (approved 31 Dec 2026): 8 surround cameras + ego status only, route input all zeros.
    "meteor2": RoverSpec(
        name="meteor2",
        adapter="adapters.meteor2:Meteor2Adapter",
        repo="https://github.com/tier4/METEOR.git",
        repo_sha="e791cdcf332c683e46ded0739ce64702f45d828c",
        weights=(WeightSource(
            kind="hf",
            subdir="meteor2",
            repo="AutowareFoundation/meteor2",
            files=("meteor2_gather.onnx", "meteor2_gather.param.yaml"),
            known_sha256=(
                ("meteor2_gather.onnx", "c7a2bcfc7f6bda6bd61c4993af609e4556bf8ab2b67c0794d282672cfa8748ad"),
                ("meteor2_gather.param.yaml", "a2eaf4c5858ee8c6556b0f50e232dda2407c114a944aebf22feae10f37085e60"),
            ),
        ),),
        cams=tuple(navsim_rig_cam(n, 1152, 648) for n in ("cam_f0", "cam_l0", "cam_r0", "cam_b0", "cam_l2", "cam_r2")) + (
            CamSpec("cam_front_narrow", 1152, 648, yaw_deg=-0.02, forward=1.656, left=-0.012, up=1.523 + NAVSIM_EGO_ORIGIN_HEIGHT, pitch_deg=1.45, fov_deg=30.0),
            CamSpec("cam_back_narrow", 1152, 648, yaw_deg=179.79, forward=-0.487, left=0.012, up=1.478 + NAVSIM_EGO_ORIGIN_HEIGHT, pitch_deg=0.04, fov_deg=30.0),
        ),
        history_frames=4,
        spawn_back=16.0,
        plan=PlanSpec(poses=12, dt=0.5, fields="xy"),
    ),
    # command_free: true (approved 31 Dec 2026): 8 surround cameras + ego speed only; no route input.
    "meteor": RoverSpec(
        name="meteor",
        adapter="adapters.meteor:MeteorAdapter",
        repo="https://github.com/tier4/METEOR.git",
        repo_sha="e791cdcf332c683e46ded0739ce64702f45d828c",
        weights=(WeightSource(
            kind="hf",
            subdir="meteor",
            repo="AutowareFoundation/meteor",
            files=("meteor_v157c3Z.onnx", "meteor_v157.param.yaml"),
            known_sha256=(
                ("meteor_v157c3Z.onnx", "50397b4df76d33df2a71e8063b38d164399255008e1f0758c2a83675a200b1a7"),
                ("meteor_v157.param.yaml", "04d723369404ec0111247380086d6584a3b7f9395623cbd59b421820ad0c5da2"),
            ),
        ),),
        cams=tuple(navsim_rig_cam(n, 768, 432) for n in ("cam_f0", "cam_l0", "cam_r0", "cam_b0", "cam_l2", "cam_r2")) + (
            CamSpec("cam_front_narrow", 768, 432, yaw_deg=-0.02, forward=1.656, left=-0.012, up=1.523 + NAVSIM_EGO_ORIGIN_HEIGHT, pitch_deg=1.45, fov_deg=30.0),
            CamSpec("cam_back_narrow", 768, 432, yaw_deg=179.79, forward=-0.487, left=0.012, up=1.478 + NAVSIM_EGO_ORIGIN_HEIGHT, pitch_deg=0.04, fov_deg=30.0),
        ),
        history_frames=4,
        spawn_back=16.0,
        plan=PlanSpec(poses=6, dt=0.5, fields="xy"),
    ),
    "coworld_vla": RoverSpec(
        name="coworld_vla",
        adapter="adapters.coworld_vla:CoWorldVLAAdapter",
        repo="https://github.com/AFARI-Research/CoWorld-VLA.git",
        repo_sha="9fd2010d55137b376a271aad7cf1433637bbaefd",
        weights=(WeightSource(
            kind="hf",
            subdir="coworld_vla",
            repo="hmq1211/CoWorld-VLA",
            files=('checkpoints/model_state_dict.pt',),
            known_sha256=(
                ('checkpoints/model_state_dict.pt', '12d08a5e54b1e750a08dc370323968f462587b18d691b2a900660f98a1a2704f'),
            ),
        ), WeightSource(
            kind="hf",
            subdir="coworld_vla/qwen3vl",
            repo="Qwen/Qwen3-VL-2B-Instruct",
            files=('config.json', 'preprocessor_config.json', 'video_preprocessor_config.json', 'tokenizer_config.json', 'tokenizer.json', 'vocab.json', 'merges.txt', 'chat_template.json', 'generation_config.json',),
            known_sha256=(
                ('config.json', 'bec4b3d446efa05807365c9e1cec03ac590836879d02f3a6da879971154bdd3b'),
                ('preprocessor_config.json', '27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516'),
                ('video_preprocessor_config.json', '7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13'),
                ('tokenizer_config.json', 'c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399'),
                ('tokenizer.json', 'a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7'),
                ('vocab.json', 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910'),
                ('merges.txt', '599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3'),
                ('chat_template.json', '6f8a6a55027e3da5160105556cda5dd69f6423f1c32645f6730d32de7773d0c4'),
                ('generation_config.json', '1e241830b48b397cb0900101421df5450baddc7adf01e5fc86b5615865f3bae4'),
            ),
        ),),
        cams=(navsim_rig_cam("cam_f0", 1920, 1080),),
        history_frames=1,
        spawn_back=16.0,
    ),
    "drivedreamer_policy": RoverSpec(
        name="drivedreamer_policy",
        adapter="adapters.drivedreamer_policy:DriveDreamerPolicyAdapter",
        repo="https://github.com/youngzhou1999/DriveDreamer-Policy.git",
        repo_sha="f35fe7836625434dc4f67176a3967bf42b0d446d",
        weights=(WeightSource(
            kind="hf",
            subdir="drivedreamer_policy",
            repo="yangzhou99/DriveDreamer-Policy",
            files=('config.yaml', 'pytorch_model.pt',),
            known_sha256=(
                ('config.yaml', '33ed063deb7677a0e7a084f32ed8d1f15f479507f328ccf7c2ee83b928e0db01'),
                ('pytorch_model.pt', '9445f9da577a8e3c6b7c636c60a98d714d602668f9a8033b0891c703bc40210f'),
            ),
        ), WeightSource(
            kind="hf",
            subdir="drivedreamer_policy/qwen3vl",
            repo="Qwen/Qwen3-VL-2B-Instruct",
            files=('config.json', 'preprocessor_config.json', 'video_preprocessor_config.json', 'tokenizer_config.json', 'tokenizer.json', 'vocab.json', 'merges.txt', 'chat_template.json', 'generation_config.json',),
            known_sha256=(
                ('config.json', 'bec4b3d446efa05807365c9e1cec03ac590836879d02f3a6da879971154bdd3b'),
                ('preprocessor_config.json', '27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516'),
                ('video_preprocessor_config.json', '7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13'),
                ('tokenizer_config.json', 'c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399'),
                ('tokenizer.json', 'a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7'),
                ('vocab.json', 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910'),
                ('merges.txt', '599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3'),
                ('chat_template.json', '6f8a6a55027e3da5160105556cda5dd69f6423f1c32645f6730d32de7773d0c4'),
                ('generation_config.json', '1e241830b48b397cb0900101421df5450baddc7adf01e5fc86b5615865f3bae4'),
            ),
        ),),
        cams=tuple(navsim_rig_cam(n, 1920, 1080) for n in ("cam_l0", "cam_f0", "cam_r0")),
        history_frames=2,
        spawn_back=16.0,
    ),
    "drivewam": RoverSpec(
        name="drivewam",
        adapter="adapters.drivewam:DriveWAMAdapter",
        repo="https://github.com/chenshi3/DriveWAM.git",
        repo_sha="3adfdf1ea162f3fc0bca4cbf00d7feeb75268e40",
        weights=(WeightSource(
            kind="hf",
            subdir="drivewam",
            repo="chenchenshi/DriveWAM",
            files=('navsim/config.json', 'navsim/diffusion_pytorch_model.safetensors',),
            known_sha256=(
                ('navsim/config.json', '62d4cc6fc0c1bafa51402d6e0fb12803c60b3a77c49631bdfab2d638d33e518a'),
                ('navsim/diffusion_pytorch_model.safetensors', '27e4846b0a25e22fc299f7aca90c01d802072d2b297741c85ed074b689ef26a9'),
            ),
        ), WeightSource(
            kind="hf",
            subdir="drivewam/lingbot",
            repo="robbyant/lingbot-va-base",
            files=('vae/config.json', 'vae/diffusion_pytorch_model.safetensors', 'text_encoder/config.json', 'text_encoder/model.safetensors.index.json', 'text_encoder/model-00001-of-00003.safetensors', 'text_encoder/model-00002-of-00003.safetensors', 'text_encoder/model-00003-of-00003.safetensors', 'tokenizer/special_tokens_map.json', 'tokenizer/spiece.model', 'tokenizer/tokenizer.json', 'tokenizer/tokenizer_config.json',),
            known_sha256=(
                ('vae/config.json', 'd996c340fe9a7df5d7371f76a7d8d6956f6c98256080074d8434fa5eeac11360'),
                ('vae/diffusion_pytorch_model.safetensors', '62cd18f19438e35b32ac63020e2852f566e9b02f46b6cdbd87972a356e3c6f4b'),
                ('text_encoder/config.json', 'a2bcb24699f6c009a2427432bdd483ef8b2b42a712abc9503759cdc77d171f07'),
                ('text_encoder/model.safetensors.index.json', '31c4c7bcce679eaa0dd4667462394ddb013dc2f748e0bffc893dc9146a320dab'),
                ('text_encoder/model-00001-of-00003.safetensors', 'a8e861969c7433e707cc5a74065d795d36cca07ec96eb6763eb4083df7248f58'),
                ('text_encoder/model-00002-of-00003.safetensors', 'd57d948ece4837d850b7a859a4415121d57cacf8b9ee1d4db200c67f592902d7'),
                ('text_encoder/model-00003-of-00003.safetensors', '0da9ee284e21d1406df708788db1d502d95d75f69faa25cd26151bf8829b7c5f'),
                ('tokenizer/special_tokens_map.json', '456b58fd240a06c743a7c2cf8008bec501240d68ebd1fc4018ea569505fea270'),
                ('tokenizer/spiece.model', 'e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458'),
                ('tokenizer/tokenizer.json', '20a46ac256746594ed7e1e3ef733b83fbc5a6f0922aa7480eda961743de080ef'),
                ('tokenizer/tokenizer_config.json', '1d8d2a216bf8e70ac15b7ddcea566c4dd0433c024b39a58ca5e4c66bd78defbd'),
            ),
        ),),
        cams=(navsim_rig_cam("cam_f0", 1920, 1080),),
        history_frames=4,
        spawn_back=16.0,
    ),
    "amc_drive": RoverSpec(
        name="amc_drive",
        adapter="adapters.amc_drive:AMCDriveAdapter",
        repo="https://github.com/lumen2023/AMC-Drive.git",
        repo_sha="d15fa539bf0db761c875d085af38b29b3376a6a8",
        weights=(WeightSource(
            kind="hf",
            subdir="amc_drive",
            repo="Lumen-SEU/AMC-Drive-NAVSIM-v1",
            files=("checkpoints/AMC-Drive_navsimv1_pdms93.9.ckpt",),
            known_sha256=(("checkpoints/AMC-Drive_navsimv1_pdms93.9.ckpt",
                           "2fc81a59e7bb183069403a2c9cc204f29cd86d4b71e4ddba4da8ba5dbb9e4047"),),
        ),),
        cams=tuple(navsim_rig_cam(n, 1920, 1080) for n in ("cam_b0", "cam_f0", "cam_l0", "cam_r0")),
        history_frames=2,
        spawn_back=16.0,
    ),
    "autovla": RoverSpec(
        name="autovla",
        adapter="adapters.autovla:AutoVLAAdapter",
        repo="https://github.com/ucla-mobility/AutoVLA.git",
        repo_sha="ba34eed74ce6729e7986592d0e66cbaca397b4fa",
        weights=(WeightSource(
            kind="hf",
            subdir="autovla",
            repo="Zewei-Zhou/AutoVLA",
            files=("AutoVLA_PDMS_89.ckpt",),
            known_sha256=(("AutoVLA_PDMS_89.ckpt",
                           "58246773393da45678a3f35d354fd969eed6833ecc8ee596edc5e283d1a87473"),),
        ),),
        cams=tuple(navsim_rig_cam(n, 1920, 1080) for n in ("cam_f0", "cam_l0", "cam_r0")),
        history_frames=4,
        spawn_back=16.0,
        plan=PlanSpec(poses=10, dt=0.5),
    ),
    "augustus": RoverSpec(
        name="augustus",
        adapter="adapters.augustus:AugustusAdapter",
        repo="https://github.com/haha-yuki-haha/AUGUstus.git",
        repo_sha="cdec55273e501b26cc25e2262103ebb224917ebb",
        weights=(WeightSource(
            kind="hf",
            subdir="augustus",
            repo="yuki-hahaha/AUGUstus",
            files=("RL/stage2_94.6/model.safetensors",),
            known_sha256=(("RL/stage2_94.6/model.safetensors",
                           "6f0c4cb86bf265c640254828bca1dc71cf215bf6560d16d0eb02d950c3144bbe"),),
        ),),
        cams=tuple(navsim_rig_cam(n, 1920, 1080) for n in ("cam_l0", "cam_f0", "cam_r0")),
        history_frames=4,
        spawn_back=16.0,
    ),
    "svwam": RoverSpec(
        name="svwam",
        adapter="adapters.svwam:SVWAMAdapter",
        repo="https://github.com/JinyangWang427/SV-WAM.git",
        repo_sha="5ff4b8acb1759e2cfb2cfffb6d17d47d85e1f326",
        weights=(WeightSource(
            kind="hf",
            subdir="svwam",
            repo="jinyang11111/svwam",
            files=("transformer/config.json", "transformer/diffusion_pytorch_model.bin",
                   "norm_stats_autodrive_2hz_8action.json", "autodrive_t5_embedding.pt"),
            known_sha256=(
                ("transformer/diffusion_pytorch_model.bin",
                 "58ac9f222ac5de154613e985739986979cd1ffdab817d69895522f4a10959862"),
                ("autodrive_t5_embedding.pt",
                 "da2b609525cff7bf7d4c74834cd9dfa50a373e7301f82652e839c93c34978af4"),
            ),
        ), WeightSource(
            kind="hf",
            subdir="svwam/wan_vae",
            repo="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            files=("vae/config.json", "vae/diffusion_pytorch_model.safetensors"),
            known_sha256=(
                ("vae/diffusion_pytorch_model.safetensors",
                 "62cd18f19438e35b32ac63020e2852f566e9b02f46b6cdbd87972a356e3c6f4b"),
            ),
        ),),
        cams=tuple(navsim_rig_cam(n, 1920, 1080) for n in ("cam_l0", "cam_f0", "cam_r0", "cam_r2", "cam_b0", "cam_l2")),
        history_frames=4,
        spawn_back=16.0,
        plan=PlanSpec(poses=12, dt=0.5),
    ),
    "ad_e2e_jepa": RoverSpec(
        name="ad_e2e_jepa",
        adapter="adapters.ad_e2e_jepa:ADE2EJEPAAdapter",
        repo="https://github.com/HaoranZhuExplorer/AD-E2E-JEPA.git",
        repo_sha="dc122f69e1ad1bd5553d4ffbc74da20a047089ee",
        weights=(WeightSource(
            kind="hf",
            subdir="ad_e2e_jepa",
            repo="HaoranZhu/AD-E2E-JEPA",
            files=("transfer_imitation_learning/with-pretrained-proj/model.ckpt",),
            known_sha256=(("transfer_imitation_learning/with-pretrained-proj/model.ckpt",
                           "83090ccd39e359833606c0e00dd1e51568eec595349a2c98a7d72f4ea0a27042"),),
        ),),
        cams=(navsim_rig_cam("cam_f0", 1920, 1080),),
        history_frames=4,
        spawn_back=16.0,
    ),
    "suv": RoverSpec(
        name="suv",
        adapter="adapters.suv:SUVAdapter",
        repo="https://github.com/ASH-2046/SUV.git",
        repo_sha="53c4cc4d892892eaccc63b7f1a52354409882bdc",
        weights=(WeightSource(
            kind="hf",
            subdir="suv",
            repo="ASH-2046/SUV",
            files=('suv_navsim.pt',),
            known_sha256=(
                ('suv_navsim.pt', 'e9f036eff6f2afd4cc4c154cbbe38f50998e700d4d0a5adc43fe28155d55102a'),
            ),
        ), WeightSource(
            kind="hf",
            subdir="suv/wan22",
            repo="Wan-AI/Wan2.2-TI2V-5B",
            files=('models_t5_umt5-xxl-enc-bf16.pth', 'Wan2.2_VAE.pth', 'google/umt5-xxl/spiece.model', 'google/umt5-xxl/tokenizer.json', 'google/umt5-xxl/tokenizer_config.json', 'google/umt5-xxl/special_tokens_map.json',),
            known_sha256=(
                ('models_t5_umt5-xxl-enc-bf16.pth', '7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d'),
                ('Wan2.2_VAE.pth', '20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36'),
                ('google/umt5-xxl/spiece.model', 'e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458'),
                ('google/umt5-xxl/tokenizer.json', '6e197b4d3dbd71da14b4eb255f4fa91c9c1f2068b20a2de2472967ca3d22602b'),
                ('google/umt5-xxl/tokenizer_config.json', 'ed9a3a8b0faa71a70a32847e0435fe036e6e112d4df4edb7bb48a921e344dc05'),
                ('google/umt5-xxl/special_tokens_map.json', '7b8a9f5040adb67b5805abdfd42c1f8d0f3d0e711f10726580eb3789cd0ad61d'),
            ),
        ),),
        cams=(navsim_rig_cam("cam_f0", 1920, 1080),),
        history_frames=4,
        spawn_back=16.0,
    ),
    "negwam": RoverSpec(
        name="negwam",
        adapter="adapters.negwam:NegWAMAdapter",
        repo="https://github.com/Zizizi-hao/NegWAM.git",
        repo_sha="7ef835ed078588a95326530b438a62522b695fb6",
        weights=(WeightSource(
            kind="hf",
            subdir="negwam",
            repo="Zizizi-hao/NegWAM",
            files=('config.json', 'diffusion_pytorch_model.safetensors',),
            known_sha256=(
                ('config.json', '815cef36c2972db0c3bed7620223e11b48dac53351c31097417ce8f1217c3034'),
                ('diffusion_pytorch_model.safetensors', 'b2597e9ab8c8f099befa0df0be96286babeec66bbab0897487075c5df7da4f2c'),
            ),
        ), WeightSource(
            kind="hf",
            subdir="negwam/lingbot",
            repo="robbyant/lingbot-va-base",
            files=('vae/config.json', 'vae/diffusion_pytorch_model.safetensors', 'text_encoder/config.json', 'text_encoder/model.safetensors.index.json', 'text_encoder/model-00001-of-00003.safetensors', 'text_encoder/model-00002-of-00003.safetensors', 'text_encoder/model-00003-of-00003.safetensors', 'tokenizer/special_tokens_map.json', 'tokenizer/spiece.model', 'tokenizer/tokenizer.json', 'tokenizer/tokenizer_config.json',),
            known_sha256=(
                ('vae/config.json', 'd996c340fe9a7df5d7371f76a7d8d6956f6c98256080074d8434fa5eeac11360'),
                ('vae/diffusion_pytorch_model.safetensors', '62cd18f19438e35b32ac63020e2852f566e9b02f46b6cdbd87972a356e3c6f4b'),
                ('text_encoder/config.json', 'a2bcb24699f6c009a2427432bdd483ef8b2b42a712abc9503759cdc77d171f07'),
                ('text_encoder/model.safetensors.index.json', '31c4c7bcce679eaa0dd4667462394ddb013dc2f748e0bffc893dc9146a320dab'),
                ('text_encoder/model-00001-of-00003.safetensors', 'a8e861969c7433e707cc5a74065d795d36cca07ec96eb6763eb4083df7248f58'),
                ('text_encoder/model-00002-of-00003.safetensors', 'd57d948ece4837d850b7a859a4415121d57cacf8b9ee1d4db200c67f592902d7'),
                ('text_encoder/model-00003-of-00003.safetensors', '0da9ee284e21d1406df708788db1d502d95d75f69faa25cd26151bf8829b7c5f'),
                ('tokenizer/special_tokens_map.json', '456b58fd240a06c743a7c2cf8008bec501240d68ebd1fc4018ea569505fea270'),
                ('tokenizer/spiece.model', 'e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458'),
                ('tokenizer/tokenizer.json', '20a46ac256746594ed7e1e3ef733b83fbc5a6f0922aa7480eda961743de080ef'),
                ('tokenizer/tokenizer_config.json', '1d8d2a216bf8e70ac15b7ddcea566c4dd0433c024b39a58ca5e4c66bd78defbd'),
            ),
        ),),
        cams=(navsim_rig_cam("cam_f0", 1920, 1080),),
        history_frames=4,
        spawn_back=16.0,
    ),
    "driveva": RoverSpec(
        name="driveva",
        adapter="adapters.driveva:DriveVAAdapter",
        repo="https://github.com/xiaomi-mlab/DriveVA.git",
        repo_sha="a6e6b225cca5288d8eaa9d2b23c3e0a588fb2e17",
        weights=(WeightSource(
            kind="hf",
            subdir="driveva",
            repo="mengmengliu1998/DriveVA",
            files=('DriveVA.safetensors',),
            known_sha256=(
                ('DriveVA.safetensors', 'e54ca3b5d53ad33bdf31930f5a0e069eb0ee180f46e49ae72fea114dd78f9da3'),
            ),
        ), WeightSource(
            kind="hf",
            subdir="driveva/wan22",
            repo="Wan-AI/Wan2.2-TI2V-5B",
            files=('models_t5_umt5-xxl-enc-bf16.pth', 'Wan2.2_VAE.pth', 'google/umt5-xxl/spiece.model', 'google/umt5-xxl/tokenizer.json', 'google/umt5-xxl/tokenizer_config.json', 'google/umt5-xxl/special_tokens_map.json',),
            known_sha256=(
                ('models_t5_umt5-xxl-enc-bf16.pth', '7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d'),
                ('Wan2.2_VAE.pth', '20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36'),
                ('google/umt5-xxl/spiece.model', 'e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458'),
                ('google/umt5-xxl/tokenizer.json', '6e197b4d3dbd71da14b4eb255f4fa91c9c1f2068b20a2de2472967ca3d22602b'),
                ('google/umt5-xxl/tokenizer_config.json', 'ed9a3a8b0faa71a70a32847e0435fe036e6e112d4df4edb7bb48a921e344dc05'),
                ('google/umt5-xxl/special_tokens_map.json', '7b8a9f5040adb67b5805abdfd42c1f8d0f3d0e711f10726580eb3789cd0ad61d'),
            ),
        ),),
        cams=(navsim_rig_cam("cam_f0", 1920, 1080),),
        history_frames=5,
        spawn_back=16.0,
    ),
    "reworld": RoverSpec(
        name="reworld",
        adapter="adapters.reworld:ReWorldAdapter",
        repo="https://github.com/xiaomi-research/ReWorld.git",
        repo_sha="7dfacf354ac13c41ab5f3f3059beb1b02b1b1d59",
        weights=(WeightSource(
            kind="hf",
            subdir="reworld",
            repo="tz2026/ReWorld",
            files=('ReWorld-Act/diffusion_pytorch_model.safetensors', 'config.json',),
            known_sha256=(
                ('ReWorld-Act/diffusion_pytorch_model.safetensors', '9767237e0f902892742d0c63db7d24758a895af13e5136f53370036f58419a9d'),
                ('config.json', '80702ac60740461562d9b528a3d188d45eaab2cd542a45b1f5ad546239171ee5'),
            ),
        ), WeightSource(
            kind="hf",
            subdir="reworld/ltx095",
            repo="Lightricks/LTX-Video-0.9.5",
            files=('model_index.json', 'scheduler/scheduler_config.json', 'text_encoder/config.json', 'text_encoder/model.safetensors.index.json', 'text_encoder/model-00001-of-00004.safetensors', 'text_encoder/model-00002-of-00004.safetensors', 'text_encoder/model-00003-of-00004.safetensors', 'text_encoder/model-00004-of-00004.safetensors', 'tokenizer/added_tokens.json', 'tokenizer/special_tokens_map.json', 'tokenizer/spiece.model', 'tokenizer/tokenizer_config.json', 'vae/config.json', 'vae/diffusion_pytorch_model.safetensors',),
            known_sha256=(
                ('model_index.json', '14d1974241a29026f6dea7bb7e1f89e35b58abc25a994ce3a903f33fa75e75d8'),
                ('scheduler/scheduler_config.json', '195c1b88aa62b95e9c96827ac04e0857334d1bb027abdf06d2ad7684d1c90cf3'),
                ('text_encoder/config.json', '0f6c83e8eeab10c1510bcb1c991287000b6448e1cc56362b322ed72fc12e38c4'),
                ('text_encoder/model.safetensors.index.json', 'a545bb25dc0f423d84be7b577311bba8bb7c6931f1eefcea65fc8b0a61a60a76'),
                ('text_encoder/model-00001-of-00004.safetensors', '7a68b2c8c080696a10109612a649bc69330991ecfea65930ccfdfbdb011f2686'),
                ('text_encoder/model-00002-of-00004.safetensors', 'b8ed6556d7507e38af5b428c605fb2a6f2bdb7e80bd481308b865f7a40c551ca'),
                ('text_encoder/model-00003-of-00004.safetensors', 'c831635f83041f83faf0024b39c6ecb21b45d70dd38a63ea5bac6c7c6e5e558c'),
                ('text_encoder/model-00004-of-00004.safetensors', '02a5f2d69205be92ad48fe5d712d38c2ff55627969116aeffc58bd75a28da468'),
                ('tokenizer/added_tokens.json', 'ea5a91a3234f66ea642c8e672d67f0f493759a9bee6910ae304ea9b9492118b5'),
                ('tokenizer/special_tokens_map.json', '7a1985a994c41886db38c719d2a3d2f40606663cc19d7c5d6a85d349320e06d2'),
                ('tokenizer/spiece.model', 'd60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86'),
                ('tokenizer/tokenizer_config.json', '1b34a8ab54163b0702e2de51171caaf55c20d30168fb960c791175f397c2dd43'),
                ('vae/config.json', 'fdf9d40b5a5d0ca3b1379a6d3f1753fb8627dee4927bb98e5ebadd14e4a3e4cb'),
                ('vae/diffusion_pytorch_model.safetensors', '7eb65b16cf8ddfd70ccb1c541384ae49ffd6639d754c6b713a11cb72d097233f'),
            ),
        ),),
        cams=(navsim_rig_cam("cam_f0", 1920, 1080),),
        history_frames=4,
        spawn_back=16.0,
    ),
    "lecdrive": RoverSpec(
        name="lecdrive",
        adapter="adapters.lecdrive:LECDriveAdapter",
        repo="https://github.com/WJ-CV/LECDrive.git",
        repo_sha="1ce57afc0eec436470cd7cb13e266504dbcb6e8d",
        weights=(WeightSource(
            kind="hf",
            subdir="lecdrive",
            repo="wang-jie825/LECDrive",
            files=('config.json', 'model.safetensors.index.json', 'model-00001-of-00004.safetensors', 'model-00002-of-00004.safetensors', 'model-00003-of-00004.safetensors', 'model-00004-of-00004.safetensors', 'tokenizer.json', 'tokenizer_config.json', 'preprocessor_config.json',),
            known_sha256=(
                ('config.json', 'd544e40ed78d59a7844b65bbab2e36b8861ef48730c87d6782380ca298341beb'),
                ('model.safetensors.index.json', '0b09e727d696acbb95c2a6a25e2b5b5cb4a541228d71e96d82d0fb4e6f1ae9ff'),
                ('model-00001-of-00004.safetensors', '69cf7b68fd595695f698e1e43a06f4b19bb795c81c9b202b783c30bc850884de'),
                ('model-00002-of-00004.safetensors', '2280ac7588517a4e4a2029acca80f73c06234ded99dc648105a47e243f593ebd'),
                ('model-00003-of-00004.safetensors', '060eac7824b4b0f33a0ffb5794bb662ae56ba8bbe6b69c0843c3b604d2cf1a92'),
                ('model-00004-of-00004.safetensors', '9af012c78537806443b54037151b60291f75dcd7c4780115bd475b208b422e70'),
                ('tokenizer.json', 'd0a40dbd406af237afa563b9530e5ead195944921030194721f8be72e5a6f62d'),
                ('tokenizer_config.json', '54d89b6e54863afd506fb3c72111b76db31298d142367e37209b1070a91d3185'),
                ('preprocessor_config.json', 'dfc7263fe735989c65c290d394198c4724d5afc58bf15c815d5e2e25b00b51b1'),
            ),
        ),),
        cams=tuple(navsim_rig_cam(n, 1920, 1080) for n in ("cam_l0", "cam_f0", "cam_r0")),
        history_frames=4,
        spawn_back=16.0,
    ),
    "qwen_drive": RoverSpec(
        name="qwen_drive",
        adapter="adapters.qwen_drive:QwenDriveAdapter",
        repo="https://github.com/QwenLM/Qwen-Drive-1.0.git",
        repo_sha="28091c1532e869bc7aee91fc0aef6b3e6fd0b2e0",
        weights=(WeightSource(
            kind="hf",
            subdir="qwen_drive",
            repo="Qwen/Qwen-Drive-1.0-4B",
            files=("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                   "preprocessor_config.json", "planner-sft/config.json", "planner-sft/model.safetensors"),
        ),),
        cams=tuple(navsim_rig_cam(n, 1920, 1080) for n in ("cam_l0", "cam_f0", "cam_r0")),
        history_frames=4,
        spawn_back=16.0,
    ),
    # command_free: true (approved 31 Dec 2026): front camera + ego states only; the mission goal is not in the input.
    "rnbencore": RoverSpec(
        name="rnbencore",
        adapter="adapters.rnbencore:RnBEnCoReAdapter",
        repo="https://github.com/rnb-encore/RnB-EnCoRe-SelfDriving.git",
        repo_sha="3dd54548e1451b28722d8bab19c5c5ebaa2ae8ef",
        weights=(WeightSource(
            kind="hf",
            subdir="rnbencore",
            repo="stanfordasl/nuscenes-rnbencore-reasoning-waypoints",
            files=('added_tokens.json', 'chat_template.jinja', 'config.json', 'generation_config.json', 'merges.txt', 'model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors', 'model.safetensors.index.json', 'preprocessor_config.json', 'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json', 'video_preprocessor_config.json', 'vocab.json',),
            known_sha256=(
                ('added_tokens.json', 'c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680'),
                ('chat_template.jinja', '3636d0f0bd6bef02654cdffdc447b79cb2cef8ab02cc75267345946291a489e4'),
                ('config.json', '145e31a51c1c47f395ad4bd495a1ae61bf01d84c1073bb54ff6b65bd8039deaf'),
                ('generation_config.json', 'b01f000f2f8e830f6298063b50e8d5db447bbbfadf9f0131c3594e284ac95ca1'),
                ('merges.txt', '8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5'),
                ('model-00001-of-00002.safetensors', '4f2845002ab4310b655c9bd5f19443c34a0ceb658ebc56a385d457f566e6e1cd'),
                ('model-00002-of-00002.safetensors', '4d89a37ce591cf686aa06d18bdf5bbd12c848ee806aa357f215b6fbbb0d9ba95'),
                ('model.safetensors.index.json', '7cb8b19d73f397586c8e836212f45b06879459161a3f0d964c87e75df669d70c'),
                ('preprocessor_config.json', '8b2f11a694a5740977cf09939228b41275ac5265ea68efd2e6aaaeba0b08c1c3'),
                ('special_tokens_map.json', '76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd'),
                ('tokenizer.json', 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'),
                ('tokenizer_config.json', '81ec7bb9530159b326c0bef1d0b6c33d392090524014ea3f0123a3c1eb9c2af5'),
                ('video_preprocessor_config.json', 'c8c7e8b2836a658c8d7e4b0f4114909020498f2c7e60d2c4e9cf53fdc429ce10'),
                ('vocab.json', 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910'),
            ),
        ),),
        cams=(navsim_rig_cam("cam_f0", 1600, 900),),
        history_frames=4,
        spawn_back=16.0,
        plan=PlanSpec(poses=6, dt=0.5, fields="xy"),
    ),
    # command_free: true (approved 31 Dec 2026): front camera + past ego status only, no turn command.
    "autodrive_r2": RoverSpec(
        name="autodrive_r2",
        adapter="adapters.autodrive_r2:AutoDriveR2Adapter",
        repo="https://github.com/AMAP-ML/AutoDrive-R2.git",
        repo_sha="928d951abd317a84c5979f4abd4074205dd10bb1",
        weights=(WeightSource(
            kind="hf",
            subdir="autodrive_r2",
            repo="GD-ML/AutoDrive-R2-7B",
            files=('added_tokens.json', 'chat_template.json', 'config.json', 'generation_config.json', 'merges.txt', 'model-00001-of-00004.safetensors', 'model-00002-of-00004.safetensors', 'model-00003-of-00004.safetensors', 'model-00004-of-00004.safetensors', 'model.safetensors.index.json', 'preprocessor_config.json', 'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json',),
            known_sha256=(
                ('added_tokens.json', '58b54bbe36fc752f79a24a271ef66a0a0830054b4dfad94bde757d851968060b'),
                ('chat_template.json', '94174d7176c52a7192f96fc34eb2cf23c7c2059d63cdbfadca1586ba89731fb7'),
                ('config.json', '9ed799aff8309cb551216695645622f3e88c271cbdecd301aa4c0bb469047e7e'),
                ('generation_config.json', '9eaacb0abbca15620acb479d2e796b336a97cbc3950fac829f3aed5ba33fc4b2'),
                ('merges.txt', '8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5'),
                ('model-00001-of-00004.safetensors', '011f71b4abc84296b0af9593c4b08a87f2184f56b713b284b20cc84eb0366d8b'),
                ('model-00002-of-00004.safetensors', '1d526024f49142544ab69fd4ac8222cec3efe090810defa4689e6d849c830af9'),
                ('model-00003-of-00004.safetensors', '9fcccbccc2d031edd9b544a9d303c4c708064332b684cdaafb2bcce3bae14d82'),
                ('model-00004-of-00004.safetensors', '6b1fe24a036343238667f24e7ad9965035b9b8a41d9245b7a3c8547073042d3f'),
                ('model.safetensors.index.json', '3067e9b0f35596ff3426a0d0ec8c982a51fa1e110c4fc30dcf3be9ea37409df6'),
                ('preprocessor_config.json', '59689b97e9256755ad0e19fd5211ac6678c0d800b138f060065da09b29ea0b96'),
                ('special_tokens_map.json', '76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd'),
                ('tokenizer.json', '5eee858c5123a4279c3e1f7b81247343f356ac767940b2692a928ad929543214'),
                ('tokenizer_config.json', 'a9aa52d205bbb86d1f34b16dc52795343197d384a2941817ac3f25b1020ecd27'),
                ('vocab.json', 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910'),
            ),
        ),),
        cams=(navsim_rig_cam("cam_f0", 1600, 900),),
        history_frames=4,
        spawn_back=16.0,
        plan=PlanSpec(poses=6, dt=0.5, fields="xy"),
    ),
    "traj_vlm": RoverSpec(
        name="traj_vlm",
        adapter="adapters.traj_vlm:TrajVLMAdapter",
        repo="https://github.com/BiroAd/trajectory-aware-vlm.git",
        repo_sha="a6e87bc80f2190d4420ca1a4bf994e80b86d5b3c",
        weights=(WeightSource(
            kind="hf",
            subdir="traj_vlm",
            repo="BiroAd/trajectory-aware-vlm",
            files=("final_policy/stage4_rl_policy.ckpt", "scorer/stage3_scorer.ckpt"),
            known_sha256=(
                ("final_policy/stage4_rl_policy.ckpt",
                 "15205d070680f265c7aa7458fc26b1c8b887af92cbc2d20c07000b6e9fb27e0f"),
                ("scorer/stage3_scorer.ckpt",
                 "e390ca1f4d4d126b6935bbde5c9e4897aaec234482a2c95f2541eb891da11bc8"),
            ),
        ), WeightSource(
            kind="hf",
            subdir="traj_vlm/qwen",
            repo="Qwen/Qwen3.5-4B",
            files=("config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json",
                   "vocab.json", "merges.txt", "chat_template.jinja", "video_preprocessor_config.json",
                   "model.safetensors-00001-of-00002.safetensors", "model.safetensors-00002-of-00002.safetensors",
                   "model.safetensors.index.json"),
            known_sha256=(
                ("model.safetensors-00001-of-00002.safetensors",
                 "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61"),
                ("model.safetensors-00002-of-00002.safetensors",
                 "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188"),
                ("tokenizer.json",
                 "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
            ),
        ),),
        cams=tuple(navsim_rig_cam(n, 1920, 1080) for n in ("cam_l0", "cam_f0", "cam_r0", "cam_r1", "cam_b0", "cam_l1")),
        history_frames=1,
        spawn_back=16.0,
    ),
    # CARE-Drive (marshal12138/CARE-Drive @94b8c68f, HF maxiao123/CARE-Drive): Qwen3-VL-2B predictive backbone
    # (A0-DYNAMIC-L1) + position residual expert (C3-XY-EP1) + heading expert (D1-H-ADAPT). NAVSIM navtrain.
    # Inputs: front/left/right (CAM_F0, CAM_L1, CAM_R1) x 4 history frames, ego pose history, velocity,
    # acceleration, driving command. Output 8 poses at 0.5 s with heading. FP16 backbone on CUDA.
    "care_drive": RoverSpec(
        name="care_drive",
        adapter="adapters.care_drive:CareDriveAdapter",
        repo="https://github.com/marshal12138/CARE-Drive.git",
        repo_sha="94b8c68f60eb366f4af1c96385545ab6b94ca23c",
        weights=(WeightSource(
            kind="hf",
            subdir="care_drive",
            repo="maxiao123/CARE-Drive",
            files=('A0-DYNAMIC-L1/epoch_005.pt', 'A0-DYNAMIC-L1/assets/added_tokens.json', 'A0-DYNAMIC-L1/assets/chat_template.jinja', 'A0-DYNAMIC-L1/assets/config.json', 'A0-DYNAMIC-L1/assets/generation_config.json', 'A0-DYNAMIC-L1/assets/manifest.json', 'A0-DYNAMIC-L1/assets/merges.txt', 'A0-DYNAMIC-L1/assets/preprocessor_config.json', 'A0-DYNAMIC-L1/assets/special_tokens_map.json', 'A0-DYNAMIC-L1/assets/tokenizer.json', 'A0-DYNAMIC-L1/assets/tokenizer_config.json', 'A0-DYNAMIC-L1/assets/video_preprocessor_config.json', 'A0-DYNAMIC-L1/assets/vocab.json', 'C3-XY-EP1/epoch_005.pt', 'D1-H-ADAPT/epoch_005.pt'),
            known_sha256=(
                ("A0-DYNAMIC-L1/epoch_005.pt",
                 "2564b89695200c6430b4e55df7754d22b21171dea0895ab19f743b618043cf6a"),
                ("C3-XY-EP1/epoch_005.pt",
                 "f759e9d282d62d28b41baf231b03d63be1594e10e8ea08ffb9fcf626971be359"),
                ("D1-H-ADAPT/epoch_005.pt",
                 "ae0e2f96f62f8d280a9daff0997bb9d8cb04e16852816447fdd9851416512392"),
                ("A0-DYNAMIC-L1/assets/tokenizer.json",
                 "9d33304f5dfed0a615ed209ed12081dde2bfd3f25b59140e4b8ad06b97dbc06d"),
            ),
        ),),
        cams=tuple(navsim_rig_cam(n, 1920, 1080) for n in ("cam_f0", "cam_l1", "cam_r1")),
        history_frames=4,
        spawn_back=16.0,
    ),
    "coarse2refine": RoverSpec(
        name="coarse2refine",
        adapter="adapters.coarse2refine:Coarse2RefineAdapter",
        repo="https://github.com/Mashiroln/Coarse2Refine.git",
        repo_sha="a5796bf1e1629805c372b57d9165185acb505967",
        weights=(WeightSource(
            kind="hf",
            subdir="coarse2refine",
            repo="MashiroLn/Coarse2Refine",
            files=("navtrain/added_tokens.json", "navtrain/chat_template.jinja", "navtrain/config.json",
                   "navtrain/generation_config.json", "navtrain/merges.txt",
                   "navtrain/model-00001-of-00002.safetensors", "navtrain/model-00002-of-00002.safetensors",
                   "navtrain/model.safetensors.index.json", "navtrain/preprocessor_config.json",
                   "navtrain/special_tokens_map.json", "navtrain/tokenizer.json", "navtrain/tokenizer_config.json",
                   "navtrain/trajectory_stats.json", "navtrain/video_preprocessor_config.json", "navtrain/vocab.json"),
            known_sha256=(
                ("navtrain/model-00001-of-00002.safetensors",
                 "cf24dbaa29c0cb9a7124a2bac77a2f446fc381405e7ac0e4e2f12952e5f8edfe"),
                ("navtrain/model-00002-of-00002.safetensors",
                 "76998315c2850c621afd77b9dab2ff434a2736a8d51943794b19d55254f91168"),
                ("navtrain/tokenizer.json",
                 "f277aa5b17a63ec8897d9bc0675566a3adf77b72ce339fc6463988c60af94c29"),
            ),
        ),),
        cams=(navsim_rig_cam("cam_f0", 1920, 1080),),
        history_frames=4,
        spawn_back=16.0,
    ),
    "auto_e2e": RoverSpec(
        name="auto_e2e",
        adapter="adapters.auto_e2e:AutoE2EAdapter",
        repo="https://github.com/autowarefoundation/auto_e2e.git",
        repo_sha="75e48cbe0302f60938a88083a0467e656c204b0f",
        weights=(WeightSource(
            kind="hf",
            subdir="auto_e2e",
            repo="AutowareFoundation/auto_e2e",
            files=("models/nuplan-epoch-5/checkpoint.pt",),
            known_sha256=(
                ("models/nuplan-epoch-5/checkpoint.pt",
                 "ca8b43d7a777d6fd9195bb253d1452f3cd645f7aab3bd0e36b1f74ffb31df29b"),
            ),
        ),),
        cams=tuple(navsim_rig_cam(n, 1920, 1080) for n in ("cam_f0", "cam_l0", "cam_r0", "cam_l2", "cam_b0", "cam_r2")),
        history_frames=8,
        spawn_back=16.0,
        ego_can_bus=True,
        plan=PlanSpec(poses=64, dt=0.1),
    ),
    "lightwam_ad": RoverSpec(
        name="lightwam_ad",
        adapter="adapters.lightwam_ad:LightWamAdAdapter",
        repo="https://github.com/L1ziang/LightWAM-AD.git",
        repo_sha="a6bf8af4699c3fb2f1c91c71a07010c7a7286d58",
        weights=(WeightSource(
            kind="hf",
            subdir="lightwam_ad",
            repo="l1ziang/LightWAM-AD-e100",
            files=("step_131700.pt",),
            known_sha256=(
                ("step_131700.pt",
                 "7b880759c6c4244cb9123cfd9320eed303dd9b6204979733fbfe4c96b95c52c5"),
            ),
        ), WeightSource(
            kind="hf",
            subdir="lightwam_ad_base/Wan-AI/Wan2.1-T2V-1.3B",
            repo="Wan-AI/Wan2.1-T2V-1.3B",
            files=("diffusion_pytorch_model.safetensors", "Wan2.1_VAE.pth"),
            known_sha256=(
                ("diffusion_pytorch_model.safetensors",
                 "96b6b242ca1c2f24e9d02cd6596066fab6d310e2d7538f33ae267cb18d957e8f"),
                ("Wan2.1_VAE.pth",
                 "38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981"),
            ),
        ),),
        cams=(navsim_rig_cam("cam_f0", 1920, 1080),),
        history_frames=1,
        spawn_back=16.0,
    ),
    "e2edriver": RoverSpec(
        name="e2edriver",
        adapter="adapters.e2edriver:E2EDriverAdapter",
        repo="https://github.com/AdeelMufti/e2edriver.git",
        repo_sha="31811eeedbe342c20cdf218d87c206dfa8df272d",
        weights=(WeightSource(
            kind="hf",
            subdir="e2edriver",
            repo="MxN0620/NAVSIM-Frequency-Checkpoints",
            files=("E2EDriver/2hz-10epochs-step16140/model.pt",),
            known_sha256=(
                ("E2EDriver/2hz-10epochs-step16140/model.pt",
                 "c9c25dbd2575777d24274a4f25a082d36c718b7951f381a98e0ee525cb8135b0"),
            ),
        ),),
        cams=tuple(navsim_rig_cam(n, 1920, 1080) for n in ("cam_f0", "cam_l0", "cam_r0", "cam_l1", "cam_r1", "cam_l2", "cam_b0", "cam_r2")),
        history_frames=4,
        spawn_back=16.0,
        plan=PlanSpec(poses=20, dt=0.25, fields="xy"),
    ),
    "dp_vla": RoverSpec(
        name="dp_vla",
        adapter="adapters.dp_vla:DpVlaAdapter",
        repo="https://github.com/ZhengYinan-AIR/Hyper-Diffusion-Planner.git",
        repo_sha="f37cb9ffc36986510691155126a1fe7a0ea89c32",
        weights=(WeightSource(
            kind="hf",
            subdir="dp_vla",
            repo="ZhengYinan2001/DP-VLA",
            files=("model.safetensors", "config.json"),
            known_sha256=(
                ("model.safetensors",
                 "95714b75bea1f63ea8685eb495a0439f2255ba4bb523aaf891153e1f7778c1ee"),
            ),
        ),),
        cams=tuple(navsim_rig_cam(n, 1920, 1080) for n in ("cam_l0", "cam_f0", "cam_r0")),
        history_frames=4,
        spawn_back=16.0,
        plan=PlanSpec(poses=8, dt=0.5, fields="xyh"),
    ),
    # JEWAM (WU-CVGL/JEWAM): V-JEPA 2.1 ViT-G/16 frame-causal encoder + MoT predictor, front camera, 4 history frames,
    # model resizes to 240x320; current-frame ego dynamics + NAVSIM command. HF RestartZero/JEWAM navsim checkpoint.
    "jewam": RoverSpec(
        name="jewam",
        adapter="adapters.jewam:JewamAdapter",
        repo="https://github.com/WU-CVGL/JEWAM.git",
        repo_sha="57444069e9752e8cc1ee3c31d7e53118c2e62cc5",
        weights=(WeightSource(kind="hf", subdir="jewam", repo="RestartZero/JEWAM",
                              files=("navsim/steps_20000_pytorch_model.pt",),
                              known_sha256=(("navsim/steps_20000_pytorch_model.pt",
                                             "ab0b32e0c79bf445e9534dcf043f2804d046a268baf1ca863c42404a044b0870"),)),),
        cams=(navsim_rig_cam("cam_f0", 1920, 1080),),
        history_frames=4,
        spawn_back=16.0,
        ego_can_bus=True,  # per-frame body velocity / acceleration of the 4 history frames
        single_input="uniform grey front camera 1920x1080 x4 frames, straight command, zero speed",
    ),
    # PACE DINOv2-S (YEENING111/PACE): DINOv2 ViT-S/14 reg4 + one-step latent proposal decoder + ray-augmented scorer,
    # 4 cameras (f0 l0 r0 b0) x 4 history frames resized to 672x384 (JPEG q90). HF YEENING/PACE weights/.
    "pace_dino": RoverSpec(
        name="pace_dino",
        adapter="adapters.pace_dino:PaceDinoAdapter",
        repo="https://github.com/YEENING111/PACE.git",
        repo_sha="0faabeffb31cc194a348dc6e03f61f40b9448435",
        weights=(WeightSource(kind="hf", subdir="pace_dino", repo="YEENING/PACE",
                              files=("weights/pace_dino.safetensors", "weights/vae_decoder.safetensors"),
                              known_sha256=(("weights/pace_dino.safetensors",
                                             "3aa3c7f7f513031223612154d185ee35fac7badea4008ce8ed486a98439ba0e4"),
                                            ("weights/vae_decoder.safetensors",
                                             "bf7662059e572305659ea3eaaae95c56860cce9e3e972956e97d89e51329e126"))),),
        cams=tuple(navsim_rig_cam(n, 1920, 1080) for n in ("cam_f0", "cam_l0", "cam_r0", "cam_b0")),
        history_frames=4,
        spawn_back=16.0,
        plan=PlanSpec(poses=8, dt=0.5, fields="xy"),
        single_input="uniform grey 1920x1080 x4 cams x4 frames, straight command, zero speed",
    ),
    # DA-WAM Bench2Drive 4-camera checkpoint (LeapWM/da-wam): checkpoint / camera variant of da_wam, not a new model.
    # 4 CARLA cameras front, front_left, front_right, back, current + 0.5 s previous; CARLA command (LANEFOLLOW) and
    # the CARLA route target point.
    "da_wam_b2d": RoverSpec(
        name="da_wam_b2d",
        adapter="adapters.da_wam_b2d:DaWamB2DAdapter",
        repo="https://github.com/LeapWM/da-wam.git",
        repo_sha="2a97cafde7d75f9d2e7642dc027e1432f3600cc1",
        weights=(WeightSource(kind="hf", subdir="da_wam", repo="Ruiguo1/DA-WAM",
                              files=("checkpoints/bench2drive_4cam_score11.ckpt",),
                              known_sha256=(("checkpoints/bench2drive_4cam_score11.ckpt",
                                             "7feba5635cdf8e8cb4c6616e193cba42a4dc5439283f990ccfcf1aff134e96af"),)),),
        cams=(CamSpec("cam_f0", 1600, 900, yaw_deg=0.0, forward=0.80, left=0.0, up=1.60, fov_deg=70.0),
              CamSpec("cam_l0", 1600, 900, yaw_deg=55.0, forward=0.27, left=0.55, up=1.60, fov_deg=70.0),
              CamSpec("cam_r0", 1600, 900, yaw_deg=-55.0, forward=0.27, left=-0.55, up=1.60, fov_deg=70.0),
              CamSpec("cam_b0", 1600, 900, yaw_deg=180.0, forward=-2.00, left=0.0, up=1.60, fov_deg=110.0)),
        history_frames=2,
        spawn_back=16.0,
        plan=PlanSpec(poses=6, dt=0.5),
        route_target="carla",
        single_input="uniform grey 1600x900 x4 CARLA cams x2 frames, LANEFOLLOW, 3 m/s, target point (8, 0)",
    ),
    # LaGym (OpenDriveLab/LaGym): DINOv2 ViT-B/14 reg4 + latent world model + diffusion planner with reward-guided
    # search, 3 cameras (l0 f0 r0) x 4 context frames resized to 448x224. Planner weights on HF BobXie/LaGym-ckpts are
    # gated (automatic approval); DINOv2 weights are public.
    "lagym": RoverSpec(
        name="lagym",
        adapter="adapters.lagym:LaGymAdapter",
        repo="https://github.com/OpenDriveLab/LaGym.git",
        repo_sha="bf65a35d9b04a557de2df4d3beaf6a6e2549ae0d",
        weights=(WeightSource(kind="hf", subdir="lagym", repo="BobXie/LaGym-ckpts",
                              files=("lagym_planner_avgpool.ckpt",)),
                 WeightSource(kind="url_file", subdir="lagym",
                              url="https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth",
                              files=("dinov2_vitb14_reg4_pretrain.pth",),
                              known_sha256=(("dinov2_vitb14_reg4_pretrain.pth",
                                             "73182a088cf94833c94b1666d1c99e02fe87e2007bff57b564fb6206e25dba71"),))),
        cams=tuple(navsim_rig_cam(n, 1920, 1080) for n in ("cam_l0", "cam_f0", "cam_r0")),
        history_frames=4,
        spawn_back=16.0,
        single_input="uniform grey 1920x1080 x3 cams (l0 f0 r0) x4 frames, straight command, zero speed",
    ),
}



# Round-1 add-ons (round1.py): weights that belong to no rover, so they are not in names() or ROVER=all.
# "ROVER=toad bash download_weights.sh" fetches them. toad: TOAD's default DrivoR scorer (toad_refiner.py), the DrivoR
# GitHub release "Scaling" asset (sha256 from the GitHub API, checked against the bytes on 2026-12-12).
ADDONS = {
    "toad": (WeightSource(kind="url_file", subdir="toad", files=("nav2_30_epochs_with_134k_simscale_85ktrain_54.6.pth",),
                          url="https://github.com/valeoai/DrivoR/releases/download/Scaling/"
                              "nav2_30_epochs_with_134k_simscale_85ktrain_54.6.pth",
                          known_sha256=(("nav2_30_epochs_with_134k_simscale_85ktrain_54.6.pth",
                                         "fecabf4cecae5dee09387f242f139280b13facfea51ab3697af9dd07ae3a1b71"),)),),
}


def names() -> list[str]:
    return list(ROVERS)


def _weights(rover: str) -> list[tuple[str, WeightSource]]:
    if rover in ADDONS:
        return [(rover, w) for w in ADDONS[rover]]
    picked = ROVERS.values() if rover == "all" else [get(rover)]
    return [(spec.name, w) for spec in picked for w in spec.weights]


def get(name: str) -> RoverSpec:
    if name not in ROVERS:
        raise SystemExit(f"unknown ROVER={name} ({'|'.join(ROVERS)})")
    return ROVERS[name]


def expected_files(rover: str = "all") -> list[str]:
    return [f"{w.subdir}/{f}" for _, w in _weights(rover) for f in w.files]


def known_digests() -> dict[str, str]:
    sources = [w for spec in ROVERS.values() for w in spec.weights] + [w for ws in ADDONS.values() for w in ws]
    return {f"{w.subdir}/{path}": digest for w in sources for path, digest in w.known_sha256}


def fetch_lines(rover: str = "all") -> list[str]:
    """Tab-separated lines download_weights.sh turns into hf / gdown calls (no shell code here)."""
    lines = []
    for name, w in _weights(rover):
        if w.kind == "hf":
            lines.append("\t".join(["hf", name, w.subdir, w.repo, w.repo_type, *w.files]))
        elif w.kind == "gdrive_folder":
            lines.append("\t".join(["gdrive_folder", name, w.subdir, w.url, w.sentinel]))
        elif w.kind in ("gdrive_file", "url_file"):
            lines.append("\t".join([w.kind, name, w.subdir, w.url, w.files[0]]))
        else:
            raise SystemExit(f"{name}: unknown weight source kind {w.kind!r}")
    return lines


def _cli(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    rover = rest[0] if rest else "all"
    if cmd == "names":
        print(" ".join(names()))
    elif cmd == "addons":
        print(" ".join(ADDONS))
    elif cmd == "expect":
        print("\n".join(expected_files(rover)))
    elif cmd == "known":
        print("\n".join(f"{p}\t{d}" for p, d in known_digests().items()))
    elif cmd == "fetch":
        print("\n".join(fetch_lines(rover)))
    else:
        print(f"unknown command {cmd!r}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(_cli(sys.argv[1:]))
