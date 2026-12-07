#!/usr/bin/env python3
"""One place that says what each rover is. Data only: no torch, no model code (download_weights.sh calls this).

Every per-rover fact the job used to hard-code in several files lives here:
  repo + pinned SHA, weight files (+ known sha256), adapter class, camera rig, NAVSIM history frames, spawn slot,
  route-command kind and plan layout, and the MODE=single input text.
infer.py, mars_scene.py, adapters/ and download_weights.sh read it. A new model is a new entry plus an adapter.

  python3 gpu_jobs/mars-three/registry.py names              # djepa ipad sgdrive
  python3 gpu_jobs/mars-three/registry.py expect ROVER|all    # weight paths that must exist (relative to cache/weights)
  python3 gpu_jobs/mars-three/registry.py known               # path<TAB>sha256 of every pinned digest
  python3 gpu_jobs/mars-three/registry.py fetch ROVER|all     # one download line per weight source (see download_weights.sh)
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
    crop_left/crop_right cut 1920-wide columns like crop_top/crop_bottom cut rows (0 = unchanged)."""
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


@dataclass(frozen=True)
class WeightSource:
    """kind 'hf': `hf download repo files --repo-type repo_type --local-dir cache/weights/<subdir>`.
    kind 'gdrive_folder': `gdown --folder <url> -O cache/weights/<subdir>` unless `sentinel` is already non-empty."""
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
    """What the model's planner returns: `poses` poses `dt` seconds apart (first one at dt), in `frame`, with `fields`."""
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
}


def names() -> list[str]:
    return list(ROVERS)


def get(name: str) -> RoverSpec:
    if name not in ROVERS:
        raise SystemExit(f"unknown ROVER={name} ({'|'.join(ROVERS)})")
    return ROVERS[name]


def expected_files(rover: str = "all") -> list[str]:
    picked = ROVERS.values() if rover == "all" else [get(rover)]
    return [f"{w.subdir}/{f}" for spec in picked for w in spec.weights for f in w.files]


def known_digests() -> dict[str, str]:
    return {f"{w.subdir}/{path}": digest for spec in ROVERS.values() for w in spec.weights
            for path, digest in w.known_sha256}


def fetch_lines(rover: str = "all") -> list[str]:
    """Tab-separated lines download_weights.sh turns into hf / gdown calls (no shell code here)."""
    picked = ROVERS.values() if rover == "all" else [get(rover)]
    lines = []
    for spec in picked:
        for w in spec.weights:
            if w.kind == "hf":
                lines.append("\t".join(["hf", spec.name, w.subdir, w.repo, w.repo_type, *w.files]))
            elif w.kind == "gdrive_folder":
                lines.append("\t".join(["gdrive_folder", spec.name, w.subdir, w.url, w.sentinel]))
            else:
                raise SystemExit(f"{spec.name}: unknown weight source kind {w.kind!r}")
    return lines


def _cli(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    rover = rest[0] if rest else "all"
    if cmd == "names":
        print(" ".join(names()))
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
