"""SimScale GTRS-Dense, V2-99 (Tian, Yang, Li et al., "SimScale: Learning to Drive via Real-World Simulation at
Scale", OpenDriveLab/SimScale @07c3305c navsim/agents/gtrs_dense, Apache-2.0): NVlabs' GTRS-Dense / Hydra scorer
(V2-99-eSE image backbone, 16384-trajectory vocabulary, 7 PDM sub-score heads + imitation) re-trained by the SimScale
authors on NAVSIM navtrain + their simulated scenes with the reward-model pseudo-labels. Checkpoint
gtrs_dense_vov_sim_reward_navtest.ckpt from HF dataset OpenDriveLab/SimScale SimScale_ckpts/GTRS_Dense/ (README: EPDMS
84.8 on NAVSIM v2 navtest, the best of the four navtest GTRS-Dense checkpoints; 332,348,155 B, sha256 df64a02c...).

SimScale's gtrs_dense code is NVlabs' with a 'vov' | 'resnet' backbone switch (gtrs_dense_vov.yaml; this checkpoint is
the vov one: backbone_type='vov') and without the unused _query_embedding; its feature builder (hydra_features.py) and
the trajectory head's inference score are line-for-line NVlabs' (diffed at the pinned commits). So the inputs, rig,
preprocess and plan are hydra_mdp's exactly: l0 | f0 | r0 stitched 2048x512, status_feature = command(4) +
velocity(2) + acceleration(2); plan = the vocabulary trajectory with the best score, 40 x 0.1 s, NAVSIM ego frame. No
LiDAR, no target point. The model is SimScale's own HydraModel class (from cache/simscale-repo, the checkout the
simscale_dd adapter uses), loaded strictly 796/796 (795 + the stored vocabulary == traj_final/16384.npy).
"""

from __future__ import annotations

import torch

import registry
from adapters import hydra_mdp as H
from adapters import simscale_dd as SD

SPEC = registry.get("simscale_gtrs")
CKPT_REL = SPEC.weights[0].files[0]  # SimScale_ckpts/GTRS_Dense/gtrs_dense_vov_sim_reward_navtest.ckpt
CKPT_BYTES = 332_348_155
CKPT_SHA256 = dict(SPEC.weights[0].known_sha256)[CKPT_REL]
WEIGHTS_EXPECTED = 796


class SimscaleGtrsAdapter(H.HydraMdpAdapter):
    def setup(self) -> None:
        self.deps = H.ensure_deps(self.cache)
        self.repo = SD.ensure_repo(self.cache / "simscale-repo")
        if SPEC.repo_sha != SD.SPEC.repo_sha:
            raise RuntimeError("simscale_gtrs and simscale_dd must pin the same SimScale commit")
        path = self.cache / "weights" / SPEC.weights[0].subdir / CKPT_REL
        if not (path.is_file() and path.stat().st_size == CKPT_BYTES):
            got = path.stat().st_size if path.is_file() else "missing"
            raise FileNotFoundError(f"SimScale GTRS-Dense weight {path}: size {got}, expected {CKPT_BYTES}. Run "
                                    "ROVER=simscale_gtrs bash gpu_jobs/mars-three/download_weights.sh first. No command invented.")
        self.sha = H.sha256_file(path)
        if self.sha != CKPT_SHA256:
            raise RuntimeError(f"{path} sha256 {self.sha} != {CKPT_SHA256}")
        self.ckpt = path

    def load(self) -> None:
        torch.backends.cuda.enable_flash_sdp(False)  # as hydra_mdp: FP16/BF16-only kernel; FP32 never used it
        self.model, info = H.load_model(self.repo, self.ckpt, expected=WEIGHTS_EXPECTED, vocab_in_ckpt=True)
        if hasattr(self.model, "_query_embedding") or not hasattr(self.model, "downscale_layer"):
            raise RuntimeError("expected SimScale's HydraModel with the vov backbone")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        sdpa = {"flash": torch.backends.cuda.flash_sdp_enabled(),
                "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
                "math": torch.backends.cuda.math_sdp_enabled()}
        self.info = {**info, **self.deps, "checkpoint": CKPT_REL.split("/")[-1], "checkpoint_bytes": CKPT_BYTES,
                     "checkpoint_sha256": self.sha, "repo_sha": SPEC.repo_sha, "device": f"{self.device} fp32",
                     "sdpa_backends_enabled": sdpa}
