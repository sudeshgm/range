"""GTRS-Dense (NVlabs/GTRS), camera only: the same official `HydraModel` (V2-99-eSE, 16384-trajectory vocabulary,
8 score heads) as adapters/hydra_mdp.py, with the GTRS-Dense checkpoint gtrs_dense_vov.ckpt (HF Zzxxxxxxxx/gtrs
revision ee629749, 945,297,414 bytes, sha256 8bab5fb8...; README: EPDMS 41.7 on navhard, Hydra-MDP img only 37.5).

gtrs_dense_vov.yaml differs from hydra_mdp_vov.yaml in one line, `vocab_dropout: True` (a training-time augmentation,
not in the inference graph), so inputs, preprocessing, plan (40 poses 0.1 s apart, NAVSIM ego frame), the rig and the
fairness statement are exactly hydra_mdp's: cameras l0 | f0 | r0 stitched to 2048x512, status_feature = driving
command(4) + velocity(2) + acceleration(2) and nothing else; no LiDAR, no target / goal / route point.

Checkpoint check (done over HTTP Range on the file's zip index, no download): 796 tensors with the same names and
shapes as hydra_mdp_vov.ckpt's 797, minus `_trajectory_head.vocab`. The official GTRSAgent.initialize drops that key
and loads with strict=False, so the vocabulary is the repo's traj_final/16384.npy (sha256 checked in hydra_mdp.py);
here the model is loaded strictly with the vocabulary taken from that file and the 796 checkpoint tensors.
"""

from __future__ import annotations

import torch

import registry
from adapters import hydra_mdp as H

SPEC = registry.get("gtrs_dense")
CKPT_FILE = SPEC.weights[0].files[0]  # gtrs_dense_vov.ckpt
CKPT_BYTES = 945_297_414
WEIGHTS_EXPECTED = 796


class GtrsDenseAdapter(H.HydraMdpAdapter):
    def setup(self) -> None:
        self.deps = H.ensure_deps(self.cache)
        self.repo = H.ensure_repo(self.cache / "gtrs-hydra")  # the same pinned NVlabs/GTRS checkout as hydra_mdp
        path = self.cache / "weights" / SPEC.weights[0].subdir / CKPT_FILE
        if not (path.is_file() and path.stat().st_size == CKPT_BYTES):
            raise FileNotFoundError(f"GTRS-Dense weight missing or not {CKPT_BYTES} bytes: {path}. Run ROVER=gtrs_dense "
                                    "bash gpu_jobs/mars-three/download_weights.sh first. No command invented.")
        self.ckpt = path

    def load(self) -> None:
        torch.backends.cuda.enable_flash_sdp(False)
        self.model, info = H.load_model(self.repo, self.ckpt, expected=WEIGHTS_EXPECTED, vocab_in_ckpt=False)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        sdpa = {"flash": torch.backends.cuda.flash_sdp_enabled(),
                "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
                "math": torch.backends.cuda.math_sdp_enabled()}
        self.info = {**info, **self.deps, "checkpoint": CKPT_FILE, "checkpoint_bytes": CKPT_BYTES,
                     "repo_sha": SPEC.repo_sha, "device": f"{self.device} fp32", "sdpa_backends_enabled": sdpa}
