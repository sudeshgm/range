"""B1 mirror-tied planner (Idea Creator's range_iter/r4_b1_mirror_spec_20261216.md), ROVER=mirror_tied.

A frozen DINOv2 ViT-S/14 trunk (timm, Apache-2.0, not gated, pinned revision 4610ca14) reads the ltfv7 stitch [l0 | f0 | r0] and its
horizontal flip; ONE trainable head g (about 4 M parameters) is applied to both and the two plans are combined inside the model's
forward, P(S, u) = 1/2 [g(a, u) + M g(b, M u)], so the output is odd under the mirror by construction (mirror_tied_model.py). One call,
one checkpoint; no wrapper in the Range loop. Inputs: the three cameras of the ltfv7 rig, the turn-level command, velocity and
acceleration; nothing else (no route, goal, target, centreline, LiDAR). Plan: 8 poses 0.5 s apart (x, y, heading), NAVSIM ego, identity to_plan.

The head is trained by kaggle_b1/train_b1.py on the public OpenScene mini split (cc-by-nc-sa-4.0), never on a Range scene. The
checkpoint (cache/weights/mirror_tied/head.pt, or the file named by MIRROR_TIED_HEAD) is placed by hand from the kernel's output: there is
no download source for it. It records whether it is the symmetric model (arms A and B) or the single-branch control (arm C);
the adapter builds what the file says.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

import mirror_tied_model as MT
import provenance as H
import registry
from adapters import ltf as LTF
from adapters.base import Adapter

SPEC = registry.get("mirror_tied")
TRUNK_FILE = SPEC.weights[0].files[0]
TRUNK_SHA256 = dict(SPEC.weights[0].known_sha256)[TRUNK_FILE]
TRUNK_BYTES = 88_240_510
TRUNK_REVISION = "4610ca143709d58a633b6397a74412c2c3842454"
HEAD_FORMAT = "mirror_tied-v1"


class MirrorTiedAdapter(Adapter):
    def head_path(self) -> Path:
        return self.cache / "weights" / SPEC.weights[0].subdir / os.environ.get("MIRROR_TIED_HEAD", "head.pt")

    def setup(self) -> None:
        trunk = self.cache / "weights" / SPEC.weights[0].subdir / TRUNK_FILE
        if not trunk.is_file() or trunk.stat().st_size != TRUNK_BYTES:
            raise FileNotFoundError(f"{trunk}: run ROVER=mirror_tied bash gpu_jobs/mars-three/download_weights.sh first")
        if H.sha256_file(trunk) != TRUNK_SHA256:
            raise RuntimeError(f"{trunk} sha256 does not match registry.py")
        if not self.head_path().is_file():
            raise FileNotFoundError(f"{self.head_path()}: the trained head (kaggle_b1/train_b1.py output head_*.pt) is not in place. "
                                    "It has no download source; copy it there by hand. No model is substituted.")
        self.trunk_file = trunk
        import importlib.util

        if importlib.util.find_spec("timm") is None:
            import subprocess
            import sys

            pins = self.cache / "pip_constraints_mirror_tied.txt"
            pins.parent.mkdir(parents=True, exist_ok=True)
            pins.write_text(f"torch=={torch.__version__}\nnumpy=={np.__version__}\n")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), "timm>=1.0", "safetensors"])

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        ck = torch.load(self.head_path(), map_location="cpu", weights_only=True)
        if ck.get("format") != HEAD_FORMAT:
            raise RuntimeError(f"{self.head_path()}: format {ck.get('format')!r}, expected {HEAD_FORMAT}")
        if ck["trunk"]["sha256"] != TRUNK_SHA256:
            raise RuntimeError("the head was trained on a different trunk than registry.py pins")
        head = MT.Head()
        head.load_state_dict(ck["state_dict"], strict=True)
        trunk = MT.Dinov2Trunk(str(self.trunk_file))
        self.model = MT.MirrorTied(trunk, head, symmetric=bool(ck["symmetric"])).eval().to(self.device)
        if self.device == "cuda":
            self.model.trunk.half()
        self.prepare_preprocess()
        self.info = {"head": self.head_path().name, "head_sha256": H.sha256_file(self.head_path()), "arm": ck.get("arm", ""),
                     "symmetric": bool(ck["symmetric"]), "trunk": TRUNK_MODEL_ID, "trunk_revision": TRUNK_REVISION,
                     "trunk_sha256": TRUNK_SHA256, "device": f"{self.device} trunk {'fp16' if self.device == 'cuda' else 'fp32'}, head fp32",
                     "head_parameters": sum(p.numel() for p in head.parameters()), "weights_matched": "head: strict load_state_dict",
                     "trained_on": ck.get("train", {}).get("data", "")}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        stitch = LTF.camera_feature([frames[-1][n] for n in LTF.CAMS])  # (1, 3, 256, 1024) in [0, 1]: byte-identical to ltfv7's
        cmd = torch.tensor(ego["command"], dtype=torch.float32)
        vel = torch.tensor(ego["velocity"], dtype=torch.float32)
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        return {"stitch": stitch, "status": torch.cat([cmd, vel, acc])[None]}

    @torch.no_grad()
    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        x = MT.stitch_to_trunk_input(inputs["stitch"].to(self.device))
        if self.device == "cuda":
            x = x.half()
        plan = self.model(x, inputs["status"].to(self.device)).float().cpu()
        extra = {"mirror_tied": bool(self.model.symmetric)}
        if os.environ.get("MIRROR_TIED_CHECK") == "1" and self.model.symmetric:  # the oddness residual (two extra forwards)
            xm = torch.flip(x, dims=[-1])
            um = MT.mirror_status(inputs["status"].to(self.device))
            pm = self.model(xm, um).float().cpu()
            extra["oddness_residual"] = float((pm - MT.mirror_plan(plan)).abs().max())
        if plan.shape != (1, 8, 3) or not torch.isfinite(plan).all():
            raise RuntimeError(f"mirror_tied plan {tuple(plan.shape)} or non-finite")
        return plan, extra

    def single(self) -> dict:
        self.open()
        grad = np.linspace(50, 200, LTF.CAM_W, dtype=np.float64)[None, :, None].repeat(LTF.CAM_H, 0).repeat(3, 2).astype(np.uint8)
        frames = [{"cam_l0": grad[:, :272], "cam_f0": grad[:, 272:752], "cam_r0": grad[:, 752:]}]
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [0.0, 0.0], "acceleration": [0.0, 0.0]}
        plan, extra, _rec = self.step(frames, ego)
        return {"state": "loaded", **self.info, "input": "gradient stitch, straight command, zero speed",
                "poses": int(plan.trajectory.shape[1]), "first_pose": [round(float(x), 4) for x in plan.trajectory[0, 0].tolist()], **extra}


TRUNK_MODEL_ID = "timm/vit_small_patch14_dinov2.lvd142m"
