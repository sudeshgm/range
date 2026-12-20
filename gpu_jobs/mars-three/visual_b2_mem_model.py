"""Stage 3 (Idea Creator's range_iter/r8_b2v5_film_stage3_20261220.md, 20 Dec 2026): Visual-First B2 v5 seeing trunk (frozen) +
D1 v4 FiLM heading + lateral memory (heading_mem_v31_model.HeadingMemoryV31, 7-D token), ROVER visual_b2_mem.

Head: the B2 v5 kinematic unicycle head (KinematicHead: proj, pos, stat, q, 2 decoder layers, out = Linear(d, 2) -> per-step raw
arc a_t and heading increment b_t) plus D1 v4's FiLM exactly as heading_mem_v31_model.HMHeadV3:
    film = Linear(7, 256) -> ReLU -> Linear(256, 512);  q_i <- q_i * (1 + gamma(m)) + beta(m) on the 8 pose queries,
    last FiLM layer zero-initialised (gamma = beta = 0 at init, so the untrained head is exactly the B2 v5 head).
Mirror tie BEFORE integration (B2 v5), with the memory token mirrored too (entries 0, 1, 2 negated):
    ds_t   = 1/2 [softplus(a_t(S, u, m)) + softplus(a_t(F S, M u, M m))]
    dpsi_t = 1/2 [b_t(S, u, m) - b_t(F S, M u, M m)]
then midpoint unicycle integration (visual_b2_model.unicycle_integrate) in fp32.
mask_accel = True: u[..., 6:8] = 0 inside the model before the head and mirror_status (visual_b2_model.mask_status_accel).
Checkpoint format "visual_b2_mem-v1" (arm B2v5mem): state_dict (head + FiLM), trunk_state_dict (full frozen B2 v5 trunk).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import heading_mem_v31_model as V31
import mirror_tied_model as MT
import visual_b2_model as B2

HEAD_FORMAT = "visual_b2_mem-v1"
ARM = "B2v5mem"
HEAD_TYPE = "kinematic_unicycle_film"
INPUT_ZOOM = 1.30
SOURCE_HEAD_SHA256 = "8d5d47cf583915f0cb9ab187a53543c76acd852dbdca81e7990bf9fe30d48e92"


class KinematicFilmHead(nn.Module):
    """B2 v3/v5 KinematicHead + D1 v4 FiLM on the 8 pose queries (HMHeadV3.film, last layer zero-initialised)."""

    def __init__(self, c_in: int = MT.TRUNK_DIM, d: int = 256, n_pose: int = 8, layers: int = 2):
        super().__init__()
        self.proj = nn.Linear(c_in, d)
        self.pos = nn.Parameter(torch.zeros(1, MT.GRID_H * MT.GRID_W, d))
        self.stat = nn.Sequential(nn.Linear(8, d), nn.ReLU(), nn.Linear(d, d))
        self.q = nn.Parameter(torch.randn(1, n_pose, d) * 0.02)
        dec = nn.TransformerDecoderLayer(d, 4, 4 * d, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(dec, layers)
        self.out = nn.Linear(d, 2)
        self.film = nn.Sequential(nn.Linear(V31.MEM_DIM, d), nn.ReLU(), nn.Linear(d, 2 * d))
        nn.init.zeros_(self.film[2].weight)
        nn.init.zeros_(self.film[2].bias)

    def queries(self, m: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(m).chunk(2, -1)
        return self.q * (1 + gamma[:, None]) + beta[:, None]

    def forward(self, tok: torch.Tensor, u: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """tok (B, 324, C), u (B, 8), m (B, 7) -> (B, 8, 2) = (a_t, b_t), NOT cumulated (kinematic head)."""
        mem = torch.cat([self.stat(u)[:, None], self.proj(tok) + self.pos], 1)
        h = self.dec(self.queries(m), mem)
        return self.out(h)

    def load_b2_head(self, sd: dict) -> list[str]:
        """Initialise the shared tensors from a B2 v3/v4/v5 KinematicHead state_dict; FiLM keeps its init (last layer zeros).
        Returns the loaded key names."""
        own = self.state_dict()
        shared = {k: v for k, v in sd.items() if not k.startswith("film.")}
        missing = [k for k in shared if k not in own]
        if missing:
            raise RuntimeError(f"B2 head has unexpected keys {missing}")
        bad = [k for k, v in shared.items() if tuple(v.shape) != tuple(own[k].shape)]
        if bad:
            raise RuntimeError(f"B2 head shape mismatch for {bad}")
        self.load_state_dict(shared, strict=False)
        film_missing = [k for k in own if k.startswith("film.") and k not in shared]
        assert len(film_missing) == 4, film_missing
        return sorted(shared)


class VisualB2Mem(nn.Module):
    """Mirror-tied B2 v5 trunk + kinematic FiLM head + v3.1 memory token.
    combine(a, b, u, raw, t, speed) has the HeadingMemV31Tied signature, so closed_loop_d1 (version v31) can drive it."""

    format = HEAD_FORMAT

    def __init__(self, trunk: nn.Module | None, head: KinematicFilmHead, mask_accel: bool = True):
        super().__init__()
        self.trunk, self.head, self.symmetric = trunk, head, True
        self.mask_accel = bool(mask_accel)

    def tied_steps(self, a, b, u, raw, t, speed):
        u = B2.mask_status_accel(u, self.mask_accel)
        m = V31.memory_token(raw, t, speed)
        mm = V31.memory_token(V31.mirror_raw(raw), t, speed)
        r1 = self.head(a.float(), u, m)
        r2 = self.head(b.float(), MT.mirror_status(u), mm)
        ds = 0.5 * (F.softplus(r1[..., 0].float()) + F.softplus(r2[..., 0].float()))
        dpsi = 0.5 * (r1[..., 1].float() - r2[..., 1].float())
        return ds, dpsi

    def combine(self, a, b, u, raw, t, speed) -> torch.Tensor:
        ds, dpsi = self.tied_steps(a, b, u, raw, t, speed)
        return B2.unicycle_integrate(ds, dpsi)

    def tokens(self, stitch: torch.Tensor):
        return self.trunk(stitch), self.trunk(torch.flip(stitch, dims=[-1]))

    def forward(self, stitch, u, raw, t, speed) -> torch.Tensor:
        a, b = self.tokens(stitch)
        return self.combine(a, b, u, raw, t, speed)


def freeze_trunk(trunk: nn.Module) -> nn.Module:
    trunk.requires_grad_(False)
    trunk.eval()
    return trunk


def load_checkpoint(path, device: str = "cpu"):
    """Load a visual_b2_mem-v1 checkpoint -> (model on CPU with the full frozen trunk, checkpoint dict). Strict checks."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("format") != HEAD_FORMAT:
        raise RuntimeError(f"{path}: format {ck.get('format')!r}, expected {HEAD_FORMAT}")
    if ck.get("arm") != ARM:
        raise RuntimeError(f"{path}: arm {ck.get('arm')!r}, expected {ARM}")
    if ck.get("symmetric") is not True:
        raise RuntimeError(f"{path}: symmetric {ck.get('symmetric')!r}, Stage 3 is always mirror-tied")
    if "trunk_state_dict" not in ck:
        raise RuntimeError(f"{path}: no trunk_state_dict (Stage 3 carries the frozen B2 v5 trunk)")
    if "input_zoom" not in ck or abs(float(ck["input_zoom"]) - INPUT_ZOOM) > 1e-9:
        raise RuntimeError(f"{path}: input_zoom {ck.get('input_zoom')!r}, Stage 3 expects {INPUT_ZOOM}")
    mem = ck.get("memory", {})
    for k, v in V31.memory_params().items():
        if k in mem and isinstance(v, float) and abs(float(mem[k]) - v) > 1e-9:
            raise RuntimeError(f"the head was trained with {k}={mem[k]}, the model uses {v}")
        if k in mem and not isinstance(v, float) and mem[k] != v:
            raise RuntimeError(f"the head was trained with {k}={mem[k]}, the model uses {v}")
    head = KinematicFilmHead()
    head.load_state_dict(ck["state_dict"], strict=True)
    trunk = B2.TrainableTrunk(None, k=0)
    trunk.load_state_dict(ck["trunk_state_dict"], strict=True)
    freeze_trunk(trunk)
    model = VisualB2Mem(trunk, head, mask_accel=bool(ck.get("mask_accel", True))).eval().to(device)
    return model, ck
