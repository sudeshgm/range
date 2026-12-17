"""D1 v3.1 "a memory with a position anchor" (Idea Creator's range_iter/r6_d1_v3_1_20261217.md), ROVER heading_mem_d1v31.

Minimal diff over D1 v3 (heading_mem_v3_model.py): same FiLM head, token and perturb_raw; new memory dynamics:
  1. ref_lat updated only by the onset command intent: ref_lat <- ref_lat + s * r * dt * 1[t < T_on] (never chases dpsi);
     lat <- clip(lat + v * dt * sin(dpsi - ref_lat), +-12 m), NO leak.
  2. slow heading reference: ref <- ref + (dt / 30 s) * (dpsi - ref) + s * r * dt * 1[t < T_on], then ref <- dpsi + clip(ref - dpsi, +-60 deg).
  3. raw state [dpsi, ref, lat, ref_lat, 0]; the first four entries are negated under the mirror.
Everything else as v3 (see below).

--- v3 description ---
D1 v3 "heading memory that actually steers" (Idea Creator's range_iter/r6_d1_v3_20261217.md), ROVER heading_mem_d1v3.

Run 22 found that head_D1 (v2) ignores its memory token (the memory was 1 of 326 cross-attention keys). v3 changes, everything else
as v2 (frozen DINOv2 ViT-S/14 trunk, ltfv7 stitch, mirror tie P = 1/2 [g(a, u, m) + M g(b, M u, M m)]):

V1  the memory key is removed from the decoder memory; the memory enters the 8 pose queries through FiLM:
        q_i <- q_i * (1 + gamma(m)) + beta(m),   [gamma, beta] = MLP(7 -> 256 -> 512), last layer zero-initialised
    (at init gamma = beta = 0, so the head is exactly the no-memory head). The status key stays.
V3  bounded short-horizon reference instead of v2's follow = 0.5 / 45 deg cap / atan2 wrap. Per call (dt 0.5 s), after integrating the
    yaw rate into dpsi:
        ref <- ref + alpha (dpsi - ref) + s * r * dt * 1[t < T_on],   alpha = dt / tau, tau = 3 s, r = 10 deg/s, T_on = 4.5 s
        lat <- lambda * lat + v * dt * sin(dpsi - ref),               lambda = exp(-dt / 6 s)
    token (7): [tanh((ref - dpsi) / 0.5 rad), tanh(lat / 4 m), sin(dpsi - ref), cos(dpsi - ref), min(t, 30) / 30, v / 10, 1[t < T_on]]
    Entries 0, 1, 2 are odd under the mirror. No wrap: |ref - dpsi| <= (|yaw rate| + r) * tau. s = the command sign only drives the
    reference during the onset window (t < 4.5 s); the command itself enters the head as the status, as in v2.
    Recurrent raw state (5): [dpsi, ref, lat, 0, 0]. perturb: dpsi += dyaw, lat += dlat, ref unchanged (spec V3).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

import mirror_tied_model as MT

DT_CALL = 0.5
TAU = 30.0                         # s, v3.1 slow reference time constant (v3: 3 s)
REF_RATE = math.radians(10.0)      # rad/s, onset turn-rate intent for LEFT / RIGHT
T_ON = 4.5                         # s, onset window
LAT_TAU = 6.0                      # s, v3 lateral leak (unused in v3.1: no leak)
REF_CLAMP = math.radians(60.0)     # rad, |ref - dpsi| clamp
LAT_CLIP = 12.0                    # m, |lat| clip
HERR_SCALE = 0.5                   # rad, tanh scale of the heading error
LAT_SCALE = 4.0                    # m, tanh scale of the lateral offset
T_CAP = 30.0
MEM_DIM = 7
RAW_DIM = 5
HEAD_FORMAT = "heading_mem_d1v31-v1"


def command_sign(cmd: torch.Tensor) -> torch.Tensor:
    return cmd[..., 0] - cmd[..., 2]


def memory_token(raw: torch.Tensor, t: torch.Tensor, speed: torch.Tensor, cmd: torch.Tensor | None = None) -> torch.Tensor:
    """raw (..., 5) = dpsi, ref, lat, ref_lat, 0 -> v3.1 token (..., 7), the unchanged v3 token (ref_lat is not in the token)."""
    dpsi, ref, lat = raw[..., 0], raw[..., 1], raw[..., 2]
    e = ref - dpsi
    return torch.stack([torch.tanh(e / HERR_SCALE), torch.tanh(lat / LAT_SCALE), torch.sin(dpsi - ref), torch.cos(dpsi - ref),
                        torch.clamp(t, max=T_CAP) / T_CAP, speed / 10.0, (t < T_ON - 1e-6).to(dpsi.dtype)], -1)


def mirror_raw(raw: torch.Tensor) -> torch.Tensor:
    return torch.stack([-raw[..., 0], -raw[..., 1], -raw[..., 2], -raw[..., 3], raw[..., 4]], -1)


def mirror_token(tok: torch.Tensor) -> torch.Tensor:
    sgn = torch.tensor([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0], dtype=tok.dtype, device=tok.device)
    return tok * sgn


def perturb_raw(raw: torch.Tensor, dyaw: torch.Tensor, dlat: torch.Tensor) -> torch.Tensor:
    """Rover moved dlat m LEFT and yawed dyaw rad LEFT: dpsi += dyaw, lat += dlat, ref and ref_lat unchanged."""
    return torch.stack([raw[..., 0] + dyaw, raw[..., 1], raw[..., 2] + dlat, raw[..., 3], raw[..., 4]], -1)


class HeadingMemoryV31:
    """Recurrent v3 memory for ONE driving sequence. Same call contract as v2's HeadingMemory: update() once per model call, reset on
    the first call and whenever the command changes (the onset call itself integrates nothing: dpsi = ref = lat = 0, t = 0)."""

    def __init__(self):
        self.reset()
        self.cmd: tuple | None = None
        self.calls = 0

    def reset(self):
        self.dpsi = self.ref = self.lat = self.ref_lat = 0.0
        self.t = 0.0

    def update(self, cmd, yaw_rate: float, speed: float, dt: float = DT_CALL) -> bool:
        cmd = tuple(float(v) for v in cmd)
        self.calls += 1
        if self.cmd is None or cmd != self.cmd:
            self.reset()
            self.cmd = cmd
            return True
        s = cmd[0] - cmd[2]
        t_before = self.t
        self.dpsi += yaw_rate * dt
        self.t = t_before + dt
        alpha = dt / TAU
        ref_prev = self.ref
        onset = 1.0 if t_before < T_ON - 1e-9 else 0.0
        pulse = s * REF_RATE * dt * onset
        ref = ref_prev + alpha * (self.dpsi - ref_prev) + pulse
        self.ref = self.dpsi + max(-REF_CLAMP, min(REF_CLAMP, ref - self.dpsi))
        # lateral against the onset-anchored frame (previous ref_lat, as v3 used the previous ref), no leak, clipped
        lat = self.lat + speed * dt * math.sin(self.dpsi - self.ref_lat)
        self.lat = max(-LAT_CLIP, min(LAT_CLIP, lat))
        self.ref_lat = self.ref_lat + pulse
        return False

    def raw(self) -> list[float]:
        return [self.dpsi, self.ref, self.lat, self.ref_lat, 0.0]

    def token(self, speed: float) -> list[float]:
        return memory_token(torch.tensor(self.raw(), dtype=torch.float64), torch.tensor(self.t, dtype=torch.float64),
                            torch.tensor(float(speed), dtype=torch.float64)).tolist()

    def state(self, speed: float) -> dict:
        tok = self.token(speed)
        s = (self.cmd[0] - self.cmd[2]) if self.cmd else 0.0
        return {"t_since_onset_s": round(self.t, 3), "heading_change_deg": round(math.degrees(self.dpsi), 3),
                "reference_heading_deg": round(math.degrees(self.ref), 3),
                "heading_error_deg": round(math.degrees(self.ref - self.dpsi), 3), "lateral_offset_m": round(self.lat, 4),
                "lateral_reference_deg": round(math.degrees(self.ref_lat), 3),
                "onset_window": bool(self.t < T_ON - 1e-6), "onset_intent": s, "token": [round(v, 5) for v in tok]}


def memory_params() -> dict:
    return {"version": "v31", "tau_s": TAU, "ref_rate_rad_s": REF_RATE, "t_on_s": T_ON, "ref_clamp_rad": REF_CLAMP,
            "lat_clip_m": LAT_CLIP, "lat_leak": 0.0,
            "herr_scale_rad": HERR_SCALE, "lat_scale_m": LAT_SCALE, "t_cap_s": T_CAP, "dt_call_s": DT_CALL}


class HMHeadV3(nn.Module):
    """v2's HMHead without the memory key; FiLM from the memory token on the 8 pose queries (last FiLM layer zero-initialised)."""

    def __init__(self, c_in: int = MT.TRUNK_DIM, d: int = 256, n_pose: int = 8, layers: int = 2):
        super().__init__()
        self.proj = nn.Linear(c_in, d)
        self.pos = nn.Parameter(torch.zeros(1, MT.GRID_H * MT.GRID_W, d))
        self.stat = nn.Sequential(nn.Linear(8, d), nn.ReLU(), nn.Linear(d, d))
        self.q = nn.Parameter(torch.randn(1, n_pose, d) * 0.02)
        dec = nn.TransformerDecoderLayer(d, 4, 4 * d, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(dec, layers)
        self.out = nn.Linear(d, 3)
        self.film = nn.Sequential(nn.Linear(MEM_DIM, d), nn.ReLU(), nn.Linear(d, 2 * d))
        nn.init.zeros_(self.film[2].weight)
        nn.init.zeros_(self.film[2].bias)

    def queries(self, m: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(m).chunk(2, -1)
        return self.q * (1 + gamma[:, None]) + beta[:, None]

    def forward(self, tok: torch.Tensor, u: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        mem = torch.cat([self.stat(u)[:, None], self.proj(tok) + self.pos], 1)  # status key + image tokens, no memory key
        h = self.dec(self.queries(m), mem)
        return torch.cumsum(self.out(h), 1)


class HeadingMemV31Tied(nn.Module):
    """P = 1/2 [g(a, u, m) + M g(b, M u, M m)] with the v3 memory token and FiLM head."""

    def __init__(self, trunk: nn.Module | None, head: HMHeadV3, symmetric: bool = True):
        super().__init__()
        self.trunk, self.head, self.symmetric = trunk, head, symmetric

    def combine(self, a, b, u, raw, t, speed) -> torch.Tensor:
        m = memory_token(raw, t, speed)
        if not self.symmetric:
            return self.head(a.float(), u, m)
        um = MT.mirror_status(u)
        mm = memory_token(mirror_raw(raw), t, speed)
        return 0.5 * (self.head(a.float(), u, m) + MT.mirror_plan(self.head(b.float(), um, mm)))

    def forward(self, stitch, u, raw, t, speed) -> torch.Tensor:
        with torch.no_grad():
            a = self.trunk(stitch)
            b = self.trunk(torch.flip(stitch, dims=[-1])) if self.symmetric else None
        return self.combine(a, b, u, raw, t, speed)


def consistency_hinge(y_lr: torch.Tensor, y_s: torch.Tensor, margin: float = 0.5) -> torch.Tensor:
    """t >= 6 s: |y4(L or R) - y4(S)| <= margin."""
    return torch.relu((y_lr - y_s).abs() - margin).mean()
