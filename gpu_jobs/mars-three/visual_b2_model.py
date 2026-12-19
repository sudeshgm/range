"""Visual-First B2: a memory-free, mirror-tied visual planner whose DINOv2 trunk is partly TRAINED (top K blocks + final norm).

Spec: Idea Creator's range_iter/r7_visual_b2_20261219.md (19 Dec 2026). Shared by adapters/visual_b2.py (Range lap / probe_grid) and
kaggle_b2/train_b2.py (training kernel).

    P(S, u) = 1/2 [ g(T(S), u) + M g(T(F S), M u) ]      T = DINOv2 ViT-S/14 (blocks 8-11 or 10-11 + final norm trained), g = B1 head

The symmetry holds for ANY trunk weights, frozen or trained, because both passes use the same T (mirror_tied_model.py conventions:
F = horizontal flip of the whole [l0 | f0 | r0] stitch, M mirrors status / plan). No memory token, no FiLM, no command history.
Inputs: cameras, command, velocity, acceleration only.

Also here: the domain-general appearance randomization A of the spec (section 3) with F(A(S)) = A(F(S)), the deterministic
epoch / subset / K sizing rule (section 5) and the Stage 1 verdict (section 6).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import mirror_tied_model as MT

HEAD_FORMAT = "visual_b2-v1"
ARM = "B2"
STITCH_H, STITCH_W = MT.STITCH_H, MT.STITCH_W


# ------------------------------------------------------------------------------------------------------------- trunk
class TrainableTrunk(nn.Module):
    """DINOv2 ViT-S/14 tokens as mirror_tied_model.Dinov2Trunk (patch tokens, 2 x 2 average-pooled to 9 x 36 = 324 x 384), but the
    top K blocks and the final LayerNorm can train. The frozen prefix (patch embed, pos embed, blocks 0 .. 12-K-1) runs under
    no_grad; its output is detached, so backward goes through the unfrozen blocks only."""

    def __init__(self, weights_file: str | None = None, k: int = 4):
        super().__init__()
        import timm

        overlay = {"file": str(weights_file)} if weights_file else {}
        self.vit = timm.create_model(MT.TRUNK_MODEL, pretrained=bool(weights_file), pretrained_cfg_overlay=overlay,
                                     img_size=(MT.TRUNK_H, MT.TRUNK_W), num_classes=0)
        self.k = 0
        self.set_unfrozen(k)

    def set_unfrozen(self, k: int) -> None:
        n = len(self.vit.blocks)
        if k not in (0, 2, 4) or k > n:
            raise ValueError(f"K={k}: B2 unfreezes the top 4 (default) or 2 (fallback) blocks")
        self.k = int(k)
        self.vit.requires_grad_(False)
        for i, blk in enumerate(self.vit.blocks):
            blk.requires_grad_(i >= n - k)
        self.vit.norm.requires_grad_(k > 0)

    def unfrozen_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = self.vit
        n = len(v.blocks)
        cut = n - self.k
        with torch.no_grad():
            h = v.patch_embed(x)
            h = v._pos_embed(h)
            h = v.patch_drop(h)
            h = v.norm_pre(h)
            for i in range(cut):
                h = v.blocks[i](h)
        h = h.detach()
        for i in range(cut, n):
            h = v.blocks[i](h)
        h = v.norm(h)
        t = h[:, v.num_prefix_tokens:]
        t = t.transpose(1, 2).reshape(x.shape[0], MT.TRUNK_DIM, MT.TRUNK_H // 14, MT.TRUNK_W // 14)
        return F.avg_pool2d(t, 2).flatten(2).transpose(1, 2)


class VisualB2(nn.Module):
    """Mirror-tied B2 model. forward(stitch, u): stitch (B, 3, 252, 1008) normalised, u (B, 8) -> (B, 8, 3)."""

    def __init__(self, trunk: nn.Module, head: MT.Head, mask_accel: bool = False):
        super().__init__()
        self.trunk, self.head, self.symmetric = trunk, head, True
        self.mask_accel = bool(mask_accel)  # B2 v5: zero (ax, ay) of the status; False = unchanged v1 path

    def combine(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        u = mask_status_accel(u, self.mask_accel)
        return 0.5 * (self.head(a.float(), u) + MT.mirror_plan(self.head(b.float(), MT.mirror_status(u))))

    def tokens(self, stitch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.trunk(stitch), self.trunk(torch.flip(stitch, dims=[-1]))

    def forward(self, stitch: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        a, b = self.tokens(stitch)
        return self.combine(a, b, u)


# ------------------------------------------------------------------------------------ appearance randomization (spec section 3)
AUG_P = {"bcs": 0.8, "hue": 0.8, "perm": 0.3, "gray": 0.2, "tint": 0.5, "gamma": 0.5, "noise": 0.3, "blur": 0.3,
         "illum": 0.3, "erase": 0.2}
P_UNAUGMENTED = 0.25
LUMA = (0.299, 0.587, 0.114)
PERMS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
MAX_ERASE_RECTS = 3


def sample_aug(rng: np.random.Generator) -> dict:
    """One appearance transform A, sampled once per FRAME (shared by the clean view, its perturbed views and both mirror branches)."""
    if rng.random() < P_UNAUGMENTED:
        return {"identity": True}
    a: dict = {"identity": False}
    on = lambda key: bool(rng.random() < AUG_P[key])  # noqa: E731
    a["bcs"] = on("bcs")
    a["brightness"], a["contrast"], a["saturation"] = (float(rng.uniform(0.5, 1.5)), float(rng.uniform(0.5, 1.5)),
                                                       float(rng.uniform(0.2, 1.8)))
    a["hue_on"] = on("hue")
    a["hue"] = float(rng.uniform(-0.5, 0.5))
    a["perm_on"] = on("perm")
    a["perm"] = PERMS[int(rng.integers(6))]
    a["gray"] = on("gray")
    a["tint_on"] = on("tint")
    a["tint"] = [float(v) for v in rng.uniform(0.6, 1.4, 3)]
    a["gamma_on"] = on("gamma")
    a["gamma"] = float(rng.uniform(0.6, 1.6))
    a["noise_on"] = on("noise")
    a["noise_sigma"] = float(rng.uniform(0.0, 0.05))
    a["noise_seed"] = int(rng.integers(0, 2**31 - 1))
    a["blur_on"] = on("blur")
    a["blur_sigma"] = float(rng.uniform(0.1, 1.5))
    a["illum_on"] = on("illum")
    a["illum_a"] = float(rng.uniform(-0.4, 0.4))
    a["illum_theta"] = float(rng.uniform(0.0, 2 * math.pi))
    a["erase_on"] = on("erase")
    rects = []
    for _ in range(int(rng.integers(1, MAX_ERASE_RECTS + 1))):
        area = float(rng.uniform(0.02, 0.10)) / MAX_ERASE_RECTS * 1.5
        aspect = float(rng.uniform(0.3, 3.3))
        h = min(1.0, math.sqrt(area * aspect))
        w = min(1.0, math.sqrt(area / aspect))
        rects.append((float(rng.uniform(0, 1 - h)), float(rng.uniform(0, 1 - w)), h, w, [float(v) for v in rng.uniform(0, 1, 3)]))
    a["erase"] = rects
    return a


def _rgb_to_hsv(x: torch.Tensor) -> torch.Tensor:
    mx, _ = x.max(1)
    mn, _ = x.min(1)
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    d = mx - mn
    dz = torch.where(d > 0, d, torch.ones_like(d))
    hr = ((g - b) / dz) % 6
    hg = (b - r) / dz + 2
    hb = (r - g) / dz + 4
    h = torch.where(mx == r, hr, torch.where(mx == g, hg, hb))
    h = torch.where(d > 0, h, torch.zeros_like(h)) / 6.0
    s = torch.where(mx > 0, d / torch.where(mx > 0, mx, torch.ones_like(mx)), torch.zeros_like(mx))
    return torch.stack([h % 1.0, s, mx], 1)


def _hsv_to_rgb(x: torch.Tensor) -> torch.Tensor:
    h, s, v = x[:, 0] * 6.0, x[:, 1], x[:, 2]
    i = torch.floor(h)
    f = h - i
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    i = i.long() % 6
    r = torch.stack([v, q, p, p, t, v], 0).gather(0, i[None])[0]
    g = torch.stack([t, v, v, q, p, p], 0).gather(0, i[None])[0]
    b = torch.stack([p, p, t, v, v, q], 0).gather(0, i[None])[0]
    return torch.stack([r, g, b], 1)


def _luma(x: torch.Tensor) -> torch.Tensor:
    w = torch.tensor(LUMA, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    return (x * w).sum(1, keepdim=True)


def _blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    rad = max(1, int(math.ceil(3 * sigma)))
    t = torch.arange(-rad, rad + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    c = x.shape[1]
    xp = F.pad(x, (rad, rad, rad, rad), mode="reflect")
    xp = F.conv2d(xp, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(xp, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


def _coords(h: int, w: int, dtype, device):
    ys = (torch.arange(h, dtype=dtype, device=device) + 0.5) / h * 2 - 1
    xs = (torch.arange(w, dtype=dtype, device=device) + 0.5) / w * 2 - 1
    return ys[:, None], xs[None, :]


def apply_aug(x: torch.Tensor, a: dict, mirrored: bool = False) -> torch.Tensor:
    """Apply A to x (B, 3, H, W) in [0, 1] (the stitch BEFORE resize / normalisation). mirrored=True: x is the flipped branch F S, so
    every directional part (noise field, illumination ramp, erase rectangles) is evaluated in mirrored coordinates, which gives
    F(A(S)) = A(F(S)) exactly (up to floating point)."""
    if a.get("identity"):
        return x
    x = x.clone()
    if a["bcs"]:
        x = x * a["brightness"]
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - m) * a["contrast"] + m
        l = _luma(x.clamp(0, 1))
        x = (x - l) * a["saturation"] + l
    x = x.clamp(0, 1)
    if a["hue_on"]:
        hsv = _rgb_to_hsv(x)
        hsv[:, 0] = (hsv[:, 0] + a["hue"]) % 1.0
        x = _hsv_to_rgb(hsv)
    if a["perm_on"]:
        x = x[:, list(a["perm"])]
    if a["gray"]:
        x = _luma(x).expand(-1, 3, -1, -1)
    if a["tint_on"]:
        x = x * torch.tensor(a["tint"], dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    x = x.clamp(0, 1)
    if a["gamma_on"]:
        x = x.clamp_min(1e-6) ** a["gamma"]
    B, _, H, W = x.shape
    if a["noise_on"] and a["noise_sigma"] > 0:
        g = torch.Generator(device="cpu").manual_seed(a["noise_seed"])
        n = torch.randn(B, 3, H, W, generator=g).to(dtype=x.dtype, device=x.device) * a["noise_sigma"]
        if mirrored:
            n = torch.flip(n, dims=[-1])
        x = x + n
    if a["blur_on"]:
        x = _blur(x.clamp(0, 1), a["blur_sigma"])
    x = x.clamp(0, 1)
    if a["illum_on"]:
        ys, xs = _coords(H, W, x.dtype, x.device)
        if mirrored:
            xs = -xs
        ramp = 1 + a["illum_a"] * (xs * math.cos(a["illum_theta"]) + ys * math.sin(a["illum_theta"]))
        x = x * ramp[None, None]
    if a["erase_on"]:
        x = x.clone()
        for (top, left, h, w, val) in a["erase"]:
            r0, r1 = int(round(top * H)), max(int(round(top * H)) + 1, int(round((top + h) * H)))
            c0, c1 = int(round(left * W)), max(int(round(left * W)) + 1, int(round((left + w) * W)))
            if mirrored:
                c0, c1 = W - c1, W - c0
            x[:, :, r0:r1, c0:c1] = torch.tensor(val, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    return x.clamp(0, 1)


# fixed heavy OOD transforms for Stage 1 check 4 (generic, not Mars-fitted)
OOD_TINT_RED_ORANGE = (1.4, 0.8, 0.6)  # strong red/orange gain inside the training tint range [0.6, 1.4]


def ood_transform(x: torch.Tensor, name: str) -> torch.Tensor:
    if name == "swap_rb":
        return x[:, [2, 1, 0]]
    if name == "gray":
        return _luma(x).expand(-1, 3, -1, -1).clone()
    if name == "hue_p0.5":
        hsv = _rgb_to_hsv(x)
        hsv[:, 0] = (hsv[:, 0] + 0.5) % 1.0
        return _hsv_to_rgb(hsv)
    if name == "tint_red_orange":
        return (x * torch.tensor(OOD_TINT_RED_ORANGE, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)).clamp(0, 1)
    if name == "gamma_1.6":
        return x.clamp_min(1e-6) ** 1.6
    raise ValueError(name)


OOD_NAMES = ("swap_rb", "gray", "hue_p0.5", "tint_red_orange", "gamma_1.6")


# ------------------------------------------------------------------------------ epoch / subset / K sizing (spec section 5)
TRAIN_CAP_S = 80 * 60


def size_for_k(s_frame: float, n_train: int) -> dict:
    """Rules 2-4 for one K: E = floor(80 min / t_epoch); E >= 5 -> min(E, 8) epochs on all train frames; else 6 epochs on a rotating
    stratified subset sized for 80/6 min per epoch."""
    t_epoch = s_frame * n_train
    E = int(math.floor(TRAIN_CAP_S / t_epoch)) if t_epoch > 0 else 0
    if E >= 5:
        return {"E": E, "epochs": min(E, 8), "n_epoch_frames": int(n_train), "rotating_subset": False}
    n_ep = int(math.floor(TRAIN_CAP_S / 6 / s_frame)) if s_frame > 0 else 0  # 80/6 min per epoch = 800 s
    return {"E": E, "epochs": 6, "n_epoch_frames": int(min(n_ep, n_train)), "rotating_subset": n_ep < n_train}


def choose_budget(timing: dict, n_train: int) -> dict:
    """timing: {4: {"s_frame": .., "oom": bool}, 2: {...} (only if K = 4 needed the fallback)}. Rule 5: fall back to K = 2 only if
    K = 4 OOMs or the K = 4 subset would hold < 50 % of the train frames."""
    t4 = timing[4]
    if not t4.get("oom"):
        s4 = size_for_k(t4["s_frame"], n_train)
        if s4["n_epoch_frames"] >= 0.5 * n_train:
            return {"K": 4, **s4, "fallback_reason": None}
        reason = f"K=4 subset {s4['n_epoch_frames']} < 50% of {n_train} train frames"
    else:
        reason = "K=4 OOM"
    if 2 not in timing:
        return {"K": 2, "needs_k2_timing": True, "fallback_reason": reason}
    t2 = timing[2]
    if t2.get("oom"):
        return {"K": 2, "abort": "K=2 OOM", "fallback_reason": reason}
    return {"K": 2, **size_for_k(t2["s_frame"], n_train), "fallback_reason": reason}


def rotating_subset(frames_by_log: dict[str, list[int]], n_epoch_frames: int, epoch: int, seed: int = 0) -> list[int]:
    """Stratified subset: an equal share per train log (remainder spread over the first logs), a rotating offset per epoch inside each
    log's seeded permutation, so consecutive epochs walk through every frame of every log."""
    logs = sorted(frames_by_log)
    if not logs or n_epoch_frames <= 0:
        return []
    base, rem = divmod(n_epoch_frames, len(logs))
    out = []
    for li, lg in enumerate(logs):
        fr = list(frames_by_log[lg])
        rng = np.random.default_rng([seed, li])
        perm = [fr[i] for i in rng.permutation(len(fr))]
        q = min(len(perm), base + (1 if li < rem else 0))
        if q == 0:
            continue
        start = (epoch * q) % len(perm)
        out += [perm[(start + j) % len(perm)] for j in range(q)]
    return out


# ------------------------------------------------------------------------------------------------ Stage 1 verdict (section 6)
S1_ODDNESS_FP32 = 1e-4
S1_ADE_MAX = 1.225            # B reference 1.0749 + 0.15
S1_CLEAN_SIGN = 0.9
S1_OOD_SIGN = 0.8
S1_OOD_DROP = 0.1
S1_CMD_ORDER = 0.9
SIDES = ("yaw+", "yaw-", "lat+", "lat-")


def stage1_verdict(c: dict) -> dict:
    """c: {"oddness_fp32", "held_ade_xy_m", "clean": {side: {"sign_correct_frac"}}, "ood": {name: {side: {...}}},
    "command_onset": {"order_pass_frac"}}. Stage 1 GO = all five checks. Missing values fail their check."""
    def signs(block):
        return [block[s]["sign_correct_frac"] for s in SIDES if s in block] if block else []
    clean = signs(c.get("clean"))
    crit = {
        "1_oddness_fp32_le_1e-4": c.get("oddness_fp32") is not None and c["oddness_fp32"] <= S1_ODDNESS_FP32,
        "2_held_ade_le_1.225m": c.get("held_ade_xy_m") is not None and c["held_ade_xy_m"] <= S1_ADE_MAX,
        "3_clean_restoring_sign_all4_ge_0.9": len(clean) == 4 and min(clean) >= S1_CLEAN_SIGN,
    }
    ood_ok, ood_detail = True, {}
    clean_by = {s: c["clean"][s]["sign_correct_frac"] for s in SIDES if c.get("clean") and s in c["clean"]}
    for nm in OOD_NAMES:
        blk = (c.get("ood") or {}).get(nm)
        sg = signs(blk)
        ok = len(sg) == 4 and len(clean_by) == 4 and min(sg) >= S1_OOD_SIGN and all(
            clean_by[s] - blk[s]["sign_correct_frac"] <= S1_OOD_DROP + 1e-12 for s in SIDES)
        ood_detail[nm] = bool(ok)
        ood_ok = ood_ok and ok
    crit["4_ood_sign_all4_ge_0.8_and_drop_le_0.1_every_transform"] = bool(ood_ok)
    co = (c.get("command_onset") or {}).get("order_pass_frac")
    crit["5_command_order_onset_ge_0.9"] = co is not None and co >= S1_CMD_ORDER
    return {"verdict": "GO" if all(crit.values()) else "NO-GO", "criteria": crit, "ood_per_transform": ood_detail,
            "note": "Stage 1 offline held-out OpenScene only; necessary, not sufficient. Stage 2 = probe_grid PROBE_MEM_MODE=zero."}


# ============================================================================================================
# Visual-First B2 v3 (Idea Creator's range_iter/r7_visual_b2_v3_20261219.md, 19 Dec 2026). Everything above is B2 v2 and unchanged.
# ============================================================================================================
HEAD_FORMAT_V3 = "visual_b2-v3"
ARM_V3 = "B2v3"
INPUT_ZOOM_V3 = 1.60
W_AUX_V3 = 0.5
# stitch columns of the three ltfv7 camera crops [l0 272 | f0 480 | r0 272] x 256
CAM_COLS = ((0, 272), (272, 752), (752, 1024))
# perturbation set of v3: dyaw +-5, +-10 deg and dlat +-1, +-2 m (dlat +-4 m dropped)
PERTURB_V3 = [(math.radians(d), 0.0) for d in (-10, -5, 5, 10)] + [(0.0, m) for m in (-2.0, -1.0, 1.0, 2.0)]


def mask_status_accel(u: torch.Tensor, mask_accel: bool) -> torch.Tensor:
    """B2 v5 (range_iter/r7_visual_b2_v5_20261220.md section 2.2): with mask_accel, return a copy of the (B, 8) status
u = [cmd(4), vx, vy, ax, ay] with u[..., 6:8] = 0 (ax, ay zeroed) before the head and before mirror_status; the caller's tensor is
not modified. Mirror-invariant (-0 = 0). With mask_accel False the input tensor is returned unchanged (v1 / v3 / v4 path)."""
    if not mask_accel:
        return u
    u = u.clone()
    u[..., 6:8] = 0.0
    return u


class KinematicHead(nn.Module):
    """Same decoder as MT.Head, but self.out = nn.Linear(d, 2): per step t = 1..8 a raw arc length a_t and a raw heading
    increment b_t (NOT cumulated). The plan is integrated from the mirror-tied (ds, dpsi) by VisualB2Kinematic.combine."""

    def __init__(self, c_in: int = MT.TRUNK_DIM, d: int = 256, n_pose: int = 8, layers: int = 2):
        super().__init__()
        self.proj = nn.Linear(c_in, d)
        self.pos = nn.Parameter(torch.zeros(1, MT.GRID_H * MT.GRID_W, d))
        self.stat = nn.Sequential(nn.Linear(8, d), nn.ReLU(), nn.Linear(d, d))
        self.q = nn.Parameter(torch.randn(1, n_pose, d) * 0.02)
        dec = nn.TransformerDecoderLayer(d, 4, 4 * d, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(dec, layers)
        self.out = nn.Linear(d, 2)

    def forward(self, tok: torch.Tensor, u: torch.Tensor) -> torch.Tensor:  # tok (B, 324, C), u (B, 8) -> (B, 8, 2) = (a_t, b_t)
        mem = torch.cat([self.stat(u)[:, None], self.proj(tok) + self.pos], 1)
        h = self.dec(self.q.expand(tok.shape[0], -1, -1), mem)
        return self.out(h)


def unicycle_integrate(ds: torch.Tensor, dpsi: torch.Tensor) -> torch.Tensor:
    """Midpoint unicycle integration, psi_0 = 0. ds, dpsi (B, 8) -> (B, 8, 3) = (x_t, y_t, psi_t).
    psi_t = cumsum(dpsi); x_t = cumsum(ds cos(psi_{t-1} + dpsi_t / 2)); y_t = cumsum(ds sin(psi_{t-1} + dpsi_t / 2))."""
    ds, dpsi = ds.float(), dpsi.float()
    psi = torch.cumsum(dpsi, 1)
    mid = psi - 0.5 * dpsi
    x = torch.cumsum(ds * torch.cos(mid), 1)
    y = torch.cumsum(ds * torch.sin(mid), 1)
    return torch.stack([x, y, psi], -1)


class VisualB2Kinematic(nn.Module):
    """B2 v3: mirror-tied trunk passes as VisualB2, kinematic unicycle head, mirror tie BEFORE integration (fp32):
        ds_t   = 1/2 [softplus(a_t(S, u)) + softplus(a_t(F S, M u))]
        dpsi_t = 1/2 [b_t(S, u) - b_t(F S, M u)]
    then midpoint integration -> (B, 8, 3) = (x, y, heading). Exact mirror symmetry for any weights by construction."""

    format = HEAD_FORMAT_V3

    def __init__(self, trunk: nn.Module, head: KinematicHead, mask_accel: bool = False):
        super().__init__()
        self.trunk, self.head, self.symmetric = trunk, head, True
        self.mask_accel = bool(mask_accel)  # B2 v5: zero (ax, ay) of the status before head / mirror_status; False = v3 / v4 path

    def tied_steps(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u = mask_status_accel(u, self.mask_accel)
        r1 = self.head(a.float(), u)
        r2 = self.head(b.float(), MT.mirror_status(u))
        ds = 0.5 * (F.softplus(r1[..., 0].float()) + F.softplus(r2[..., 0].float()))
        dpsi = 0.5 * (r1[..., 1].float() - r2[..., 1].float())
        return ds, dpsi

    def combine(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        ds, dpsi = self.tied_steps(a, b, u)
        return unicycle_integrate(ds, dpsi)

    def tokens(self, stitch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.trunk(stitch), self.trunk(torch.flip(stitch, dims=[-1]))

    def forward(self, stitch: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        a, b = self.tokens(stitch)
        return self.combine(a, b, u)


def plan_step_lengths(p: torch.Tensor) -> torch.Tensor:
    """Polyline step lengths of a plan (B, 8, 3), starting from the origin (0, 0): (B, 8)."""
    xy = p[..., :2].float()
    prev = torch.cat([torch.zeros_like(xy[:, :1]), xy[:, :-1]], 1)
    return (xy - prev).norm(dim=-1)


def kinematic_aux_loss(plan: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """Aux heading + step arc-length loss: L1(psi_t, label heading_t) + L1(step length of the plan, step length of the label
    polyline). For the unicycle plan the plan step length IS ds_t (each midpoint step moves exactly ds_t)."""
    lh = (plan[..., 2].float() - label[..., 2].float()).abs().mean()
    ls = (plan_step_lengths(plan) - plan_step_lengths(label)).abs().mean()
    return lh + ls


def centered_zoom_stitch(stitch01: torch.Tensor, zoom: float = INPUT_ZOOM_V3) -> torch.Tensor:
    """Centred zoom per camera crop of the (B, 3, 256, 1024) stitch in [0, 1]: take the centre (h / zoom, w / zoom) window of each
    crop and resize it back to the crop size (bilinear, align_corners=False), then stitch. zoom == 1 returns the input unchanged.
    The window sizes are h / zoom and w / zoom in continuous pixel coordinates (integer crop via slicing is not needed), realised by
    a sampling grid, so the result is exactly symmetric under the horizontal flip of the whole stitch (l0 <-> r0, reversed)."""
    if zoom == 1.0:
        return stitch01
    B, C, H, W = stitch01.shape
    outs = []
    for c0, c1 in CAM_COLS:
        crop = stitch01[..., c0:c1]
        h, w = crop.shape[-2:]
        # output pixel i (centre i + 0.5) maps to window coordinate: top + (i + 0.5) * (h / zoom) / h
        # crop pixel coordinate p of output pixel i: window start (size - size/zoom)/2 + (i + 0.5) * (1/zoom) - 0.5, computed in
        # float64 so the grid is symmetric under the flip to float32 precision; grid_sample: g = 2 (p + 0.5) / size - 1
        def axis(size):
            win = size / zoom
            p = (size - win) / 2 + (torch.arange(size, dtype=torch.float64, device=crop.device) + 0.5) / zoom - 0.5
            return ((p + 0.5) / size * 2 - 1).float()
        ys, xs = axis(h), axis(w)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack([gx, gy], -1)[None].expand(B, -1, -1, -1)
        outs.append(F.grid_sample(crop.float(), grid, mode="bilinear", padding_mode="border", align_corners=False).to(stitch01.dtype))
    return torch.cat(outs, dim=-1)


def command_class(u) -> int:
    """0 LEFT, 1 STRAIGHT, 2 RIGHT, 3 unknown, from the command one-hot u[:4]."""
    c = np.asarray(u[:4], dtype=np.float64)
    return int(np.argmax(c)) if c.sum() > 0 else 3


CMD_NAMES = ("LEFT", "STRAIGHT", "RIGHT", "unknown")
RARE_FRAC, TARGET_FRAC = 0.05, 0.10


def class_balance_weights(classes, rare_frac: float = RARE_FRAC, target_frac: float = TARGET_FRAC) -> dict:
    """Mild class-balanced sampling (spec Fix 2). classes: command class per TRAIN frame. If natural RIGHT or LEFT < rare_frac of
    train frames, give that class a sampling weight so it reaches target_frac of sampled frames; the other classes keep their
    relative proportions and share the rest. No change (all weights 1) if both are >= rare_frac. Returns per-class weights and info."""
    classes = np.asarray(classes)
    n = len(classes)
    counts = {CMD_NAMES[k]: int((classes == k).sum()) for k in range(4)}
    frac = {k: (counts[k] / n if n else 0.0) for k in counts}
    boost = [k for k in (0, 2) if 0 < counts[CMD_NAMES[k]] and frac[CMD_NAMES[k]] < rare_frac]
    target = {k: frac[CMD_NAMES[k]] for k in range(4)}
    if boost:
        for k in boost:
            target[k] = target_frac
        rest = [k for k in range(4) if k not in boost]
        rest_mass = sum(frac[CMD_NAMES[k]] for k in rest)
        left = 1.0 - sum(target[k] for k in boost)
        for k in rest:
            target[k] = frac[CMD_NAMES[k]] / rest_mass * left if rest_mass > 0 else 0.0
    w = {k: (target[k] / frac[CMD_NAMES[k]] if frac[CMD_NAMES[k]] > 0 else 0.0) for k in range(4)}
    return {"counts": counts, "fractions": frac, "boosted": [CMD_NAMES[k] for k in boost],
            "target_fractions": {CMD_NAMES[k]: target[k] for k in range(4)},
            "weights": {CMD_NAMES[k]: w[k] for k in range(4)}, "weights_by_index": w, "resample": bool(boost)}


def balanced_epoch_frames(fids, classes_by_fid: dict, info: dict, rng: np.random.Generator) -> list[int]:
    """Resample an epoch's frame list with the class weights (with replacement, same length). Unchanged list if no re-sampling."""
    fids = list(fids)
    if not info.get("resample") or not fids:
        return fids
    w = np.array([info["weights_by_index"][classes_by_fid[int(f)]] for f in fids], dtype=np.float64)
    idx = rng.choice(len(fids), size=len(fids), replace=True, p=w / w.sum())
    return [fids[i] for i in idx]


def stratified_stage1_subset(rows: list[dict], n_total: int = 400, n_near: int = 200, seed: int = 0) -> list[int]:
    """Fixed Stage 1 subset of held-out rows: up to n_near near-straight frames, stratified by held-out log (proportional, largest
    remainder), then fill up to n_total with the other held-out frames stratified by (held-out log, command class). Seeded."""
    rng = np.random.default_rng(seed)

    def take(pool: list[dict], n: int, key) -> list[int]:
        if n <= 0 or not pool:
            return []
        if n >= len(pool):
            return [r["fid"] for r in pool]
        strata: dict = {}
        for r in pool:
            strata.setdefault(key(r), []).append(r)
        keys = sorted(strata)
        quota = {k: n * len(strata[k]) / len(pool) for k in keys}
        alloc = {k: int(math.floor(quota[k])) for k in keys}
        for k in sorted(keys, key=lambda k: (-(quota[k] - alloc[k]), k))[: n - sum(alloc.values())]:
            alloc[k] += 1
        out = []
        for k in keys:
            fr = sorted(r["fid"] for r in strata[k])
            pick = rng.permutation(len(fr))[: alloc[k]]
            out += [fr[i] for i in pick]
        return out

    near = [r for r in rows if r["near_straight"]]
    sel = take(near, min(n_near, n_total), lambda r: r["log"])
    chosen = set(sel)
    rest = [r for r in rows if r["fid"] not in chosen]
    sel += take(rest, n_total - len(sel), lambda r: (r["log"], command_class(r["u"])))
    return sorted(sel)


def stage1_verdict_v3(c: dict) -> dict:
    """B2 v3 Stage 1: checks 1-4 as B2 v2; check 5 (command order at onset) is REPORT-ONLY and never gates."""
    v = stage1_verdict(c)
    crit = dict(v["criteria"])
    c5 = crit.pop("5_command_order_onset_ge_0.9")
    co = c.get("command_onset") or {}
    return {"verdict": "GO" if all(crit.values()) else "NO-GO", "criteria": crit, "ood_per_transform": v["ood_per_transform"],
            "report_only": {"5_command_order_onset_ge_0.9": bool(c5), "order_pass_frac": co.get("order_pass_frac"),
                             "right_minus_straight_y4_spread_m": co.get("right_minus_straight_y4_spread_m")},
            "note": "Stage 1 offline held-out OpenScene only (400-frame stratified subset); criterion 5 report-only. "
                    "Stage 2 = probe_grid PROBE_MEM_MODE=zero incl. the RIGHT donut / offset and road-following guards."}
