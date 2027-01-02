"""Symmetric valid-pixel border masking + BEV VIS_MASK gating + photometric jitter (no haze) for r40.

Replaces cv2.border-replicate in perturb_homography so neither +dlat/-dlat nor +dyaw/-dyaw can
leak sign through replicated border stripes.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import visual_elr_model as ELR

CAMS = ("CAM_L0", "CAM_F0", "CAM_R0")
RIG = {
    "CAM_F0": (1.656, -0.012, 1.523, -0.02, 1.45),
    "CAM_L0": (1.641, 0.146, 1.521, 54.90, 0.84),
    "CAM_R0": (1.626, -0.162, 1.525, -55.46, 0.41),
}
K_FULL = np.array([[1545.0, 0, 960], [0, 1545.0, 560], [0, 0, 1]], dtype=np.float64)
EGO_ORIGIN_HEIGHT = 0.35
CROP = {"CAM_L0": (7, 263, 104, 376), "CAM_F0": (7, 263, 0, 480), "CAM_R0": (7, 263, 104, 376)}
IMAGENET_MEAN_U8 = np.array([0.485, 0.456, 0.406], dtype=np.float32) * 255.0

_MASK_CACHE: dict[tuple[float, float], tuple[dict[str, np.ndarray], torch.Tensor]] = {}


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def cam_to_ego(name: str) -> tuple[np.ndarray, np.ndarray]:
    fwd, left, up, yaw, pitch = RIG[name]
    y, p = math.radians(yaw), math.radians(pitch)
    z = np.array([math.cos(y) * math.cos(p), math.sin(y) * math.cos(p), -math.sin(p)], dtype=np.float64)
    x = np.array([math.sin(y), -math.cos(y), 0.0], dtype=np.float64)
    x = x - z * (x @ z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1), np.array([fwd, left, up], dtype=np.float64)


def perturb_homography(name: str, dyaw: float, dlat: float, scale: float = 0.25) -> np.ndarray:
    r, c = cam_to_ego(name)
    t = np.array([0.0, dlat, 0.0], dtype=np.float64)
    rr = r.T @ _rz(-dyaw) @ r
    tau = -(r.T @ _rz(-dyaw) @ t)
    n_c = r.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    h_cam = c[2] + EGO_ORIGIN_HEIGHT
    n = n_c / (-h_cam)
    k = K_FULL.copy() * np.array([[scale], [scale], [1.0]], dtype=np.float64)
    return k @ (rr + np.outer(tau, n)) @ np.linalg.inv(k)


def valid_pixel_mask(cam: str, dyaw: float, dlat: float) -> np.ndarray:
    """Boolean (270, 480) mask of destination pixels whose source sample lies strictly inside [0..479]x[0..269]."""
    if dyaw == 0.0 and dlat == 0.0:
        return np.ones((270, 480), dtype=bool)
    Hi = np.linalg.inv(perturb_homography(cam, dyaw, dlat))
    ys, xs = np.meshgrid(np.arange(270), np.arange(480), indexing="ij")
    p = Hi @ np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)])
    sx = (p[0] / p[2]).reshape(270, 480)
    sy = (p[1] / p[2]).reshape(270, 480)
    return (sx >= 0.0) & (sx <= 479.0) & (sy >= 0.0) & (sy <= 269.0)


def _stitch_masks_to_bev(cam_masks: dict[str, np.ndarray]) -> torch.Tensor:
    """Crop the three (270, 480) boolean masks into the (256, 1024) stitch, downsample to (18, 72)
    patch grid, and lift via ELR.SAMPLE_GRID -> (1, 1, 33, 25) float32 valid mask in [0, 1],
    symmetrised across Y so mirror symmetry is exact."""
    outs = []
    for cam in CAMS:
        r0, r1, c0, c1 = CROP[cam]
        outs.append(cam_masks[cam][r0:r1, c0:c1].astype(np.float32))
    st = np.concatenate(outs, axis=1)  # (256, 1024)
    t = torch.from_numpy(st)[None, None]  # (1, 1, 256, 1024)
    patch_m = F.interpolate(t, size=(18, 72), mode="area")
    bev_m = F.grid_sample(patch_m, ELR.SAMPLE_GRID, mode="bilinear", padding_mode="zeros", align_corners=False)
    # Exact mirror symmetry across Y axis
    bev_m = 0.5 * (bev_m + torch.flip(bev_m, dims=[-1]))
    return bev_m.clamp(0.0, 1.0).contiguous()


def symmetric_warp_mask(dyaw: float, dlat: float) -> tuple[dict[str, np.ndarray], torch.Tensor]:
    """Return (cam_masks, bev_valid_mask) for pair (dyaw, dlat) & (-dyaw, -dlat), mirror-symmetrised."""
    key = (round(abs(float(dyaw)), 6), round(abs(float(dlat)), 6))
    # Preserve relative sign between dyaw and dlat (same-sign vs opposite-sign combined states)
    rel_sign = 1.0 if (dyaw * dlat >= 0.0) else -1.0
    cache_key = (key[0], key[1] * rel_sign)
    if cache_key in _MASK_CACHE:
        return _MASK_CACHE[cache_key]

    dy, dl = key[0], key[1] * rel_sign
    plus = {cam: valid_pixel_mask(cam, dy, dl) for cam in CAMS}
    minus = {cam: valid_pixel_mask(cam, -dy, -dl) for cam in CAMS}
    m = {cam: plus[cam] & minus[cam] for cam in CAMS}
    # Mirror-symmetrise across L0 <-> R0 and horizontally on F0
    f = m["CAM_F0"] & np.fliplr(m["CAM_F0"])
    l = m["CAM_L0"] & np.fliplr(m["CAM_R0"])
    r = m["CAM_R0"] & np.fliplr(m["CAM_L0"])
    cam_masks = {"CAM_L0": l, "CAM_F0": f, "CAM_R0": r}
    bev_m = _stitch_masks_to_bev(cam_masks)
    _MASK_CACHE[cache_key] = (cam_masks, bev_m)
    return cam_masks, bev_m


def warp_and_mask_stack(
    stack: np.ndarray,
    dyaw: float,
    dlat: float,
    mask_dyaw: float | None = None,
    mask_dlat: float | None = None,
) -> tuple[np.ndarray, torch.Tensor]:
    """Warp an (810, 480, 3) RGB camera stack with symmetric valid-pixel masking (NO border-replicate).
    Pass mask_dyaw/mask_dlat when rendering the clean partner of a perturbed view so both share
    the exact same valid-pixel support. Returns (stitch (256, 1024, 3) float32 in [0, 255], bev_mask (1, 1, 33, 25))."""
    mdy = dyaw if mask_dyaw is None else mask_dyaw
    mdl = dlat if mask_dlat is None else mask_dlat
    cam_masks, bev_m = symmetric_warp_mask(mdy, mdl)

    outs = []
    for k, cam in enumerate(CAMS):
        img = np.ascontiguousarray(stack[k * 270:(k + 1) * 270])
        if dyaw != 0.0 or dlat != 0.0:
            img = cv2.warpPerspective(
                img,
                perturb_homography(cam, dyaw, dlat),
                (480, 270),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )
        out = img.astype(np.float32)
        out[~cam_masks[cam]] = IMAGENET_MEAN_U8
        r0, r1, c0, c1 = CROP[cam]
        outs.append(out[r0:r1, c0:c1])
    stitch = np.ascontiguousarray(np.concatenate(outs, axis=1))
    assert stitch.shape == (256, 1024, 3)
    return stitch, bev_m


def sample_photometric_params(rng: np.random.Generator) -> dict[str, float]:
    """Standard domain-general photometric jitter only (NO haze)."""
    return {
        "brightness": float(rng.uniform(0.80, 1.20)),
        "contrast": float(rng.uniform(0.80, 1.20)),
        "saturation": float(rng.uniform(0.80, 1.20)),
        "gamma": float(rng.uniform(0.80, 1.25)),
        "grayscale": 1.0 if float(rng.random()) < 0.10 else 0.0,
    }


def apply_photometric_jitter(x01: torch.Tensor, params: dict[str, float]) -> torch.Tensor:
    """Apply photometric jitter to (B, 3, H, W) tensor in [0, 1]. Exact flip equivariance: A(F(x)) == F(A(x))."""
    x = x01.float().clamp(0.0, 1.0)
    # Gamma
    g = params["gamma"]
    if abs(g - 1.0) > 1e-6:
        x = x.clamp(min=1e-6).pow(g)
    # Brightness
    x = x * params["brightness"]
    # Contrast around per-image mean
    mean = x.mean(dim=(-2, -1), keepdim=True)
    x = (x - mean) * params["contrast"] + mean
    # Saturation / grayscale
    luma = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
    sat = 0.0 if params["grayscale"] > 0.5 else params["saturation"]
    x = luma + (x - luma) * sat
    return x.clamp(0.0, 1.0)
