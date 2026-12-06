"""CAHV / CAHVOR pixel <-> ray, rover frame +X forward +Y right +Z down."""
import numpy as np

def parse_model(s):
    parts = s.split(';')
    def vec(t):
        return np.array([float(x) for x in t.strip().strip('()').split(',')], dtype=np.float64)
    C, A, H, V, O, R, E = (vec(parts[i]) for i in range(7))
    lin = float(parts[7]) if len(parts) > 7 else 0.0
    return dict(C=C, A=A, H=H, V=V, O=O, R=R, E=E, lin=lin)

def model_xy(ix, iy, sx, sy, sf):
    """Image pixel (0-based, ix/iy arrays or floats) -> camera-model coordinates."""
    return (sx - 1) / sf + (ix + 0.5), (sy - 1) / sf + (iy + 0.5)

def image_xy(x, y, sx, sy, sf):
    return (x - (sx - 1) / sf) - 0.5, (y - (sy - 1) / sf) - 0.5

def azel_from_dir(d):
    az = np.degrees(np.arctan2(d[..., 1], d[..., 0]))
    el = np.degrees(np.arcsin(np.clip(-d[..., 2], -1.0, 1.0)))
    return az, el

def dir_from_azel(az, el):
    azr, elr = np.radians(az), np.radians(el)
    c = np.cos(elr)
    # +X fwd, +Y right, +Z down; up is -Z
    return np.stack([c * np.cos(azr), c * np.sin(azr), -np.sin(elr)], axis=-1)

def _cahv_dir(A, H, V, x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    Hx = H - x[..., None] * A
    Vy = V - y[..., None] * A
    d = np.cross(Hx, Vy)
    d = d * np.sign((d * A).sum(-1, keepdims=True) + 1e-30)
    n = np.linalg.norm(d, axis=-1, keepdims=True)
    return d / np.maximum(n, 1e-15)

def pixel_to_dir(m, x, y, niter=8):
    """CAHVOR inverse: model pixels -> unit incoming direction (rover frame)."""
    A, H, V, O, R = m['A'], m['H'], m['V'], m['O'], m['R']
    p_prime = _cahv_dir(A, H, V, x, y)  # direction of the distorted point
    # Invert radial warp p' = p + r*(I-OO^T)p
    alpha = (p_prime * O).sum(-1, keepdims=True)
    pperp = p_prime - alpha * O
    lam_p = np.linalg.norm(pperp, axis=-1, keepdims=True) / np.maximum(alpha, 1e-12)
    # Newton: (1+k0)λ + k1 λ^3 + k2 λ^5 = λ'
    k0, k1, k2 = float(R[0]), float(R[1]), float(R[2])
    lam = lam_p / max(1.0 + k0, 0.5)
    for _ in range(niter):
        lam2 = lam * lam
        f = lam * (1.0 + k0 + (k1 + k2 * lam2) * lam2) - lam_p
        df = 1.0 + k0 + (3 * k1 + 5 * k2 * lam2) * lam2
        lam = lam - f / np.maximum(df, 1e-9)
    rr = k0 + (k1 + k2 * (lam * lam)) * (lam * lam)
    p = pperp / np.maximum(1.0 + rr, 1e-9) + alpha * O
    p = p * np.sign(alpha + 1e-15)
    n = np.linalg.norm(p, axis=-1, keepdims=True)
    return p / np.maximum(n, 1e-15)

def dir_to_pixel(m, d):
    """CAHVOR forward: unit dir -> model pixels (x, y) and in-front mask (A·p' > 0)."""
    A, H, V, O, R = m['A'], m['H'], m['V'], m['O'], m['R']
    d = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-15)
    wo = (d * O).sum(-1, keepdims=True)
    perp = d - wo * O
    lam = np.linalg.norm(perp, axis=-1, keepdims=True) / np.maximum(wo, 1e-12)
    k0, k1, k2 = float(R[0]), float(R[1]), float(R[2])
    lam2 = lam * lam
    rr = k0 + (k1 + k2 * lam2) * lam2
    pp = d + rr * perp
    den = (pp * A).sum(-1)
    x = (pp * H).sum(-1) / np.maximum(den, 1e-12)
    y = (pp * V).sum(-1) / np.maximum(den, 1e-12)
    return x, y, den > 1e-6
