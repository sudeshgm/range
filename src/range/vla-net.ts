import { CAM_H, CAM_W, LANG } from "./sense";

export const C1F = 8;
export const C1K = 4;
export const C1S = 2;
export const C1P = 1;
export const C2F = 12;
export const C2K = 3;
export const C2S = 2;
export const C2P = 0;
export const HIDDEN = 48;

export const C1H = Math.floor((CAM_H + 2 * C1P - C1K) / C1S) + 1;
export const C1W = Math.floor((CAM_W + 2 * C1P - C1K) / C1S) + 1;
export const C2H = Math.floor((C1H + 2 * C2P - C2K) / C2S) + 1;
export const C2W = Math.floor((C1W + 2 * C2P - C2K) / C2S) + 1;
export const FLAT = C2H * C2W * C2F;
export const FCIN = FLAT + LANG;

export type Net = {
  c1w: ArrayLike<number>;
  c1b: ArrayLike<number>;
  c2w: ArrayLike<number>;
  c2b: ArrayLike<number>;
  fcw: ArrayLike<number>;
  fcb: ArrayLike<number>;
  ow: ArrayLike<number>;
  ob: ArrayLike<number>;
};

export type Grad = {
  c1w: Float64Array;
  c1b: Float64Array;
  c2w: Float64Array;
  c2b: Float64Array;
  fcw: Float64Array;
  fcb: Float64Array;
  ow: Float64Array;
  ob: Float64Array;
};

type Fwd = {
  a1: Float64Array;
  h2pre: Float64Array;
  a2: Float64Array;
  inp: Float64Array;
  hid: Float64Array;
  z0: number;
  z1: number;
  z2: number;
  steer: number;
  throttle: number;
  brake: number;
};

function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rng: () => number) {
  const u = Math.max(1e-12, rng());
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(Math.PI * 2 * v);
}

export function createNet(seed: number): Grad {
  const rng = mulberry32(seed);
  const fill = (n: number, fan: number) => {
    const a = new Float64Array(n);
    const s = Math.sqrt(2 / fan);
    for (let i = 0; i < n; i++) a[i] = randn(rng) * s;
    return a;
  };
  return {
    c1w: fill(C1F * 3 * C1K * C1K, 3 * C1K * C1K),
    c1b: new Float64Array(C1F),
    c2w: fill(C2F * C1F * C2K * C2K, C1F * C2K * C2K),
    c2b: new Float64Array(C2F),
    fcw: fill(HIDDEN * FCIN, FCIN),
    fcb: new Float64Array(HIDDEN),
    ow: fill(3 * HIDDEN, HIDDEN),
    ob: new Float64Array(3),
  };
}

export function zeroGrad(): Grad {
  return {
    c1w: new Float64Array(C1F * 3 * C1K * C1K),
    c1b: new Float64Array(C1F),
    c2w: new Float64Array(C2F * C1F * C2K * C2K),
    c2b: new Float64Array(C2F),
    fcw: new Float64Array(HIDDEN * FCIN),
    fcb: new Float64Array(HIDDEN),
    ow: new Float64Array(3 * HIDDEN),
    ob: new Float64Array(3),
  };
}

function conv(
  x: ArrayLike<number>,
  w: ArrayLike<number>,
  b: ArrayLike<number>,
  H: number,
  W: number,
  C: number,
  F: number,
  K: number,
  stride: number,
  pad: number,
) {
  const OH = Math.floor((H + 2 * pad - K) / stride) + 1;
  const OW = Math.floor((W + 2 * pad - K) / stride) + 1;
  const y = new Float64Array(OH * OW * F);
  for (let f = 0; f < F; f++) {
    for (let oy = 0; oy < OH; oy++) {
      for (let ox = 0; ox < OW; ox++) {
        let s = b[f] ?? 0;
        for (let c = 0; c < C; c++) {
          for (let ky = 0; ky < K; ky++) {
            const iy = oy * stride + ky - pad;
            if (iy < 0 || iy >= H) continue;
            for (let kx = 0; kx < K; kx++) {
              const ix = ox * stride + kx - pad;
              if (ix < 0 || ix >= W) continue;
              const xv = x[(iy * W + ix) * C + c] ?? 0;
              const wv = w[((f * C + c) * K + ky) * K + kx] ?? 0;
              s += xv * wv;
            }
          }
        }
        y[(oy * OW + ox) * F + f] = s;
      }
    }
  }
  return y;
}

function dconv(
  dh: ArrayLike<number>,
  x: ArrayLike<number>,
  w: ArrayLike<number>,
  dx: Float64Array | null,
  dw: Float64Array,
  db: Float64Array,
  H: number,
  W: number,
  C: number,
  F: number,
  K: number,
  stride: number,
  pad: number,
) {
  const OH = Math.floor((H + 2 * pad - K) / stride) + 1;
  const OW = Math.floor((W + 2 * pad - K) / stride) + 1;
  for (let f = 0; f < F; f++) {
    for (let oy = 0; oy < OH; oy++) {
      for (let ox = 0; ox < OW; ox++) {
        const g = dh[(oy * OW + ox) * F + f] ?? 0;
        if (g === 0) continue;
        db[f] = (db[f] ?? 0) + g;
        for (let c = 0; c < C; c++) {
          for (let ky = 0; ky < K; ky++) {
            const iy = oy * stride + ky - pad;
            if (iy < 0 || iy >= H) continue;
            for (let kx = 0; kx < K; kx++) {
              const ix = ox * stride + kx - pad;
              if (ix < 0 || ix >= W) continue;
              const wi = ((f * C + c) * K + ky) * K + kx;
              dw[wi] = (dw[wi] ?? 0) + (x[(iy * W + ix) * C + c] ?? 0) * g;
              if (dx) {
                const xi = (iy * W + ix) * C + c;
                dx[xi] = (dx[xi] ?? 0) + (w[wi] ?? 0) * g;
              }
            }
          }
        }
      }
    }
  }
}

export function forward(net: Net, image: ArrayLike<number>, lang: ArrayLike<number>): Fwd {
  const h1 = conv(image, net.c1w, net.c1b, CAM_H, CAM_W, 3, C1F, C1K, C1S, C1P);
  const a1 = new Float64Array(h1.length);
  for (let i = 0; i < h1.length; i++) a1[i] = h1[i]! > 0 ? h1[i]! : 0;
  const h2 = conv(a1, net.c2w, net.c2b, C1H, C1W, C1F, C2F, C2K, C2S, C2P);
  const a2 = new Float64Array(h2.length);
  for (let i = 0; i < h2.length; i++) a2[i] = h2[i]! > 0 ? h2[i]! : 0;
  const inp = new Float64Array(FCIN);
  inp.set(a2);
  for (let i = 0; i < LANG; i++) inp[FLAT + i] = lang[i] ?? 0;
  const hid = new Float64Array(HIDDEN);
  for (let o = 0; o < HIDDEN; o++) {
    let s = net.fcb[o] ?? 0;
    const row = o * FCIN;
    for (let i = 0; i < FCIN; i++) s += (net.fcw[row + i] ?? 0) * (inp[i] ?? 0);
    hid[o] = s > 0 ? s : 0;
  }
  const z = [net.ob[0] ?? 0, net.ob[1] ?? 0, net.ob[2] ?? 0];
  for (let o = 0; o < 3; o++) {
    const row = o * HIDDEN;
    for (let i = 0; i < HIDDEN; i++) z[o] = (z[o] ?? 0) + (net.ow[row + i] ?? 0) * (hid[i] ?? 0);
  }
  const steer = Math.tanh(z[0] ?? 0);
  const throttle = 1 / (1 + Math.exp(-(z[1] ?? 0)));
  const brake = 1 / (1 + Math.exp(-(z[2] ?? 0)));
  return { a1, h2pre: h2, a2, inp, hid, z0: z[0] ?? 0, z1: z[1] ?? 0, z2: z[2] ?? 0, steer, throttle, brake };
}

export function backward(
  net: Net,
  image: ArrayLike<number>,
  fwd: Fwd,
  target: { steer: number; throttle: number; brake: number },
  grad: Grad,
) {
  const errS = fwd.steer - target.steer;
  const errT = fwd.throttle - target.throttle;
  const errB = fwd.brake - target.brake;
  const ds = errS * 1.7;
  const dz0 = ds * (1 - fwd.steer * fwd.steer);
  const dz1 = errT * fwd.throttle * (1 - fwd.throttle);
  const dz2 = errB * fwd.brake * (1 - fwd.brake);
  const dz = [dz0, dz1, dz2];
  const dhid = new Float64Array(HIDDEN);
  for (let o = 0; o < 3; o++) {
    grad.ob[o] = (grad.ob[o] ?? 0) + (dz[o] ?? 0);
    const row = o * HIDDEN;
    for (let i = 0; i < HIDDEN; i++) {
      grad.ow[row + i] = (grad.ow[row + i] ?? 0) + (dz[o] ?? 0) * (fwd.hid[i] ?? 0);
      dhid[i] = (dhid[i] ?? 0) + (net.ow[row + i] ?? 0) * (dz[o] ?? 0);
    }
  }
  for (let i = 0; i < HIDDEN; i++) if ((fwd.hid[i] ?? 0) <= 0) dhid[i] = 0;
  const dinp = new Float64Array(FCIN);
  for (let o = 0; o < HIDDEN; o++) {
    const g = dhid[o] ?? 0;
    if (g === 0) continue;
    grad.fcb[o] = (grad.fcb[o] ?? 0) + g;
    const row = o * FCIN;
    for (let i = 0; i < FCIN; i++) {
      grad.fcw[row + i] = (grad.fcw[row + i] ?? 0) + g * (fwd.inp[i] ?? 0);
      dinp[i] = (dinp[i] ?? 0) + (net.fcw[row + i] ?? 0) * g;
    }
  }
  const da2 = new Float64Array(FLAT);
  for (let i = 0; i < FLAT; i++) da2[i] = (fwd.a2[i] ?? 0) > 0 ? (dinp[i] ?? 0) : 0;
  const da1 = new Float64Array(fwd.a1.length);
  dconv(da2, fwd.a1, net.c2w, da1, grad.c2w, grad.c2b, C1H, C1W, C1F, C2F, C2K, C2S, C2P);
  const dh1 = new Float64Array(fwd.a1.length);
  for (let i = 0; i < dh1.length; i++) dh1[i] = (fwd.a1[i] ?? 0) > 0 ? (da1[i] ?? 0) : 0;
  dconv(dh1, image, net.c1w, null, grad.c1w, grad.c1b, CAM_H, CAM_W, 3, C1F, C1K, C1S, C1P);
  return 0.5 * (1.7 * errS * errS + errT * errT + errB * errB);
}
