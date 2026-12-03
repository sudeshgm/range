import type { WorldId } from "./types";

export type Sample = {
  x: number;
  z: number;
  s: number;
  tx: number;
  tz: number;
  lx: number;
  lz: number;
  curvature: number;
  roadH: number;
  pit: number;
  pitSide: number;
  roughness: number;
};

export type Hazard = {
  x: number;
  z: number;
  radius: number;
  /** Negative is a hole, positive is a stone. */
  depth: number;
  kind: "pit" | "stone";
};

export type World = {
  id: WorldId;
  name: string;
  place: string;
  g: number;
  muRoad: number;
  muOff: number;
  halfWidth: number;
  shoulder: number;
  length: number;
  samples: Sample[];
  hazards: Hazard[];
  horizon: string;
  zenith: string;
  sun: [number, number, number];
  sunColor: string;
  fog: number;
  exposure: number;
  berm: boolean;
  curbs: boolean;
  trees: boolean;
  /** Collision when |lateral| exceeds halfWidth + wall. Null = open ground. */
  wall: number | null;
  grade: number;
  detail: number;
  road: [number, number, number];
  soilA: [number, number, number];
  soilB: [number, number, number];
  hash: Map<number, number[]>;
};

const CELL = 28;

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

function hash2(ix: number, iz: number) {
  let n = Math.imul(ix, 374761393) + Math.imul(iz, 668265263);
  n = (n ^ (n >>> 13)) >>> 0;
  n = Math.imul(n, 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

function noise(x: number, z: number) {
  const x0 = Math.floor(x);
  const z0 = Math.floor(z);
  const fx = x - x0;
  const fz = z - z0;
  const sx = fx * fx * (3 - 2 * fx);
  const sz = fz * fz * (3 - 2 * fz);
  const a = hash2(x0, z0);
  const b = hash2(x0 + 1, z0);
  const c = hash2(x0, z0 + 1);
  const d = hash2(x0 + 1, z0 + 1);
  return a + (b - a) * sx + (c - a) * sz + (a - b - c + d) * sx * sz;
}

function fbm(x: number, z: number) {
  let a = 0;
  let w = 0.5;
  let f = 1;
  for (let i = 0; i < 5; i++) {
    a += w * noise(x * f, z * f);
    w *= 0.5;
    f *= 2;
  }
  return a;
}

function curve(id: WorldId, t: number) {
  const u = t * Math.PI * 2;
  if (id === "hellas") {
    return {
      x: 170 * Math.cos(u) + 14 * Math.cos(2 * u),
      z: 120 * Math.sin(u) + 8 * Math.sin(3 * u),
    };
  }
  if (id === "underwood") {
    return {
      x: 145 * Math.cos(u) + 16 * Math.cos(2 * u + 0.4),
      z: 95 * Math.sin(u) + 8 * Math.sin(3 * u),
    };
  }
  return {
    x: 250 * Math.cos(u) + 12 * Math.cos(2 * u),
    z: 130 * Math.sin(u) + 18 * Math.sin(2 * u),
  };
}

function resample(id: WorldId): { x: number; z: number; s: number }[] {
  const n = 2400;
  const raw: { x: number; z: number }[] = [];
  for (let i = 0; i < n; i++) raw.push(curve(id, i / n));
  const cum = new Float64Array(n + 1);
  for (let i = 1; i <= n; i++) {
    const a = raw[i - 1]!;
    const b = raw[i % n]!;
    cum[i] = cum[i - 1]! + Math.hypot(b.x - a.x, b.z - a.z);
  }
  const total = cum[n]!;
  const out: { x: number; z: number; s: number }[] = [];
  const step = 2;
  for (let s = 0; s < total - step * 0.5; s += step) {
    let lo = 0;
    let hi = n - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (cum[mid + 1]! < s) lo = mid + 1;
      else hi = mid;
    }
    const s0 = cum[lo]!;
    const s1 = cum[lo + 1]!;
    const u = s1 > s0 ? (s - s0) / (s1 - s0) : 0;
    const a = raw[lo]!;
    const b = raw[(lo + 1) % n]!;
    out.push({ x: a.x + (b.x - a.x) * u, z: a.z + (b.z - a.z) * u, s });
  }
  return out;
}

function buildHash(samples: Sample[]) {
  const map = new Map<number, number[]>();
  for (let i = 0; i < samples.length; i++) {
    const s = samples[i]!;
    const k = Math.floor(s.x / CELL) * 8192 + Math.floor(s.z / CELL);
    const arr = map.get(k);
    if (arr) arr.push(i);
    else map.set(k, [i]);
  }
  return map;
}

const SPECS: Record<
  WorldId,
  Omit<World, "samples" | "hazards" | "length" | "hash">
> = {
  hellas: {
    id: "hellas",
    name: "Hellas Basin",
    place: "Mars",
    g: 3.71,
    muRoad: 0.72,
    muOff: 0.3,
    halfWidth: 7.4,
    shoulder: 5,
    horizon: "#f0c4a0",
    zenith: "#c9846a",
    sun: [0.72, 0.42, 0.18],
    sunColor: "#ffe6cc",
    fog: 0.0032,
    exposure: 1.22,
    berm: true,
    curbs: false,
    trees: false,
    wall: null,
    grade: 8,
    detail: 1.15,
    road: [0.48, 0.26, 0.16],
    soilA: [0.55, 0.28, 0.16],
    soilB: [0.78, 0.46, 0.26],
  },
  underwood: {
    id: "underwood",
    name: "Underwood",
    place: "Forest",
    g: 9.81,
    muRoad: 0.58,
    muOff: 0.32,
    halfWidth: 4.5,
    shoulder: 2.4,
    horizon: "#d4ddd2",
    zenith: "#7d94aa",
    sun: [0.35, 0.55, 0.22],
    sunColor: "#fff4e4",
    fog: 0.01,
    exposure: 1.05,
    berm: false,
    curbs: false,
    trees: true,
    wall: 1.4,
    grade: 9,
    detail: 1.6,
    road: [0.24, 0.22, 0.19],
    soilA: [0.14, 0.18, 0.12],
    soilB: [0.22, 0.26, 0.16],
  },
  circuit: {
    id: "circuit",
    name: "Club Circuit",
    place: "Asphalt",
    g: 9.81,
    muRoad: 1.02,
    muOff: 0.4,
    halfWidth: 6,
    shoulder: 3.2,
    horizon: "#f0d2b4",
    zenith: "#6d8eb8",
    sun: [0.78, 0.42, 0.12],
    sunColor: "#ffe1c2",
    fog: 0.0036,
    exposure: 1.15,
    berm: false,
    curbs: true,
    trees: false,
    wall: 0.35,
    grade: 2.2,
    detail: 0.4,
    road: [0.17, 0.18, 0.2],
    soilA: [0.22, 0.26, 0.18],
    soilB: [0.34, 0.32, 0.26],
  },
};

export function buildWorld(id: WorldId): World {
  const spec = SPECS[id];
  const raw = resample(id);
  const n = raw.length;
  const samples: Sample[] = raw.map((p) => ({
    x: p.x,
    z: p.z,
    s: p.s,
    tx: 0,
    tz: 1,
    lx: 1,
    lz: 0,
    curvature: 0,
    roadH: 0,
    pit: 0,
    pitSide: 0,
    roughness: 0,
  }));

  for (let i = 0; i < n; i++) {
    const prev = samples[(i - 1 + n) % n]!;
    const next = samples[(i + 1) % n]!;
    let tx = next.x - prev.x;
    let tz = next.z - prev.z;
    const len = Math.hypot(tx, tz) || 1;
    tx /= len;
    tz /= len;
    const s = samples[i]!;
    s.tx = tx;
    s.tz = tz;
    s.lx = tz;
    s.lz = -tx;
  }
  for (let i = 0; i < n; i++) {
    const a = samples[i]!;
    const b = samples[(i + 1) % n]!;
    const cross = a.tx * b.tz - a.tz * b.tx;
    const dot = a.tx * b.tx + a.tz * b.tz;
    const ds = Math.hypot(b.x - a.x, b.z - a.z) || 1;
    a.curvature = Math.atan2(cross, dot) / ds;
  }

  const rawH = samples.map(
    (s) => (fbm(s.x * 0.0055, s.z * 0.0055) - 0.45) * spec.grade,
  );
  const win = 12;
  for (let i = 0; i < n; i++) {
    let a = 0;
    for (let k = -win; k <= win; k++) a += rawH[(i + k + n) % n]!;
    samples[i]!.roadH = a / (win * 2 + 1);
  }

  const world: World = {
    ...spec,
    length: samples[n - 1]!.s + Math.hypot(
      samples[0]!.x - samples[n - 1]!.x,
      samples[0]!.z - samples[n - 1]!.z,
    ),
    samples,
    hazards: [],
    hash: buildHash(samples),
  };

  const rng = mulberry32(id === "hellas" ? 11 : id === "underwood" ? 29 : 47);
  const pits = id === "hellas" ? 14 : id === "underwood" ? 10 : 7;
  for (let i = 0; i < pits; i++) {
    const idx = 28 + Math.floor(rng() * (n - 70));
    const s = samples[idx]!;
    if (Math.abs(s.curvature) < 0.003 && rng() < 0.55) continue;
    const inside = Math.sign(s.curvature) || (rng() < 0.5 ? -1 : 1);
    const centered = rng() < 0.62;
    const lat = centered
      ? (rng() - 0.5) * 1.4
      : inside * spec.halfWidth * (0.12 + rng() * 0.32);
    world.hazards.push({
      x: s.x + s.lx * lat,
      z: s.z + s.lz * lat,
      radius: 4.2 + rng() * (id === "hellas" ? 4.4 : 2.8),
      depth: -(0.7 + rng() * (id === "hellas" ? 1.25 : 0.75)),
      kind: "pit",
    });
  }
  const stones = id === "circuit" ? 10 : 28;
  for (let i = 0; i < stones; i++) {
    const idx = 30 + Math.floor(rng() * (n - 60));
    const s = samples[idx]!;
    const side = rng() < 0.5 ? -1 : 1;
    const lat = side * (spec.halfWidth + 0.6 + rng() * (id === "circuit" ? 2.2 : 4));
    world.hazards.push({
      x: s.x + s.lx * lat,
      z: s.z + s.lz * lat,
      radius: 1.1 + rng() * 1.5,
      depth: 0.22 + rng() * 0.7,
      kind: "stone",
    });
  }

  const mark = samples.reduce((best, s, i) => (Math.abs(s.s - 50) < Math.abs(samples[best]!.s - 50) ? i : best), 0);
  const gate = samples[mark]!;
  world.hazards.push({
    x: gate.x,
    z: gate.z,
    radius: id === "hellas" ? 6.8 : 4.6,
    depth: id === "hellas" ? -1.45 : -0.85,
    kind: "pit",
  });

  for (let i = 0; i < n; i++) {
    const s = samples[i]!;
    let pit = 0;
    let side = 0;
    for (const hz of world.hazards) {
      if (hz.kind !== "pit") continue;
      const dx = hz.x - s.x;
      const dz = hz.z - s.z;
      if (dx * dx + dz * dz > (hz.radius + 1.5) ** 2) continue;
      const depth = -hz.depth;
      if (depth > pit) {
        pit = depth;
        const lat = dx * s.lx + dz * s.lz;
        side = Math.abs(lat) < 0.8 ? 0 : Math.sign(lat);
      }
    }
    s.pit = pit;
    s.pitSide = side;
    let min = Infinity;
    let max = -Infinity;
    for (const o of [-2.2, 0, 2.2]) {
      const h = heightAt(world, s.x + s.lx * o, s.z + s.lz * o);
      min = Math.min(min, h);
      max = Math.max(max, h);
    }
    s.roughness = max - min;
  }

  return world;
}

export type Projection = {
  index: number;
  s: number;
  lateral: number;
  dist: number;
  tx: number;
  tz: number;
  lx: number;
  lz: number;
  roadH: number;
  pit: number;
  pitSide: number;
  roughness: number;
};

export function projectGeom(world: World, x: number, z: number): Projection {
  const ix = Math.floor(x / CELL);
  const iz = Math.floor(z / CELL);
  let best = 0;
  let bestD = Infinity;
  const consider = (i: number) => {
    const s = world.samples[i]!;
    const dx = x - s.x;
    const dz = z - s.z;
    const d = dx * dx + dz * dz;
    if (d < bestD) {
      bestD = d;
      best = i;
    }
  };
  for (let dx = -2; dx <= 2; dx++) {
    for (let dz = -2; dz <= 2; dz++) {
      const arr = world.hash.get((ix + dx) * 8192 + (iz + dz));
      if (!arr) continue;
      for (const i of arr) consider(i);
    }
  }
  if (bestD > 36 * 36) {
    const n = world.samples.length;
    for (let i = 0; i < n; i += 8) consider(i);
    const from = Math.max(0, best - 10);
    const to = Math.min(n - 1, best + 10);
    for (let i = from; i <= to; i++) consider(i);
  }
  const s = world.samples[best]!;
  const dx = x - s.x;
  const dz = z - s.z;
  const lateral = dx * s.lx + dz * s.lz;
  return {
    index: best,
    s: s.s,
    lateral,
    dist: Math.abs(lateral),
    tx: s.tx,
    tz: s.tz,
    lx: s.lx,
    lz: s.lz,
    roadH: s.roadH,
    pit: s.pit,
    pitSide: s.pitSide,
    roughness: s.roughness,
  };
}

export function heightAt(world: World, x: number, z: number): number {
  const q = projectGeom(world, x, z);
  const detail = (fbm(x * 0.045, z * 0.045) - 0.5) * world.detail;
  const low = (fbm(x * 0.007, z * 0.007) - 0.45) * world.grade * 0.35;
  let h = q.roadH + low + detail;
  const shoulder = world.halfWidth + world.shoulder;
  if (q.dist < shoulder) {
    const t = q.dist <= world.halfWidth
      ? 0
      : (q.dist - world.halfWidth) / world.shoulder;
    const u = t * t * (3 - 2 * t);
    h = q.roadH * (1 - u) + h * u;
  }
  if (world.berm && Math.abs(q.dist - world.halfWidth) < 0.85) {
    const e = 1 - Math.abs(q.dist - world.halfWidth) / 0.85;
    h += 0.28 * e * e;
  }
  if (world.curbs && Math.abs(q.dist - world.halfWidth) < 0.4) {
    const e = 1 - Math.abs(q.dist - world.halfWidth) / 0.4;
    h += 0.06 * e;
  }
  for (const hz of world.hazards) {
    const dx = x - hz.x;
    const dz = z - hz.z;
    const r2 = dx * dx + dz * dz;
    const r = hz.radius;
    if (r2 >= r * r) continue;
    const u = Math.sqrt(r2) / r;
    if (hz.kind === "pit") {
      const rim = Math.exp(-((u - 0.84) * (u - 0.84)) / 0.0075) * 0.22;
      const bowl = u < 0.93 ? Math.cos((u / 0.93) * Math.PI * 0.5) ** 1.25 : 0;
      h += rim + hz.depth * bowl;
    } else {
      h += hz.depth * (1 - u) * (1 - u);
    }
  }
  return h;
}

export function minSeparation(world: World) {
  const n = world.samples.length;
  let min = Infinity;
  for (let i = 0; i < n; i += 2) {
    for (let j = i + 25; j < n - 25; j += 2) {
      const a = world.samples[i]!;
      const b = world.samples[j]!;
      const d = Math.hypot(a.x - b.x, a.z - b.z);
      if (d < min) min = d;
    }
  }
  return min;
}
