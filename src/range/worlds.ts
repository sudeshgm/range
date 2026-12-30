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
  /** 0 dry dirt, 1 mud, 2 stream. */
  ground: number;
};

export type Hazard = {
  x: number;
  z: number;
  radius: number;
  /** Negative is a hole, positive is unused for solids. */
  depth: number;
  kind: "pit" | "stone" | "log" | "bush";
  /** Log long-axis heading. */
  yaw?: number;
  /** Log half-length. */
  span?: number;
};

/**
 * Airless-world relief (moon, europa only; docs/WORLDS_MOON_EUROPA.md). heightAt adds every feature whose support
 * covers (x, z), found through `reliefHash` (RELIEF_CELL m cells). Absent on hellas / underwood / circuit.
 *   crater: simple bowl, depth d below the pre-impact surface at the centre, raised rim `rim` at r = R, ejecta
 *           blanket falling off as (R / r)^3 to zero at 2.2 R.
 *   ridge:  linear feature from (x, z) along (dx, dz) for +-len metres; cross-section half-width w, crest height h;
 *           dbl = 1 is a Europa double ridge (two crests at +-0.45 w with a central trough), 0 a single crest.
 */
export type Relief =
  | { kind: "crater"; x: number; z: number; r: number; d: number; rim: number }
  | { kind: "ridge"; x: number; z: number; dx: number; dz: number; len: number; w: number; h: number; dbl: number };

/** Sky body (Earth from the Moon, Jupiter from Europa). dir = unit vector from the observer, world axes. */
export type SkyBody = { name: string; dir: [number, number, number]; diameterDeg: number; albedo: number };

/** Per-world vehicle and terrain constants. Every field is optional; absent = the plant.ts literal (bit-identical). */
export type Vehicle = {
  /** v|v| drag coefficient, m^-1 (plant.ts literal 0.011). 0 = no atmosphere. */
  airDrag?: number;
  /** Constant rolling resistance, m/s^2 (plant.ts literal 0.05). */
  rolling?: number;
  /** Floor on the traction limit, m/s^2 (plant.ts literal 0.45). */
  aFloor?: number;
  /** Off-road drag terms (plant.ts OFF_ROAD_DRAG_C0 / _C1). */
  offC0?: number;
  offC1?: number;
  /** Motor speed limit, m/s: full-throttle traction fades as (1 - v / vTop). Absent = no motor limit. */
  vTop?: number;
  /** Wheelbase / track, m (plant.ts WHEELBASE 2.8 / TRACK 1.6 with its 1.35 / 0.75 / 0.78 probe offsets). */
  wheelbase?: number;
  track?: number;
  /** Longitudinal full-throttle drive fraction of aMax (plant.ts literal 0.45). */
  driveFrac?: number;
  /** True slope mechanics: -g*sin(theta) gravity, mu*cos(theta) normal force, v*cos(theta) horizontal advance (default false). */
  trueSlope?: boolean;
  /** Visual pitch clamp in radians (plant.ts literal 0.55 rad ≈ 31.5 deg). */
  maxPitch?: number;
  /** Smooth-slope bump filter: subtract smooth roadH rise before checking rise > 0.04 (default false). */
  smoothBump?: boolean;
  /** Allow backward rollback (v < 0) when stalled on a slope (default false). */
  rollback?: boolean;
};

export type Crosser = {
  kind: "alien" | "animal";
  index: number;
  period: number;
  offset: number;
  side: 1 | -1;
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
  crossers: Crosser[];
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
  /** Airless worlds only (moon, europa): relief features, their cell hash, vehicle constants, sky body. */
  relief?: Relief[];
  reliefHash?: Map<number, number[]>;
  vehicle?: Vehicle;
  sky?: SkyBody;
  /** SETUP=v3 Mars laps only (set by simulate.ts attachTrace): roadH interpolated along the centreline, as
   * mars_scene.py road_h_along does for SETUP=v3. Unset = nearest 2 m sample, exactly as before. */
  roadHInterp?: boolean;
};

export const RELIEF_CELL = 16;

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
  if (id === "moon") {
    return {
      x: 150 * Math.cos(u) + 18 * Math.cos(2 * u + 0.6),
      z: 105 * Math.sin(u) + 10 * Math.sin(3 * u),
    };
  }
  if (id === "europa") {
    return {
      x: 160 * Math.cos(u) + 14 * Math.sin(2 * u + 0.3),
      z: 100 * Math.sin(u) + 9 * Math.cos(3 * u + 0.5),
    };
  }
  if (id === "titan") {
    return {
      x: 155 * Math.cos(u) + 15 * Math.cos(2 * u - 0.5),
      z: 102 * Math.sin(u) + 11 * Math.sin(3 * u + 0.4),
    };
  }
  if (id === "hillclimb") {
    // Elongated mountain loop (~850 m): long straight-ish climb on the north/west flank, ridge crest, gentle descent.
    return {
      x: 165 * Math.cos(u) + 12 * Math.cos(2 * u),
      z: 100 * Math.sin(u) + 6 * Math.sin(3 * u),
    };
  }
  if (id === "venus") {
    return {
      x: 148 * Math.cos(u) + 12 * Math.sin(2 * u + 0.8),
      z: 108 * Math.sin(u) + 8 * Math.cos(3 * u - 0.3),
    };
  }
  return circuitPoint(t);
}

/**
 * Circuit: an original closed lap in the style of a technical street circuit (Monaco-like sequence: long start/finish
 * straight, tight first corner, a hairpin, chicane and esses), built by hand from straights and circular arcs, not from
 * any traced or surveyed coordinates. Segments: ["S", length] or ["A", radius, degrees, dir] with dir +1 / -1 for the
 * two turn directions. Starts at the beginning of the start/finish straight heading +x; the straight lengths were
 * solved so the lap closes exactly (position and heading).
 */
type CircuitSeg = ["S", number] | ["A", number, number, number];
const CIRCUIT_SEGS: CircuitSeg[] = [
  ["S", 310.3], // start/finish straight
  ["A", 26, 85, 1], // T1, tight right-hander
  ["S", 168.31],
  ["A", 60, 30, -1], // fast left kink
  ["S", 99.9],
  ["A", 38, 70, 1], // medium right
  ["S", 107.3],
  ["A", 16, 165, 1], // hairpin
  ["S", 62.4],
  ["A", 45, 60, -1], // medium left
  ["S", 62],
  ["A", 22, 40, 1], // chicane, right
  ["S", 7],
  ["A", 22, 40, -1], // chicane, left
  ["S", 78],
  ["A", 30, 50, -1], // esses
  ["A", 30, 55, 1],
  ["A", 30, 50, -1],
  ["S", 117.988],
  ["A", 75, 55, 1], // fast sweeper
  ["S", 45.8],
  ["A", 32, 70, 1], // medium right
  ["S", 6.9],
  ["A", 24, 50, 1], // last corner onto the straight
];

const CIRCUIT_PATH = (() => {
  let x = 0;
  let z = 0;
  let h = 0;
  let s0 = 0;
  const segs = CIRCUIT_SEGS.map((sg) => {
    const len = sg[0] === "S" ? sg[1] : (sg[1] * sg[2] * Math.PI) / 180;
    const seg = { sg, x, z, h, s0, len };
    if (sg[0] === "S") {
      x += Math.cos(h) * len;
      z += Math.sin(h) * len;
    } else {
      const R = sg[1];
      const A = (sg[2] * Math.PI) / 180;
      const d = sg[3];
      const n = Math.max(2, Math.round(len / 0.05));
      for (let i = 0; i < n; i++) {
        const dh = (d * A) / n;
        const hm = h + dh / 2;
        x += (Math.cos(hm) * len) / n;
        z += (Math.sin(hm) * len) / n;
        h += dh;
      }
      h = seg.h + d * A;
    }
    s0 += len;
    return seg;
  });
  return { segs, total: s0 };
})();

function circuitPoint(t: number) {
  const s = t * CIRCUIT_PATH.total;
  const segs = CIRCUIT_PATH.segs;
  let k = segs.length - 1;
  for (let i = 0; i < segs.length; i++) {
    if (s < segs[i]!.s0 + segs[i]!.len) {
      k = i;
      break;
    }
  }
  const g = segs[k]!;
  const u = s - g.s0;
  if (g.sg[0] === "S") return { x: g.x + Math.cos(g.h) * u, z: g.z + Math.sin(g.h) * u };
  const R = g.sg[1];
  const d = g.sg[3];
  const h1 = g.h + (d * u) / R;
  return {
    x: g.x + (R / d) * (Math.sin(h1) - Math.sin(g.h)),
    z: g.z - (R / d) * (Math.cos(h1) - Math.cos(g.h)),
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
  Omit<World, "samples" | "hazards" | "crossers" | "length" | "hash">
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
    horizon: "#d7a484",
    zenith: "#e6cbb6",
    sun: [0.62, 0.58, 0.2],
    sunColor: "#ffd0aa",
    fog: 0.0012,
    exposure: 1.02,
    berm: true,
    curbs: false,
    trees: false,
    wall: null,
    grade: 8,
    detail: 1.15,
    road: [0.62, 0.26, 0.14],
    soilA: [0.68, 0.28, 0.14],
    soilB: [0.84, 0.4, 0.2],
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
  // Airless worlds: every constant and its source is in docs/WORLDS_MOON_EUROPA.md. Site frame: +x east, +y up,
  // +z south. sun / sky.dir are computed for the named site and time (scripts/space/sky_geometry.py).
  moon: {
    id: "moon",
    name: "Mare Undarum",
    place: "Moon",
    g: 1.62,
    muRoad: 0.55,
    muOff: 0.45,
    halfWidth: 3.5,
    shoulder: 2.5,
    horizon: "#000000",
    zenith: "#000000",
    sun: [0.9122, 0.4067, 0.0499],
    sunColor: "#fffcf8", // sunlight outside an atmosphere is ~white (5772 K blackbody, no Rayleigh reddening): round 1
    fog: 0,
    exposure: 1,
    berm: false,
    curbs: false,
    trees: false,
    wall: null,
    grade: 3,
    detail: 0.35,
    road: [0.1, 0.095, 0.088],
    soilA: [0.115, 0.109, 0.1],
    soilB: [0.13, 0.123, 0.112],
    vehicle: { airDrag: 0, rolling: 0.05, aFloor: 0, offC0: 0.06, offC1: 0.01, vTop: 4.2, wheelbase: 2.29, track: 1.83 },
    sky: { name: "Earth", dir: [-0.9332, 0.3566, 0.0443], diameterDeg: 1.9, albedo: 0.3 },
  },
  europa: {
    id: "europa",
    name: "Ridged plains",
    place: "Europa",
    g: 1.315,
    muRoad: 0.35,
    muOff: 0.3,
    halfWidth: 4,
    shoulder: 3,
    horizon: "#000000",
    zenith: "#000000",
    sun: [0.8632, 0.5, 0.0703],
    sunColor: "#fffcf8",
    fog: 0,
    exposure: 1,
    berm: false,
    curbs: false,
    trees: false,
    wall: null,
    grade: 4,
    detail: 0.5,
    road: [0.6, 0.6, 0.6],
    soilA: [0.66, 0.65, 0.64],
    soilB: [0.5, 0.41, 0.34],
    vehicle: { airDrag: 0, rolling: 0.026, aFloor: 0, offC0: 0.03, offC1: 0.01, vTop: 3.4 },
    sky: { name: "Jupiter", dir: [-0.9665, 0.2541, 0.036], diameterDeg: 12.17, albedo: 0.52 },
  },
  // Thick-atmosphere worlds: every constant and its source is in docs/WORLDS_TITAN_VENUS.md.
  titan: {
    id: "titan",
    name: "Belet Interdune",
    place: "Titan",
    g: 1.352,
    muRoad: 0.42,
    muOff: 0.32,
    halfWidth: 4.0,
    shoulder: 3.0,
    horizon: "#965722",
    zenith: "#b57230",
    sun: [0.25, 0.94, 0.22],
    sunColor: "#e8a85c",
    fog: 0.0145,
    exposure: 1.0,
    berm: false,
    curbs: false,
    trees: false,
    wall: null,
    grade: 3.2,
    detail: 0.45,
    road: [0.11, 0.08, 0.05],
    soilA: [0.13, 0.095, 0.06],
    soilB: [0.18, 0.14, 0.095],
    // 1.47 bar N2/CH4 (rho ~ 5.3 kg/m^3): k_drag = 0.5 * 5.3 * 1.05 * 2.2 / 450 = 0.0136 -> 0.014 m^-1
    vehicle: { airDrag: 0.014, rolling: 0.025, aFloor: 0, offC0: 0.035, offC1: 0.01, vTop: 5.0, wheelbase: 2.6, track: 2.0 },
  },
  venus: {
    id: "venus",
    name: "Lavinia Planitia",
    place: "Venus",
    g: 8.87,
    muRoad: 0.62,
    muOff: 0.45,
    halfWidth: 4.0,
    shoulder: 3.0,
    horizon: "#b87c29",
    zenith: "#cf943a",
    sun: [0.15, 0.98, 0.12],
    sunColor: "#f0be5c",
    fog: 0.023,
    exposure: 1.0,
    berm: false,
    curbs: false,
    trees: false,
    wall: null,
    grade: 2.6,
    detail: 0.55,
    road: [0.095, 0.085, 0.07],
    soilA: [0.105, 0.095, 0.08],
    soilB: [0.14, 0.125, 0.105],
    // 92 bar CO2 (rho ~ 65 kg/m^3): k_drag = 0.5 * 65 * 1.15 * 1.8 / 600 = 0.112 m^-1
    vehicle: { airDrag: 0.112, rolling: 0.18, aFloor: 0, offC0: 0.28, offC1: 0.04, vTop: 3.8, wheelbase: 2.4, track: 1.8 },
  },
  hillclimb: {
    id: "hillclimb",
    name: "Timberline Ridge",
    place: "Hillclimb",
    g: 9.81,
    muRoad: 0.88,
    muOff: 0.52,
    halfWidth: 4.6,
    shoulder: 2.6,
    horizon: "#c8d4de",
    zenith: "#7b98b8",
    sun: [0.42, 0.62, 0.28],
    sunColor: "#fff6e8",
    fog: 0.0022,
    exposure: 1.06,
    berm: false,
    curbs: false,
    trees: true,
    wall: 1.8,
    grade: 3.5,
    detail: 0.55,
    road: [0.42, 0.36, 0.28],
    soilA: [0.24, 0.26, 0.16],
    soilB: [0.36, 0.31, 0.22],
    roadHInterp: true,
    vehicle: {
      airDrag: 0.011,
      rolling: 0.05,
      aFloor: 0.45,
      driveFrac: 1.18,
      trueSlope: true,
      maxPitch: 0.95,
      smoothBump: true,
      rollback: true,
      vTop: 24,
    },
  },
};

function sampleAwayFromStart(samples: Sample[], rng: () => number) {
  const n = samples.length;
  for (let guard = 0; guard < 12; guard++) {
    const idx = Math.floor(rng() * n);
    const s = samples[idx]!.s;
    const start = 48;
    const span = Math.min(Math.abs(s - start), samples[n - 1]!.s - Math.abs(s - start));
    if (span > 70) return idx;
  }
  return Math.floor(n * 0.45);
}

export function crosserAt(world: World, c: Crosser, time: number) {
  const s = world.samples[c.index]!;
  const cycle = ((time + c.offset) % c.period) / c.period;
  const edge = world.halfWidth + 4.5;
  let lat: number;
  if (cycle < 0.64) lat = c.side * edge;
  else if (cycle < 0.84) {
    const u = (cycle - 0.64) / 0.2;
    lat = c.side * edge * (1 - 2 * u);
  } else lat = -c.side * edge;
  const x = s.x + s.lx * lat;
  const z = s.z + s.lz * lat;
  return {
    x,
    z,
    y: 0,
    yaw: Math.atan2(s.lx, s.lz),
    lat,
    onRoad: Math.abs(lat) < world.halfWidth + 0.3,
  };
}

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
    ground: 0,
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
    crossers: [],
    hash: buildHash(samples),
  };

  if (id === "moon" || id === "europa") return buildSpace(world);
  if (id === "titan" || id === "venus") return buildAtmo(world);
  if (id === "hillclimb") return buildHillclimb(world);

  const rng = mulberry32(id === "hellas" ? 11 : id === "underwood" ? 29 : 47);
  // Circuit: a clean asphalt road with no pits or stones (requested 29 Dec 2026). The hazard loops still draw from
  // the same generator, but nothing is placed, so the per-sample pit / roughness loop below runs unchanged.
  const placeHazards = id !== "circuit";
  const pits = id === "hellas" ? 11 : id === "underwood" ? 8 : 6;
  for (let i = 0; i < pits; i++) {
    const idx = sampleAwayFromStart(samples, rng);
    const s = samples[idx]!;
    const roll = rng();
    const radius =
      roll < 0.4 ? 1.15 + rng() * 0.75 : roll < 0.75 ? 1.85 + rng() * 0.85 : 2.5 + rng() * (id === "hellas" ? 1.5 : 0.9);
    const side = rng() < 0.5 ? -1 : 1;
    const room = Math.max(0.3, spec.halfWidth - radius - 0.9);
    const lat = side * (0.35 + rng() * room);
    const rawDepth = -(0.55 + rng() * (radius > 2.4 ? 0.9 : 0.45));
    if (placeHazards) world.hazards.push({
      x: s.x + s.lx * lat,
      z: s.z + s.lz * lat,
      radius,
      depth: id === "underwood" ? softPitDepth(rawDepth, radius) : rawDepth,
      kind: "pit",
    });
  }

  const onRoad = id === "circuit" ? 6 : id === "underwood" ? 8 : 9;
  for (let i = 0; i < onRoad; i++) {
    const s = samples[sampleAwayFromStart(samples, rng)]!;
    const radius = id === "underwood" ? 0.26 + rng() * 0.22 : 0.55 + rng() * (id === "hellas" ? 0.85 : 0.55);
    const side = rng() < 0.5 ? -1 : 1;
    const room = Math.max(0.2, spec.halfWidth - radius - 1.1);
    const lat = id === "underwood" ? side * (1.55 + rng() * 1.5) : side * rng() * room;
    if (placeHazards) world.hazards.push({
      x: s.x + s.lx * lat,
      z: s.z + s.lz * lat,
      radius,
      depth: 0.4,
      kind: "stone",
    });
  }
  const offRoad = id === "circuit" ? 6 : 16;
  for (let i = 0; i < offRoad; i++) {
    const s = samples[Math.floor(rng() * n)]!;
    const side = rng() < 0.5 ? -1 : 1;
    const lat = side * (spec.halfWidth + 1.2 + rng() * 6);
    if (placeHazards) world.hazards.push({
      x: s.x + s.lx * lat,
      z: s.z + s.lz * lat,
      radius: 0.4 + rng() * 0.9,
      depth: 0.3,
      kind: "stone",
    });
  }
  if (id === "underwood") {
    for (let i = 0; i < 5; i++) {
      const s = samples[sampleAwayFromStart(samples, rng)]!;
      const side = rng() < 0.5 ? -1 : 1;
      world.hazards.push({
        x: s.x + s.lx * side * (1.7 + rng() * 1.3),
        z: s.z + s.lz * side * (1.7 + rng() * 1.3),
        radius: 0.42,
        depth: 0.25,
        kind: "bush",
      });
    }
    for (let i = 0; i < 2; i++) {
      const s = samples[sampleAwayFromStart(samples, rng)]!;
      const side = rng() < 0.5 ? -1 : 1;
      world.hazards.push({
        x: s.x + s.lx * side * (spec.halfWidth - 0.7),
        z: s.z + s.lz * side * (spec.halfWidth - 0.7),
        radius: 0.28,
        depth: 0.3,
        kind: "log",
        yaw: Math.atan2(s.tz, s.tx),
        span: 1.15,
      });
    }
    const length = world.length;
    const paint = (center: number, half: number, kind: number) => {
      for (const s of samples) {
        let ds = Math.abs(s.s - center);
        ds = Math.min(ds, length - ds);
        const fromStart = Math.min(Math.abs(s.s - 48), length - Math.abs(s.s - 48));
        if (ds < half && fromStart > 55 && s.ground === 0) s.ground = kind;
      }
    };
    paint(length * 0.16, 9, 2);
    paint(length * 0.24, 20, 1);
    paint(length * 0.48, 16, 1);
    paint(length * 0.7, 22, 1);
    paint(length * 0.84, 8, 2);
    // a pit whose centre lies in a ford (ground 2) is shallower still: ford dip + pit stay under the 0.22 m "bite" drop
    for (const hz of world.hazards) {
      if (hz.kind !== "pit") continue;
      let best = 0;
      let bd = Infinity;
      samples.forEach((smp, i) => {
        const d = (smp.x - hz.x) ** 2 + (smp.z - hz.z) ** 2;
        if (d < bd) {
          bd = d;
          best = i;
        }
      });
      if (samples[best]!.ground === 2) hz.depth = Math.max(hz.depth, -UW_PIT_FORD_MAX);
    }
  }

  const show = samples.reduce((best, s, i) => (Math.abs(s.s - 90) < Math.abs(samples[best]!.s - 90) ? i : best), 0);
  const gate = samples[show]!;
  const showR = id === "hellas" ? 3.3 : id === "underwood" ? 2.2 : 2.6;
  if (placeHazards) world.hazards.push({
    x: gate.x + gate.lx * 2.1,
    z: gate.z + gate.lz * 2.1,
    radius: showR,
    depth: id === "hellas" ? -1.15 : id === "underwood" ? softPitDepth(-0.7, showR) : -0.7,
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

// ---------------------------------------------------------------- airless worlds (moon, europa)

function hashRelief(relief: Relief[]) {
  const map = new Map<number, number[]>();
  relief.forEach((f, i) => {
    let ext: number;
    let cx = f.x;
    let cz = f.z;
    let hx: number;
    let hz: number;
    if (f.kind === "crater") {
      ext = f.r * 2.2;
      hx = ext;
      hz = ext;
    } else {
      ext = f.w * 1.6;
      hx = Math.abs(f.dx) * f.len + Math.abs(f.dz) * ext;
      hz = Math.abs(f.dz) * f.len + Math.abs(f.dx) * ext;
    }
    for (let ix = Math.floor((cx - hx) / RELIEF_CELL); ix <= Math.floor((cx + hx) / RELIEF_CELL); ix++) {
      for (let iz = Math.floor((cz - hz) / RELIEF_CELL); iz <= Math.floor((cz + hz) / RELIEF_CELL); iz++) {
        const k = ix * 8192 + iz;
        const arr = map.get(k);
        if (arr) arr.push(i);
        else map.set(k, [i]);
      }
    }
  });
  return map;
}

/** Track-relative clearance test: true when no point of the disc (x, z, rad) comes within `keep` m of the centreline. */
function clearOf(world: World, x: number, z: number, rad: number, keep: number) {
  return projectGeom(world, x, z).dist > keep + rad;
}

/**
 * Moon / Europa hazards and relief. The same hazard semantics as the other worlds (pit = hole in the lane, stone =
 * solid), plus a relief field that heightAt adds on top. Moon: craters with the lunar-mare equilibrium size-frequency
 * distribution N(>D) = 0.079 D^-2 per m^2 (Gault 1970), d/D 0.04-0.2 (mostly degraded), rocks from the Surveyor
 * distribution N(>D) = 3.7e-5 D^-2.11 per m^2 (Shoemaker & Morris 1969). Europa: ridge sets (single and double
 * ridges) in three cross-cutting orientations, a chaos patch of ice blocks, few craters. The driven lane is a graded
 * route: no crater wider than 1.6 m and no ridge taller than 0.3 m inside it (docs/WORLDS_MOON_EUROPA.md).
 */
function buildSpace(world: World): World {
  const id = world.id;
  const samples = world.samples;
  const n = samples.length;
  const rng = mulberry32(id === "moon" ? 61 : 73);
  const lane = world.halfWidth + world.shoulder;
  let minX = Infinity;
  let maxX = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;
  for (const s of samples) {
    minX = Math.min(minX, s.x);
    maxX = Math.max(maxX, s.x);
    minZ = Math.min(minZ, s.z);
    maxZ = Math.max(maxZ, s.z);
  }
  const pad = 90;
  minX -= pad;
  maxX += pad;
  minZ -= pad;
  maxZ += pad;
  const area = (maxX - minX) * (maxZ - minZ);
  const at = () => ({ x: minX + rng() * (maxX - minX), z: minZ + rng() * (maxZ - minZ) });
  const relief: Relief[] = [];

  // track hazards first (same roles as hellas / circuit): pits in the lane, stones in the lane
  const pits = id === "moon" ? 8 : 6;
  for (let i = 0; i < pits; i++) {
    const s = samples[sampleAwayFromStart(samples, rng)]!;
    const radius = 1.1 + rng() * 1.1;
    const side = rng() < 0.5 ? -1 : 1;
    const lat = side * (0.3 + rng() * Math.max(0.3, world.halfWidth - radius - 0.6));
    world.hazards.push({ x: s.x + s.lx * lat, z: s.z + s.lz * lat, radius, depth: -(0.32 + rng() * 0.3), kind: "pit" });
  }
  const stones = id === "moon" ? 7 : 7;
  for (let i = 0; i < stones; i++) {
    const s = samples[sampleAwayFromStart(samples, rng)]!;
    const radius = 0.3 + rng() * 0.3;
    const side = rng() < 0.5 ? -1 : 1;
    const lat = side * rng() * Math.max(0.2, world.halfWidth - radius - 0.8);
    world.hazards.push({ x: s.x + s.lx * lat, z: s.z + s.lz * lat, radius, depth: 0.4, kind: "stone" });
  }
  {
    const show = samples.reduce((best, s, i) => (Math.abs(s.s - 90) < Math.abs(samples[best]!.s - 90) ? i : best), 0);
    const gate = samples[show]!;
    world.hazards.push({ x: gate.x + gate.lx * 1.6, z: gate.z + gate.lz * 1.6, radius: 2.0, depth: -0.55, kind: "pit" });
  }

  if (id === "moon") {
    // craters, largest first; cumulative N(>D) = 0.079 D^-2 per m^2 between D = 1 and 40 m
    const dMin = 1;
    const dMax = 40;
    const total = Math.round(0.079 * area * (dMin ** -2 - dMax ** -2));
    const ds: number[] = [];
    for (let i = 0; i < total; i++) ds.push((dMin ** -2 - rng() * (dMin ** -2 - dMax ** -2)) ** -0.5);
    ds.sort((a, b) => b - a);
    for (const D of ds) {
      // Tuning pass (docs/WORLDS_MOON_EUROPA.md, round 1): 3 % young craters (d/D 0.13-0.2, bright ejecta), the rest
      // degraded and soft (d/D 0.025-0.08, wall slopes < ~15 deg): Apollo mare frames show shallow, rounded depressions, few crisp bowls
      const young = rng() < 0.03;
      const fresh = young ? 0.55 + 0.45 * rng() : 0.45 * rng() ** 2;
      let dd = young ? 0.04 + 0.16 * fresh : 0.025 + 0.055 * rng() ** 1.3;
      for (let guard = 0; guard < 8; guard++) {
        const p = at();
        const q = projectGeom(world, p.x, p.z);
        if (D >= 1.6 && q.dist < lane + 1.2 * (D / 2)) continue;
        if (D < 1.6 && q.dist < world.halfWidth + 0.5) dd = Math.min(dd, 0.08);
        relief.push({ kind: "crater", x: p.x, z: p.z, r: D / 2, d: dd * D, rim: dd * D * (0.12 + 0.3 * fresh) });
        break;
      }
    }
    // one fresh 34 m crater 30 m off the route on the far straight, with an ejecta boulder field (stones below)
    const s = samples[Math.floor(n * 0.62)]!;
    const cx = s.x + s.lx * 52;
    const cz = s.z + s.lz * 52;
    relief.push({ kind: "crater", x: cx, z: cz, r: 17, d: 5.8, rim: 1.4 });
    for (let i = 0; i < 46; i++) {
      const a = rng() * Math.PI * 2;
      const r = 17 * (0.9 + rng() * 1.3);
      const x = cx + Math.cos(a) * r;
      const z = cz + Math.sin(a) * r;
      const radius = 0.25 + rng() ** 2 * 1.1;
      if (!clearOf(world, x, z, radius, lane)) continue;
      world.hazards.push({ x, z, radius, depth: 0.5, kind: "stone" });
    }
    // rocks >= 0.5 m (solid; smaller ones are visual only, space.ts addRocks). Cumulative number per m^2, from the LRO NAC
    // counts at the Surveyor VI mare site, N(>=D) = 2.7e-4 D^-3.68 for D >= 0.8 m (Li et al. 2017, LPSC 48 abstract 1800,
    // Table 1), continued below 0.8 m with the shallower slope -2.3 that the same abstract reports for small sizes.
    // Round-1 replacement of the earlier 3.7e-5 D^-2.11, which gave ~10-70x too few rocks against the Apollo photographs.
    const nAt = (D: number) => (D >= 0.8 ? 2.7e-4 * D ** -3.68 : 2.7e-4 * 0.8 ** -3.68 * (D / 0.8) ** -2.3);
    const dLo = 0.5;
    const dHi = 3;
    const big = Math.round(area * (nAt(dLo) - nAt(dHi)));
    const cdf = (D: number) => (nAt(dLo) - nAt(D)) / (nAt(dLo) - nAt(dHi));
    for (let i = 0; i < big; i++) {
      const p = at();
      const u = rng();
      let lo = dLo;
      let hi = dHi;
      for (let it = 0; it < 40; it++) {
        const mid = 0.5 * (lo + hi);
        if (cdf(mid) < u) lo = mid;
        else hi = mid;
      }
      const D = 0.5 * (lo + hi);
      if (!clearOf(world, p.x, p.z, D / 2, world.halfWidth + 0.8)) continue;
      world.hazards.push({ x: p.x, z: p.z, radius: D / 2, depth: 0.5, kind: "stone" });
    }
  } else {
    // ridge sets: three orientations (Galileo SSI ridged plains: cross-cutting generations)
    const sets = [0.35, 1.45, 2.35];
    for (let i = 0; i < 260; i++) {
      const ang = sets[i % 3]! + (rng() - 0.5) * 0.3;
      const dx = Math.cos(ang);
      const dz = Math.sin(ang);
      const p = at();
      const big = rng() < 0.12;
      const w = big ? 6 + rng() * 8 : 0.8 + rng() * 2.2;
      let h = big ? 2 + rng() * 4 : 0.15 + rng() * 0.8;
      const len = big ? 60 + rng() * 120 : 8 + rng() * 40;
      const dbl = rng() < (big ? 0.7 : 0.35) ? 1 : 0;
      // graded route: anything crossing the lane is cut down to <= 0.3 m (and a tall ridge is moved off it)
      let crosses = false;
      for (let k = -8; k <= 8; k++) {
        const t = (k / 8) * len;
        if (projectGeom(world, p.x + dx * t, p.z + dz * t).dist < lane + w * 1.6) crosses = true;
      }
      if (crosses && big) continue;
      if (crosses) h = Math.min(h, 0.3);
      relief.push({ kind: "ridge", x: p.x, z: p.z, dx, dz, len, w, h, dbl });
    }
    // a few small craters (Europa's surface is young: few craters; secondaries of Pwyll exist at this scale)
    for (let i = 0; i < 40; i++) {
      const p = at();
      const D = 1.5 + rng() ** 2 * 14;
      if (projectGeom(world, p.x, p.z).dist < lane + D * 1.2) continue;
      const dd = 0.06 + rng() * 0.1;
      // round 2: keep 2 in 5 (Europa's 10-100 m craters are far sparser than the lunar equilibrium: crater-retention age 40-90 Myr, Bierhaus et al. 2005; the draws above are kept so every later hazard stays where it was)
      if (i % 5 >= 2) continue;
      relief.push({ kind: "crater", x: p.x, z: p.z, r: D / 2, d: dd * D, rim: dd * D * 0.25 });
    }
    // chaos patch: tilted ice blocks inside the loop, beside the far straight
    const s = samples[Math.floor(n * 0.4)]!;
    const cx = s.x - s.lx * 40;
    const cz = s.z - s.lz * 40;
    for (let i = 0; i < 70; i++) {
      const a = rng() * Math.PI * 2;
      const r = Math.sqrt(rng()) * 32;
      const x = cx + Math.cos(a) * r;
      const z = cz + Math.sin(a) * r;
      const radius = 0.4 + rng() ** 1.5 * 1.8;
      if (!clearOf(world, x, z, radius, lane)) continue;
      world.hazards.push({ x, z, radius, depth: 0.7, kind: "stone" });
    }
    for (let i = 0; i < 30; i++) {
      const p = at();
      const radius = 0.4 + rng() * 0.8;
      if (!clearOf(world, p.x, p.z, radius, world.halfWidth + 1)) continue;
      world.hazards.push({ x: p.x, z: p.z, radius, depth: 0.5, kind: "stone" });
    }
  }
  world.relief = relief;
  world.reliefHash = hashRelief(relief);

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

/**
 * Titan / Venus hazards and relief (docs/WORLDS_TITAN_VENUS.md). Uses the same Relief and hashRelief machinery as
 * buildSpace so heightAt and mars_scene.py evaluate them identically.
 *   Titan (Belet Interdune): parallel linear organic sand dunes off-corridor, rounded icy cobble hazards, shallow
 *     fluvial depressions.
 *   Venus (Lavinia Planitia): Magellan-style low basaltic wrinkle ridges, sparse degraded craters (92 bar atmosphere
 *     filters out small impactors), platy/slabby basalt rock hazards.
 */
function buildAtmo(world: World): World {
  const id = world.id;
  const samples = world.samples;
  const n = samples.length;
  const rng = mulberry32(id === "titan" ? 83 : 97);
  const lane = world.halfWidth + world.shoulder;
  let minX = Infinity;
  let maxX = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;
  for (const s of samples) {
    minX = Math.min(minX, s.x);
    maxX = Math.max(maxX, s.x);
    minZ = Math.min(minZ, s.z);
    maxZ = Math.max(maxZ, s.z);
  }
  const pad = 200;
  minX -= pad;
  maxX += pad;
  minZ -= pad;
  maxZ += pad;
  const at = () => ({ x: minX + rng() * (maxX - minX), z: minZ + rng() * (maxZ - minZ) });
  const relief: Relief[] = [];

  if (id === "titan") {
    // Linear equatorial organic sand dunes (oriented ENE-WSW, ~18-34 m half-width, 3.5-9.5 m tall) off-corridor
    const baseAng = 0.32;
    for (let i = 0; i < 65; i++) {
      const p = at();
      const ang = baseAng + (rng() - 0.5) * 0.22;
      const dx = Math.cos(ang);
      const dz = Math.sin(ang);
      const len = 55 + rng() * 95;
      const w = 16 + rng() * 18;
      const h = 3.2 + rng() * 6.0;
      let clear = true;
      for (let t = -len; t <= len; t += 14) {
        if (projectGeom(world, p.x + dx * t, p.z + dz * t).dist < lane + w * 0.95) {
          clear = false;
          break;
        }
      }
      if (!clear) continue;
      relief.push({ kind: "ridge", x: p.x, z: p.z, dx, dz, len, w, h, dbl: 0 });
    }
    // Gentle off-lane fluvial channels / shallow depressions (crater bowl shape with zero rim)
    for (let i = 0; i < 28; i++) {
      const p = at();
      const r = 3.0 + rng() * 7.0;
      if (projectGeom(world, p.x, p.z).dist < lane + r * 1.4) continue;
      relief.push({ kind: "crater", x: p.x, z: p.z, r, d: 0.25 + rng() * 0.45, rim: 0 });
    }
    // Shallow lane pits (soft organic silt hollows, gentle depth so low-g rover does not snag)
    for (let i = 0; i < 6; i++) {
      const idx = sampleAwayFromStart(samples, rng);
      const s = samples[idx]!;
      const radius = 1.2 + rng() * 1.1;
      const side = rng() < 0.5 ? -1 : 1;
      const lat = side * (0.7 + rng() * Math.max(0.3, world.halfWidth - radius - 0.8));
      world.hazards.push({ x: s.x + s.lx * lat, z: s.z + s.lz * lat, radius, depth: -(0.22 + rng() * 0.16), kind: "pit" });
    }
    // Rounded water-ice cobbles / boulders: off-lane scatter + a few lane-edge hazards
    for (let i = 0; i < 110; i++) {
      const p = at();
      const radius = 0.35 + rng() ** 1.6 * 1.45;
      if (!clearOf(world, p.x, p.z, radius, world.halfWidth + 0.8)) continue;
      world.hazards.push({ x: p.x, z: p.z, radius, depth: 0.45, kind: "stone" });
    }
    for (let i = 0; i < 7; i++) {
      const idx = sampleAwayFromStart(samples, rng);
      const s = samples[idx]!;
      const radius = 0.45 + rng() * 0.45;
      const side = rng() < 0.5 ? -1 : 1;
      const lat = side * (1.2 + rng() * Math.max(0.3, world.halfWidth - radius - 1.1));
      world.hazards.push({ x: s.x + s.lx * lat, z: s.z + s.lz * lat, radius, depth: 0.45, kind: "stone" });
    }
  } else {
    // Venus (Lavinia Planitia): low Magellan-style basaltic wrinkle ridges in two cross-cutting trends
    const sets = [0.45, 2.05];
    for (const a0 of sets) {
      for (let i = 0; i < 38; i++) {
        const p = at();
        const ang = a0 + (rng() - 0.5) * 0.32;
        const dx = Math.cos(ang);
        const dz = Math.sin(ang);
        const len = 45 + rng() * 90;
        const w = 12 + rng() * 16;
        const h = 1.6 + rng() * 3.0;
        let clear = true;
        for (let t = -len; t <= len; t += 14) {
          if (projectGeom(world, p.x + dx * t, p.z + dz * t).dist < lane + w * 0.9) {
            clear = false;
            break;
          }
        }
        if (!clear) continue;
        relief.push({ kind: "ridge", x: p.x, z: p.z, dx, dz, len, w, h, dbl: 0 });
      }
    }
    // Very sparse degraded impact basins (Venus's 92-bar atmosphere filters out small impactors)
    for (let i = 0; i < 10; i++) {
      const p = at();
      const D = 14 + rng() * 24;
      if (projectGeom(world, p.x, p.z).dist < lane + D * 1.1) continue;
      const d = D * (0.04 + rng() * 0.04);
      relief.push({ kind: "crater", x: p.x, z: p.z, r: D / 2, d, rim: d * 0.22 });
    }
    // Shallow volcanic subsidence pits in the lane
    for (let i = 0; i < 6; i++) {
      const idx = sampleAwayFromStart(samples, rng);
      const s = samples[idx]!;
      const radius = 1.2 + rng() * 1.1;
      const side = rng() < 0.5 ? -1 : 1;
      const lat = side * (0.7 + rng() * Math.max(0.3, world.halfWidth - radius - 0.8));
      world.hazards.push({ x: s.x + s.lx * lat, z: s.z + s.lz * lat, radius, depth: -(0.24 + rng() * 0.16), kind: "pit" });
    }
    // Platy/slabby basalt rock outcrops off-lane + a few lane-edge rocks
    for (let i = 0; i < 120; i++) {
      const p = at();
      const radius = 0.4 + rng() ** 1.5 * 1.55;
      if (!clearOf(world, p.x, p.z, radius, world.halfWidth + 0.8)) continue;
      world.hazards.push({ x: p.x, z: p.z, radius, depth: 0.55, kind: "stone" });
    }
    for (let i = 0; i < 7; i++) {
      const idx = sampleAwayFromStart(samples, rng);
      const s = samples[idx]!;
      const radius = 0.45 + rng() * 0.45;
      const side = rng() < 0.5 ? -1 : 1;
      const lat = side * (1.2 + rng() * Math.max(0.3, world.halfWidth - radius - 1.1));
      world.hazards.push({ x: s.x + s.lx * lat, z: s.z + s.lz * lat, radius, depth: 0.55, kind: "stone" });
    }
  }

  world.relief = relief;
  world.reliefHash = hashRelief(relief);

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

/**
 * Earth steep hill-climb world (Timberline Ridge):
 * - Flat valley start/finish (s < 85 m, s > 745 m)
 * - Sustained ~30 deg climb (s = 85..195 m, core 30 deg on s = 110..175 m)
 * - Brief bench (s = 195..225 m, ~12 deg)
 * - Short ~42-45 deg sandy-rock cliff pitch (s = 225..272 m, core 43-44 deg on s = 240..258 m)
 * - Ridge crest plateau (s = 272..340 m, ~74 m elevation)
 * - Gentle winding descent back to valley (s = 340..745 m, avg ~10.5 deg, peak ~16 deg)
 * Flanking hillside ridges are added via world.relief so heightAt and mars_scene.py match bit-for-bit.
 */
function buildHillclimb(world: World): World {
  const samples = world.samples;
  const n = samples.length;
  const ss = (t: number) => {
    const u = Math.max(0, Math.min(1, t));
    return u * u * (3 - 2 * u);
  };
  // Integrate a smooth grade profile tan(theta(s)) along the climb so the sustained 30 deg
  // and short 43-44 deg pitch hit exact target angles with smooth transitions.
  const tan30 = Math.tan((30 * Math.PI) / 180);
  const tan12 = Math.tan((12 * Math.PI) / 180);
  const tan44 = Math.tan((44 * Math.PI) / 180);
  const climbSlope = (s: number) => {
    if (s < 85) return 0;
    if (s < 110) return tan30 * ss((s - 85) / 25);
    if (s < 175) return tan30;
    if (s < 195) return tan30 + (tan12 - tan30) * ss((s - 175) / 20);
    if (s < 222) return tan12;
    if (s < 238) return tan12 + (tan44 - tan12) * ss((s - 222) / 16);
    if (s < 258) return tan44;
    if (s < 276) return tan44 * (1 - ss((s - 258) / 18));
    return 0;
  };
  // Integrate upward for s in [0, 276]
  let hPeak = 0;
  for (let i = 0; i < n; i++) {
    const s = samples[i]!;
    if (i > 0 && s.s <= 278) {
      const prev = samples[i - 1]!;
      const ds = s.s - prev.s;
      const sm = 0.5 * (prev.s + s.s);
      hPeak += climbSlope(sm) * ds;
    }
    if (s.s <= 278) s.roadH = hPeak;
  }
  // Plateau [278..340], smooth cosine descent [340..745], flat [745..L]
  for (let i = 0; i < n; i++) {
    const s = samples[i]!;
    if (s.s <= 278) continue;
    if (s.s < 340) s.roadH = hPeak;
    else if (s.s < 745) s.roadH = hPeak * (1 - ss((s.s - 340) / 405));
    else s.roadH = 0;
  }

  // Flanking hillside ridges & rock buttresses (strictly outside halfWidth + shoulder + margin)
  const rng = mulberry32(131);
  const relief: Relief[] = [];
  const lane = world.halfWidth + world.shoulder;
  // Add rising mountain slopes flanking the main climb (s = 80..290)
  for (let i = 0; i < n; i += 8) {
    const s = samples[i]!;
    if (s.s < 75 || s.s > 310) continue;
    for (const side of [-1, 1]) {
      const off = lane + 14 + rng() * 14;
      const rx = s.x + s.lx * side * off;
      const rz = s.z + s.lz * side * off;
      if (projectGeom(world, rx, rz).dist < lane + 10) continue;
      relief.push({
        kind: "ridge",
        x: rx,
        z: rz,
        dx: s.tx,
        dz: s.tz,
        len: 18 + rng() * 14,
        w: 11 + rng() * 7,
        h: 4.5 + rng() * 5.5,
        dbl: 0,
      });
    }
  }
  // Off-road boulders (solid hazards well outside lane so drivers can stay clean on the dirt track)
  for (let i = 0; i < 65; i++) {
    const s = samples[Math.floor(rng() * n)]!;
    const side = rng() < 0.5 ? -1 : 1;
    const radius = 0.45 + rng() * 1.1;
    const lat = side * (world.halfWidth + 1.4 + rng() * 14);
    const x = s.x + s.lx * lat;
    const z = s.z + s.lz * lat;
    if (!clearOf(world, x, z, radius, world.halfWidth + 0.9)) continue;
    world.hazards.push({ x, z, radius, depth: 0.5, kind: "stone" });
  }
  // A few small lane-edge rocks on the flatter/gentler sections (not on the 44 deg face)
  for (let i = 0; i < 5; i++) {
    const idx = sampleAwayFromStart(samples, rng);
    const s = samples[idx]!;
    if (s.s > 205 && s.s < 285) continue;
    const radius = 0.3 + rng() * 0.2;
    const side = rng() < 0.5 ? -1 : 1;
    const lat = side * (world.halfWidth - radius - 0.55);
    world.hazards.push({ x: s.x + s.lx * lat, z: s.z + s.lz * lat, radius, depth: 0.35, kind: "stone" });
  }

  world.relief = relief;
  world.reliefHash = hashRelief(relief);

  for (let i = 0; i < n; i++) {
    const s = samples[i]!;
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
  ground: number;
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
  const nAll = world.samples.length;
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
  let roadH = s.roadH;
  if (world.roadHInterp) {
    // mars_scene.py road_h_along: linear between the nearest sample and the neighbour on the side of the projection.
    const along = dx * s.tx + dz * s.tz;
    const a = along >= 0 ? best : (best - 1 + nAll) % nAll;
    const b = along >= 0 ? (best + 1) % nAll : best;
    let ds = world.samples[b]!.s - world.samples[a]!.s;
    if (ds <= 0) ds += world.length;
    const pos = along >= 0 ? along : ds + along;
    const u = Math.min(1, Math.max(0, pos / ds));
    roadH = world.samples[a]!.roadH + (world.samples[b]!.roadH - world.samples[a]!.roadH) * u;
  }
  return {
    index: best,
    s: s.s,
    lateral,
    dist: Math.abs(lateral),
    tx: s.tx,
    tz: s.tz,
    lx: s.lx,
    lz: s.lz,
    roadH,
    pit: s.pit,
    pitSide: s.pitSide,
    roughness: s.roughness,
    ground: s.ground,
  };
}

/**
 * Underwood pits (hazard kind "pit"): the random pits were 0.55-0.9 m deep with a 0.22 m rim, deep enough to pitch a car
 * nose-down and stall it. In underwood they are capped at UW_PIT_MAX metres and at UW_PIT_SLOPE x radius (so the steepest
 * wall stays under about 12 degrees), and use a smooth cosine bowl with no raised rim. Hellas and the circuit keep the
 * original pits exactly.
 */
export const UW_PIT_MAX = 0.3;
export const UW_PIT_SLOPE = 0.13;
/** Deepest pit centred inside a ford (m); the ford dip (FORD_DIP) comes on top of it. */
export const UW_PIT_FORD_MAX = 0.14;
function softPitDepth(depth: number, radius: number): number {
  return -Math.min(-depth, UW_PIT_MAX, UW_PIT_SLOPE * radius);
}

/**
 * Underwood river fords (ground 2): a gentle, shallow wet crossing. Depth of the dip at the centreline (m); it was
 * 0.28 with a square step at both ends of the ground-2 span, deep enough that cars stalled in it. Only used where a
 * sample has ground 2, which only underwood paints, so Hellas and the circuit are unchanged.
 */
export const FORD_DIP = 0.11;
/** Length (m) of the smooth ramp at each end of a ford, centred on the ground-2 boundary. */
export const FORD_RAMP = 4;

/**
 * Along-road profile of a ford dip, 0..1: 1 inside the ground-2 span, smoothstep ramps of FORD_RAMP metres across
 * each end of the span (the boundary lies halfway between the last dry sample and the first wet one).
 */
export function fordAlong(world: World, index: number, x: number, z: number): number {
  const n = world.samples.length;
  const smp = world.samples;
  const s0 = smp[index]!;
  const along = s0.s + (x - s0.x) * s0.tx + (z - s0.z) * s0.tz;
  let a = index;
  while (smp[(a - 1 + n) % n]!.ground === 2 && a !== (index + 1) % n) a = (a - 1 + n) % n;
  let b = index;
  while (smp[(b + 1) % n]!.ground === 2 && b !== (index - 1 + n) % n) b = (b + 1) % n;
  const L = world.length;
  const entry = smp[a]!.s - 1; // halfway to the dry sample before the span (2 m samples)
  let exit = smp[b]!.s + 1;
  let t = along;
  if (a > b) {
    // span wraps around s = 0
    exit += L;
    if (t < entry) t += L;
  }
  const u = Math.max(0, Math.min(1, (t - (entry - FORD_RAMP / 2)) / FORD_RAMP, (exit + FORD_RAMP / 2 - t) / FORD_RAMP));
  return u * u * (3 - 2 * u);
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
  const ground = world.samples[q.index]!.ground;
  if (ground === 2 && q.dist < world.halfWidth + 0.6) {
    const e = Math.max(0, 1 - q.dist / (world.halfWidth + 0.2));
    h -= FORD_DIP * e * fordAlong(world, q.index, x, z);
  } else if (ground === 1 && q.dist < world.halfWidth) {
    h -= 0.07;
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
      if (world.id === "underwood") {
        h += hz.depth * 0.5 * (1 + Math.cos(Math.PI * u));
        continue;
      }
      const rim = Math.exp(-((u - 0.84) * (u - 0.84)) / 0.0075) * 0.22;
      const bowl = u < 0.93 ? Math.cos((u / 0.93) * Math.PI * 0.5) ** 1.25 : 0;
      h += rim + hz.depth * bowl;
    }
  }
  if (world.reliefHash) h += reliefAt(world, x, z);
  return h;
}

/** Sum of the relief features (craters, ridges) covering (x, z). Airless worlds only; see Relief. */
export function reliefAt(world: World, x: number, z: number): number {
  const list = world.reliefHash!.get(Math.floor(x / RELIEF_CELL) * 8192 + Math.floor(z / RELIEF_CELL));
  if (!list) return 0;
  let h = 0;
  for (const i of list) h += reliefOne(world.relief![i]!, x, z);
  return h;
}

export function reliefOne(f: Relief, x: number, z: number): number {
  const dx = x - f.x;
  const dz = z - f.z;
  if (f.kind === "crater") {
    const u = Math.sqrt(dx * dx + dz * dz) / f.r;
    if (u >= 2.2) return 0;
    if (u < 1) return -f.d + (f.d + f.rim) * u * u;
    const k = 1 / (2.2 * 2.2 * 2.2);
    return (f.rim * (1 / (u * u * u) - k)) / (1 - k);
  }
  const a = dx * f.dx + dz * f.dz;
  const t = Math.abs(dx * f.dz - dz * f.dx) / f.w;
  if (t >= 1.6 || Math.abs(a) >= f.len) return 0;
  const e = Math.abs(a) / f.len;
  const taper = e < 0.75 ? 1 : 1 - ((e - 0.75) / 0.25) * ((e - 0.75) / 0.25);
  const g = (v: number) => Math.exp(-(v * v));
  const crest = f.dbl ? g((t - 0.45) / 0.28) + g((t + 0.45) / 0.28) - 0.1 * g(t / 0.2) : g(t / 0.55);
  return f.h * taper * crest * (1 - t / 1.6);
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
