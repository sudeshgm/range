/**
 * Underwood "woods_v2" layout: where the look puts its trees, streams, logs, stumps, rocks and undergrowth. Pure
 * functions of the world (no three.js), shared by the viewer (woods.ts) and by the headless camera renderer's bake
 * (scripts/mars-world/export.ts -> gpu_jobs/mars-three/mars/underwood.json -> woods_scene.py), so both draw the same
 * forest. Positions only: heights are left to the caller (`yOff` = offset from the caller's own ground at x, z), since
 * the viewer's coarse terrain mesh and the Python height grid differ slightly far from the road. Nothing here is read by
 * the physics; every solid-looking object sits past halfWidth + 1.6 m, beyond the physics wall (1.4 m).
 */
import { projectGeom, type World } from "./worlds";

export function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// value noise, identical in JS and GLSL (patch masks drive both the shader and the prop placement)
function hash2(x: number, y: number) {
  const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453;
  return s - Math.floor(s);
}
export function vnoise(x: number, y: number) {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const a = hash2(ix, iy);
  const b = hash2(ix + 1, iy);
  const c = hash2(ix, iy + 1);
  const d = hash2(ix + 1, iy + 1);
  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
}
/** Stony-patch mask on the forest floor (0..1), same formula as GLSL stoneMask(). */
export function stoneMask(x: number, z: number) {
  const n = vnoise(x * 0.045 + 17.0, z * 0.045 - 5.0) * 0.75 + vnoise(x * 0.19, z * 0.19) * 0.25;
  return Math.min(1, Math.max(0, (n - 0.66) / 0.08));
}

export type StreamPoint = { x: number; z: number; hw: number; ford: boolean };
export type Spot = { x: number; z: number; r: number };
/** An instance: base at (x, ground(x, z) + yOff, z), uniform scale s (or s * wide / flat / deep), yaw ry. */
export type LayoutPlace = { x: number; z: number; yOff: number; s: number; ry: number; wide?: number; flat?: number; deep?: number; tint?: [number, number, number]; exact?: boolean };
export type TreeKind = "tall" | "young" | "sap";
/** A conifer: crown base at ground + crownY, crown height crownH (whole tree for young firs and saplings). */
export type Tree = { kind: TreeKind; x: number; z: number; variant: number; crownY: number; crownH: number; ry: number; tint: [number, number, number]; trunk?: { h: number; r: number; ry: number; tiltX: number; tiltZ: number } };

/**
 * Stream centrelines: one per physics ford (ground 2 span), crossing the road at the ford centre, meandering out
 * ~80 m each side and stopping before it would come near any other part of the road.
 */
export function traceStreams(w: World): StreamPoint[][] {
  const out: StreamPoint[][] = [];
  const n = w.samples.length;
  const spans: [number, number][] = [];
  let start = -1;
  for (let i = 0; i < n; i++) {
    const wet = w.samples[i]!.ground === 2;
    if (wet && start < 0) start = i;
    if (!wet && start >= 0) {
      spans.push([start, i - 1]);
      start = -1;
    }
  }
  if (start >= 0) spans.push([start, n - 1]);
  const rng = mulberry32(71);
  for (const [a, b] of spans) {
    const mid = w.samples[Math.round((a + b) / 2)]!;
    const half = ((b - a + 1) * 2) / 2; // span length / 2 in m (2 m samples)
    const pts: StreamPoint[] = [];
    for (const side of [-1, 1]) {
      const branch: StreamPoint[] = [];
      const p1 = rng() * 6;
      const p2 = rng() * 6;
      const skew = (rng() - 0.5) * 0.6;
      for (let t = 0; t <= 85; t += 1.5) {
        const along = skew * t + (t > 8 ? 7 * Math.sin(t / 16 + p1) + 3 * Math.sin(t / 6.5 + p2) : 0) * Math.min(1, (t - 8) / 12);
        const lat = side * t;
        const x = mid.x + mid.lx * lat + mid.tx * along;
        const z = mid.z + mid.lz * lat + mid.tz * along;
        const q = projectGeom(w, x, z);
        const far = Math.abs(q.s - mid.s) > half + 25 && Math.abs(q.s - mid.s) < w.length - half - 25;
        if (t > w.halfWidth + 4 && far && q.dist < w.halfWidth + 9) break; // approaching another stretch of road
        const onRoad = q.dist < w.halfWidth + 1.2 && !far;
        const hw = onRoad ? Math.min(half * 0.75, 6) : 1.1 + 0.9 * vnoise(t * 0.08 + p1, side) + (t < 14 ? (14 - t) * 0.25 : 0);
        branch.push({ x, z, hw, ford: onRoad });
      }
      if (side < 0) pts.push(...branch.reverse());
      else pts.push(...branch.slice(1));
    }
    out.push(pts);
  }
  return out;
}

/** distance from (x, z) to the nearest stream centreline minus its half-width (negative = in the water) */
export function streamGap(stream: StreamPoint[][], x: number, z: number) {
  let best = Infinity;
  for (const line of stream)
    for (const p of line) {
      const d = Math.hypot(x - p.x, z - p.z) - p.hw;
      if (d < best) best = d;
    }
  return best;
}

/** Positions off the road (past the physics wall), out of the stream, Poisson-ish via a 4 m occupancy grid. */
export function spots(w: World, stream: StreamPoint[][], seed: number, count: number, latMin: number, latMax: number, minGap: number, taken: Map<number, number[]>): Spot[] {
  const rng = mulberry32(seed);
  const out: Spot[] = [];
  const key = (x: number, z: number) => Math.floor(x / 4) * 65536 + Math.floor(z / 4);
  const free = (x: number, z: number, gap: number) => {
    for (let a = -1; a <= 1; a++)
      for (let b = -1; b <= 1; b++) {
        const arr = taken.get(key(x + a * 4, z + b * 4));
        if (!arr) continue;
        for (let i = 0; i < arr.length; i += 3) if (Math.hypot(arr[i]! - x, arr[i + 1]! - z) < Math.max(gap, arr[i + 2]!)) return false;
      }
    return true;
  };
  for (let g = 0; g < count * 8 && out.length < count; g++) {
    const s = w.samples[Math.floor(rng() * w.samples.length)]!;
    const side = rng() < 0.5 ? -1 : 1;
    const u = rng();
    const lat = side * (w.halfWidth + latMin + (latMax - latMin) * u * u * 0.6 + (latMax - latMin) * u * 0.4);
    const x = s.x + s.lx * lat + s.tx * (rng() - 0.5) * 2;
    const z = s.z + s.lz * lat + s.tz * (rng() - 0.5) * 2;
    if (projectGeom(w, x, z).dist < w.halfWidth + latMin) continue;
    if (streamGap(stream, x, z) < 1.2) continue;
    if (!free(x, z, minGap)) continue;
    const k = key(x, z);
    const arr = taken.get(k);
    if (arr) arr.push(x, z, minGap);
    else taken.set(k, [x, z, minGap]);
    out.push({ x, z, r: rng() });
  }
  return out;
}

/**
 * The conifer stand: tall firs (bare bark trunk 15-27 m, crown on the upper ~half), young firs (4-12 m) and saplings
 * (1.2-3.8 m), denser near the road edge. `variant` picks one of the two crown shapes.
 */
export function layoutTrees(w: World, stream: StreamPoint[][]): Tree[] {
  const taken = new Map<number, number[]>();
  const tall = spots(w, stream, 101, 2600, 2.6, 60, 3.4, taken);
  const young = spots(w, stream, 202, 2400, 2.2, 45, 2.6, taken);
  const sap = spots(w, stream, 303, 900, 1.8, 14, 1.6, taken);
  const rng = mulberry32(404);
  const tint = (k: number): [number, number, number] => [0.78 + 0.3 * k, 0.8 + 0.28 * k, 0.72 + 0.26 * rng()];
  const out: Tree[] = [];
  for (const t of tall) {
    const variant = t.r < 0.55 ? 0 : 1;
    const H = 15 + rng() * 12;
    const trunk = { h: H * 0.8, r: 0.17 + rng() * 0.2, ry: rng() * 6, tiltX: 0, tiltZ: 0 };
    const crownH = H * (0.42 + rng() * 0.12);
    out.push({ kind: "tall", x: t.x, z: t.z, variant, crownY: H - crownH, crownH, ry: rng() * 6.28, tint: tint(rng()), trunk });
  }
  for (const t of young) {
    const variant = t.r < 0.5 ? 0 : 1;
    const H = 4 + rng() * 8;
    out.push({ kind: "young", x: t.x, z: t.z, variant, crownY: -0.1, crownH: H, ry: rng() * 6.28, tint: tint(rng()) });
  }
  for (const t of sap) {
    const variant = t.r < 0.5 ? 0 : 1;
    const H = 1.2 + rng() * 2.6;
    out.push({ kind: "sap", x: t.x, z: t.z, variant, crownY: -0.05, crownH: H, ry: rng() * 6.28, tint: tint(rng()) });
  }
  // trunk lean, drawn in the same order as the trunks
  for (const t of out) {
    if (!t.trunk) continue;
    t.trunk.tiltX = (rng() - 0.5) * 0.04;
    t.trunk.tiltZ = (rng() - 0.5) * 0.04;
  }
  return out;
}

export type ModelSizes = { logA: { x: number; y: number; z: number } | null; rockParts: { y: number }[]; branchParts: number };
export type ModelLayout = Record<string, LayoutPlace[][]>; // model name -> per part instance list

/** Fallen logs, the two physics logs (exact footprint), stumps, mossy rocks and dead branches. */
export function layoutModels(w: World, stream: StreamPoint[][], heightAt: (x: number, z: number) => number, sizes: ModelSizes): ModelLayout {
  const rng = mulberry32(505);
  const taken = new Map<number, number[]>();
  const out: ModelLayout = {};
  const put = (name: string, part: number, places: LayoutPlace[]) => {
    (out[name] ??= [])[part] = places;
  };
  // the two physics logs (hazard kind "log": radius r, half-length span, long axis = yaw), same footprint as the
  // default look's cylinders, drawn with the scanned trunk
  const logA = sizes.logA;
  if (logA) {
    const phys: LayoutPlace[] = [];
    for (const h of w.hazards) {
      if (h.kind !== "log") continue;
      const len = (h.span ?? 1.2) * 2;
      phys.push({ x: h.x, z: h.z, yOff: heightAt(h.x, h.z) - 0.04, exact: true, s: 1, wide: len / logA.x, flat: (h.radius * 2.1) / logA.y, deep: (h.radius * 2.1) / logA.z, ry: h.yaw ?? 0 });
    }
    put("dead_tree_trunk_phys", 0, phys);
  }
  // fallen logs along the verge, mostly parallel to the road, some angled into the stand
  for (const [name, count, scale] of [["dead_tree_trunk", 70, [1.0, 1.9]], ["dead_tree_trunk_02", 45, [0.9, 1.6]]] as const) {
    const places: LayoutPlace[] = [];
    for (const s of spots(w, stream, name.length * 31 + 7, count, 1.9, 16, 3.5, taken)) {
      const q = projectGeom(w, s.x, s.z);
      const yaw = Math.atan2(q.tz, q.tx);
      const ang = rng() < 0.6 ? (rng() - 0.5) * 0.5 : (rng() - 0.5) * 2.6;
      const k = scale[0] + rng() * (scale[1] - scale[0]);
      places.push({ x: s.x, z: s.z, yOff: -0.06 * k, s: k, ry: -yaw + ang + (rng() < 0.5 ? Math.PI : 0) });
    }
    put(name, 0, places);
  }
  // stumps
  {
    const places: LayoutPlace[] = [];
    for (const s of spots(w, stream, 606, 60, 2.0, 22, 3, taken)) places.push({ x: s.x, z: s.z, yOff: -0.05, s: 0.7 + rng() * 0.6, ry: rng() * 6.28 });
    put("tree_stump_01", 0, places);
  }
  // mossy rocks: clusters on the stony floor patches (same mask as the shader) plus some along the stream banks
  const rocks = sizes.rockParts;
  if (rocks.length) {
    const per: LayoutPlace[][] = rocks.map(() => []);
    const cand = spots(w, stream, 707, 900, 1.7, 30, 1.2, taken);
    for (const s of cand) {
      const stony = stoneMask(s.x, s.z);
      const bank = streamGap(stream, s.x, s.z) < 2.5;
      if (stony < 0.3 && !bank && rng() > 0.06) continue;
      const k = rng() < 0.15 ? 0.45 + rng() * 0.5 : 0.12 + rng() * 0.25;
      const i = Math.floor(rng() * rocks.length);
      per[i]!.push({ x: s.x, z: s.z, yOff: -rocks[i]!.y * k * 0.3, s: k, ry: rng() * 6.28, flat: 0.8 + rng() * 0.4 });
    }
    per.forEach((pl, i) => put("rock_moss_set_01", i, pl));
  }
  // dead branches on the verge (flat, < 0.35 m tall), never on the drivable track
  if (sizes.branchParts) {
    const per: LayoutPlace[][] = Array.from({ length: sizes.branchParts }, () => []);
    for (const s of spots(w, stream, 808, 260, 1.0, 12, 1.0, taken)) {
      const i = Math.floor(rng() * sizes.branchParts);
      per[i]!.push({ x: s.x, z: s.z, yOff: -0.03, s: 0.9 + rng() * 1.2, ry: rng() * 6.28 });
    }
    per.forEach((pl, i) => put("dry_branches_medium_01", i, pl));
  }
  return out;
}

/** Undergrowth: the physics bushes (exact), ferns, shrubs (`more` = the second shrub set, when both models exist). */
export function layoutPlants(w: World, stream: StreamPoint[][], heightAt: (x: number, z: number) => number, more: boolean) {
  const rng = mulberry32(909);
  const taken = new Map<number, number[]>();
  const phys: LayoutPlace[] = [];
  for (const h of w.hazards) if (h.kind === "bush") phys.push({ x: h.x, z: h.z, yOff: heightAt(h.x, h.z), exact: true, s: 0.85 + (h.x % 0.3), ry: h.z });
  const ferns: LayoutPlace[] = [];
  for (const s of spots(w, stream, 910, 1400, 1.0, 26, 0.9, taken)) {
    const edge = projectGeom(w, s.x, s.z).dist - w.halfWidth;
    const k = edge < 2 ? 0.8 + rng() * 0.6 : 1.0 + rng() * 1.0;
    const ry = rng() * 6.28;
    const r = 0.75 + 0.3 * rng();
    const g = 0.85 + 0.2 * rng();
    const b = 0.7 + 0.2 * rng();
    ferns.push({ x: s.x, z: s.z, yOff: -0.03, s: k, ry, tint: [r, g, b] });
  }
  const shrubs: LayoutPlace[] = [];
  for (const s of spots(w, stream, 911, 500, 1.7, 30, 1.6, taken)) shrubs.push({ x: s.x, z: s.z, yOff: -0.05, s: 1.0 + rng() * 1.8, ry: rng() * 6.28 });
  const extra: LayoutPlace[] = [];
  if (more) for (const s of spots(w, stream, 912, 300, 1.8, 30, 1.6, taken)) extra.push({ x: s.x, z: s.z, yOff: -0.05, s: 0.9 + rng() * 1.4, ry: rng() * 6.28 });
  return { phys, ferns, shrubs, extra };
}

/**
 * Ford water (woods_v2 only, visual): for each stream, the frame of the road at the physics ford (mid sample, its
 * tangent t and left l), the along-road extent of the ground-2 span (+-6 m, relative to the mid sample), the half-width
 * across the road that the flat water grid covers, and the still-water level that fills the physics dip: the mean height
 * of the dip's rim (lat +-(halfWidth - 0.5)) minus 6 cm, kept 5 cm under the road just outside the span. `flow` = +1 when the stream runs towards +l (its +l end lies
 * lower), else -1. Heights come from the caller's `heightAt`; nothing here changes terrain or physics.
 */
export type FordWater = { x: number; z: number; tx: number; tz: number; lx: number; lz: number; a0: number; a1: number; lat: number; level: number; floor: number; flow: number };
export function fordWaters(w: World, stream: StreamPoint[][], heightAt: (x: number, z: number) => number): FordWater[] {
  const out: FordWater[] = [];
  const n = w.samples.length;
  const spans: [number, number][] = [];
  let start = -1;
  for (let i = 0; i < n; i++) {
    const wet = w.samples[i]!.ground === 2;
    if (wet && start < 0) start = i;
    if (!wet && start >= 0) {
      spans.push([start, i - 1]);
      start = -1;
    }
  }
  if (start >= 0) spans.push([start, n - 1]);
  spans.forEach(([a, b], k) => {
    const mid = w.samples[Math.round((a + b) / 2)]!;
    let rim = 0;
    let cnt = 0;
    let floor = Infinity;
    for (let i = a; i <= b; i++) {
      const s = w.samples[i]!;
      for (const side of [-1, 1]) {
        const l = side * (w.halfWidth - 0.5);
        rim += heightAt(s.x + s.lx * l, s.z + s.lz * l);
        cnt++;
      }
      floor = Math.min(floor, heightAt(s.x, s.z));
    }
    // below the rim and below the road just outside the span, so the water stays inside the dip
    let outside = Infinity;
    for (const i of [a - 3, a - 2, a - 1, b + 1, b + 2, b + 3]) {
      const s = w.samples[(i + n) % n]!;
      outside = Math.min(outside, heightAt(s.x, s.z));
    }
    // the shallow ford (worlds.ts FORD_DIP 0.11) is only ~0.1 m deep, so the old 8 cm minimum depth put the level above
    // the road at the ford ends (ford 2: a sheet on the approach); 5 cm keeps it inside the dip
    const level = Math.max(Math.min(rim / cnt - 0.06, outside - 0.05), floor + 0.05);
    const line = stream[k] ?? [];
    const e0 = line[0];
    const e1 = line[line.length - 1];
    // stream ends: line[0] is the far -l end, the last point the far +l end
    const flow = e0 && e1 && heightAt(e1.x, e1.z) > heightAt(e0.x, e0.z) ? -1 : 1;
    out.push({ x: mid.x, z: mid.z, tx: mid.tx, tz: mid.tz, lx: mid.lx, lz: mid.lz, a0: w.samples[a]!.s - mid.s - 6, a1: w.samples[b]!.s - mid.s + 6, lat: 17, level, floor, flow });
  });
  return out;
}

/**
 * Wet stones along the stream banks and in the shallows (woods_v2, visual only): 3 per centreline step, off the road
 * and past the physics wall (halfWidth + 1.6 m) like every other solid-looking prop. `yOff` sinks them into the ground.
 */
export function layoutPebbles(w: World, stream: StreamPoint[][]): LayoutPlace[] {
  const rng = mulberry32(505);
  const out: LayoutPlace[] = [];
  for (const line of stream)
    for (let i = 0; i < line.length - 1; i++) {
      const p = line[i]!;
      const q = line[i + 1]!;
      const dx = q.x - p.x;
      const dz = q.z - p.z;
      const m = Math.hypot(dx, dz) || 1;
      for (let k = 0; k < 3; k++) {
        const u = rng();
        const side = rng() < 0.5 ? -1 : 1;
        const inBed = rng() < 0.25;
        const off = inBed ? (rng() - 0.5) * 1.2 * p.hw : side * p.hw * (0.75 + rng() * 0.55);
        const x = p.x + dx * u - (dz / m) * off;
        const z = p.z + dz * u + (dx / m) * off;
        const big = rng();
        const s = 0.07 + 0.24 * big * big * big + (inBed ? 0.04 : 0);
        const ry = rng() * Math.PI * 2;
        const flat = 0.45 + rng() * 0.35;
        const wide = 0.8 + rng() * 0.5;
        const g = 0.75 + rng() * 0.35;
        if (projectGeom(w, x, z).dist < w.halfWidth + 1.6) continue;
        out.push({ x, z, yOff: -s * flat * (inBed ? 0.45 : 0.25), s, ry, wide, flat, tint: [g, g * 0.97, g * 0.92] });
      }
    }
  return out;
}
