// Bake a world exactly as the viewer builds it, for the headless renderer in gpu_jobs/mars-three.
// Run from the repo root:
//   node --experimental-strip-types --import ./scripts/mars-world/register.mjs scripts/mars-world/export.ts [hellas|underwood]
// Writes gpu_jobs/mars-three/mars/<world>.json (default hellas; also underwood, moon, europa). Re-run whenever src/range/worlds.ts, plant.ts or view.ts
// change (underwood also: woods-layout.ts); infer.py refuses to run if the source hashes recorded in the file no longer
// match. underwood.json also carries the woods_v2 forest layout (woods-layout.ts) for woods_scene.py.
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { buildWorld, heightAt, projectGeom } from "../../src/range/worlds.ts";
import { resolveSolids, spawnCars, stepCar, type Car } from "../../src/range/plant.ts";
import { fordWaters, layoutModels, layoutPebbles, layoutPlants, layoutTrees, traceStreams } from "../../src/range/woods-layout.ts";

const worldId = (process.argv[2] ?? "hellas") as "hellas" | "underwood" | "moon" | "europa" | "titan" | "venus" | "hillclimb";
if (!["hellas", "underwood", "moon", "europa", "titan", "venus", "hillclimb"].includes(worldId)) throw new Error(`world must be hellas, underwood, moon, europa, titan or venus, not ${worldId}`);
const space = worldId === "moon" || worldId === "europa" || worldId === "titan" || worldId === "venus" || worldId === "hillclimb";
const world = buildWorld(worldId);

function mulberry32(seed: number) {
  // copy of worlds.ts / view.ts mulberry32 (not exported)
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

type Prop = { kind: string; x: number; y: number; z: number; rx: number; ry: number; rz: number; color: [number, number, number] };
const props: Prop[] = [];

if (worldId === "hellas") {
// view.ts addHills (hellas): rock geometry baked to max-dim 1, base at y; scale (s*wide, s*flat, s*deep).
{
  let cx = 0;
  let cz = 0;
  for (const s of world.samples) {
    cx += s.x;
    cz += s.z;
  }
  cx /= world.samples.length;
  cz /= world.samples.length;
  let far = 0;
  for (const s of world.samples) far = Math.max(far, Math.hypot(s.x - cx, s.z - cz));
  const rng = mulberry32(3);
  for (let i = 0; i < 7; i++) {
    const size = 12 + rng() * 10;
    const dist = far + world.halfWidth + 18 + size * 0.65;
    const ang = (i / 7) * Math.PI * 2 + rng() * 0.3;
    const x = cx + Math.cos(ang) * dist;
    const z = cz + Math.sin(ang) * dist;
    const y = heightAt(world, x, z);
    for (let k = 0; k < 4; k++) {
      const spin = rng() * Math.PI * 2;
      const rad = k === 0 ? 0 : size * (0.22 + rng() * 0.2);
      const px = x + Math.cos(spin) * rad;
      const pz = z + Math.sin(spin) * rad;
      const py = y - size * 0.32;
      const s = size * (k === 0 ? 1 : 0.62 + rng() * 0.28);
      rng(); // ry
      const flat = 0.8 + rng() * 0.35;
      const wide = 0.85 + rng() * 0.4;
      const deep = 0.85 + rng() * 0.4;
      props.push({ kind: "hill", x: px, y: py, z: pz, rx: 0.5 * s * wide, ry: 0.5 * s * flat, rz: 0.5 * s * deep, color: [0.2, 0.11, 0.08] });
    }
  }
}

// view.ts dress(): photo-stones on the stone hazards (size radius*2, flat 0.65) and 80 scattered rocks.
for (const h of world.hazards) {
  if (h.kind !== "stone") continue;
  const s = h.radius * 2;
  props.push({ kind: "stone", x: h.x, y: heightAt(world, h.x, h.z), z: h.z, rx: 0.5 * s, ry: 0.5 * s * 0.65, rz: 0.5 * s, color: [0.14, 0.08, 0.06] });
}
{
  const rng = mulberry32(19);
  for (let i = 0; i < 80; i++) {
    const s = world.samples[Math.floor(rng() * world.samples.length)]!;
    const side = rng() < 0.5 ? -1 : 1;
    const lat = side * (world.halfWidth + 2 + rng() * 22);
    const x = s.x + s.lx * lat + s.tx * (rng() - 0.5) * 4;
    const z = s.z + s.lz * lat + s.tz * (rng() - 0.5) * 4;
    if (projectGeom(world, x, z).dist < world.halfWidth + 1.6) continue;
    const scale = 0.7 + rng() * 1.8;
    const y = heightAt(world, x, z) - scale * 0.3;
    rng(); // ry
    const flat = 0.75 + rng() * 0.4;
    const wide = 0.85 + rng() * 0.4;
    const deep = 0.85 + rng() * 0.4;
    props.push({ kind: "rock", x, y, z, rx: 0.5 * scale * wide, ry: 0.5 * scale * flat, rz: 0.5 * scale * deep, color: [0.18, 0.1, 0.075] });
  }
}
// view.ts addRegolith: dodecahedron r=1 scaled, centred at y + sc*0.28.
{
  const rng = mulberry32(19);
  const count = 380;
  let n = 0;
  for (let i = 0; i < count * 5 && n < count; i++) {
    const s = world.samples[Math.floor(rng() * world.samples.length)]!;
    const side = rng() < 0.5 ? -1 : 1;
    const lat = side * (world.halfWidth + 1.2 + rng() * 26);
    const x = s.x + s.lx * lat + s.tx * (rng() - 0.5) * 8;
    const z = s.z + s.lz * lat + s.tz * (rng() - 0.5) * 8;
    const q = projectGeom(world, x, z);
    if (q.dist < world.halfWidth + 0.6) continue;
    const sc = 0.12 + rng() * (rng() < 0.08 ? 1.1 : 0.42);
    const y = heightAt(world, x, z);
    const rx = sc * (0.75 + rng() * 0.5);
    const ry = sc * (0.32 + rng() * 0.45);
    const rz = sc * (0.7 + rng() * 0.4);
    rng();
    rng();
    rng();
    const g = 0.16 + rng() * 0.14;
    props.push({ kind: "regolith", x, y: y + sc * 0.28, z, rx, ry, rz, color: [g + 0.08, g * 0.55, g * 0.38] });
    n++;
  }
}
}

// moon / europa: the stone hazards as LiDAR stand-ins (space.ts draws them with the scanned rock mesh, flat 0.7)
if (space) {
  for (const h of world.hazards) {
    if (h.kind !== "stone") continue;
    const s = h.radius * 2;
    props.push({ kind: "stone", x: h.x, y: heightAt(world, h.x, h.z), z: h.z, rx: 0.5 * s, ry: 0.5 * s * 0.7, rz: 0.5 * s, color: [0.12, 0.115, 0.105] });
  }
}

const r = (v: number) => Number(v.toPrecision(15));

// Reference values so the Python port can prove it matches this code.
const checkRng = mulberry32(1234);
const heights: [number, number, number, number, number][] = [];
for (let i = 0; i < 400; i++) {
  const s = world.samples[Math.floor(checkRng() * world.samples.length)]!;
  const lat = (checkRng() - 0.5) * 60;
  const x = s.x + s.lx * lat;
  const z = s.z + s.lz * lat;
  const q = projectGeom(world, x, z);
  heights.push([x, z, heightAt(world, x, z), q.index, q.lateral]);
}
const plantRuns: { id: string; start: Car; cmds: [number, number, number][]; states: number[][] }[] = [];
for (const car of spawnCars(world)) {
  const start = { ...car };
  const cmds: [number, number, number][] = [];
  const states: number[][] = [];
  for (let k = 0; k < 24; k++) {
    const cmd: [number, number, number] = [Math.sin(k * 0.7) * 0.8, k < 14 ? 0.9 : 0.2, k >= 18 ? 0.6 : 0];
    cmds.push(cmd);
    for (let t = 0; t < 30; t++) {
      stepCar(car, world, { steer: cmd[0], throttle: cmd[1], brake: cmd[2] }, 1 / 60, false);
      resolveSolids(car, world, []);
    }
    states.push([car.x, car.z, car.yaw, car.v, car.h, car.pitch, car.roll, car.wheel, car.slip]);
  }
  plantRuns.push({ id: car.id, start, cmds, states });
}

/** Part sizes (bounding box, metres) of a woods_v2 glb, in three.js scene-traversal order (one mesh per node here). */
function glbParts(name: string) {
  const b = readFileSync(new URL(`../../public/assets/woods/models/${name}.glb`, import.meta.url));
  const j = JSON.parse(b.subarray(20, 20 + b.readUInt32LE(12)).toString("utf8"));
  const out: { min: number[]; max: number[] }[] = [];
  const visit = (n: number) => {
    const node = j.nodes[n];
    if (node.mesh !== undefined)
      for (const pr of j.meshes[node.mesh].primitives) {
        const a = j.accessors[pr.attributes.POSITION];
        out.push({ min: a.min, max: a.max });
      }
    for (const c of node.children ?? []) visit(c);
  };
  for (const n of j.scenes[j.scene ?? 0].nodes) visit(n);
  return out;
}

let woods: unknown = undefined;
if (worldId === "underwood") {
  const stream = traceStreams(world);
  const names = ["dead_tree_trunk", "dead_tree_trunk_02", "tree_stump_01", "rock_moss_set_01", "dry_branches_medium_01"];
  const parts = Object.fromEntries(names.map((n) => [n, glbParts(n)]));
  const size = (p: { min: number[]; max: number[] }) => ({ x: p.max[0]! - p.min[0]!, y: p.max[1]! - p.min[1]!, z: p.max[2]! - p.min[2]! });
  const H = (x: number, z: number) => heightAt(world, x, z);
  const round = (v: unknown): unknown =>
    typeof v === "number" ? Number(v.toFixed(4)) : Array.isArray(v) ? v.map(round) : v && typeof v === "object" ? Object.fromEntries(Object.entries(v).map(([k, x]) => [k, round(x)])) : v;
  woods = round({
    note: "woods_v2 layout (src/range/woods-layout.ts), the same calls woods.ts makes. y = caller's ground + yOff (exact: y = yOff).",
    streams: stream.map((line) => line.map((p) => [r(p.x), r(p.z), r(p.hw), p.ford ? 1 : 0])),
    trees: layoutTrees(world, stream),
    models: layoutModels(world, stream, H, {
      logA: size(parts.dead_tree_trunk![0]!),
      rockParts: parts.rock_moss_set_01!.map((p) => ({ y: size(p).y })),
      branchParts: parts.dry_branches_medium_01!.length,
    }),
    modelParts: parts,
    plants: layoutPlants(world, stream, H, true),
    // river (visual only): still-water level and road frame per ford, wet stones along the banks
    fords: fordWaters(world, stream, H),
    pebbles: layoutPebbles(world, stream),
  });
}

const hash = (p: string) => createHash("sha256").update(readFileSync(new URL(p, import.meta.url))).digest("hex");
const out = {
  note: "Generated by scripts/mars-world/export.ts from src/range. Do not edit by hand.",
  sources: {
    "src/range/worlds.ts": hash("../../src/range/worlds.ts"),
    "src/range/plant.ts": hash("../../src/range/plant.ts"),
    "src/range/view.ts": hash("../../src/range/view.ts"),
    ...(worldId === "underwood" ? { "src/range/woods-layout.ts": hash("../../src/range/woods-layout.ts") } : {}),
    ...(space ? { "src/range/space.ts": hash("../../src/range/space.ts") } : {}),
  },
  world: {
    id: world.id, g: world.g, muRoad: world.muRoad, muOff: world.muOff, halfWidth: world.halfWidth,
    shoulder: world.shoulder, length: world.length, horizon: world.horizon, zenith: world.zenith, sun: world.sun,
    sunColor: world.sunColor, fog: world.fog, exposure: world.exposure, berm: world.berm, curbs: world.curbs,
    wall: world.wall, grade: world.grade, detail: world.detail,
    ...(space ? { vehicle: world.vehicle, sky: world.sky, place: world.place, name: world.name, ...(world.roadHInterp ? { roadHInterp: true } : {}) } : {}),
  },
  samples: Object.fromEntries(
    (["x", "z", "s", "tx", "tz", "lx", "lz", "roadH", "pit", "pitSide", "roughness", "ground"] as const).map((k) => [
      k,
      world.samples.map((s) => r(s[k])),
    ]),
  ),
  hazards: world.hazards,
  ...(space ? { relief: world.relief } : {}),
  spawn: spawnCars(world).map((c) => ({ id: c.id, x: c.x, z: c.z, yaw: c.yaw, h: c.h, pitch: c.pitch, roll: c.roll })),
  props,
  check: { heights, plant: plantRuns },
  ...(woods ? { woods } : {}),
};
mkdirSync(new URL("../../gpu_jobs/mars-three/mars/", import.meta.url), { recursive: true });
writeFileSync(new URL(`../../gpu_jobs/mars-three/mars/${worldId}.json`, import.meta.url), JSON.stringify(out) + "\n");
console.log(`samples ${world.samples.length}, hazards ${world.hazards.length}, props ${props.length}, length ${world.length.toFixed(1)}`);
