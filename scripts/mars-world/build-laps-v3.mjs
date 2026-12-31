#!/usr/bin/env node
// Join gpu_jobs/mars-three/out/trace_v3.json (SETUP=v3 controls, 10 Hz, warm start at 6 m/s) with the results in
// out/manifest.json into the file the viewer loads on Hellas:
//   public/traces/hellas-laps.json  { world, setup: "v3", dt, tick, road_h_interp: true,
//                                    cars: {key: [[steer, throttle, brake, ticks], ...]}, starts: {key: {x, z, yaw, h, s, v}},
//                                    laps: {key: {progress_m, need_m, finished, stop_reason, lap_time_s, route_cmd_mode}} }
// Only the plain v3 laps are kept: keys ending in _openscene_v3 or _nusc3s_v3 (diagnostic variants such as _toad, _gov,
// _egocf, _oracleedges, _diag, _straight_ and the _rep2 repeat do not end that way). Numbers are copied, not computed.
//   node scripts/mars-world/build-laps-v3.mjs [outDir] [outFile]
import { readFileSync, writeFileSync, readdirSync } from "node:fs";

const dir = process.argv[2] ?? "gpu_jobs/mars-three/out";
const dest = process.argv[3] ?? "public/traces/hellas-laps.json";
const trace = JSON.parse(readFileSync(`${dir}/trace_v3.json`, "utf8"));
const manifest = JSON.parse(readFileSync(`${dir}/manifest.json`, "utf8"));
const rovers = manifest.rovers ?? {};
if (trace.setup !== "v3") throw new Error(`trace_v3.json setup is ${trace.setup}, not v3`);
const PLAIN = /_(openscene|nusc3s)_v3$/;
const KEEP = ["progress_m", "need_m", "finished", "stop_reason", "lap_time_s", "route_cmd_mode"];
const cars = {}, starts = {}, laps = {}, skipped = [], missing = [];
for (const [key, car] of Object.entries(trace.cars)) {
  if (!PLAIN.test(key)) {
    skipped.push(key);
    continue;
  }
  cars[key] = car.controls.map((r) => [r[0], r[1], r[2], r[3]]);
  starts[key] = { x: car.start.x, z: car.start.z, yaw: car.start.yaw, h: car.start.h, s: car.start.s, v: car.start.v };
  const row = rovers[key];
  if (!row) {
    missing.push(key);
    continue;
  }
  laps[key] = Object.fromEntries(KEEP.filter((k) => k in row).map((k) => [k, row[k]]));
}
const full = new Map();
for (const name of readdirSync(dir).sort()) {
  const match = /^mars_(.+)\.json$/.exec(name);
  if (!match || !PLAIN.test(match[1])) continue;
  const lap = JSON.parse(readFileSync(`${dir}/${name}`, "utf8"));
  if (lap.setup !== "v3" || (lap.world && lap.world !== trace.world)) {
    throw new Error(`${dir}/${name} is not a SETUP=v3 lap on ${trace.world}`);
  }
  full.set(match[1], lap);
}
const rounded = (v) => (typeof v === "number" ? Math.round(v * 1000) / 1000 : v);
const fromFull = (lap) => Object.fromEntries(KEEP.filter((k) => k in lap).map((k) => [k, rounded(lap[k])]));

const first = Object.values(trace.cars)[0];
const recovered = [];
for (const [key, lap] of full) {
  if (cars[key]) {
    if (!laps[key]) {
      laps[key] = fromFull(lap);
      missing.splice(missing.indexOf(key), 1);
    }
    continue;
  }
  if (lap.dt !== first.row_dt) throw new Error(`${key}: dt ${lap.dt} differs from ${first.row_dt}`);
  const controls = [];
  for (const row of lap.steps) {
    row.controls.forEach((c, i) => {
      const ticks = (i + 1 < row.controls.length ? row.controls[i + 1].tick : row.ticks) - c.tick;
      controls.push([c.applied[0], c.applied[1], c.applied[2], ticks]);
    });
  }
  cars[key] = controls;
  const { x, z, yaw, h, s } = lap.spawn;
  starts[key] = { x, z, yaw, h, s, v: lap.start_v };
  laps[key] = rovers[key]
    ? Object.fromEntries(KEEP.filter((k) => k in rovers[key]).map((k) => [k, rovers[key][k]]))
    : fromFull(lap);
  recovered.push(key);
}
writeFileSync(dest, JSON.stringify({ world: trace.world, setup: "v3", dt: first.row_dt, tick: first.tick, road_h_interp: true, cars, starts, laps }));
console.log(`${recovered.length} plain v3 laps added from out/mars_<key>.json: ${recovered.join(", ")}`);
console.log(`${dest}: ${Object.keys(cars).length} plain v3 laps, ${Object.keys(laps).length} with results; skipped ${skipped.length}: ${skipped.join(", ")}${missing.length ? `; no manifest entry for ${missing.join(", ")}` : ""}`);
