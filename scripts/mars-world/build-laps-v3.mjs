#!/usr/bin/env node
// Join gpu_jobs/mars-three/out/trace_v3.json (SETUP=v3 controls, 10 Hz, warm start at 6 m/s) with the results in
// out/manifest.json into the file the viewer loads on Hellas:
//   public/traces/hellas-laps.json  { world, setup: "v3", dt, tick, road_h_interp: true,
//                                    cars: {key: [[steer, throttle, brake, ticks], ...]}, starts: {key: {x, z, yaw, h, s, v}},
//                                    laps: {key: {progress_m, need_m, finished, stop_reason, lap_time_s, route_cmd_mode}} }
// Only the plain v3 laps are kept: keys ending in _openscene_v3 or _nusc3s_v3 (diagnostic variants such as _toad, _gov,
// _egocf, _oracleedges, _diag, _straight_ and the _rep2 repeat do not end that way). Numbers are copied, not computed.
//   node scripts/mars-world/build-laps-v3.mjs [outDir] [outFile]
import { readFileSync, writeFileSync } from "node:fs";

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
const first = Object.values(trace.cars)[0];
writeFileSync(dest, JSON.stringify({ world: trace.world, setup: "v3", dt: first.row_dt, tick: first.tick, road_h_interp: true, cars, starts, laps }));
console.log(`${dest}: ${Object.keys(cars).length} plain v3 laps, ${Object.keys(laps).length} with results; skipped ${skipped.length}: ${skipped.join(", ")}${missing.length ? `; no manifest entry for ${missing.join(", ")}` : ""}`);
