#!/usr/bin/env node
// Join gpu_jobs/mars-three/out/trace.json (actions) with out/manifest.json (results) into one file the viewer loads:
//   public/traces/hellas-laps.json  { world, dt, cars: {key: [[steer, throttle, brake], ...]}, laps: {key: {progress_m, ...}} }
// Nothing is computed here: the numbers are copied from the manifest. A key with no manifest entry gets no `laps` entry.
//   node scripts/mars-world/build-laps.mjs [outDir] [outFile]
import { readFileSync, writeFileSync } from "node:fs";

const dir = process.argv[2] ?? "gpu_jobs/mars-three/out";
const dest = process.argv[3] ?? "public/traces/hellas-laps.json";
const trace = JSON.parse(readFileSync(`${dir}/trace.json`, "utf8"));
const manifest = JSON.parse(readFileSync(`${dir}/manifest.json`, "utf8"));
const rovers = manifest.rovers ?? {};
const KEEP = ["progress_m", "need_m", "finished", "stop_reason", "lap_time_s", "route_cmd_mode"];
const laps = {};
const missing = [];
for (const key of Object.keys(trace.cars)) {
  const row = rovers[key];
  if (!row) {
    missing.push(key);
    continue;
  }
  laps[key] = Object.fromEntries(KEEP.filter((k) => k in row).map((k) => [k, row[k]]));
}
writeFileSync(dest, JSON.stringify({ world: trace.world, dt: trace.dt, cars: trace.cars, laps }));
console.log(`${dest}: ${Object.keys(trace.cars).length} laps, ${Object.keys(laps).length} with results${missing.length ? `, no manifest entry for ${missing.join(", ")}` : ""}`);
