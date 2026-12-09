// Replay a trace.json through the viewer's own simulation (simulate.ts tick at 1/60 s, all cars) and print each
// Mars rover's pose at every trace step. Used to check that infer.py MODE=mars poses match what the viewer shows.
//   node --experimental-strip-types --import ./scripts/mars-world/register.mjs scripts/mars-world/replay.ts \
//     gpu_jobs/mars-three/out/trace.json
import { readFileSync } from "node:fs";
import { attachTrace, createRace, parseTrace, tick } from "../../src/range/simulate.ts";

const file = process.argv[2] ?? "gpu_jobs/mars-three/out/trace.json";
const parsed = parseTrace(JSON.parse(readFileSync(file, "utf8")), "hellas");
if (!parsed.trace) throw new Error(parsed.note);
const race = createRace("hellas");
attachTrace(race, parsed.trace, parsed.note);
const dt = parsed.trace.dt;
const steps = Math.max(...Object.values(parsed.trace.cars).map((r) => r!.length));
const out: Record<string, { step: number; x: number; z: number; yaw: number; v: number }[]> = {};
let k = 0;
while (k < steps) {
  tick(race, 1 / 60, null);
  if (Math.floor(race.time / dt) > k) {
    for (const car of race.cars) {
      (out[car.id] ??= []).push({ step: k, x: +car.x.toFixed(3), z: +car.z.toFixed(3), yaw: +car.yaw.toFixed(4), v: +car.v.toFixed(3) });
    }
    k++;
  }
}
console.log(JSON.stringify(out));
