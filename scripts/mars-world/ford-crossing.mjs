// Underwood river ford crossing check (physics only, no rendering).
// Run from the repo root:
//   node --experimental-strip-types --import ./scripts/mars-world/register.mjs scripts/mars-world/ford-crossing.mjs
// Drives one car (plant.ts stepCar + resolveSolids) along the centreline, and at lat -2.1 / +2.1 m, through both
// ground-2 fords with a centre-following steer, in three modes:
//   lap   - full throttle from 30 m before the ford (normal lap speed at the ford, ~9-10 m/s)
//   slow  - crawls at ~0.6 m/s, then full throttle from 6 m before the ford
//   crawl - crawls at ~0.6 m/s up to the ford lip, then full throttle
// Prints the speed at the ford entry (vIn), the lowest speed from 2 m before the ford to 12 m past its end (vMin),
// and whether the car got through. Exit code 1 if a centreline run does not cross.
import { buildWorld, projectGeom } from "../../src/range/worlds.ts";
import { spawnRover, stepCar, resolveSolids } from "../../src/range/plant.ts";

const DT = 1 / 60;
const w = buildWorld("underwood");
const spans = [];
let st = -1;
w.samples.forEach((s, i) => {
  const wet = s.ground === 2;
  if (wet && st < 0) st = i;
  if (!wet && st >= 0) {
    spans.push([st, i - 1]);
    st = -1;
  }
});

function contS(x, z) {
  const q = projectGeom(w, x, z);
  const s = w.samples[q.index];
  return q.s + (x - s.x) * q.tx + (z - s.z) * q.tz;
}

function run(ford, mode, lat) {
  const [a, b] = spans[ford];
  const sA = w.samples[a].s;
  const sEnd = w.samples[b].s + 12;
  const car = spawnRover(w, "djepa");
  const smp = w.samples[a - 15];
  car.x = smp.x + smp.lx * lat;
  car.z = smp.z + smp.lz * lat;
  car.yaw = Math.atan2(-smp.tx, -smp.tz);
  let vIn = null;
  let vMin = Infinity;
  let s = contS(car.x, car.z);
  let t = 0;
  for (let k = 0; k < 60 * 120; k++) {
    const q = projectGeom(w, car.x, car.z);
    const err = q.lateral - lat;
    const head = Math.atan2(-q.tx, -q.tz);
    let dyaw = car.yaw - head;
    while (dyaw > Math.PI) dyaw -= 2 * Math.PI;
    while (dyaw < -Math.PI) dyaw += 2 * Math.PI;
    const steer = Math.max(-1, Math.min(1, -(0.6 * err + 2.5 * dyaw)));
    let thr = 1;
    if (mode === "slow" && s < sA - 6) thr = car.v < 0.6 ? 0.3 : 0;
    if (mode === "crawl" && s < sA - 1) thr = car.v < 0.6 ? 0.3 : 0;
    stepCar(car, w, { steer, throttle: thr, brake: 0 }, DT, false);
    resolveSolids(car, w, []);
    t += DT;
    s = contS(car.x, car.z);
    if (vIn === null && s >= sA - 2) vIn = car.v;
    if (s >= sA - 2 && s <= sEnd) vMin = Math.min(vMin, car.v);
    if (s >= sEnd) break;
  }
  return { vIn, vMin, crossed: s >= sEnd, t };
}

let ok = true;
const only = process.argv[2]; // optional: "centre" = lat 0 only
for (let f = 0; f < spans.length; f++) {
  for (const mode of ["lap", "slow", "crawl"]) {
    for (const lat of only === "centre" ? [0] : [0, -2.1, 2.1]) {
      const r = run(f, mode, lat);
      if (lat === 0 && !r.crossed) ok = false;
      console.log(
        `ford ${f + 1} ${mode.padEnd(5)} lat ${String(lat).padStart(4)}  vIn ${(r.vIn ?? NaN).toFixed(2)} m/s  ` +
          `vMin ${r.vMin.toFixed(2)} m/s  ${r.crossed ? "crossed" : "STUCK"}  t ${r.t.toFixed(1)} s`,
      );
    }
  }
}
process.exit(ok ? 0 : 1);
