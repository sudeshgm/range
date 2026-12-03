import { writeFileSync } from "node:fs";
import { spawnCars, stepCar, updateProgress, type Car } from "../src/range/plant";
import { scriptedAct } from "../src/range/policies";
import { CAM_H, CAM_W, embedInstruction, LANG, senseFrame } from "../src/range/sense";
import { backward, createNet, forward, zeroGrad, type Grad } from "../src/range/vla-net";
import type { DriverId } from "../src/range/types";
import { buildWorld, heightAt, type World } from "../src/range/worlds";

const AVOID = "stay on the road avoid holes";
const FAST = "drive fast take the inside";

function pose(car: Car, world: World, s: number, lat: number, speed: number) {
  const length = world.length;
  const target = ((s % length) + length) % length;
  let best = 0;
  let bd = 1e9;
  for (let i = 0; i < world.samples.length; i++) {
    const ds = Math.abs(world.samples[i]!.s - target);
    const wrap = Math.min(ds, Math.abs(ds - length));
    if (wrap < bd) {
      bd = wrap;
      best = i;
    }
  }
  const p = world.samples[best]!;
  car.x = p.x + p.lx * lat;
  car.z = p.z + p.lz * lat;
  car.yaw = Math.atan2(-p.tx, -p.tz);
  car.v = speed;
  car.h = heightAt(world, car.x, car.z);
  car.prevH = car.h;
  car.prevS = p.s;
  car.wheel = 0;
  car.throttle = 0.4;
  car.brake = 0;
  car.pitch = 0;
  car.roll = 0;
  car.slip = 0;
  car.surprise = 0;
  car.traveled = 0;
  car.finished = null;
  car.onRoad = true;
}

type Sample = { img: Float32Array; lang: Float64Array; y: [number, number, number] };

function collect(world: World, teacher: DriverId, phrase: string, starts: { s: number; lat: number; v: number; steps: number }[]) {
  const lang = embedInstruction(phrase);
  const out: Sample[] = [];
  const [car] = spawnCars(world);
  if (!car) return out;
  const dt = 1 / 60;
  for (const start of starts) {
    pose(car, world, start.s, start.lat, start.v);
    let time = 0;
    for (let step = 0; step < start.steps; step++) {
      const ghost = { ...car, id: teacher };
      const cmd = scriptedAct(ghost, world, dt);
      if (step % 6 === 0) {
        const img = new Float32Array(CAM_W * CAM_H * 3);
        senseFrame(car, world, img);
        out.push({ img, lang, y: [cmd.steer, cmd.throttle, cmd.brake] });
      }
      stepCar(car, world, cmd, dt, false);
      updateProgress(car, world, time);
      time += dt;
      if (car.finished != null) break;
    }
  }
  return out;
}

function writeNet(net: Grad) {
  const fmt = (a: ArrayLike<number>) => Array.from(a, (x) => (Math.round(x * 1e6) / 1e6).toString()).join(",");
  const body = `import type { Net } from "./vla-net";

export const WEIGHTS: Net = {
  c1w: [${fmt(net.c1w)}],
  c1b: [${fmt(net.c1b)}],
  c2w: [${fmt(net.c2w)}],
  c2b: [${fmt(net.c2b)}],
  fcw: [${fmt(net.fcw)}],
  fcb: [${fmt(net.fcb)}],
  ow: [${fmt(net.ow)}],
  ob: [${fmt(net.ob)}],
};
`;
  writeFileSync("/workspace/src/range/vla-weights.ts", body);
}

function checkGrad(net: Grad) {
  const img = new Float32Array(CAM_W * CAM_H * 3);
  for (let i = 0; i < img.length; i++) img[i] = ((i * 17) % 100) / 100;
  const lang = embedInstruction(AVOID);
  const target = { steer: 0.25, throttle: 0.7, brake: 0.1 };
  const fwd = forward(net, img, lang);
  const grad = zeroGrad();
  backward(net, img, fwd, target, grad);
  const probe = (arr: ArrayLike<number>, g: Float64Array, index: number) => {
    const eps = 1e-4;
    const base = arr[index] ?? 0;
    (arr as Float64Array)[index] = base + eps;
    const lp = forward(net, img, lang);
    (arr as Float64Array)[index] = base - eps;
    const lm = forward(net, img, lang);
    (arr as Float64Array)[index] = base;
    const loss = (p: typeof lp) =>
      0.5 *
      (1.7 * (p.steer - target.steer) ** 2 +
        (p.throttle - target.throttle) ** 2 +
        (p.brake - target.brake) ** 2);
    const num = (loss(lp) - loss(lm)) / (2 * eps);
    const ana = g[index] ?? 0;
    const denom = Math.max(1e-6, Math.abs(num), Math.abs(ana));
    if (Math.abs(num - ana) / denom > 0.05) {
      throw new Error(`grad mismatch at ${index}: numeric ${num.toFixed(5)} analytic ${ana.toFixed(5)}`);
    }
  };
  probe(net.c1w, grad.c1w, 17);
  probe(net.fcw, grad.fcw, 40);
  probe(net.ow, grad.ow, 3);
  console.log("grad check ok");
}

function adamStep(net: Grad, grad: Grad, m: Grad, v: Grad, t: number, lr: number) {
  const b1 = 0.9;
  const b2 = 0.999;
  const eps = 1e-8;
  const keys = ["c1w", "c1b", "c2w", "c2b", "fcw", "fcb", "ow", "ob"] as const;
  let norm = 0;
  for (const k of keys) for (let i = 0; i < grad[k].length; i++) norm += grad[k][i]! * grad[k][i]!;
  norm = Math.sqrt(norm) || 1;
  const scale = norm > 2 ? 2 / norm : 1;
  for (const k of keys) {
    const p = net[k] as Float64Array;
    const g = grad[k];
    const mm = m[k];
    const vv = v[k];
    for (let i = 0; i < p.length; i++) {
      const gi = (g[i] ?? 0) * scale;
      mm[i] = b1 * (mm[i] ?? 0) + (1 - b1) * gi;
      vv[i] = b2 * (vv[i] ?? 0) + (1 - b2) * gi * gi;
      const mh = (mm[i] ?? 0) / (1 - b1 ** t);
      const vh = (vv[i] ?? 0) / (1 - b2 ** t);
      p[i] = (p[i] ?? 0) - (lr * mh) / (Math.sqrt(vh) + eps) - lr * 1e-5 * (p[i] ?? 0);
      g[i] = 0;
    }
  }
}

function lossOf(net: Grad, batch: Sample[]) {
  let s = 0;
  for (const sample of batch) {
    const f = forward(net, sample.img, sample.lang);
    s += (f.steer - sample.y[0]) ** 2 + (f.throttle - sample.y[1]) ** 2 + (f.brake - sample.y[2]) ** 2;
  }
  return s / Math.max(1, batch.length);
}

const worlds = (["hellas", "underwood", "circuit"] as const).map((id) => buildWorld(id));
const data: Sample[] = [];
const t0 = Date.now();
for (const world of worlds) {
  const pits = world.hazards.filter((h) => h.kind === "pit").slice(0, 4);
  const pitStarts = pits.map((h) => {
    let best = 0;
    let bd = 1e9;
    for (let i = 0; i < world.samples.length; i++) {
      const d = Math.hypot(world.samples[i]!.x - h.x, world.samples[i]!.z - h.z);
      if (d < bd) {
        bd = d;
        best = i;
      }
    }
    const s = world.samples[best]!.s - 22;
    return [
      { s, lat: 0.2, v: 11, steps: 60 * 4 },
      { s, lat: 1.2, v: 8, steps: 60 * 3 },
    ];
  }).flat();
  const cruise = [80, 220, 420, 640, 860].flatMap((s, i) => [
    { s, lat: (i % 2 === 0 ? -1 : 1) * (0.4 + (i % 3) * 0.7), v: 7 + (i % 4) * 2, steps: 60 * 5 },
    { s: s + 30, lat: (i % 2 === 0 ? 1 : -1) * 3.4, v: 9, steps: 60 * 4 },
  ]);
  const starts = [...cruise, ...pitStarts];
  const a = collect(world, "jepa", AVOID, starts);
  const b = collect(world, "apex", FAST, starts);
  data.push(...a, ...b);
  console.log(world.id, "samples", a.length + b.length, "elapsed", ((Date.now() - t0) / 1000).toFixed(1));
}

const net = createNet(7);
checkGrad(net);
const m = zeroGrad();
const v = zeroGrad();
const order = data.map((_, i) => i);
let step = 0;
const epochs = 6;
const batch = 24;
console.log("train", data.length, "samples");
for (let epoch = 0; epoch < epochs; epoch++) {
  for (let i = order.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    const tmp = order[i]!;
    order[i] = order[j]!;
    order[j] = tmp;
  }
  let running = 0;
  let seen = 0;
  for (let i = 0; i < order.length; i += batch) {
    const grad = zeroGrad();
    const n = Math.min(batch, order.length - i);
    for (let k = 0; k < n; k++) {
      const sample = data[order[i + k]!]!;
      const fwd = forward(net, sample.img, sample.lang);
      running += backward(net, sample.img, fwd, { steer: sample.y[0], throttle: sample.y[1], brake: sample.y[2] }, grad);
      seen++;
    }
    for (const key of ["c1w", "c1b", "c2w", "c2b", "fcw", "fcb", "ow", "ob"] as const) {
      for (let t = 0; t < grad[key].length; t++) grad[key][t] = (grad[key][t] ?? 0) / n;
    }
    step++;
    adamStep(net, grad, m, v, step, 0.0012);
  }
  const hold = data.filter((_, i) => i % 11 === 0);
  console.log(`epoch ${epoch + 1} train ${(running / seen).toFixed(4)} hold ${lossOf(net, hold).toFixed(4)}`);
}

writeNet(net);
console.log("wrote weights", ((Date.now() - t0) / 1000).toFixed(1), "s");
