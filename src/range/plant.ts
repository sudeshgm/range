import type { Command, DriverId } from "./types";
import { heightAt, projectGeom, type World } from "./worlds";

/**
 * Underwood river fords (ground 2), shallow wet crossing (was grip x0.32 and a flat 7 m/s^2 speed bleed, which stalled
 * cars in the ford). Grip factor on the road in a ford. Ground 2 is only painted in underwood.
 */
export const FORD_GRIP = 0.6;
/** Speed bleed in a ford (m/s^2) at FORD_BLEED_FULL_V and above; it scales down linearly with speed below that, so a
 * car crawling in from near standstill can still pull through at full throttle (a flat 2 m/s^2 held it at v = 0). */
export const FORD_BLEED = 2;
export const FORD_BLEED_FULL_V = 3;

export const WHEELBASE = 2.8;
const TRACK = 1.6;

export type Car = {
  id: DriverId;
  x: number;
  z: number;
  yaw: number;
  v: number;
  wheel: number;
  throttle: number;
  brake: number;
  pitch: number;
  roll: number;
  slip: number;
  h: number;
  prevH: number;
  traveled: number;
  need: number;
  finished: number | null;
  surprise: number;
  forecastV: number;
  forecastPitch: number;
  due: number;
  onRoad: boolean;
  nearest: number;
  prevS: number;
  /** Seconds until another pit-entry impulse is allowed. */
  bite: number;
};

export function basis(yaw: number) {
  const fx = -Math.sin(yaw);
  const fz = -Math.cos(yaw);
  return { fx, fz, lx: -Math.cos(yaw), lz: Math.sin(yaw) };
}

export function clamp(v: number, lo: number, hi: number) {
  return Math.max(lo, Math.min(hi, v));
}

function lerpExp(cur: number, target: number, dt: number, tau: number) {
  return cur + (target - cur) * (1 - Math.exp(-dt / tau));
}

export function gripAccel(throttle: number, brake: number, mu: number, g: number, floor = 0.45, drive = 0.45) {
  const aMax = Math.max(floor, mu * g);
  const ax = clamp(throttle * aMax * drive - brake * aMax * 1.2, -aMax, aMax * Math.max(0.55, drive));
  return { ax, aMax };
}

// Off-road longitudinal penalty. A rover that leaves the lane is slower (it should
// cost time) but can still crawl back at full throttle on flat ground.
//
// The old constant 1.35 m/s² was larger than off-road full-throttle accel, so once
// a rover left the road it stopped for good, and at v = 0 it could not yaw either.
// Off-road ax = throttle * aMax * 0.45 with aMax = max(0.45, muOff * g). On Hellas
// (muOff = 0.3, g = 3.71) that is ≈ 0.501 m/s²; minus rolling 0.05, net at v = 0
// is ≈ 0.451 − c0. c0 = 0.2 leaves ≈ +0.25 m/s² (target ≥ +0.2). At speed, c0 +
// c1 |v| plus the existing 0.011 v|v| term caps off-road top speed at ≈ 3.5 m/s
// at full throttle on flat ground. The penalty ramps linearly across the shoulder
// (0 at the lane edge, full at halfWidth + shoulder and beyond).
export const OFF_ROAD_DRAG_C0 = 0.2;
export const OFF_ROAD_DRAG_C1 = 0.033;

export function offRoadDrag(v: number, dist: number, halfWidth: number, shoulder: number, c0 = OFF_ROAD_DRAG_C0, c1 = OFF_ROAD_DRAG_C1) {
  if (dist < halfWidth) return 0;
  const t = Math.min(1, (dist - halfWidth) / Math.max(shoulder, 1e-6));
  return t * (c0 + c1 * Math.abs(v));
}

// Per-world vehicle constants (worlds.ts Vehicle; moon / europa only). Every getter returns the old literal when the
// world has no `vehicle`, so hellas / underwood / circuit run the same arithmetic as before, bit for bit.
const airDrag = (w: World) => w.vehicle?.airDrag ?? 0.011;
const rolling = (w: World) => w.vehicle?.rolling ?? 0.05;
const aFloor = (w: World) => w.vehicle?.aFloor ?? 0.45;
const driveFrac = (w: World) => w.vehicle?.driveFrac ?? 0.45;
const trueSlope = (w: World) => w.vehicle?.trueSlope === true;
const maxPitch = (w: World) => w.vehicle?.maxPitch ?? 0.55;
const smoothBump = (w: World) => w.vehicle?.smoothBump === true;
const rollback = (w: World) => w.vehicle?.rollback === true;
export const wheelbaseOf = (w: World) => w.vehicle?.wheelbase ?? WHEELBASE;
/** Motor limit (moon / europa): throttle authority fades as (1 - v / vTop); worlds without vTop pass throttle through. */
function motor(w: World, throttle: number, v: number) {
  const top = w.vehicle?.vTop;
  return top == null ? throttle : throttle * Math.max(0, 1 - v / top);
}

export function muHere(world: World, dist: number, h: number, roadH: number, ground = 0) {
  const inLane = dist < world.halfWidth;
  let mu = inLane ? world.muRoad : world.muOff;
  const drop = Math.max(0, roadH - h);
  if (drop > 0.15) mu *= clamp(1 - drop * 0.28, 0.5, 1);
  if (inLane && ground === 1) mu *= 0.5;
  if (inLane && ground === 2) mu *= FORD_GRIP;
  return { mu, onRoad: inLane, drop };
}

export function slopeAlong(world: World, x: number, z: number, yaw: number) {
  const { fx, fz } = basis(yaw);
  const eps = 0.8;
  const h1 = heightAt(world, x + fx * eps, z + fz * eps);
  const h0 = heightAt(world, x - fx * eps, z - fz * eps);
  const grad = (h1 - h0) / (2 * eps);
  if (trueSlope(world)) return -world.g * (grad / Math.sqrt(1 + grad * grad));
  return -world.g * grad;
}

export function pitchAt(world: World, x: number, z: number, yaw: number) {
  const { fx, fz, lx, lz } = basis(yaw);
  const veh = world.vehicle;
  // probe offsets: the literals for the plant's own car; half the wheelbase / track for a world vehicle (moon LRV)
  const ax = veh?.wheelbase != null ? veh.wheelbase / 2 : 1.35;
  const ay = veh?.track != null ? veh.track / 2 : 0.75;
  const ar = veh?.track != null ? veh.track / 2 : 0.78;
  const hf =
    (heightAt(world, x + fx * ax + lx * ay, z + fz * ax + lz * ay) +
      heightAt(world, x + fx * ax - lx * ay, z + fz * ax - lz * ay)) *
    0.5;
  const hr =
    (heightAt(world, x - fx * ax + lx * ay, z - fz * ax + lz * ay) +
      heightAt(world, x - fx * ax - lx * ay, z - fz * ax - lz * ay)) *
    0.5;
  const hl =
    (heightAt(world, x + lx * ar, z + lz * ar) +
      heightAt(world, x + fx * 0.2 + lx * ar, z + fz * 0.2 + lz * ar)) *
    0.5;
  const hrr =
    (heightAt(world, x - lx * ar, z - lz * ar) +
      heightAt(world, x + fx * 0.2 - lx * ar, z + fz * 0.2 - lz * ar)) *
    0.5;
  const mp = maxPitch(world);
  return {
    pitch: clamp(Math.atan2(hf - hr, wheelbaseOf(world)), -mp, mp),
    roll: clamp(Math.atan2(hl - hrr, veh?.track ?? TRACK), -0.5, 0.5),
  };
}

function maxWheel(v: number) {
  return Math.min(0.5, 0.2 + 0.45 / (1 + v * 0.12));
}

export function stepCar(car: Car, world: World, cmd: Command, dt: number, manual: boolean) {
  const lag = 1 - Math.exp(-dt / 0.14);
  const targetWheel = clamp(cmd.steer, -1, 1) * maxWheel(car.v);
  if (manual) {
    car.wheel = targetWheel;
    car.throttle = clamp(cmd.throttle, 0, 1);
    car.brake = clamp(cmd.brake, 0, 1);
  } else {
    car.wheel += (targetWheel - car.wheel) * lag;
    car.throttle += (clamp(cmd.throttle, 0, 1) - car.throttle) * lag;
    car.brake += (clamp(cmd.brake, 0, 1) - car.brake) * lag;
  }

  const q = projectGeom(world, car.x, car.z);
  const h0 = heightAt(world, car.x, car.z);
  const grip = muHere(world, q.dist, h0, q.roadH, q.ground);
  const useTrue = trueSlope(world);
  let cosT = 1;
  if (useTrue) {
    const { fx, fz } = basis(car.yaw);
    const eps = 0.8;
    const grad =
      (heightAt(world, car.x + fx * eps, car.z + fz * eps) - heightAt(world, car.x - fx * eps, car.z - fz * eps)) /
      (2 * eps);
    cosT = 1 / Math.sqrt(1 + grad * grad);
  }
  const slope = slopeAlong(world, car.x, car.z, car.yaw);
  const effMu = useTrue ? grip.mu * cosT : grip.mu;
  const { ax, aMax } = gripAccel(
    motor(world, car.throttle, car.v),
    car.brake,
    effMu,
    world.g,
    aFloor(world),
    driveFrac(world),
  );
  const allowRoll = rollback(world);
  if (allowRoll) {
    const r = rolling(world);
    const rollDrag = Math.abs(car.v) > 0.02 ? Math.sign(car.v) * r : clamp(ax + slope, -r, r);
    let a = ax + slope - airDrag(world) * car.v * Math.abs(car.v) - rollDrag;
    const ord = offRoadDrag(
      car.v,
      q.dist,
      world.halfWidth,
      world.shoulder,
      world.vehicle?.offC0 ?? OFF_ROAD_DRAG_C0,
      world.vehicle?.offC1 ?? OFF_ROAD_DRAG_C1,
    );
    a -= Math.abs(car.v) > 0.02 ? Math.sign(car.v) * ord : ord;
    car.v = clamp(car.v + a * dt, -8, 1e9);
  } else {
    let a = ax + slope - airDrag(world) * car.v * Math.abs(car.v) - rolling(world);
    a -= offRoadDrag(
      car.v,
      q.dist,
      world.halfWidth,
      world.shoulder,
      world.vehicle?.offC0 ?? OFF_ROAD_DRAG_C0,
      world.vehicle?.offC1 ?? OFF_ROAD_DRAG_C1,
    );
    car.v = Math.max(0, car.v + a * dt);
  }

  const yawCmd = (car.v * Math.tan(car.wheel)) / wheelbaseOf(world);
  const aLat = car.v * yawCmd;
  const latMax = Math.sqrt(Math.max(0, aMax * aMax - Math.min(aMax, Math.abs(ax)) ** 2));
  let yawRate = yawCmd;
  let slip = 0;
  if (Math.abs(aLat) > latMax && car.v > 0.4) {
    yawRate = (Math.sign(yawCmd) * latMax) / car.v;
    slip = (Math.abs(aLat) - latMax) / aMax;
  }
  if (manual && Math.abs(car.wheel) > 0.02) {
    const scrub = car.wheel * 1.15;
    if (Math.abs(scrub) > Math.abs(yawRate)) yawRate = scrub;
  }
  car.slip = lerpExp(car.slip, slip, dt, 0.18);
  if (allowRoll && car.v < 0) car.v = Math.min(0, car.v + car.slip * 5 * dt);
  else car.v = Math.max(0, car.v - car.slip * 5 * dt);
  if (q.ground === 2 && q.dist < world.halfWidth + 0.4) car.v = Math.max(0, car.v - FORD_BLEED * Math.min(1, car.v / FORD_BLEED_FULL_V) * dt);
  else if (q.ground === 1 && q.dist < world.halfWidth) car.v = Math.max(0, car.v - 1.6 * dt);
  car.yaw += yawRate * dt;

  const b = basis(car.yaw);
  const slide = -Math.sign(yawCmd || 1) * car.slip * Math.min(car.v, 12);
  const vAdv = useTrue ? car.v * cosT : car.v;
  car.x += (b.fx * vAdv + b.lx * slide) * dt;
  car.z += (b.fz * vAdv + b.lz * slide) * dt;

  let q2 = projectGeom(world, car.x, car.z);
  if (world.wall != null && q2.dist > world.halfWidth + world.wall) {
    const pen = q2.dist - (world.halfWidth + world.wall);
    const sign = Math.sign(q2.lateral) || 1;
    car.x -= q2.lx * sign * pen;
    car.z -= q2.lz * sign * pen;
    car.v *= Math.max(0.62, 1 - pen * 0.25);
    q2 = projectGeom(world, car.x, car.z);
  }

  const h = heightAt(world, car.x, car.z);
  const rise = h - car.prevH;
  const bumpRise = smoothBump(world) ? rise - Math.max(0, q2.roadH - q.roadH) : rise;
  if (bumpRise > 0.04) {
    const vert = bumpRise / dt;
    if (!allowRoll || car.v >= 0) car.v = Math.max(0, car.v - Math.max(0, vert - 1.2) * 0.22);
  }
  const fall = car.prevH - h;
  const drop = Math.max(0, q2.roadH - h);
  car.bite = Math.max(0, car.bite - dt);
  if (fall > 0.05 && drop > 0.22 && car.bite <= 0) {
    car.v *= clamp(1 - fall * 3.2, 0.62, 1);
    car.bite = 0.75;
  }
  car.prevH = h;
  car.h = h;

  const att = pitchAt(world, car.x, car.z, car.yaw);
  car.pitch = lerpExp(car.pitch, att.pitch, dt, 0.1);
  car.roll = lerpExp(car.roll, att.roll, dt, 0.1);
  car.onRoad = q2.dist < world.halfWidth;
  car.nearest = q2.index;

  if (!Number.isFinite(car.v) || !Number.isFinite(car.x)) {
    car.v = 0;
    car.x = q.roadH ? car.x : 0;
  }
}

const BODY = 2.05;
const SKIN = 0.9;

function pushCircle(car: Car, ox: number, oz: number, rad: number) {
  const b = basis(car.yaw);
  const dx = ox - car.x;
  const dz = oz - car.z;
  const along = clamp(dx * b.fx + dz * b.fz, -BODY, BODY);
  const cx = car.x + b.fx * along;
  const cz = car.z + b.fz * along;
  let vx = cx - ox;
  let vz = cz - oz;
  const d = Math.hypot(vx, vz) || 1e-4;
  const min = rad + SKIN;
  if (d >= min) return;
  const pen = min - d;
  car.x += (vx / d) * pen;
  car.z += (vz / d) * pen;
  if (car.v > 3) car.v *= pen > 0.4 ? 0.55 : 0.75;
}

export function resolveSolids(car: Car, world: World, extras: { x: number; z: number; r: number }[]) {
  for (const hz of world.hazards) {
    if (hz.kind === "pit") continue;
    if (hz.kind === "log" && hz.span != null && hz.yaw != null) {
      const c = Math.cos(hz.yaw);
      const s = Math.sin(hz.yaw);
      const along = clamp((car.x - hz.x) * c + (car.z - hz.z) * s, -hz.span, hz.span);
      pushCircle(car, hz.x + c * along, hz.z + s * along, hz.radius);
    } else {
      pushCircle(car, hz.x, hz.z, hz.radius);
    }
  }
  for (const extra of extras) pushCircle(car, extra.x, extra.z, extra.r);
}

export function separateCars(cars: Car[]) {
  const min = SKIN * 2;
  for (let i = 0; i < cars.length; i++) {
    for (let j = i + 1; j < cars.length; j++) {
      const a = cars[i]!;
      const b = cars[j]!;
      const ba = basis(a.yaw);
      const bb = basis(b.yaw);
      let best = 99;
      let ax = a.x;
      let az = a.z;
      let bx = b.x;
      let bz = b.z;
      for (const ua of [-1, -0.35, 0.35, 1]) {
        for (const ub of [-1, -0.35, 0.35, 1]) {
          const x1 = a.x + ba.fx * ua * BODY;
          const z1 = a.z + ba.fz * ua * BODY;
          const x2 = b.x + bb.fx * ub * BODY;
          const z2 = b.z + bb.fz * ub * BODY;
          const d = Math.hypot(x1 - x2, z1 - z2);
          if (d < best) {
            best = d;
            ax = x1;
            az = z1;
            bx = x2;
            bz = z2;
          }
        }
      }
      if (best >= min) continue;
      const pen = (min - best) * 0.5;
      let nx = ax - bx;
      let nz = az - bz;
      const n = Math.hypot(nx, nz) || 1;
      nx /= n;
      nz /= n;
      a.x += nx * pen;
      a.z += nz * pen;
      b.x -= nx * pen;
      b.z -= nz * pen;
      if (a.v > 6) a.v *= 0.86;
      if (b.v > 6) b.v *= 0.86;
    }
  }
}

export function forecast(car: Car, world: World, cmd: Command, knowGround: boolean, beliefG: number, beliefMu: number) {
  const lag = 1 - Math.exp(-0.4 / 0.14);
  const throttle = car.throttle + (clamp(cmd.throttle, 0, 1) - car.throttle) * lag;
  const brake = car.brake + (clamp(cmd.brake, 0, 1) - car.brake) * lag;
  const q = projectGeom(world, car.x, car.z);
  const h = heightAt(world, car.x, car.z);
  const actual = muHere(world, q.dist, h, q.roadH, q.ground);
  const mu = knowGround ? actual.mu : beliefMu;
  const g = knowGround ? world.g : beliefG;
  const slope = knowGround ? slopeAlong(world, car.x, car.z, car.yaw) : 0;
  const { ax } = gripAccel(motor(world, throttle, car.v), brake, mu, g, aFloor(world), driveFrac(world));
  const a = ax + slope - airDrag(world) * car.v * Math.abs(car.v) - rolling(world);
  const v = Math.max(0, car.v + a * 0.4);
  const b = basis(car.yaw);
  const nx = car.x + b.fx * car.v * 0.4;
  const nz = car.z + b.fz * car.v * 0.4;
  const pitch = knowGround ? pitchAt(world, nx, nz, car.yaw).pitch : car.pitch;
  car.forecastV = v;
  car.forecastPitch = pitch;
}

export function scoreForecast(car: Car, time: number) {
  if (car.due <= 0) return;
  if (time < car.due) return;
  const dv = Math.abs(car.v - car.forecastV) / 2.4;
  const dp = Math.abs(car.pitch - car.forecastPitch) * 5;
  const sample = dv + dp;
  car.surprise = car.surprise * 0.62 + sample * 0.38;
}

export function spawnCars(world: World): Car[] {
  const order: DriverId[] =
    world.id === "hellas" ? ["djepa", "ipad", "sgdrive"] : ["jepa", "vla", "safety", "apex"];
  const slots =
    order.length === 3
      ? [
          { back: 16, lat: 0 },
          { back: 16, lat: 0 },
          { back: 16, lat: 0 },
        ]
      : [
          { back: 9, lat: -2.15 },
          { back: 9, lat: 2.15 },
          { back: 16, lat: -2.15 },
          { back: 16, lat: 2.15 },
        ];
  return order.map((id, i) => placeCar(world, id, slots[i]!));
}

export function spawnRover(world: World, id: DriverId): Car {
  return placeCar(world, id, { back: 16, lat: 0 });
}

function placeCar(world: World, id: DriverId, slot: { back: number; lat: number }): Car {
  const lineS = 48;
  {
    const target = (lineS - slot.back + world.length) % world.length;
    let best = 0;
    let bestD = Infinity;
    for (let k = 0; k < world.samples.length; k++) {
      const ds = Math.abs(world.samples[k]!.s - target);
      const wrap = Math.min(ds, world.length - ds);
      if (wrap < bestD) {
        bestD = wrap;
        best = k;
      }
    }
    const s = world.samples[best]!;
    const yaw = Math.atan2(-s.tx, -s.tz);
    const x = s.x + s.lx * slot.lat;
    const z = s.z + s.lz * slot.lat;
    const h = heightAt(world, x, z);
    const need = slot.back + world.length;
    return {
      id,
      x,
      z,
      yaw,
      v: 0,
      wheel: 0,
      throttle: 0,
      brake: 0,
      pitch: 0,
      roll: 0,
      slip: 0,
      h,
      prevH: h,
      traveled: 0,
      need,
      finished: null,
      surprise: 0,
      forecastV: 0,
      forecastPitch: 0,
      due: 0,
      onRoad: true,
      nearest: best,
      prevS: s.s,
      bite: 0,
    };
  }
}

export function updateProgress(car: Car, world: World, time: number) {
  const q = projectGeom(world, car.x, car.z);
  if (q.dist > 18) {
    car.prevS = q.s;
    return;
  }
  const L = world.length;
  let delta = q.s - car.prevS;
  if (delta > L / 2) delta -= L;
  if (delta < -L / 2) delta += L;
  if (q.dist > 12 && delta > 0) delta = 0;
  car.traveled += delta;
  car.prevS = q.s;
  if (car.finished == null && car.traveled >= car.need) car.finished = time;
}
