import { runTrial } from "./simulate";
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { heightAt, projectGeom, buildWorld } from "./worlds.ts";
import {
  OFF_ROAD_DRAG_C0,
  OFF_ROAD_DRAG_C1,
  gripAccel,
  offRoadDrag,
  spawnCars,
  stepCar,
} from "./plant.ts";

const DT = 1 / 60;

// On-road SGDrive spawn, throttle already 1, steer 0, brake 0. Captured on
// main before the off-road change; on-road behaviour must stay identical.
const ON_ROAD_SGDRIVE: { ticks: number; v: number; x: number; z: number; yaw: number }[] = [
  { ticks: 1, v: 0.019200666666666664, x: 178.47391715932017, z: 31.35497825638447, yaw: 2.79277915718687 },
  { ticks: 30, v: 0.5754424416911184, x: 178.4231933969169, z: 31.49445014957452, yaw: 2.79277915718687 },
  { ticks: 60, v: 1.0669287850790767, x: 178.2802483475304, z: 31.88749703165657, yaw: 2.79277915718687 },
  { ticks: 120, v: 1.1749750706488493, x: 177.93758355727377, z: 32.82970054264031, yaw: 2.79277915718687 },
];

function flatOffRoad(): { world: ReturnType<typeof buildWorld>; x: number; z: number; yaw: number } {
  const world = buildWorld("hellas");
  const past = world.halfWidth + world.shoulder + 1;
  for (let i = 0; i < world.samples.length; i += 5) {
    const s = world.samples[i]!;
    for (const sign of [1, -1] as const) {
      const x = s.x + s.lx * sign * past;
      const z = s.z + s.lz * sign * past;
      const q = projectGeom(world, x, z);
      const h = heightAt(world, x, z);
      const yaw = Math.atan2(-s.tx, -s.tz);
      const eps = 0.8;
      const fx = -Math.sin(yaw);
      const fz = -Math.cos(yaw);
      const h1 = heightAt(world, x + fx * eps, z + fz * eps);
      const h0 = heightAt(world, x - fx * eps, z - fz * eps);
      const slope = -world.g * ((h1 - h0) / (2 * eps));
      if (q.dist > world.halfWidth + world.shoulder && Math.abs(q.roadH - h) < 0.08 && Math.abs(slope) < 0.05) {
        return { world, x, z, yaw };
      }
    }
  }
  throw new Error("no flat off-road pose");
}

describe("offRoadDrag", () => {
  it("is zero on the lane and ramps across the shoulder", () => {
    const half = 7.4;
    const shoulder = 5;
    assert.equal(offRoadDrag(0, 0, half, shoulder), 0);
    assert.equal(offRoadDrag(3, half - 0.01, half, shoulder), 0);
    assert.equal(offRoadDrag(0, half, half, shoulder), 0);
    assert.ok(Math.abs(offRoadDrag(0, half + shoulder / 2, half, shoulder) - 0.5 * OFF_ROAD_DRAG_C0) < 1e-12);
    assert.equal(offRoadDrag(2, half + shoulder, half, shoulder), OFF_ROAD_DRAG_C0 + OFF_ROAD_DRAG_C1 * 2);
    assert.equal(offRoadDrag(2, half + shoulder + 10, half, shoulder), OFF_ROAD_DRAG_C0 + OFF_ROAD_DRAG_C1 * 2);
  });
});

describe("stepCar on-road", () => {
  it("is unchanged from the pre-soft-offroad baseline for SGDrive at full throttle", () => {
    const world = buildWorld("hellas");
    const car = spawnCars(world).find((c) => c.id === "sgdrive");
    assert.ok(car);
    car.throttle = 1;
    let ticks = 0;
    for (const want of ON_ROAD_SGDRIVE) {
      while (ticks < want.ticks) {
        stepCar(car, world, { steer: 0, throttle: 1, brake: 0 }, DT, false);
        ticks += 1;
      }
      assert.ok(Math.abs(car.v - want.v) < 1e-9, `v at ${ticks}: ${car.v} vs ${want.v}`);
      assert.ok(Math.abs(car.x - want.x) < 1e-9, `x at ${ticks}`);
      assert.ok(Math.abs(car.z - want.z) < 1e-9, `z at ${ticks}`);
      assert.ok(Math.abs(car.yaw - want.yaw) < 1e-9, `yaw at ${ticks}`);
      assert.equal(car.onRoad, true);
    }
  });
});

describe("stepCar off-road", () => {
  it("gains speed from v=0 at throttle 1 and steer 0 on flat ground", () => {
    const { world, x, z, yaw } = flatOffRoad();
    const h = heightAt(world, x, z);
    const q0 = projectGeom(world, x, z);
    assert.ok(q0.dist >= world.halfWidth + world.shoulder);
    const car = spawnCars(world).find((c) => c.id === "sgdrive")!;
    car.x = x;
    car.z = z;
    car.yaw = yaw;
    car.v = 0;
    car.wheel = 0;
    car.throttle = 1;
    car.brake = 0;
    car.h = h;
    car.prevH = h;
    car.onRoad = false;
    const speeds: number[] = [0];
    for (let i = 0; i < 180; i++) {
      stepCar(car, world, { steer: 0, throttle: 1, brake: 0 }, DT, false);
      speeds.push(car.v);
    }
    assert.equal(car.onRoad, false);
    assert.ok(speeds[30]! > speeds[0]!, `no speed after 0.5 s: ${speeds[30]}`);
    assert.ok(speeds[180]! > speeds[30]!, `speed did not keep rising: ${speeds[30]} -> ${speeds[180]}`);
    assert.ok(speeds[180]! > 0.4, `crawl too slow: ${speeds[180]}`);
    // Off-road top speed target is about 3-4 m/s; 3 s at full throttle should
    // stay below the old on-road cruise and below 5 m/s.
    assert.ok(speeds[180]! < 5, `off-road speed too high: ${speeds[180]}`);
  });
});

describe("airless worlds (moon, europa)", () => {
  for (const id of ["moon", "europa"] as const) {
    it(`${id}: full throttle on the lane stays under the motor limit vTop and never runs away`, () => {
      const world = buildWorld(id);
      const car = spawnCars(world)[0]!;
      let vMax = 0;
      for (let i = 0; i < 60 * 40; i++) {
        stepCar(car, world, { steer: 0, throttle: 1, brake: 0 }, DT, false);
        vMax = Math.max(vMax, car.v);
        assert.ok(Number.isFinite(car.x) && Number.isFinite(car.v));
      }
      assert.ok(vMax > 0.5 * world.vehicle!.vTop!, `${id} v ${vMax}`);
      assert.ok(vMax <= world.vehicle!.vTop! + 1e-9, `${id} v ${vMax} > vTop`);
    });
  }
  it("moon: relief adds craters off the lane and keeps the lane graded", () => {
    const world = buildWorld("moon");
    assert.ok((world.relief?.length ?? 0) > 1000);
    for (const s of world.samples) assert.ok(Math.abs(heightAt(world, s.x, s.z) - s.roadH) < 0.6);
  });
});

describe("thick-atmosphere worlds (titan, venus)", () => {
  for (const id of ["titan", "venus"] as const) {
    it(`${id}: dense-air drag and motor limit keep speed bounded and finite`, () => {
      const world = buildWorld(id);
      const car = spawnCars(world)[0]!;
      let vMax = 0;
      for (let i = 0; i < 60 * 40; i++) {
        stepCar(car, world, { steer: 0, throttle: 1, brake: 0 }, DT, false);
        vMax = Math.max(vMax, car.v);
        assert.ok(Number.isFinite(car.x) && Number.isFinite(car.v));
      }
      assert.ok(vMax > 0.4 * world.vehicle!.vTop!, `${id} v ${vMax}`);
      assert.ok(vMax <= world.vehicle!.vTop! + 1e-9, `${id} v ${vMax} > vTop`);
      for (const s of world.samples) assert.ok(Math.abs(heightAt(world, s.x, s.z) - s.roadH) < 0.6);
    });
  }
});

describe("hillclimb opt-in physics", () => {
  it("driveFrac, trueSlope, maxPitch, smoothBump, rollback and hillclimb laps", () => {
    const hill = buildWorld("hillclimb");
    assert.ok(hill.roadHInterp === true);
    assert.ok(hill.vehicle?.trueSlope === true);
    assert.ok((hill.vehicle?.driveFrac ?? 0) > 0.8 && (hill.vehicle?.driveFrac ?? 2) <= 1.0);
    assert.ok((hill.vehicle?.maxPitch ?? 0) > 0.85);
    assert.ok(hill.vehicle?.smoothBump === true);
    assert.ok(hill.vehicle?.rollback === true);

    const def = gripAccel(1, 0, 0.8, 9.81);
    const hi = gripAccel(1, 0, 0.8, 9.81, 0.45, 1.1);
    assert.ok(hi.ax > def.ax * 2.2);

    const faceIdx = hill.samples.findIndex((x) => x.s >= 246);
    const fs = hill.samples[faceIdx]!;
    const car = spawnCars(hill)[0]!;
    car.x = fs.x;
    car.z = fs.z;
    car.yaw = Math.atan2(-fs.tx, -fs.tz);
    car.v = 0;
    car.h = heightAt(hill, car.x, car.z);
    car.prevH = car.h;
    for (let i = 0; i < 60; i++) stepCar(car, hill, { steer: 0, throttle: 0, brake: 0 }, 1 / 60, true);
    assert.ok(car.v < -1.0);
    assert.ok(car.pitch > 0.65);

    const c2 = spawnCars(hill)[0]!;
    c2.x = fs.x;
    c2.z = fs.z;
    c2.yaw = Math.atan2(-fs.tx, -fs.tz);
    c2.v = 2.0;
    c2.h = heightAt(hill, c2.x, c2.z);
    c2.prevH = c2.h;
    for (let i = 0; i < 180; i++) stepCar(c2, hill, { steer: 0, throttle: 1, brake: 0 }, 1 / 60, true);
    assert.ok(Number.isFinite(c2.v) && c2.v > 0.5 && c2.h > fs.roadH + 1.0, `c2.v=${c2.v} h=${c2.h} vs ${fs.roadH}`);

    const trial = runTrial("hillclimb", 180);
    assert.equal(trial.nan, false);
    for (const id of ["jepa", "safety", "apex"]) {
      const row = trial.cars.find((c) => c.id === id)!;
      assert.ok(row.finished != null);
    }
  });
});
