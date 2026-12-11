// Woods (underwood) screenshot harness: the real CourseView scene, the in-app rover eye camera (view.renderEye(), the
// frame game.ts sends to the models via captureEye()) and the viewer chase / high / field cameras, at fixed lap poses.
// Driven by shoot.mjs; not part of the app bundle. ?woodslook=default|woods_v2 picks the look (view.ts readWoodsLook),
// ?suvlook=default|suv_v2 the car (suv.ts).
import { CourseView } from "../../src/range/view.ts";
import { createRace } from "../../src/range/simulate.ts";
import { heightAt } from "../../src/range/worlds.ts";
import { pitchAt } from "../../src/range/plant.ts";
import { traceStreams } from "../../src/range/woods-layout.ts";

const canvas = document.getElementById("c") as HTMLCanvasElement;
canvas.width = 960;
canvas.height = 540;
const eyeCanvas = document.getElementById("eye") as HTMLCanvasElement;
const view = new CourseView(canvas);
view.attachEye(eyeCanvas);
const v = view as any;
const race = createRace("underwood");
view.setWorld(race.world);

// Woods lap poses. The built-in scripted drivers all stop in front of the first stream ford (s ~ 120 m) and never get
// further, so the "lap" here is a fixed centreline follow at 5 m/s, 1.7 m left of centre, one step = 0.5 s:
// step k sits at s = 38 + 2.5 k m (step 0 = start straight, 64 = first mud stretch, 128 = second mud stretch),
// plus "ford" (s = 108 m, looking at the first stream crossing, centre s = 124 m) and "ford2" (s = 636 m, the second, 653 m). Same poses for every look.
const world = race.world;
const STEPS: Record<string, number> = { "0": 38, "64": 198, "128": 358, ford: 108, ford2: 636 };
function poseAt(sm: number, lat: number) {
  const n = world.samples.length;
  let best = 0;
  for (let i = 0; i < n; i++) if (Math.abs(world.samples[i]!.s - sm) < Math.abs(world.samples[best]!.s - sm)) best = i;
  const s = world.samples[best]!;
  const x = s.x + s.lx * lat;
  const z = s.z + s.lz * lat;
  const yaw = Math.atan2(-s.tx, -s.tz);
  return { id: "jepa", x, z, yaw, h: heightAt(world, x, z), pitch: pitchAt(world, x, z, yaw).pitch, roll: 0, v: 5, wheel: 0, brake: 0 };
}
const poses = new Map<string, any[]>();
for (const [k, sm] of Object.entries(STEPS)) poses.set(k, [poseAt(sm, -1.7)]);
view.setHidden(["vla", "safety", "apex", "djepa", "ipad", "sgdrive"] as any);

async function ready(timeoutMs = 120000) {
  const t0 = performance.now();
  while (performance.now() - t0 < timeoutMs) {
    const a = (window as unknown as { __assets?: { rock: boolean; shrub: boolean; fern: boolean } }).__assets;
    if (view.isDressed() && a?.rock && a.shrub && a.fern && v.bushGeo && v.pebbleGeo && v.vehicleTemplates.has("truck") && (v.suvLook !== "suv_v4" || v.vehicleTemplates.has("suv_v4"))) {
      await new Promise((r) => setTimeout(r, 500));
      return true;
    }
    await new Promise((r) => setTimeout(r, 200));
  }
  return false;
}

/** Lap pose by step key; "s<metres>" is any arc length (lat -1.7, like STEPS) for the Python parity shots. */
function pose(step: string) {
  if (!poses.has(step) && step.startsWith("s")) poses.set(step, [poseAt(Number(step.slice(1)), -1.7)]);
  return poses.get(step)!;
}

function shoot(step: string, mode: string, orbit = 0) {
  const cars = pose(step);
  const focus = cars[0].id;
  view.setOrbit(orbit, mode === "high" ? 4 : 0);
  // big dt: the camera lerps converge in one call
  for (let i = 0; i < 4; i++) view.sync(cars, focus, mode as any, 50, 0);
  view.render();
  return { main: canvas.toDataURL("image/png"), eye: v.eyeRenderer.domElement.toDataURL("image/png") };
}

/** Straight-down / oblique overview above a pose: camera `h` m up, `back` m behind (along -forward), looking at it. */
function top(step: string, h: number, back = 0) {
  const c = poses.get(step)![0];
  view.sync([c], c.id, "chase" as any, 50, 0);
  const fx = -Math.sin(c.yaw);
  const fz = -Math.cos(c.yaw);
  v.camera.position.set(c.x - fx * back, c.h + h, c.z - fz * back);
  v.camera.up.set(fx, 0, fz);
  v.camera.lookAt(c.x + fx * 0.01, c.h, c.z + fz * 0.01);
  v.camera.up.set(0, 1, 0);
  if (v.dome) v.dome.position.copy(v.camera.position);
  v.renderer.render(v.scene, v.camera);
  return canvas.toDataURL("image/png");
}

/** Close-up of the car at a pose: camera `dist` m away at azimuth `az` deg (0 = straight ahead of the car), `h` m up. */
function car(step: string, az: number, dist: number, h: number) {
  const c = poses.get(step)![0];
  view.sync([c], c.id, "chase" as any, 50, 0);
  const fx = -Math.sin(c.yaw);
  const fz = -Math.cos(c.yaw);
  const a = (az * Math.PI) / 180;
  const dx = fx * Math.cos(a) - fz * Math.sin(a);
  const dz = fz * Math.cos(a) + fx * Math.sin(a);
  v.camera.position.set(c.x + dx * dist, c.h + h, c.z + dz * dist);
  v.camera.lookAt(c.x, c.h + 0.75, c.z);
  if (v.dome) v.dome.position.copy(v.camera.position);
  v.renderer.render(v.scene, v.camera);
  return canvas.toDataURL("image/png");
}

/**
 * Wheel roll / steer check: from step 0 the car advances `ds` m per frame along its heading with steering angle
 * `wheels[k]` (rad, + = left); the camera stays where `car()` would put it for the first frame and follows the car.
 */
function roll(az: number, dist: number, h: number, ds: number, wheels: number[]) {
  const c0 = poses.get("0")![0];
  const fx = -Math.sin(c0.yaw);
  const fz = -Math.cos(c0.yaw);
  const a = (az * Math.PI) / 180;
  const dx = fx * Math.cos(a) - fz * Math.sin(a);
  const dz = fz * Math.cos(a) + fx * Math.sin(a);
  view.sync([c0], c0.id, "chase" as any, 0.05, 0);
  return wheels.map((w, k) => {
    const x = c0.x + fx * ds * k;
    const z = c0.z + fz * ds * k;
    const c = { ...c0, x, z, h: heightAt(world, x, z), wheel: w };
    view.sync([c], c.id, "chase" as any, 0.05, 0);
    v.camera.position.set(c0.x + dx * dist, c0.h + h, c0.z + dz * dist);
    v.camera.lookAt(x, c.h + 0.5, z);
    if (v.dome) v.dome.position.copy(v.camera.position);
    v.renderer.render(v.scene, v.camera);
    return canvas.toDataURL("image/png");
  });
}

/**
 * River close-up: stand on the bank of stream `k` (0 = first ford) at |lat| = t m from the road on `side`, 2.5 m off the
 * centreline, eye height `h`, looking back along the stream to the ford centre (shows the channel meeting the road).
 * `time` (s) is the race clock the ripples advect with.
 */
function river(k: number, side: number, t: number, h: number, time = 0) {
  const c = poses.get("ford")![0];
  view.sync([c], c.id, "chase" as any, 0.05, time); // time drives the water ripples
  const line = traceStreams(world)[k]!;
  const fx = line.filter((p) => p.ford);
  const cx = fx.reduce((a, p) => a + p.x, 0) / fx.length;
  const cz = fx.reduce((a, p) => a + p.z, 0) / fx.length;
  let best = line[0]!;
  for (const p of line) {
    const lat = Math.hypot(p.x - cx, p.z - cz);
    const sgn = Math.sign((p.x - cx) * (line[line.length - 1]!.x - line[0]!.x) + (p.z - cz) * (line[line.length - 1]!.z - line[0]!.z));
    if (sgn === side && Math.abs(lat - t) < Math.abs(Math.hypot(best.x - cx, best.z - cz) - t)) best = p;
  }
  const dx = cx - best.x;
  const dz = cz - best.z;
  const m = Math.hypot(dx, dz) || 1;
  const x = best.x + (-dz / m) * 2.5;
  const z = best.z + (dx / m) * 2.5;
  v.camera.position.set(x, heightAt(world, x, z) + h, z);
  v.camera.lookAt(cx, heightAt(world, cx, cz) + 0.3, cz);
  if (v.dome) v.dome.position.copy(v.camera.position);
  v.renderer.render(v.scene, v.camera);
  return canvas.toDataURL("image/png");
}

Object.assign(window, { woods: { ready, shoot, pose, top, car, roll, river, view: v, look: v.woodsLook ?? "default", steps: Object.keys(STEPS) } });
