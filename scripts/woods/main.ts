// Woods (underwood) screenshot harness: the real CourseView scene, the in-app rover eye camera (view.renderEye(), the
// frame game.ts sends to the models via captureEye()) and the viewer chase / high / field cameras, at fixed lap poses.
// Driven by shoot.mjs; not part of the app bundle. ?woodslook=default|woods_v2 picks the look (view.ts readWoodsLook).
import { CourseView } from "../../src/range/view.ts";
import { createRace } from "../../src/range/simulate.ts";
import { heightAt } from "../../src/range/worlds.ts";
import { pitchAt } from "../../src/range/plant.ts";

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
// plus "ford" (s = 112 m, looking at the first stream crossing). Same poses for every look.
const world = race.world;
const STEPS: Record<string, number> = { "0": 38, "64": 198, "128": 358, ford: 108 };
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
    if (view.isDressed() && a?.rock && a.shrub && a.fern && v.bushGeo && v.pebbleGeo && v.vehicleTemplates.has("truck")) {
      await new Promise((r) => setTimeout(r, 500));
      return true;
    }
    await new Promise((r) => setTimeout(r, 200));
  }
  return false;
}

function shoot(step: string, mode: string, orbit = 0) {
  const cars = poses.get(step)!;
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

Object.assign(window, { woods: { ready, shoot, top, view: v, look: v.woodsLook ?? "default", steps: Object.keys(STEPS) } });
