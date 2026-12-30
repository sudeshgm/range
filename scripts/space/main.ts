// Moon / Europa screenshot harness (?world=moon|europa): the real CourseView scene, the in-app rover eye camera and the
// viewer cameras at fixed lap poses. Driven by scripts/space/shoot.mjs; not part of the app bundle.
import { CourseView } from "../../src/range/view.ts";
import { createRace } from "../../src/range/simulate.ts";
import { heightAt } from "../../src/range/worlds.ts";
import { pitchAt } from "../../src/range/plant.ts";

const id = (new URLSearchParams(location.search).get("world") ?? "moon") as "moon" | "europa" | "titan" | "venus" | "hillclimb";
const canvas = document.getElementById("c") as HTMLCanvasElement;
canvas.width = 960;
canvas.height = 540;
const eyeCanvas = document.getElementById("eye") as HTMLCanvasElement;
const view = new CourseView(canvas);
view.attachEye(eyeCanvas);
const v = view as any;
const race = createRace(id);
view.setWorld(race.world);
const world = race.world;

function poseAt(sm: number, lat: number, speed = 3) {
  const n = world.samples.length;
  let best = 0;
  for (let i = 0; i < n; i++) if (Math.abs(world.samples[i]!.s - sm) < Math.abs(world.samples[best]!.s - sm)) best = i;
  const s = world.samples[best]!;
  const x = s.x + s.lx * lat;
  const z = s.z + s.lz * lat;
  const yaw = Math.atan2(-s.tx, -s.tz);
  const p = pitchAt(world, x, z, yaw);
  return { id: "jepa", x, z, yaw, h: heightAt(world, x, z), pitch: p.pitch, roll: p.roll ?? 0, v: speed, wheel: 0, brake: 0 };
}
view.setHidden(["vla", "safety", "apex", "djepa", "ipad", "sgdrive"] as any);

async function ready(timeoutMs = 180000) {
  const t0 = performance.now();
  while (performance.now() - t0 < timeoutMs) {
    const a = (window as any).__assets;
    if (view.isDressed() && (id === "titan" || id === "venus" || id === "hillclimb" || a?.rock)) {
      await new Promise((r) => setTimeout(r, 500));
      return true;
    }
    await new Promise((r) => setTimeout(r, 200));
  }
  return false;
}

function shoot(sm: number, lat: number, mode: string, orbit = 0, lift = 0, speed = 3) {
  const cars = [poseAt(sm, lat, speed)];
  view.setOrbit(orbit, lift);
  for (let i = 0; i < 4; i++) view.sync(cars as any, "jepa", mode as any, 50, 0);
  view.render();
  return { main: canvas.toDataURL("image/png"), eye: v.eyeRenderer.domElement.toDataURL("image/png"), pose: cars[0] };
}

/** Free camera: position, look-at point, vertical FOV (deg). The car at (sm, lat) is placed first. */
function free(sm: number, lat: number, pos: number[], at: number[], fov = 42, speed = 0) {
  const c = poseAt(sm, lat, speed);
  view.sync([c] as any, "jepa", "chase" as any, 50, 0);
  v.camera.fov = fov;
  v.camera.updateProjectionMatrix();
  v.camera.position.set(pos[0], pos[1], pos[2]);
  v.camera.lookAt(at[0], at[1], at[2]);
  if (v.dome) v.dome.position.copy(v.camera.position);
  v.renderer.render(v.scene, v.camera);
  v.camera.fov = 42;
  v.camera.updateProjectionMatrix();
  return canvas.toDataURL("image/png");
}

/** Car close-up: camera `dist` m away at azimuth `az` deg (0 = ahead), `h` m up; wheel = steer angle. */
function car(sm: number, lat: number, az: number, dist: number, h: number, wheel = 0, speed = 0) {
  const c = { ...poseAt(sm, lat, speed), wheel };
  view.sync([c] as any, "jepa", "chase" as any, 50, 0);
  const fx = -Math.sin(c.yaw);
  const fz = -Math.cos(c.yaw);
  const a = (az * Math.PI) / 180;
  const dx = fx * Math.cos(a) - fz * Math.sin(a);
  const dz = fz * Math.cos(a) + fx * Math.sin(a);
  v.camera.position.set(c.x + dx * dist, c.h + h, c.z + dz * dist);
  v.camera.lookAt(c.x, c.h + 0.6, c.z);
  if (v.dome) v.dome.position.copy(v.camera.position);
  v.renderer.render(v.scene, v.camera);
  return canvas.toDataURL("image/png");
}

/** Wheel roll: the car advances ds m per frame with steering wheels[k]; camera fixed. */
function roll(sm: number, lat: number, az: number, dist: number, h: number, ds: number, wheels: number[]) {
  const c0 = poseAt(sm, lat, 0);
  const fx = -Math.sin(c0.yaw);
  const fz = -Math.cos(c0.yaw);
  const a = (az * Math.PI) / 180;
  const dx = fx * Math.cos(a) - fz * Math.sin(a);
  const dz = fz * Math.cos(a) + fx * Math.sin(a);
  view.sync([c0] as any, "jepa", "chase" as any, 0.05, 0);
  return wheels.map((w, k) => {
    const x = c0.x + fx * ds * k;
    const z = c0.z + fz * ds * k;
    const c = { ...c0, x, z, h: heightAt(world, x, z), wheel: w };
    view.sync([c] as any, "jepa", "chase" as any, 0.05, 0);
    v.camera.position.set(c0.x + dx * dist, c0.h + h, c0.z + dz * dist);
    v.camera.lookAt(x, c.h + 0.45, z);
    if (v.dome) v.dome.position.copy(v.camera.position);
    v.renderer.render(v.scene, v.camera);
    return canvas.toDataURL("image/png");
  });
}

/**
 * Reference-matching shot (docs/WORLDS_MOON_EUROPA.md, tuning pass): the sun is put at `sunEl` degrees elevation and
 * `sunAz` degrees to the right of the view direction (0 = looking into the sun, 180 = sun behind the camera), the free
 * camera stands `camH` m above the ground at route position (sm, lat), turned `yawOff` deg from the route direction,
 * pitched `pitch` deg, vertical FOV `fov`. Rebuilds the scene, so every case starts clean. car = keep the rover visible.
 */
function matched(c: { sm: number; lat?: number; camH?: number; yawOff?: number; pitch?: number; fov?: number; sunEl: number; sunAz: number; car?: boolean; carAt?: number[]; noRebuild?: boolean; dbg?: string }) {
  const p0 = poseAt(c.sm, c.lat ?? 0, 0);
  const yaw = p0.yaw + ((c.yawOff ?? 0) * Math.PI) / 180;
  const fx = -Math.sin(yaw);
  const fz = -Math.cos(yaw);
  // sun azimuth: rotate the view direction to the right (clockwise seen from above: +x east, +z south)
  const a = (c.sunAz * Math.PI) / 180;
  const sx = fx * Math.cos(a) - fz * Math.sin(a);
  const sz = fz * Math.cos(a) + fx * Math.sin(a);
  const el = (c.sunEl * Math.PI) / 180;
  world.sun = [sx * Math.cos(el), Math.sin(el), sz * Math.cos(el)];
  if (!c.noRebuild) view.setWorld(world);
  view.setHidden(c.car ? (["vla", "safety", "apex", "djepa", "ipad", "sgdrive"] as any) : (["vla", "safety", "apex", "djepa", "ipad", "sgdrive", "jepa"] as any));
  const pc = c.car ? poseAt(c.carAt?.[0] ?? c.sm + 6, c.carAt?.[1] ?? c.lat ?? 0, 0) : p0;
  view.sync([pc] as any, "jepa", "chase" as any, 50, 0);
  const h = heightAt(world, p0.x, p0.z) + (c.camH ?? 1.7);
  const pitch = ((c.pitch ?? 0) * Math.PI) / 180;
  v.camera.fov = c.fov ?? 49;
  v.camera.updateProjectionMatrix();
  v.camera.position.set(p0.x, h, p0.z);
  v.camera.lookAt(p0.x + fx * Math.cos(pitch), h + Math.sin(pitch), p0.z + fz * Math.cos(pitch));
  if (v.dome) v.dome.position.copy(v.camera.position);
  if (c.dbg) {
    // debugging switches: which layer makes the ground pattern
    v.scene.traverse((o: any) => {
      if (c.dbg!.includes("noshadow") && o.receiveShadow) o.receiveShadow = false;
      if (c.dbg!.includes("redpeb") && o.name === "space-pebble") { o.material = new (o.material.constructor)({ color: 0xff0000 }); }
      const u = o.material?.userData?.phot;
      if (u) {
        if (c.dbg!.includes("nocn")) u.uCraterStr.value = 0;
        if (c.dbg!.includes("notex")) u.uTexK.value = 0;
        if (c.dbg!.includes("nomac")) u.uMacro.value = 0;
        if (c.dbg!.includes("nonor")) u.uFadeNor.value = 1, u.uFadeA.value = -1, u.uFadeB.value = 0;
      }
      if (c.dbg!.includes("nonormal") && o.material?.normalMap) o.material.normalMap = null, (o.material.needsUpdate = true);
    });
  }
  v.renderer.render(v.scene, v.camera);
  const url = canvas.toDataURL("image/png");
  v.camera.fov = 42;
  v.camera.updateProjectionMatrix();
  return url;
}

function info() {
  return { world: id, sky: world.sky, sun: world.sun, ground: (window as any).__spaceGround, length: world.length, hazards: world.hazards.length };
}

function countPeb() {
  let n = 0, m = 0, vis = 0, ex: any = null;
  v.stage.traverse((o: any) => { if (o.name === "space-pebble") { m++; n += o.count; if (o.visible) vis++; ex = ex ?? { pos: o.position.toArray(), bs: o.boundingSphere?.center?.toArray(), r: o.boundingSphere?.radius, mat: o.material.type }; } });
  return { meshes: m, instances: n, vis, ex };
}
Object.assign(window, { space: { countPeb, ready, shoot, free, car, roll, info, poseAt, view, world, matched } });
