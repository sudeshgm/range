// Rover camera frames for the headless Python renderer (gpu_jobs/mars-three/woods_three.py, RANGE_WORLD=underwood,
// woods_v2): the real CourseView scene drawn by the viewer's own rover eye renderer (view.ts attachEye / renderEye),
// so every mesh, texture, material, the fog, sky dome, tone mapping, water and the visible bonnet are the viewer's.
// Built by scripts/woods/build_cam.mjs into gpu_jobs/mars-three/woods_cam/; not part of the app bundle.
// ?woodslook=woods_v2 (only look ported to the cameras) and ?suvlook=default|suv_v2 pick the looks like the app.
// ?world=moon|europa draws the airless worlds instead (src/range/space.ts; gpu_jobs/mars-three/space_scene.py); absent =
// underwood, exactly as before.
//
// window.rangeCam.frame(req) -> PNG data URLs, one per camera:
//   req.car   physics state of the rover (x, z, yaw, h, pitch, roll, v, wheel, brake), read only
//   req.time  race clock (s): drives the river ripples exactly like view.sync(..., time) in the app
//   req.cams  [{ w, h, fx, fy, cx, cy, mode }]: pinhole intrinsics in output pixels (cy from the top row);
//             mode "eye": the viewer eye-camera pose (view.ts renderEye: 1.05 m ahead, 1.45 m up, looking at a point
//             40 m ahead, h + 0.85 - pitch * 10) with the bonnet drawn; mode "rig": origin / cf / cl / up given by
//             mars_scene.cam_frame, the body hidden (as in every other mars-three camera).
import * as THREE from "three";
import { CourseView } from "../../src/range/view.ts";
import { createRace } from "../../src/range/simulate.ts";
import { DRIVERS } from "../../src/range/drivers.ts";
import { basis } from "../../src/range/plant.ts";

const canvas = document.getElementById("c") as HTMLCanvasElement;
const eyeCanvas = document.getElementById("eye") as HTMLCanvasElement;
const view = new CourseView(canvas);
view.attachEye(eyeCanvas);
const v = view as any;
const WORLD = (new URLSearchParams(location.search).get("world") ?? "underwood") as "underwood" | "moon" | "europa" | "titan" | "venus" | "hillclimb";
const SPACE = WORLD === "moon" || WORLD === "europa" || WORLD === "titan" || WORLD === "venus" || WORLD === "hillclimb";
const race = createRace(WORLD);
view.setWorld(race.world);
// the viewer's own focus car stands in for the rover body (same car whatever model drives: no per-model cue)
const EGO = DRIVERS[0]!.id;
const others = DRIVERS.map((d) => d.id).filter((id) => id !== EGO);

async function ready(timeoutMs = 180000) {
  const t0 = performance.now();
  while (performance.now() - t0 < timeoutMs) {
    const a = (window as unknown as { __assets?: { rock: boolean; shrub: boolean; fern: boolean } }).__assets;
    const ok = SPACE
      ? view.isDressed() && a?.rock
      : view.isDressed() && a?.rock && a.shrub && a.fern && v.bushGeo && v.pebbleGeo && v.vehicleTemplates.has("truck") && (v.suvLook !== "suv_v4" || v.vehicleTemplates.has("suv_v4"));
    if (ok) {
      await new Promise((r) => setTimeout(r, 500));
      return true;
    }
    await new Promise((r) => setTimeout(r, 200));
  }
  return false;
}

function info() {
  const gl = (v.eyeRenderer as THREE.WebGLRenderer).getContext();
  const ext = gl.getExtension("WEBGL_debug_renderer_info");
  return { world: WORLD, look: v.woodsLook, suv: v.suvLook, gl: ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER) };
}

type CamReq = { w: number; h: number; fx: number; fy: number; cx: number; cy: number; mode: "eye" | "rig"; origin?: number[]; cf?: number[]; cl?: number[]; up?: number[] };
type Req = { car: { x: number; z: number; yaw: number; h: number; pitch: number; roll: number; v: number; wheel: number; brake: number }; time: number; cams: CamReq[] };

const cam = new THREE.PerspectiveCamera(62, 16 / 9, 0.15, 800); // near / far of view.ts eyeCam
const m4 = new THREE.Matrix4();

// Per-instance frustum culling for the instanced woods (the viewer draws every instance: ~12 M triangles a frame, the
// cost of a software rasterizer). An instance whose bounding sphere lies wholly outside the view frustum puts no
// fragment on screen, and the kept instances stay in their original order, so the image is unchanged bit for bit.
type Cull = { mesh: THREE.InstancedMesh; n: number; attrs: { a: THREE.InstancedBufferAttribute; src: Float32Array | Uint8Array | Uint16Array | Int32Array | Uint32Array | Int16Array | Int8Array }[]; c: Float32Array };
let culls: Cull[] | null = null;
function cullSetup() {
  culls = [];
  const users = new Map<THREE.BufferGeometry, number>();
  v.scene.traverse((o: THREE.Object3D) => {
    if ((o as THREE.InstancedMesh).isInstancedMesh) users.set((o as THREE.InstancedMesh).geometry, (users.get((o as THREE.InstancedMesh).geometry) ?? 0) + 1);
  });
  v.scene.updateMatrixWorld(true);
  v.scene.traverse((o: THREE.Object3D) => {
    const mesh = o as THREE.InstancedMesh;
    if (!mesh.isInstancedMesh || mesh.count < 8) return;
    const g = mesh.geometry;
    const geoInst = Object.values(g.attributes).filter((a) => (a as THREE.InstancedBufferAttribute).isInstancedBufferAttribute) as THREE.InstancedBufferAttribute[];
    if (geoInst.length && (users.get(g) ?? 0) > 1) return;
    if (geoInst.some((a) => (a as any).isInterleavedBufferAttribute || a.meshPerAttribute !== 1)) return;
    // own sphere from the vertices (the geometry's cached one may predate an edit; leave it as the viewer has it)
    const pos = g.attributes.position as THREE.BufferAttribute;
    const bs = new THREE.Sphere();
    new THREE.Box3().setFromBufferAttribute(pos).getCenter(bs.center);
    const q = new THREE.Vector3();
    for (let i = 0; i < pos.count; i++) bs.radius = Math.max(bs.radius, q.fromBufferAttribute(pos, i).distanceTo(bs.center));
    const n = mesh.count;
    const c = new Float32Array(n * 4);
    const im = new THREE.Matrix4();
    const p = new THREE.Vector3();
    for (let i = 0; i < n; i++) {
      mesh.getMatrixAt(i, im);
      im.premultiply(mesh.matrixWorld);
      p.copy(bs.center).applyMatrix4(im);
      c.set([p.x, p.y, p.z, bs.radius * im.getMaxScaleOnAxis() * 1.001 + 1e-3], i * 4);
    }
    const attrs = [mesh.instanceMatrix as THREE.InstancedBufferAttribute, ...(mesh.instanceColor ? [mesh.instanceColor as THREE.InstancedBufferAttribute] : []), ...geoInst];
    culls!.push({ mesh, n, c, attrs: attrs.map((a) => ({ a, src: (a.array as any).slice() })) });
  });
}
const frustum = new THREE.Frustum();
const sph = new THREE.Sphere();
const sunV = new THREE.Vector3();
const SHADOW_STEPS = 10;
function cull(camera: THREE.Camera) {
  if (!culls) cullSetup();
  frustum.setFromProjectionMatrix(m4.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
  // woods_v3 has sun shadows on the eye camera: an instance outside the view frustum can still throw its shadow into it,
  // so it is kept when the sphere swept along the light direction (down to the ground, 50 m of fall at most) meets the
  // frustum. Conservative (keeps extra instances, never drops one whose shadow shows), so the frame is unchanged.
  const shadows = v.woodsLook === "woods_v3" || Boolean(v.eyeShadows);
  let reach = 0;
  if (shadows) {
    sunV.copy(v.sun.position).sub(v.sun.target.position).normalize();
    reach = Math.min(150, (50 * Math.sqrt(Math.max(0, 1 - sunV.y * sunV.y))) / Math.max(sunV.y, 0.3) + 5);
  }
  for (const k of culls!) {
    let m = 0;
    for (let i = 0; i < k.n; i++) {
      const cx = k.c[i * 4]!, cy = k.c[i * 4 + 1]!, cz = k.c[i * 4 + 2]!, r = k.c[i * 4 + 3]!;
      sph.center.set(cx, cy, cz);
      sph.radius = r;
      let keep = frustum.intersectsSphere(sph);
      for (let j = 1; shadows && !keep && j <= SHADOW_STEPS; j++) {
        const t = (reach * j) / SHADOW_STEPS;
        sph.center.set(cx - sunV.x * t, cy - sunV.y * t, cz - sunV.z * t);
        sph.radius = r + (reach / SHADOW_STEPS) * 0.6;
        keep = frustum.intersectsSphere(sph);
      }
      if (!keep) continue;
      for (const { a, src } of k.attrs) {
        const s = a.itemSize;
        (a.array as any).set(src.subarray(i * s, i * s + s), m * s);
      }
      m++;
    }
    for (const { a } of k.attrs) a.needsUpdate = true;
    k.mesh.count = m;
    k.mesh.frustumCulled = false;
  }
}

const cullOn = new URLSearchParams(location.search).get("cull") !== "0";

function frame(req: Req): string[] {
  const car = { id: EGO, ...req.car };
  const eye = v.eyeRenderer as THREE.WebGLRenderer;
  eye.setPixelRatio(1);
  const out: string[] = [];
  for (const c of req.cams) {
    view.setHidden((c.mode === "eye" ? others : [EGO, ...others]) as any);
    // places the car, wheels, sun / shadow frustum on the car, ripples (time); dt only eases the viewer's own camera
    view.sync([car as any], EGO as any, "chase" as any, 0.05, req.time);
    if (eye.domElement.width !== c.w || eye.domElement.height !== c.h) eye.setSize(c.w, c.h, false);
    eye.toneMappingExposure = v.renderer.toneMappingExposure;
    if (c.mode === "eye") {
      const b = basis(car.yaw);
      if (WORLD === "hillclimb") {
        // same hillclimb eye pose as view.ts renderEye: mount and aim fixed to the jeep, tilted by car.pitch
        const cp = Math.cos(car.pitch), sp = Math.sin(car.pitch);
        cam.position.set(car.x + b.fx * (1.05 * cp - 1.45 * sp), car.h + 1.05 * sp + 1.45 * cp, car.z + b.fz * (1.05 * cp - 1.45 * sp));
        cam.up.set(-b.fx * sp, cp, -b.fz * sp);
        cam.lookAt(car.x + b.fx * (40 * cp - 0.85 * sp), car.h + 40 * sp + 0.85 * cp, car.z + b.fz * (40 * cp - 0.85 * sp));
      } else {
        cam.position.set(car.x + b.fx * 1.05, car.h + 1.45, car.z + b.fz * 1.05);
        cam.up.set(0, 1, 0);
        cam.lookAt(car.x + b.fx * 40, car.h + 0.85 - car.pitch * 10, car.z + b.fz * 40);
      }
    } else {
      const [o, f, l, u] = [c.origin!, c.cf!, c.cl!, c.up!];
      const right = new THREE.Vector3(-l[0]!, -l[1]!, -l[2]!);
      const up = new THREE.Vector3(u[0], u[1], u[2]);
      const back = new THREE.Vector3(-f[0]!, -f[1]!, -f[2]!);
      cam.position.set(o[0]!, o[1]!, o[2]!);
      cam.quaternion.setFromRotationMatrix(m4.makeBasis(right, up, back));
    }
    cam.updateMatrixWorld();
    cam.far = v.eyeCam.far; // 800 (view.ts eyeCam) everywhere but the airless worlds (3200: ground to the horizon)
    const n = cam.near;
    cam.projectionMatrix.makePerspective((-c.cx * n) / c.fx, ((c.w - c.cx) * n) / c.fx, (c.cy * n) / c.fy, (-(c.h - c.cy) * n) / c.fy, n, cam.far);
    cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert();
    if (v.dome) v.dome.position.copy(cam.position);
    cam.matrixWorldInverse.copy(cam.matrixWorld).invert();
    if (cullOn) cull(cam);
    eye.render(v.scene, cam);
    out.push(eye.domElement.toDataURL("image/png"));
  }
  return out;
}

/** Draw calls / triangles of the last frame (eye renderer). */
function stats() {
  const r = (v.eyeRenderer as THREE.WebGLRenderer).info.render;
  return { calls: r.calls, triangles: r.triangles };
}

Object.assign(window, { rangeCam: { ready, info, frame, stats } });
