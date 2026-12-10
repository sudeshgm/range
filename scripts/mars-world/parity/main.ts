// Parity harness: the real CourseView scene, rendered through a pinhole camera that matches mars_scene.py exactly.
// Driven by shoot.mjs; not part of the app bundle.
import * as THREE from "three";
import { CourseView } from "../../../src/range/view.ts";
import { createRace } from "../../../src/range/simulate.ts";

type Case = {
  name: string;
  width: number;
  height: number;
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  origin: number[];
  forward: number[];
  right: number[];
  up: number[];
  car: number[];
};

const canvas = document.getElementById("c") as HTMLCanvasElement;
canvas.width = 960;
canvas.height = 540;
canvas.style.width = "960px";
canvas.style.height = "540px";
const view = new CourseView(canvas);
const race = createRace("hellas");
view.setWorld(race.world);
const v = view as any;
const cam = new THREE.PerspectiveCamera(50, 16 / 9, 0.15, 800);

function hideCars() {
  for (const car of v.cars.values()) car.group.visible = false;
}

async function ready(timeoutMs = 60000) {
  const t0 = performance.now();
  while (performance.now() - t0 < timeoutMs) {
    const assets = (window as unknown as { __assets?: { rock: boolean } }).__assets;
    if (view.isDressed() && assets?.rock && v.pebbleGeo && v.hillGeo) return true;
    await new Promise((r) => setTimeout(r, 200));
  }
  return false;
}

function shoot(c: Case) {
  hideCars();
  const { width: W, height: H, fx, fy, cx, cy } = c;
  view.renderer.setPixelRatio(1);
  view.renderer.setSize(W, H, false);
  const near = 0.15;
  const far = 800;
  const p = new THREE.Matrix4().set(
    (2 * fx) / W, 0, 1 - (2 * cx) / W, 0,
    0, (2 * fy) / H, (2 * cy) / H - 1, 0,
    0, 0, -(far + near) / (far - near), (-2 * far * near) / (far - near),
    0, 0, -1, 0,
  );
  cam.projectionMatrix.copy(p);
  cam.projectionMatrixInverse.copy(p).invert();
  const right = new THREE.Vector3(...c.right);
  const up = new THREE.Vector3(...c.up);
  const back = new THREE.Vector3(...c.forward).multiplyScalar(-1);
  cam.position.set(c.origin[0]!, c.origin[1]!, c.origin[2]!);
  cam.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(right, up, back));
  cam.updateMatrixWorld(true);
  if (v.dome) v.dome.position.copy(cam.position);
  const focus = new THREE.Vector3(c.car[0], c.car[1], c.car[2]);
  v.sun.position.set(focus.x + v.sunDir.x * 80, v.sunDir.y * 90 + 20, focus.z + v.sunDir.z * 80);
  v.sun.target.position.copy(focus);
  v.sun.target.updateMatrixWorld();
  view.renderer.render(v.scene, cam);
  return view.renderer.domElement.toDataURL("image/png");
}

/** World positions + scales of the instanced far hills ("photo-hill"), for aiming cameras at them. */
function hills() {
  const out: number[][] = [];
  v.stage.traverse((o: any) => {
    if (o.name !== "photo-hill" || !o.isInstancedMesh) return;
    const m = new THREE.Matrix4();
    const p = new THREE.Vector3();
    const sc = new THREE.Vector3();
    const q = new THREE.Quaternion();
    for (let i = 0; i < o.count; i++) {
      o.getMatrixAt(i, m);
      m.decompose(p, q, sc);
      out.push([p.x, p.y, p.z, sc.x, sc.y, sc.z]);
    }
  });
  return out;
}

Object.assign(window, { parity: { ready, shoot, hills, look: view.marsLook } });

/**
 * Lighting probe: a flat white MeshStandardMaterial plane under exactly one of the Hellas lights (env / hemi / sun),
 * read back linear (no tone mapping), at several view elevations. Used to fit mars_scene.py's shading constants.
 */
function probe(opts: { light: "env" | "hemi" | "sun"; roughness: number; viewEl: number; albedo?: number; viewAz?: number }) {
  const r = view.renderer;
  const scene = new THREE.Scene();
  const albedo = opts.albedo ?? 0.25;
  if (opts.light === "env") scene.environment = v.envTex;
  if (opts.light === "hemi") {
    const h = new THREE.HemisphereLight(0xffffff, 0x000000, 1);
    h.color.copy(v.hemi.color);
    h.groundColor.copy(v.hemi.groundColor);
    h.intensity = v.hemi.intensity;
    scene.add(h);
  }
  if (opts.light === "sun") {
    const s = new THREE.DirectionalLight(v.sun.color, v.sun.intensity);
    s.position.copy(v.sunDir).multiplyScalar(50);
    scene.add(s);
    scene.add(s.target);
  }
  const plane = new THREE.Mesh(
    new THREE.PlaneGeometry(400, 400).rotateX(-Math.PI / 2),
    new THREE.MeshStandardMaterial({ color: new THREE.Color().setRGB(albedo, albedo, albedo, THREE.LinearSRGBColorSpace), roughness: opts.roughness, metalness: 0 }),
  );
  scene.add(plane);
  const c = new THREE.PerspectiveCamera(10, 1, 0.1, 1000);
  const el = (opts.viewEl * Math.PI) / 180;
  // camera azimuth: by default on the anti-sun side looking towards the sun (specular shows); viewAz rotates it (deg)
  const az = Math.atan2(v.sunDir.z, v.sunDir.x) + Math.PI + ((opts.viewAz ?? 0) * Math.PI) / 180;
  c.position.set(Math.cos(az) * Math.cos(el) * 20, Math.sin(el) * 20, Math.sin(az) * Math.cos(el) * 20);
  c.lookAt(0, 0, 0);
  const tm = r.toneMapping;
  const cs = r.outputColorSpace;
  r.toneMapping = THREE.NoToneMapping;
  r.outputColorSpace = THREE.LinearSRGBColorSpace;
  r.setPixelRatio(1);
  r.setSize(16, 16, false);
  r.render(scene, c);
  const gl = r.getContext();
  const px = new Uint8Array(4);
  gl.readPixels(8, 8, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
  r.toneMapping = tm;
  r.outputColorSpace = cs;
  plane.geometry.dispose();
  (plane.material as THREE.Material).dispose();
  return [px[0]! / 255, px[1]! / 255, px[2]! / 255];
}

/** Lambert response of the probe's sun (red channel, flat plane): intensity * colour.r * NdotL / pi. */
function sunInfo() {
  const n = v.sunDir.clone().normalize();
  return { lambertR: (v.sun.intensity * v.sun.color.r * n.y) / Math.PI };
}

Object.assign((window as unknown as { parity: object }).parity, { probe, sunInfo });
