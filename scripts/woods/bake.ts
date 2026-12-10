// Impostor bake for woods_v2 conifers (run by bake.mjs; not part of the app bundle).
// Loads Poly Haven fir_sapling_medium (CC0, ~78 MB, NOT committed: download it to a scratch dir) and renders each
// chosen variant from 4 azimuths (0/45/90/135 deg) with an orthographic camera into 512x1024 RGBA tiles:
// albedo (unlit base colour, alpha = needle coverage), view-space normal (= tangent-space normal of the card) and depth.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const canvas = document.getElementById("c") as HTMLCanvasElement;
const r = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true });
r.setPixelRatio(1);
r.setSize(512, 1024, false);
r.outputColorSpace = THREE.SRGBColorSpace;
r.toneMapping = THREE.NoToneMapping;
r.setClearColor(0x000000, 0);

async function load(url: string) {
  const gltf = await new GLTFLoader().loadAsync(url);
  return gltf.scene;
}

function frame(obj: THREE.Object3D) {
  const box = new THREE.Box3().setFromObject(obj);
  const c = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3());
  // square footprint radius around the trunk axis (bbox centre in xz)
  const rad = Math.hypot(size.x, size.z) / 2;
  // 1:2 tiles: fit the height, or the silhouette half-width (~0.85 of the xz half-diagonal) if wider
  const halfH = Math.max(size.y / 2, rad * 0.85 * 2) * 1.02;
  return { c, size, halfH, minY: box.min.y, rad };
}

async function bake(url: string, node: string) {
  const root = await load(url);
  const obj = root.getObjectByName(node)!;
  obj.position.set(0, 0, 0);
  obj.updateMatrixWorld(true);
  const scene = new THREE.Scene();
  scene.add(obj);
  const f = frame(obj);
  const albedo = new Map<THREE.Mesh, THREE.Material | THREE.Material[]>();
  obj.traverse((o: any) => {
    if (!o.isMesh) return;
    albedo.set(o, o.material);
  });
  const basic = (m: any) =>
    new THREE.MeshBasicMaterial({ map: m.map ?? null, color: m.color ?? new THREE.Color(1, 1, 1), side: THREE.DoubleSide, alphaTest: m.alphaTest || 0, transparent: false });
  const normalMat = new THREE.MeshNormalMaterial({ side: THREE.DoubleSide });
  const depthMat = new THREE.MeshDepthMaterial({ side: THREE.DoubleSide });
  const out: Record<string, string[]> = { albedo: [], normal: [], depth: [] };
  const halfW = f.halfH / 2;
  const cam = new THREE.OrthographicCamera(-halfW, halfW, f.halfH, -f.halfH, 0.01, 4 * f.halfH + 2 * f.rad + 10);
  for (let k = 0; k < 4; k++) {
    const az = (k * Math.PI) / 4;
    const dist = f.rad + 5;
    cam.position.set(f.c.x + Math.sin(az) * dist, f.minY + f.halfH, f.c.z + Math.cos(az) * dist);
    cam.lookAt(f.c.x, f.minY + f.halfH, f.c.z);
    cam.near = dist - f.rad - 0.5;
    cam.far = dist + f.rad + 0.5;
    cam.updateProjectionMatrix();
    for (const pass of ["albedo", "normal", "depth"]) {
      obj.traverse((o: any) => {
        if (!o.isMesh) return;
        const m = albedo.get(o)!;
        if (pass === "albedo") o.material = Array.isArray(m) ? m.map(basic) : basic(m);
        else o.material = pass === "normal" ? normalMat : depthMat;
      });
      r.outputColorSpace = pass === "albedo" ? THREE.SRGBColorSpace : THREE.LinearSRGBColorSpace;
      r.render(scene, cam);
      out[pass].push(canvas.toDataURL("image/png"));
    }
  }
  return { out, frame: { halfH: f.halfH, halfW, rad: f.rad, height: f.size.y, minY: f.minY } };
}

Object.assign(window, { bake });
