#!/usr/bin/env node
// One-off converter for the suv_v4 open jeep (CC0, OpenGameArt "lowpoly soviet jeep" GAZ-67 by artie31):
//   node scripts/woods/gaz_v4_convert.mjs "<path to GAZ 67.fbx>" public/assets/cars/gaz67_v4.glb
// Loads the FBX (three FBXLoader in headless Chrome, units are cm, nose already at -z, left-hand drive) and bakes it into metres in
// the vehicle frame of view.ts (x right, y up, -z forward, origin between the axles on the ground):
//   - the four wheel centres sit on the plant axles: z = -1.4 / +1.4 m (wheelbase 2.8 m, the model's own is 2.07 m, so the body is
//     stretched along z by 2.8 / 2.066 = 1.355) and the wheels are dropped so that all four tyres touch the ground (the model's
//     front and rear tyre bottoms differ by 2 cm);
//   - width and height are scaled by 1.15 only (not 1.355) so it stays a jeep, not a van: 1.93 m wide, 1.8 m tall to the top of the
//     windscreen frame, track 1.67 m, wheels 0.83 m round (a wheel is scaled uniformly 1.15 about its own centre, so it stays round);
//   - the body above 0.5 m is squeezed to 0.92 of its height and lowered 0.06 m (bonnet share of the eye frame, see ASSETS.md);
//   - every wheel becomes its own node with the origin at the hub; body, details (lamps, mirror, bumper..), frame and steering wheel
//     are baked meshes. Phong materials become MeshStandard (same names and colours); the look is set in suv.ts makeSuvV4.
import { createServer } from "node:http";
import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { extname, resolve, dirname } from "node:path";
import { chromium } from "playwright";

const [src, out] = [resolve(process.argv[2]), resolve(process.argv[3])];
const three = resolve(dirname(new URL(import.meta.url).pathname), "../../node_modules/three");
const html = `<!doctype html><script type=importmap>{"imports":{"three":"/three/build/three.module.js","three/addons/":"/three/examples/jsm/"}}</script><script type=module>
import * as THREE from "three"; import {FBXLoader} from "three/addons/loaders/FBXLoader.js"; import {GLTFExporter} from "three/addons/exporters/GLTFExporter.js";
window.convert = async () => {
  const fbx = await new FBXLoader().loadAsync("/src.fbx");
  fbx.updateMatrixWorld(true);
  const mats = new Map();
  const swap = (m) => { if (!mats.has(m)) mats.set(m, new THREE.MeshStandardMaterial({ name: m.name, color: m.color, roughness: 0.6, metalness: 0 })); return mats.get(m); };
  const meshes = []; fbx.traverse((o) => { if (o.isMesh) meshes.push(o); });
  const wheels = meshes.filter((m) => /^wheel_/.test(m.name));
  const info = wheels.map((m) => { const g = m.geometry.clone().applyMatrix4(m.matrixWorld); g.computeBoundingBox(); const b = g.boundingBox; return { m, g, c: b.getCenter(new THREE.Vector3()), r: (b.max.y - b.min.y) / 2 }; });
  const zF = info.filter((w) => /F[LR]$/.test(w.m.name)).reduce((a, w) => a + w.c.z, 0) / 2;
  const zR = info.filter((w) => /R[LR]$/.test(w.m.name)).reduce((a, w) => a + w.c.z, 0) / 2;
  const xc = info.reduce((a, w) => a + w.c.x, 0) / 4, zc = (zF + zR) / 2;
  const ground = info.reduce((a, w) => a + (w.c.y - w.r), 0) / 4; // mean tyre bottom, lowered to y = 0
  const SQUEEZE = 0.92, LOWER = 0.06;
  const KXY = 1.15 / 100, KZ = 2.8 / (zR - zF);
  // UVs (the FBX has none): body parts get a box projection by dominant normal axis, 1 UV unit = 0.8 m (the wear / normal textures tile at
  // that size); wheels are un-indexed and get cylindrical UVs about their axle (x): u = 3 tyre-tread tiles round the circumference, v across.
  const boxUV = (g) => { const n = g.attributes.normal, p = g.attributes.position, uv = new Float32Array(p.count * 2);
    for (let i = 0; i < p.count; i++) { const ax = Math.abs(n.getX(i)), ay = Math.abs(n.getY(i)), az = Math.abs(n.getZ(i)); let u, v;
      if (ay >= ax && ay >= az) { u = p.getX(i); v = p.getZ(i); } else if (ax >= az) { u = p.getZ(i); v = p.getY(i); } else { u = p.getX(i); v = p.getY(i); }
      uv[i * 2] = u / 0.8; uv[i * 2 + 1] = v / 0.8; }
    g.setAttribute("uv", new THREE.BufferAttribute(uv, 2)); };
  const cylUV = (g0) => { const g = g0.index ? g0.toNonIndexed() : g0, p = g.attributes.position, uv = new Float32Array(p.count * 2);
    g.computeBoundingBox(); const wx = g.boundingBox.max.x - g.boundingBox.min.x;
    for (let t = 0; t < p.count; t += 3) { const a = [0, 1, 2].map((k) => Math.atan2(p.getY(t + k), p.getZ(t + k)));
      if (Math.max(...a) - Math.min(...a) > Math.PI) for (let k = 0; k < 3; k++) if (a[k] < 0) a[k] += 2 * Math.PI;
      for (let k = 0; k < 3; k++) { uv[(t + k) * 2] = (a[k] / (2 * Math.PI)) * 3; uv[(t + k) * 2 + 1] = p.getX(t + k) / wx + 0.5; } }
    g.setAttribute("uv", new THREE.BufferAttribute(uv, 2)); return g; };
  const root = new THREE.Group(); root.name = "gaz67_v4";
  for (const m of meshes) {
    if (/^wheel_/.test(m.name)) continue;
    const g = m.geometry.clone().applyMatrix4(m.matrixWorld);
    g.translate(-xc, -ground, -zc); g.scale(KXY, KXY, KZ); // x, y * 1.15, z * 1.355
    // Open jeep, but the shared eye camera sits 1.05 m ahead of the car centre and 1.45 m up: at the model's own height the bonnet and
    // fender crest fill 29-36 % of the frame (suv_v2 13-22 %, suv_v3 14-18 %). Everything but the frame and the wheels is squeezed to
    // SQUEEZE (0.92) of its height above y = 0.5 m and lowered by LOWER (0.06 m), so the nose top drops from 1.28 m to about 1.16 m.
    if (m.name !== "frame") { const pos = g.attributes.position; for (let i = 0; i < pos.count; i++) pos.setY(i, 0.5 + (pos.getY(i) - 0.5) * SQUEEZE - LOWER); g.computeBoundingBox(); g.computeBoundingSphere(); }
    boxUV(g);
    const mesh = new THREE.Mesh(g, Array.isArray(m.material) ? m.material.map(swap) : swap(m.material)); mesh.name = m.name; root.add(mesh);
  }
  for (const w of info) {
    const g = w.g.clone(); g.translate(-w.c.x, -w.c.y, -w.c.z); g.scale(KXY, KXY, KXY);
    const mesh = new THREE.Mesh(cylUV(g), w.m.material.map(swap)); mesh.name = w.m.name;
    mesh.position.set((w.c.x - xc) * KXY, w.r * KXY, (w.c.z - zc) * KZ); root.add(mesh);
  }
  root.updateMatrixWorld(true);
  const buf = await new GLTFExporter().parseAsync(root, { binary: true });
  const u8 = new Uint8Array(buf); let s = ""; for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode(...u8.subarray(i, i + 0x8000));
  return { b64: btoa(s), KZ, zF, zR, xc, zc, ground, radius: info.map((w) => w.r * KXY) };
};</script>`;
const srv = createServer((q, s) => {
  if (q.url === "/") { s.setHeader("content-type", "text/html"); return s.end(html); }
  if (q.url === "/src.fbx") return s.end(readFileSync(src));
  if (q.url.startsWith("/three/")) { const f = three + q.url.slice(6).split("?")[0]; if (existsSync(f)) { s.setHeader("content-type", extname(f) === ".js" ? "text/javascript" : "application/octet-stream"); return s.end(readFileSync(f)); } }
  s.statusCode = 404; s.end();
}).listen(5303);
const b = await chromium.launch({ executablePath: process.env.CHROME ?? "/usr/bin/google-chrome", args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"] });
const pg = await b.newPage(); pg.on("pageerror", (e) => console.log("pageerror", e.message));
await pg.goto("http://127.0.0.1:5303/");
const r = await pg.evaluate(() => window.convert());
writeFileSync(out, Buffer.from(r.b64, "base64"));
console.log("wrote", out, JSON.stringify({ ...r, b64: undefined }));
await b.close(); srv.close();
