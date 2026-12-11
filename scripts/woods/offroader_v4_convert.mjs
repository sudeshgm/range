#!/usr/bin/env node
// One-off converter for the suv_v4 off-roader (CC0, OpenGameArt "soviet military off-road vehicle" by artie31):
//   node scripts/woods/offroader_v4_convert.mjs "<path to soviet military off-road vehicle.fbx>" public/assets/cars/offroader_v4.glb
// Loads the FBX (three FBXLoader in headless Chrome), wraps it in a node that scales it to metres so that the wheel centres sit on
// the plant axles (wheelbase 2.8 m: scale 2.8 / 360.774 cm), turns it so the nose points to -z (the vehicle frame of view.ts),
// swaps Phong for MeshStandard materials (same colours / names) and exports a GLB. Nothing else is edited: the body is one
// mesh with 10 named materials, the four wheels are separate meshes.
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
  const mats = new Map();
  fbx.traverse((o) => { if (!o.isMesh) return; const a = Array.isArray(o.material) ? o.material : [o.material];
    const n = a.map((m) => { if (!mats.has(m)) { const metal = /metal|mirror/.test(m.name) ? 0.8 : 0; mats.set(m, new THREE.MeshStandardMaterial({ name: m.name, color: m.color, roughness: /rubber|plastic/.test(m.name) ? 0.85 : 0.5, metalness: metal, emissive: m.emissive ?? 0x000000 })); } return mats.get(m); });
    o.material = Array.isArray(o.material) ? n : n[0]; });
  const k = 2.8 / 360.774; // wheelbase 2.8 m
  // The model is a UAZ-469 lookalike at 4.8 x 2.3 x 2.3 m once the wheel centres sit on the 2.8 m axles (the real vehicle has a
  // 2.38 m wheelbase), so its bonnet (1.5 m) would reach the 1.45 m eye camera. The body (not the wheels) is squeezed to
  // 0.85 wide x 0.87 tall (about Defender 110 proportions: 1.96 x 2.0 m, bonnet 1.3 m); the wheels and their centres are untouched.
  const SQUEEZE = [0.85, 0.87, 1.0];
  const body = fbx.children.find((c) => /body/i.test(c.name));
  const bw = new THREE.Group(); bw.name = "body_squeeze"; bw.scale.set(...SQUEEZE);
  fbx.add(bw); bw.add(body);
  const root = new THREE.Group(); root.name = "offroader_v4";
  root.add(fbx); root.scale.setScalar(k); root.rotation.y = Math.PI; root.position.z = ((190.702 - 170.072) / 2) * k;
  root.updateMatrixWorld(true);
  const buf = await new GLTFExporter().parseAsync(root, { binary: true });
  const u8 = new Uint8Array(buf); let s = ""; for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode(...u8.subarray(i, i + 0x8000));
  return btoa(s);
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
writeFileSync(out, Buffer.from(await pg.evaluate(() => window.convert()), "base64"));
console.log("wrote", out);
await b.close(); srv.close();
