// @ts-nocheck
/**
 * "suv_v2" vehicle look for the Underwood (woods) cars: a procedural mid-size SUV (no external asset, so nothing to
 * license), replacing the low-poly Kenney truck.glb only when `?suvlook=suv_v2` is set (SUV_LOOK_DEFAULT = "default"
 * keeps the truck). `?suvlook=suv_v3` is the same SUV muddied (dirtMaterial: splashed mud, caked tyres, trail dust, no clear
 * coat on muddy parts); since the off-road rework suv_v3 is a different body (makeOffroad: 56 cm sill, 35" tyres, rack, snorkel,
 * skid plates, tailgate spare; track 1.72 m, wheel radius 0.44 m, same plant axles). Visual only: the plant (plant.ts WHEELBASE 2.8 m, TRACK 1.6 m, BODY / SKIN collision radii) and
 * the eye camera pose (view.ts renderEye: 1.05 m forward, 1.45 m up) are untouched; the visual wheelbase is the
 * physics wheelbase, so the wheels sit where the plant puts its axles.
 *
 * Local frame as makeVehicle(): x = right, y = up (ground at 0), -z = forward. 4.62 m long, 1.88 m wide, 1.77 m tall, crossover-height bonnet (0.94-1.01 m, so the
 * eye camera sees about as much bonnet as with the truck),
 * 0.38 m wheels. Body: extruded side profile with wheel-arch cut-outs and bevelled edges; tapered glasshouse (tinted
 * glass, painted roof and D-pillars, black A/B pillars); clear-coat metallic paint; black plastic cladding, arches, sills
 * and bumpers; mesh grille; headlamps with chrome reflectors and LED running lights; tail lamps that light on braking;
 * mirrors, handles, roof rails, blank plates; tyres with sidewall and tread grooves on 5-spoke alloys with brake discs.
 */
import * as THREE from "three";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";

export type SuvLook = "default" | "suv_v2" | "suv_v3" | "suv_v4";
/** suv_v4 (the CC0 GAZ-67 open jeep) is the default Underwood car since 12 Dec 2026; ?suvlook=default picks the old Kenney truck, suv_v2 / suv_v3 the procedural SUV. */
export const SUV_LOOK_DEFAULT: SuvLook = "suv_v4";

export function readSuvLook(): SuvLook {
  try {
    const q = new URLSearchParams(window.location.search).get("suvlook");
    if (q === "default" || q === "suv_v2" || q === "suv_v3" || q === "suv_v4") return q;
  } catch {
    /* no window (node) */
  }
  return SUV_LOOK_DEFAULT;
}

const L = { front: -2.31, rear: 2.31, axleF: -1.4, axleR: 1.4, wheelR: 0.38, arch: 0.47, halfW: 0.93, track: 1.6 };

function sideShape() {
  const s = new THREE.Shape();
  // (x = along the car, front negative; y = up)
  s.moveTo(-2.29, 0.36);
  s.lineTo(-2.33, 0.5);
  s.quadraticCurveTo(-2.36, 0.68, -2.31, 0.8);
  s.quadraticCurveTo(-2.27, 0.92, -2.12, 0.94);
  s.lineTo(-1.6, 0.98);
  s.lineTo(-0.98, 1.01);
  s.lineTo(1.9, 1.07);
  s.quadraticCurveTo(2.24, 1.07, 2.3, 0.98);
  s.lineTo(2.33, 0.62);
  s.quadraticCurveTo(2.33, 0.42, 2.24, 0.36);
  s.lineTo(L.axleR + L.arch, 0.36);
  s.absarc(L.axleR, 0.36, L.arch, 0, Math.PI, false);
  s.lineTo(L.axleF + L.arch, 0.36);
  s.absarc(L.axleF, 0.36, L.arch, 0, Math.PI, false);
  s.lineTo(-2.29, 0.36);
  return s;
}

function glassShape() {
  const s = new THREE.Shape();
  s.moveTo(-1.0, 0.99);
  s.lineTo(-0.3, 1.64);
  s.quadraticCurveTo(-0.15, 1.7, 0.1, 1.71);
  s.lineTo(1.6, 1.71);
  s.quadraticCurveTo(1.86, 1.7, 1.93, 1.6);
  s.lineTo(2.12, 1.08);
  s.lineTo(2.0, 1.04);
  s.lineTo(-1.0, 0.99);
  return s;
}

/** Extrude a side profile across the car (centred, symmetric), mapped to the vehicle frame. */
function extrudeSide(shape: THREE.Shape, width: number, bevel: number) {
  const g = new THREE.ExtrudeGeometry(shape, { depth: width - 2 * bevel, bevelEnabled: true, bevelThickness: bevel, bevelSize: bevel * 0.8, bevelOffset: -bevel * 0.8, bevelSegments: 4, curveSegments: 20 });
  g.translate(0, 0, -(width - 2 * bevel) / 2);
  g.rotateY(-Math.PI / 2); // shape x (along the car) -> z, extrusion -> x
  return g;
}

function rbox(w: number, h: number, d: number, r: number, mat: THREE.Material, x: number, y: number, z: number) {
  const m = new THREE.Mesh(new RoundedBoxGeometry(w, h, d, 3, Math.min(r, w / 2 - 1e-3, h / 2 - 1e-3, d / 2 - 1e-3)), mat);
  m.position.set(x, y, z);
  return m;
}

function wheel(mats: { tyre: THREE.Material; rim: THREE.Material; disc: THREE.Material; hub: THREE.Material }) {
  const g = new THREE.Group();
  // tyre cross-section (radius, axial offset), lathed around the axle: tread with three grooves, rounded shoulders, sidewalls
  const R = L.wheelR;
  const hw = 0.118;
  const prof: [number, number][] = [
    [0.235, -hw * 0.82], [0.3, -hw], [R - 0.03, -hw * 0.98], [R - 0.008, -hw * 0.86], [R, -hw * 0.7],
    [R, -0.052], [R - 0.012, -0.048], [R - 0.012, -0.036], [R, -0.032], [R, -0.008], [R - 0.012, -0.004], [R - 0.012, 0.004], [R, 0.008],
    [R, 0.032], [R - 0.012, 0.036], [R - 0.012, 0.048], [R, 0.052],
    [R, hw * 0.7], [R - 0.008, hw * 0.86], [R - 0.03, hw * 0.98], [0.3, hw], [0.235, hw * 0.82],
  ];
  const tyreGeo = new THREE.LatheGeometry(prof.map(([r, y]) => new THREE.Vector2(r, y)), 48);
  tyreGeo.rotateZ(Math.PI / 2);
  g.add(new THREE.Mesh(tyreGeo, mats.tyre));
  // tread blocks (two staggered rows) and raised sidewall ribs, so the roll reads on screen
  const block = new THREE.BoxGeometry(0.044, 0.016, 0.052);
  const tread = new THREE.InstancedMesh(block, mats.tyre, 64);
  const rib = new THREE.BoxGeometry(0.012, 0.05, 0.016);
  const ribs = new THREE.InstancedMesh(rib, new THREE.MeshStandardMaterial({ color: 0x55575a, roughness: 0.8 }), 12);
  const m4 = new THREE.Matrix4();
  const q = new THREE.Quaternion();
  const ax = new THREE.Vector3(1, 0, 0);
  for (let k = 0; k < 64; k++) {
    const row = k % 2;
    const a = ((Math.floor(k / 2) + row * 0.5) / 32) * Math.PI * 2;
    q.setFromAxisAngle(ax, a);
    m4.compose(new THREE.Vector3(row ? 0.03 : -0.03, Math.cos(a) * (R + 0.004), Math.sin(a) * (R + 0.004)), q, new THREE.Vector3(1, 1, 1));
    tread.setMatrixAt(k, m4);
  }
  for (let k = 0; k < 12; k++) {
    const a = (k / 12) * Math.PI * 2;
    q.setFromAxisAngle(ax, a);
    m4.compose(new THREE.Vector3(hw * 0.97, Math.cos(a) * 0.3, Math.sin(a) * 0.3), q, new THREE.Vector3(1, 1, 1));
    ribs.setMatrixAt(k, m4);
  }
  g.add(tread, ribs);
  // brake disc and caliper-dark barrel
  const disc = new THREE.Mesh(new THREE.CylinderGeometry(0.17, 0.17, 0.03, 28), mats.disc);
  disc.rotation.z = Math.PI / 2;
  disc.position.x = -0.03;
  g.add(disc);
  const barrel = new THREE.Mesh(new THREE.CylinderGeometry(0.236, 0.236, 0.2, 32, 1, true), mats.disc);
  barrel.rotation.z = Math.PI / 2;
  g.add(barrel);
  // 5-spoke alloy face
  const face = new THREE.Shape();
  face.absarc(0, 0, 0.232, 0, Math.PI * 2, false);
  for (let k = 0; k < 5; k++) {
    const a0 = (k / 5) * Math.PI * 2 + 0.2;
    const a1 = a0 + Math.PI * 2 / 5 - 0.4;
    const hole = new THREE.Path();
    hole.absarc(0, 0, 0.19, a0, a1, false);
    hole.absarc(0, 0, 0.085, a1 - 0.08, a0 + 0.08, true);
    face.holes.push(hole);
  }
  const faceGeo = new THREE.ExtrudeGeometry(face, { depth: 0.025, bevelEnabled: true, bevelThickness: 0.008, bevelSize: 0.006, bevelSegments: 2, curveSegments: 24 });
  faceGeo.rotateY(Math.PI / 2);
  const outer = new THREE.Mesh(faceGeo, mats.rim);
  outer.position.x = 0.075;
  g.add(outer);
  const hub = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.05, 0.03, 16), mats.hub);
  hub.rotation.z = Math.PI / 2;
  hub.position.x = 0.105;
  g.add(hub);
  return g;
}

/**
 * suv_v3 only: per-vertex position for the dirt shader (`aDirt` = x, y, z, kind). Body parts: position in the car frame
 * (y = height above the ground, z = along the car, +z rear) so the mud can ride up the lower body; wheel parts (kind 1):
 * wheel-local position, so the mud turns with the wheel. Instanced tread blocks have no attribute and read (0, 0, 0, 1):
 * fully muddy.
 */
function tagDirt(root: THREE.Object3D, kind: 0 | 1) {
  root.updateMatrixWorld(true);
  const v = new THREE.Vector3();
  root.traverse((o) => {
    const m = o as THREE.Mesh;
    if (!m.isMesh || (m as THREE.InstancedMesh).isInstancedMesh) return;
    const g = m.geometry as THREE.BufferGeometry;
    const pos = g.getAttribute("position") as THREE.BufferAttribute;
    const arr = new Float32Array(pos.count * 4);
    for (let i = 0; i < pos.count; i++) {
      v.fromBufferAttribute(pos, i);
      if (kind === 0) v.applyMatrix4(m.matrixWorld);
      arr.set([v.x, v.y, v.z, kind], i * 4);
    }
    g.setAttribute("aDirt", new THREE.BufferAttribute(arr, 4));
  });
}

/**
 * suv_v3 dirt: red-brown mud splashed up the lower body (heavier at the rear), caked on tyres and rims, a film of trail
 * dust above; muddy parts lose their clear coat, metalness and gloss. Lamps (emissive) stay clean.
 */
function dirtMaterial(m: THREE.MeshStandardMaterial) {
  m.onBeforeCompile = (sh: any) => {
    sh.vertexShader = sh.vertexShader
      .replace("#include <common>", "#include <common>\nattribute vec4 aDirt;\nvarying vec4 vDirt;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvDirt = aDirt;");
    sh.fragmentShader = sh.fragmentShader
      .replace("#include <common>", `#include <common>
varying vec4 vDirt;
float dirtAmt = 0.0;
float dh(vec3 p) { return fract(sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453); }
float dn(vec3 p) {
  vec3 i = floor(p); vec3 f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(dh(i), dh(i + vec3(1, 0, 0)), f.x), mix(dh(i + vec3(0, 1, 0)), dh(i + vec3(1, 1, 0)), f.x), f.y),
             mix(mix(dh(i + vec3(0, 0, 1)), dh(i + vec3(1, 0, 1)), f.x), mix(dh(i + vec3(0, 1, 1)), dh(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}`)
      .replace("#include <color_fragment>", `#include <color_fragment>
  {
    vec3 p = vDirt.xyz;
    float wheel = step(0.5, vDirt.w);
    float n = dn(p * 7.0) * 0.5 + dn(p * 19.0) * 0.3 + dn(p * 53.0) * 0.2;
    float low = mix(smoothstep(1.25, 0.25, p.y), 0.9, wheel);
    float rear = 0.82 + 0.3 * smoothstep(-1.0, 2.2, p.z) * (1.0 - wheel);
    float mud = smoothstep(0.08, 0.5, clamp(low * rear * 1.6 - n * 0.9, 0.0, 1.0));
    float dust = (0.25 + 0.2 * n) * mix(smoothstep(0.35, 1.6, p.y), 0.8, wheel);
    vec3 mudC = mix(vec3(0.1, 0.062, 0.036), vec3(0.24, 0.16, 0.095), n);
    diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.36, 0.28, 0.2), dust * 0.55);
    diffuseColor.rgb = mix(diffuseColor.rgb, mudC, mud);
    dirtAmt = clamp(mud + dust * 0.35, 0.0, 1.0);
  }`)
      .replace("#include <roughnessmap_fragment>", "#include <roughnessmap_fragment>\nroughnessFactor = mix(roughnessFactor, 0.93, dirtAmt);")
      .replace("#include <metalnessmap_fragment>", "#include <metalnessmap_fragment>\nmetalnessFactor *= 1.0 - dirtAmt;")
      .replace("#include <lights_physical_fragment>", "#include <lights_physical_fragment>\n#ifdef USE_CLEARCOAT\n  material.clearcoat *= 1.0 - dirtAmt;\n#endif");
  };
  m.customProgramCacheKey = () => "suv-v3-dirt";
  m.needsUpdate = true;
}

/**
 * suv_v3 contact shadow: a soft dark pad under the body and darker blobs under the four tyres, so the SUV sits on the
 * ground instead of hovering above its (offset) sun shadow. Alpha-blended black, no depth write, fogged like the ground.
 */
function contactShadow(track = L.track, axleF = L.axleF, axleR = L.axleR) {
  const W = 128;
  const H = 256;
  const c = document.createElement("canvas");
  c.width = W;
  c.height = H;
  const g = c.getContext("2d")!;
  const pxW = W / 2.8; // px per metre across the car
  const pxH = H / 5.6; // along it
  const blob = (x: number, y: number, rx: number, ry: number, a: number) => {
    g.save();
    g.translate(W / 2 + x * pxW, H / 2 + y * pxH);
    g.scale(rx * pxW, ry * pxH);
    const grad = g.createRadialGradient(0, 0, 0, 0, 0, 1);
    grad.addColorStop(0, `rgba(0,0,0,${a})`);
    grad.addColorStop(0.55, `rgba(0,0,0,${a * 0.5})`);
    grad.addColorStop(1, "rgba(0,0,0,0)");
    g.fillStyle = grad;
    g.fillRect(-1, -1, 2, 2);
    g.restore();
  };
  blob(0, 0, 1.4, 2.7, 0.5);
  for (const sx of [-1, 1]) for (const z of [axleF, axleR]) blob(sx * (track / 2), z, 0.5, 0.75, 0.55);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.MeshBasicMaterial({
    map: tex, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4,
  });
  const geo = new THREE.PlaneGeometry(2.8, 5.6);
  geo.rotateX(-Math.PI / 2);
  const m = new THREE.Mesh(geo, mat);
  m.position.y = 0.04;
  m.renderOrder = 1;
  m.name = "suv-contact-shadow";
  return m;
}

// ---------------------------------------------------------------------------------------------------------------------
// suv_v3 off-roader body. Same plant axles (wheelbase 2.8 m); track widened to 1.72 m for the chunkier tyres (visual only).
const O = { axleF: -1.4, axleR: 1.4, wheelR: 0.44, track: 1.72, sill: 0.56, arch: 0.47, belt: 1.16, roof: 1.92 };

function offSideShape() {
  const s = new THREE.Shape();
  const y0 = O.sill;
  // (x = along the car, front negative; y = up): short upright nose (front face 0.6 m ahead of the front axle, was 0.9 m: boxy
  // Defender / Wrangler / Land Cruiser proportions), tall flat bonnet near the belt line, vertical tail, raised sill
  s.moveTo(-1.96, y0);
  s.lineTo(-2.0, 0.7);
  s.lineTo(-2.0, 1.0);
  s.quadraticCurveTo(-2.0, 1.09, -1.92, 1.1);
  s.lineTo(-1.5, 1.125);
  s.lineTo(-1.1, 1.155);
  s.lineTo(-0.98, O.belt);
  s.lineTo(2.2, O.belt);
  s.quadraticCurveTo(2.3, O.belt, 2.32, 1.06);
  s.lineTo(2.34, 0.7);
  s.lineTo(2.28, y0);
  s.lineTo(O.axleR + O.arch, y0);
  s.absarc(O.axleR, y0, O.arch, 0, Math.PI, false);
  s.lineTo(O.axleF + O.arch, y0);
  s.absarc(O.axleF, y0, O.arch, 0, Math.PI, false);
  s.lineTo(-1.96, y0);
  return s;
}

function offGlassShape() {
  const s = new THREE.Shape();
  s.moveTo(-0.98, O.belt - 0.01);
  s.lineTo(-0.62, 1.9);
  s.lineTo(2.08, 1.9);
  s.lineTo(2.14, O.belt - 0.01);
  return s;
}

/** Cylinder between two points (car frame). */
function tube(a: [number, number, number], b: [number, number, number], r: number, mat: THREE.Material, seg = 10) {
  const va = new THREE.Vector3(...a);
  const vb = new THREE.Vector3(...b);
  const len = va.distanceTo(vb);
  const m = new THREE.Mesh(new THREE.CylinderGeometry(r, r, len, seg), mat);
  m.position.copy(va).add(vb).multiplyScalar(0.5);
  m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), vb.clone().sub(va).normalize());
  return m;
}

/** 35" all-terrain tyre (block tread, shoulder lugs, tall sidewall) on a steel beadlock-style wheel. Axle along x, face +x. */
function offWheel(mats: { tyre: THREE.Material; rim: THREE.Material; disc: THREE.Material; hub: THREE.Material; bolt: THREE.Material }) {
  const g = new THREE.Group();
  const R = O.wheelR;
  const hw = 0.15;
  const base = R - 0.034; // tread base; the lugs stand 3.4 cm proud of it
  const prof: [number, number][] = [
    [0.235, -hw * 0.7], [0.27, -hw * 0.98], [0.34, -hw * 1.06], [base - 0.03, -hw * 1.0], [base, -hw * 0.84], [base + 0.006, -hw * 0.6],
    [base + 0.006, hw * 0.6], [base, hw * 0.84], [base - 0.03, hw * 1.0], [0.34, hw * 1.06], [0.27, hw * 0.98], [0.235, hw * 0.7],
  ];
  const tyreGeo = new THREE.LatheGeometry(prof.map(([r, y]) => new THREE.Vector2(r, y)), 56);
  tyreGeo.rotateZ(Math.PI / 2);
  g.add(new THREE.Mesh(tyreGeo, mats.tyre));
  const m4 = new THREE.Matrix4();
  const q = new THREE.Quaternion();
  const ax = new THREE.Vector3(1, 0, 0);
  const one = new THREE.Vector3(1, 1, 1);
  // tread: three staggered rows of blocks across the face
  const N = 30;
  const rows = [-0.085, 0, 0.085];
  const treadG = new THREE.BoxGeometry(0.066, 0.04, 0.078);
  const tread = new THREE.InstancedMesh(treadG, mats.tyre, N * rows.length);
  let k = 0;
  rows.forEach((x, ri) => {
    for (let i = 0; i < N; i++) {
      const a = ((i + (ri % 2) * 0.5) / N) * Math.PI * 2;
      q.setFromAxisAngle(ax, a);
      m4.compose(new THREE.Vector3(x, Math.cos(a) * (base + 0.012), Math.sin(a) * (base + 0.012)), q, one);
      tread.setMatrixAt(k++, m4);
    }
  });
  // shoulder / sidewall lugs: wrap round the edge so the tread reads from the side
  const lugG = new THREE.BoxGeometry(0.05, 0.075, 0.062);
  const lugs = new THREE.InstancedMesh(lugG, mats.tyre, N * 2);
  k = 0;
  for (const sx of [-1, 1])
    for (let i = 0; i < N; i++) {
      const a = ((i + (sx > 0 ? 0.5 : 0)) / N) * Math.PI * 2;
      q.setFromAxisAngle(ax, a);
      m4.compose(new THREE.Vector3(sx * (hw * 0.86), Math.cos(a) * (R - 0.034), Math.sin(a) * (R - 0.034)), q, one);
      lugs.setMatrixAt(k++, m4);
    }
  g.add(tread, lugs);
  // steel wheel: dished face, beadlock ring with bolts, hub cap with lug nuts; dark barrel and brake disc behind
  const barrel = new THREE.Mesh(new THREE.CylinderGeometry(0.236, 0.236, 0.26, 36, 1, true), mats.disc);
  barrel.rotation.z = Math.PI / 2;
  g.add(barrel);
  const disc = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.18, 0.03, 28), mats.disc);
  disc.rotation.z = Math.PI / 2;
  disc.position.x = -0.04;
  g.add(disc);
  const face = new THREE.Mesh(new THREE.CylinderGeometry(0.222, 0.222, 0.026, 40), mats.rim);
  face.rotation.z = Math.PI / 2;
  face.position.x = 0.07;
  g.add(face);
  const ring = new THREE.Mesh(new THREE.TorusGeometry(0.236, 0.022, 10, 48), mats.rim);
  ring.rotation.y = Math.PI / 2;
  ring.position.x = 0.12;
  g.add(ring);
  const boltG = new THREE.CylinderGeometry(0.0125, 0.0125, 0.026, 8);
  const bolts = new THREE.InstancedMesh(boltG, mats.bolt, 24);
  for (let i = 0; i < 24; i++) {
    const a = (i / 24) * Math.PI * 2;
    q.setFromAxisAngle(new THREE.Vector3(0, 0, 1), Math.PI / 2);
    m4.compose(new THREE.Vector3(0.138, Math.cos(a) * 0.236, Math.sin(a) * 0.236), q, one);
    bolts.setMatrixAt(i, m4);
  }
  g.add(bolts);
  for (let i = 0; i < 6; i++) {
    const a = (i / 6) * Math.PI * 2;
    const nut = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.014, 0.03, 6), mats.bolt);
    nut.rotation.z = Math.PI / 2;
    nut.position.set(0.1, Math.cos(a) * 0.09, Math.sin(a) * 0.09);
    g.add(nut);
  }
  const hub = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.066, 0.04, 20), mats.hub);
  hub.rotation.z = Math.PI / 2;
  hub.position.x = 0.1;
  g.add(hub);
  return g;
}

/**
 * suv_v3 body: a high-clearance off-roader on the same plant axles. Raised sill (56 cm) with rock sliders, skid plates,
 * recovery shackles, chunky tyres on beadlock steel wheels, fender flares, boxy upright cabin, roof rack with light bar,
 * snorkel and a tailgate spare. The bonnet slopes down to 0.96 m at the nose (crossover: 0.94 m), so the rover eye camera (unchanged,
 * view.ts renderEye, 1.05 m forward / 1.45 m up) loses only a few percent of the frame to it.
 */
function makeOffroad(paint: number) {
  const group = new THREE.Group();
  const body = new THREE.MeshPhysicalMaterial({ color: paint, metalness: 0.55, roughness: 0.32, clearcoat: 1, clearcoatRoughness: 0.06 });
  const plastic = new THREE.MeshStandardMaterial({ color: 0x17181a, roughness: 0.78, metalness: 0.0 });
  const gloss = new THREE.MeshPhysicalMaterial({ color: 0x0d0e10, roughness: 0.25, metalness: 0.2, clearcoat: 0.6 });
  const glass = new THREE.MeshPhysicalMaterial({ color: 0x0f1418, roughness: 0.04, metalness: 0.1, clearcoat: 1, clearcoatRoughness: 0.02, reflectivity: 0.6 });
  const chrome = new THREE.MeshStandardMaterial({ color: 0xd8dade, roughness: 0.12, metalness: 1.0 });
  const lens = new THREE.MeshPhysicalMaterial({ color: 0xc9d2d8, roughness: 0.05, metalness: 0.85, clearcoat: 1 });
  const drl = new THREE.MeshStandardMaterial({ color: 0xffffff, emissive: 0xf4f6ff, emissiveIntensity: 1.4 });
  const amber = new THREE.MeshStandardMaterial({ color: 0xc87818, roughness: 0.3, emissive: 0x2a1404 });
  const tail = new THREE.MeshStandardMaterial({ color: 0x6a0a08, roughness: 0.18, metalness: 0.1, emissive: 0x1a0504, emissiveIntensity: 0.35 });
  const plate = new THREE.MeshStandardMaterial({ color: 0xe8e6de, roughness: 0.5 });
  const tyre = new THREE.MeshStandardMaterial({ color: 0x1a1a1b, roughness: 0.92, metalness: 0 });
  const rim = new THREE.MeshStandardMaterial({ color: 0x8c9094, roughness: 0.42, metalness: 0.85 });
  const disc = new THREE.MeshStandardMaterial({ color: 0x33353a, roughness: 0.6, metalness: 0.7 });
  const bolt = new THREE.MeshStandardMaterial({ color: 0x15161a, roughness: 0.5, metalness: 0.8 });
  const steel = new THREE.MeshStandardMaterial({ color: 0x6d7175, roughness: 0.5, metalness: 0.85 });
  const rack = new THREE.MeshStandardMaterial({ color: 0x1d1e21, roughness: 0.55, metalness: 0.5 });
  const olive = new THREE.MeshStandardMaterial({ color: 0x5b6a3a, roughness: 0.6, metalness: 0.2 });
  const red = new THREE.MeshStandardMaterial({ color: 0xc4231a, roughness: 0.45, metalness: 0.3 });
  const yellow = new THREE.MeshStandardMaterial({ color: 0xd9a21b, roughness: 0.4, metalness: 0.4 });
  const add = (m: THREE.Object3D) => {
    group.add(m);
    return m;
  };
  const y0 = O.sill;

  // body shell and glasshouse
  add(new THREE.Mesh(extrudeSide(offSideShape(), 1.94, 0.07), body));
  const gh = extrudeSide(offGlassShape(), 1.7, 0.05);
  const p = gh.getAttribute("position") as THREE.BufferAttribute;
  for (let i = 0; i < p.count; i++) {
    const t = Math.min(1, Math.max(0, (p.getY(i) - O.belt) / 0.74));
    p.setX(i, p.getX(i) * (1 - 0.06 * t));
  }
  gh.computeVertexNormals();
  add(new THREE.Mesh(gh, glass));
  add(rbox(1.62, 0.07, 2.84, 0.03, body, 0, O.roof, 0.74)); // flat roof
  for (const sx of [-1, 1]) {
    const a = rbox(0.06, 0.82, 0.07, 0.015, gloss, sx * 0.83, 1.53, -0.8); // A pillar
    a.rotation.x = 0.46;
    add(a);
    add(rbox(0.06, 0.76, 0.1, 0.015, gloss, sx * 0.855, 1.54, 0.55)); // B pillar
    add(rbox(0.06, 0.78, 0.22, 0.02, body, sx * 0.84, 1.54, 2.06)); // D pillar
    // doors: seams, handles, mirrors on arms
    for (const z of [-0.86, 0.38, 1.38]) add(rbox(0.012, 0.52, 0.008, 0.003, plastic, sx * 0.975, 0.9, z));
    for (const z of [-0.2, 0.95]) add(rbox(0.03, 0.035, 0.16, 0.012, chrome, sx * 0.985, 1.05, z));
    add(rbox(0.05, 0.04, 0.16, 0.015, plastic, sx * 0.99, 1.19, -0.9));
    add(rbox(0.1, 0.17, 0.11, 0.035, body, sx * 1.12, 1.3, -0.9));
    add(rbox(0.12, 0.03, 0.03, 0.01, plastic, sx * 1.04, 1.2, -0.9));
    // rock sliders and body mounts
    add(tube([sx * 1.0, 0.47, -0.95], [sx * 1.0, 0.47, 0.95], 0.052, steel));
    for (const z of [-0.85, 0, 0.85]) add(rbox(0.05, 0.12, 0.06, 0.012, steel, sx * 0.97, 0.52, z));
    // fender flares
    for (const az of [O.axleF, O.axleR]) {
      const flare = new THREE.Mesh(new THREE.TorusGeometry(O.arch + 0.02, 0.05, 8, 28, Math.PI), plastic);
      flare.rotation.y = Math.PI / 2;
      flare.position.set(sx * 1.0, y0, az);
      flare.scale.set(1, 1, 1.9);
      add(flare);
    }
    // round headlamps with LED rings, indicators, fog lamps; vertical tail lamps
    const hl = new THREE.Mesh(new THREE.CylinderGeometry(0.085, 0.085, 0.06, 28), lens);
    hl.rotation.x = Math.PI / 2;
    hl.position.set(sx * 0.7, 0.9, -2.02);
    add(hl);
    const ringL = new THREE.Mesh(new THREE.TorusGeometry(0.097, 0.01, 8, 28), drl);
    ringL.position.set(sx * 0.7, 0.9, -2.05);
    add(ringL);
    add(rbox(0.1, 0.05, 0.05, 0.02, amber, sx * 0.93, 0.84, -1.98));
    add(rbox(0.13, 0.07, 0.05, 0.02, lens, sx * 0.62, 0.64, -2.2)); // fog lamps in the bumper
    add(rbox(0.12, 0.36, 0.08, 0.035, tail, sx * 0.93, 0.98, 2.3));
  }
  // front: grille, steel bumper with winch plate, skid plate, plate
  add(rbox(0.9, 0.3, 0.08, 0.04, gloss, 0, 0.86, -2.0));
  for (const y of [0.78, 0.86, 0.94]) add(rbox(0.84, 0.018, 0.03, 0.008, plastic, 0, y, -2.04));
  add(rbox(2.0, 0.2, 0.2, 0.06, plastic, 0, 0.64, -2.1));
  add(rbox(0.62, 0.14, 0.16, 0.03, steel, 0, 0.64, -2.2)); // winch housing
  add(rbox(1.5, 0.05, 0.62, 0.02, steel, 0, 0.5, -1.75)); // front skid plate
  // rear: bumper, skid plate, plate, tailgate spare
  add(rbox(2.0, 0.22, 0.2, 0.06, plastic, 0, 0.64, 2.4));
  add(rbox(1.3, 0.05, 0.5, 0.02, steel, 0, 0.5, 2.0)); // rear skid plate
  add(rbox(0.5, 0.11, 0.02, 0.008, plate, 0.55, 0.7, 2.51));
  // recovery shackles: red D-rings on bolted plates, front and rear
  for (const [z, s] of [[-2.22, -1], [2.52, 1]] as const)
    for (const sx of [-1, 1]) {
      add(rbox(0.1, 0.16, 0.04, 0.01, steel, sx * 0.72, 0.62, z));
      const ringR = new THREE.Mesh(new THREE.TorusGeometry(0.055, 0.014, 8, 20), red);
      ringR.position.set(sx * 0.72, 0.56, z + s * 0.035);
      add(ringR);
    }
  // underbody: skid, axles, diffs, driveshaft, dampers (all visible through the raised gap)
  add(rbox(1.2, 0.06, 2.2, 0.02, plastic, 0, 0.5, 0));
  for (const az of [O.axleF, O.axleR]) {
    add(tube([-O.track / 2, O.wheelR, az], [O.track / 2, O.wheelR, az], 0.05, plastic, 12));
    const diff = new THREE.Mesh(new THREE.SphereGeometry(0.15, 16, 12), disc);
    diff.position.set(0.08, O.wheelR, az + (az < 0 ? 0.05 : -0.05));
    diff.scale.set(1, 0.9, 0.85);
    add(diff);
    for (const sx of [-1, 1]) add(tube([sx * 0.58, O.wheelR + 0.06, az + 0.14], [sx * 0.62, 1.0, az + 0.14], 0.03, yellow, 8));
  }
  add(tube([0, 0.5, O.axleF], [0, 0.48, O.axleR], 0.035, plastic, 8));
  // roof rack with light bar, cargo box and jerry can
  const rz0 = -0.4;
  const rz1 = 2.0;
  for (const sx of [-1, 1]) add(rbox(0.04, 0.04, rz1 - rz0, 0.012, rack, sx * 0.72, 2.07, (rz0 + rz1) / 2));
  for (const z of [rz0, rz1]) add(rbox(1.48, 0.04, 0.04, 0.012, rack, 0, 2.07, z));
  for (let i = 0; i < 9; i++) add(rbox(1.44, 0.024, 0.03, 0.008, rack, 0, 2.065, rz0 + 0.15 + i * 0.26));
  for (const sx of [-1, 1]) for (const z of [rz0 + 0.1, 0.75, rz1 - 0.1]) add(rbox(0.05, 0.1, 0.05, 0.012, rack, sx * 0.72, 1.99, z));
  add(rbox(1.0, 0.07, 0.07, 0.02, gloss, 0, 2.14, rz0 + 0.04));
  add(rbox(0.96, 0.04, 0.02, 0.01, drl, 0, 2.14, rz0 - 0.005));
  add(rbox(0.9, 0.3, 0.55, 0.05, plastic, -0.2, 2.25, 1.15));
  add(rbox(0.36, 0.46, 0.18, 0.03, olive, 0.45, 2.32, 1.72));
  // snorkel up the right A pillar to a forward-facing ram head
  add(tube([0.97, 0.98, -1.3], [0.97, 1.2, -0.96], 0.045, plastic, 10));
  add(tube([0.97, 1.18, -0.97], [0.97, 1.96, -0.62], 0.045, plastic, 10));
  add(tube([0.97, 1.98, -0.62], [0.97, 2.0, -0.8], 0.062, plastic, 12));
  add(rbox(0.12, 0.2, 0.14, 0.03, plastic, 0.97, 1.05, -1.33));
  if (true) tagDirt(group, 0);

  // spare wheel on the tailgate (static, face outward)
  const mats = { tyre, rim, disc, hub: chrome, bolt };
  const spare = offWheel(mats);
  tagDirt(spare, 1);
  spare.rotation.y = -Math.PI / 2;
  spare.position.set(0, 1.28, 2.6);
  add(spare);
  add(rbox(0.3, 0.1, 0.12, 0.02, steel, 0, 1.28, 2.42));

  // wheels: plant axles (wheelbase 2.8 m), widened track
  const wheels: THREE.Object3D[] = [];
  const steered: THREE.Group[] = [];
  for (const sx of [-1, 1])
    for (const [az, front] of [[O.axleF, true], [O.axleR, false]] as const) {
      const w = offWheel(mats);
      tagDirt(w, 1);
      if (sx < 0) w.rotation.y = Math.PI;
      const spin = new THREE.Group();
      spin.add(w);
      if (front) {
        const pivot = new THREE.Group();
        pivot.position.set(sx * (O.track / 2), O.wheelR, az);
        pivot.add(spin);
        group.add(pivot);
        steered.push(pivot);
      } else {
        spin.position.set(sx * (O.track / 2), O.wheelR, az);
        group.add(spin);
      }
      wheels.push(spin);
    }
  for (const m of [body, plastic, gloss, glass, chrome, tyre, rim, disc, plate, steel, rack, olive, red, yellow, bolt]) dirtMaterial(m);
  group.traverse((o) => {
    const m = o as THREE.Mesh;
    if (m.isMesh) {
      m.castShadow = true;
      m.receiveShadow = true;
    }
  });
  group.add(contactShadow(O.track, O.axleF, O.axleR));
  // view.ts sync(): rotation.x += ds * spinPerMetre, so the roll stays consistent with the visual radius
  return { group, wheels, steered, lampMat: new THREE.MeshStandardMaterial(), brakeMats: [tail], spinPerMetre: -1 / O.wheelR };
}

/** Same return shape as view.ts makeVehicle(): wheels spin about x, `steered` pivots turn about y. suv_v3 (`mud`) is the off-roader. */
export function makeSuvV2(paint: number, mud = false) {
  if (mud) return makeOffroad(paint);
  const group = new THREE.Group();
  const body = new THREE.MeshPhysicalMaterial({ color: paint, metalness: 0.55, roughness: 0.32, clearcoat: 1, clearcoatRoughness: 0.06 });
  const plastic = new THREE.MeshStandardMaterial({ color: 0x17181a, roughness: 0.78, metalness: 0.0 });
  const gloss = new THREE.MeshPhysicalMaterial({ color: 0x0d0e10, roughness: 0.25, metalness: 0.2, clearcoat: 0.6 });
  const glass = new THREE.MeshPhysicalMaterial({ color: 0x0f1418, roughness: 0.04, metalness: 0.1, clearcoat: 1, clearcoatRoughness: 0.02, reflectivity: 0.6 });
  const chrome = new THREE.MeshStandardMaterial({ color: 0xd8dade, roughness: 0.12, metalness: 1.0 });
  const lens = new THREE.MeshPhysicalMaterial({ color: 0xc9d2d8, roughness: 0.05, metalness: 0.85, clearcoat: 1 });
  const drl = new THREE.MeshStandardMaterial({ color: 0xffffff, emissive: 0xf4f6ff, emissiveIntensity: 1.4 });
  const amber = new THREE.MeshStandardMaterial({ color: 0xc87818, roughness: 0.3, emissive: 0x2a1404 });
  const tail = new THREE.MeshStandardMaterial({ color: 0x6a0a08, roughness: 0.18, metalness: 0.1, emissive: 0x1a0504, emissiveIntensity: 0.35 });
  const plate = new THREE.MeshStandardMaterial({ color: 0xe8e6de, roughness: 0.5 });
  const tyre = new THREE.MeshStandardMaterial({ color: 0x1a1a1b, roughness: 0.9, metalness: 0 });
  const rim = new THREE.MeshStandardMaterial({ color: 0xb9bcc0, roughness: 0.28, metalness: 0.9 });
  const disc = new THREE.MeshStandardMaterial({ color: 0x3a3c3f, roughness: 0.55, metalness: 0.7 });
  const add = (m: THREE.Object3D) => {
    group.add(m);
    return m;
  };

  // body shell and glasshouse
  add(new THREE.Mesh(extrudeSide(sideShape(), 1.88, 0.07), body));
  const gh = extrudeSide(glassShape(), 1.66, 0.05);
  const p = gh.getAttribute("position") as THREE.BufferAttribute;
  for (let i = 0; i < p.count; i++) {
    const t = Math.min(1, Math.max(0, (p.getY(i) - 1.02) / 0.68));
    p.setX(i, p.getX(i) * (1 - 0.13 * t)); // tumblehome
  }
  gh.computeVertexNormals();
  add(new THREE.Mesh(gh, glass));
  // painted roof panel and D-pillars over the glass, black A/B pillars
  const roof = rbox(1.36, 0.05, 1.72, 0.022, body, 0, 1.715, 0.83);
  add(roof);
  for (const sx of [-1, 1]) {
    const d = rbox(0.03, 0.5, 0.34, 0.012, body, sx * 0.735, 1.39, 1.83);
    d.rotation.z = sx * 0.13;
    d.rotation.x = -0.24;
    add(d);
    const b = rbox(0.025, 0.6, 0.09, 0.01, gloss, sx * 0.765, 1.35, 0.42);
    b.rotation.z = sx * 0.13;
    add(b);
    // door seams, handles, mirrors, sills, roof rails
    for (const z of [-0.86, 0.38, 1.38]) add(rbox(0.012, 0.56, 0.008, 0.003, plastic, sx * 0.945, 0.76, z));
    for (const z of [-0.2, 0.95]) add(rbox(0.03, 0.035, 0.16, 0.012, chrome, sx * 0.955, 0.95, z));
    const mirror = rbox(0.2, 0.15, 0.12, 0.04, body, sx * 1.02, 1.12, -0.82);
    add(mirror);
    add(rbox(0.05, 0.04, 0.08, 0.015, plastic, sx * 0.93, 1.08, -0.82));
    add(rbox(0.06, 0.13, 1.7, 0.04, plastic, sx * 0.93, 0.43, 0));
    add(rbox(0.05, 0.035, 1.55, 0.015, plastic, sx * 0.6, 1.765, 0.85));
    for (const z of [0.15, 1.55]) add(rbox(0.05, 0.05, 0.08, 0.015, plastic, sx * 0.6, 1.74, z));
    // wheel-arch flares
    for (const az of [L.axleF, L.axleR]) {
      const flare = new THREE.Mesh(new THREE.TorusGeometry(L.arch + 0.02, 0.045, 8, 24, Math.PI), plastic);
      flare.rotation.y = Math.PI / 2;
      flare.position.set(sx * 0.925, 0.36, az);
      flare.scale.set(1, 1, 1.0);
      add(flare);
    }
    // headlamp: chrome reflector under a clear lens, LED running-light strip, amber indicator
    add(rbox(0.42, 0.13, 0.08, 0.035, lens, sx * 0.62, 0.84, -2.3));
    add(rbox(0.34, 0.025, 0.03, 0.01, drl, sx * 0.62, 0.895, -2.34));
    add(rbox(0.1, 0.05, 0.05, 0.02, amber, sx * 0.86, 0.8, -2.28));
    add(rbox(0.12, 0.06, 0.04, 0.018, lens, sx * 0.66, 0.47, -2.355)); // fog lamp
    // tail lamps (wrap onto the flank)
    add(rbox(0.36, 0.15, 0.08, 0.035, tail, sx * 0.66, 0.95, 2.29));
    const wrap = rbox(0.04, 0.14, 0.2, 0.015, tail, sx * 0.925, 0.95, 2.17);
    add(wrap);
  }
  // front: grille with slats, bumper, skid plate, plate
  add(rbox(1.0, 0.26, 0.08, 0.04, gloss, 0, 0.7, -2.3));
  for (const y of [0.63, 0.7, 0.77]) add(rbox(0.94, 0.018, 0.03, 0.008, chrome, 0, y, -2.34));
  add(rbox(1.84, 0.18, 0.16, 0.07, plastic, 0, 0.42, -2.27));
  add(rbox(0.9, 0.05, 0.3, 0.02, chrome, 0, 0.36, -2.18));
  add(rbox(0.5, 0.11, 0.02, 0.008, plate, 0, 0.535, -2.36));
  // rear: bumper, tailgate glass trim, plate, spoiler
  add(rbox(1.84, 0.22, 0.16, 0.07, plastic, 0, 0.45, 2.27));
  add(rbox(0.5, 0.11, 0.02, 0.008, plate, 0, 0.74, 2.33));
  add(rbox(1.3, 0.04, 0.22, 0.02, body, 0, 1.72, 2.02));
  add(rbox(1.5, 0.2, 3.3, 0.05, plastic, 0, 0.3, 0)); // underbody
  if (mud) tagDirt(group, 0);

  // wheels: same axles as the plant (wheelbase 2.8 m), track 1.6 m
  const wheels: THREE.Object3D[] = [];
  const steered: THREE.Group[] = [];
  const mats = { tyre, rim, disc, hub: chrome };
  for (const sx of [-1, 1])
    for (const [az, front] of [[L.axleF, true], [L.axleR, false]] as const) {
      const w = wheel(mats);
      if (mud) tagDirt(w, 1);
      if (sx < 0) w.rotation.y = Math.PI; // alloy face outward
      const spin = new THREE.Group(); // spins about x (view.ts sets rotation.x)
      spin.add(w);
      if (front) {
        const pivot = new THREE.Group();
        pivot.position.set(sx * (L.track / 2), L.wheelR, az);
        pivot.add(spin);
        group.add(pivot);
        steered.push(pivot);
      } else {
        spin.position.set(sx * (L.track / 2), L.wheelR, az);
        group.add(spin);
      }
      wheels.push(spin);
    }
  if (mud) for (const m of [body, plastic, gloss, glass, chrome, tyre, rim, disc, plate]) dirtMaterial(m);
  group.traverse((o) => {
    const m = o as THREE.Mesh;
    if (m.isMesh) {
      m.castShadow = true;
      m.receiveShadow = true;
    }
  });
  if (mud) group.add(contactShadow());
  // brake lamps: view.ts sync() drives lampMat.emissive (hex) and brakeMats (emissive + intensity)
  // view.ts sync(): rotation.x += ds * spinPerMetre (nose is -z, so rolling forward is a negative turn about +x);
  // front pivots take rotation.y = car.wheel (plant steering angle, + = left)
  return { group, wheels, steered, lampMat: new THREE.MeshStandardMaterial(), brakeMats: [tail], spinPerMetre: -1 / L.wheelR };
}

/**
 * suv_v4: a ready-made open jeep (public/assets/cars/gaz67_v4.glb, CC0 GAZ-67 "lowpoly soviet jeep" by artie31, see ASSETS.md)
 * instead of the code-built SUV. Prepared by scripts/woods/gaz_v4_convert.mjs: metres, nose to -z, origin between the axles on the
 * ground, the four wheel centres on the plant axles (+-1.4 m, wheelbase 2.8 m), track 1.67 m, wheel radius 0.417 m, 4.5 m long,
 * 1.93 m wide. Same return shape as makeSuvV2: each wheel is re-pivoted on its own centre so it spins (rotation.x) and the front
 * pair steers (pivot.rotation.y). The materials suit the woods_v2 lighting (ACES, hemisphere 0.55, forest probe 0.35: matte paint,
 * no clear coat), and none of them depends on woods_v3. Visual only.
 */
export const SUV_V4_URL = "/assets/cars/gaz67_v4.glb";
const V4 = { wheelR: 0.4167, track: 1.67, axleF: -1.4, axleR: 1.4 };

/** suv_v4 surface textures (public/assets/cars/gaz/, CC0, see ASSETS.md); loaded with the GLB so the first frame already has them. */
export type SuvV4Tex = { wear: THREE.Texture; paintNor: THREE.Texture; leather: THREE.Texture; leatherNor: THREE.Texture; tread: THREE.Texture };
export function loadSuvV4Tex(): Promise<SuvV4Tex> {
  const loader = new THREE.TextureLoader();
  const get = async (f: string, srgb: boolean, repeat = 1) => {
    const t = await loader.loadAsync(`/assets/cars/gaz/${f}`);
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    t.repeat.set(repeat, repeat);
    t.anisotropy = 4;
    return t;
  };
  return Promise.all([get("paint_wear.jpg", false), get("paint_nor.jpg", false), get("leather_diff.jpg", true, 3), get("leather_nor.jpg", false, 3), get("tread_nor.jpg", false)]).then(
    ([wear, paintNor, leather, leatherNor, tread]) => ({ wear, paintNor, leather, leatherNor, tread }),
  );
}

type Wear = { wear: THREE.Texture; body: boolean; dirt: number; scratch: number; chip: number; dirtCol: number; rings?: boolean };
/**
 * Worn, dusty surface for the GAZ materials: the wear texture (ambientCG PaintedMetal 004 / 006 / 013 channels, see gaz_textures.py) gives
 * scratches that show bare metal, a few chips down to rust, and a roughness variation; dirt (dust / dried mud) climbs the lower body, the wheel
 * arches and the whole chassis, and covers the tyres thinly. Object-space height and wheel positions are the model's own (metres, origin
 * between the axles on the ground); wheels use a noise mask instead. Everything is a function of the model and its textures: nothing random or
 * time dependent, so the viewer and the Python camera renderer draw the same pixels.
 */
function wearShader(mat: THREE.MeshStandardMaterial, w: Wear, key: string) {
  mat.customProgramCacheKey = () => `gaz-${key}`;
  mat.onBeforeCompile = (sh) => {
    sh.uniforms.tWear = { value: w.wear };
    sh.uniforms.uBody = { value: w.body ? 1 : 0 };
    sh.uniforms.uDirt = { value: w.dirt };
    sh.uniforms.uScratch = { value: w.scratch };
    sh.uniforms.uChip = { value: w.chip };
    sh.uniforms.uRing = { value: w.rings ? 1 : 0 };
    sh.uniforms.uDirtCol = { value: new THREE.Color(w.dirtCol) };
    sh.vertexShader = sh.vertexShader
      .replace("#include <common>", "#include <common>\nvarying vec2 vGuv;\nvarying vec3 vGp;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvGuv = uv;\nvGp = position;");
    sh.fragmentShader = sh.fragmentShader
      .replace(
        "#include <common>",
        "#include <common>\nvarying vec2 vGuv;\nvarying vec3 vGp;\nuniform sampler2D tWear;\nuniform float uBody, uDirt, uScratch, uChip, uRing;\nuniform vec3 uDirtCol;",
      )
      .replace(
        "#include <color_fragment>",
        `#include <color_fragment>
        vec3 gw = texture2D(tWear, vGuv).rgb;
        vec3 gw2 = texture2D(tWear, vGuv * 0.37 + vec2(0.31, 0.57)).rgb;
        float gDirt;
        if (uBody > 0.5) {
          float gh = vGp.y + (gw2.b - 0.5) * 0.55 + (gw.b - 0.5) * 0.2;
          float gArch = 1.0 - smoothstep(0.45, 0.95, length(vec2(abs(vGp.z) - 1.4, vGp.y - 0.417)));
          gDirt = max(1.0 - smoothstep(0.12, 0.62, gh), gArch * 0.85);
        } else {
          gDirt = smoothstep(0.25, 0.8, gw2.b + 0.25 * gw.b);
        }
        gDirt = clamp(gDirt * uDirt, 0.0, 1.0);
        float gScr = gw.r * uScratch * (1.0 - gDirt);
        float gChip = smoothstep(0.35, 0.75, gw.g * (0.5 + gw2.g)) * uChip * (1.0 - gDirt);
        diffuseColor.rgb *= 0.88 + 0.24 * gw.b;
        diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.30, 0.31, 0.31), gScr * 0.9);
        diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.17, 0.075, 0.04), gChip * 0.8);
        diffuseColor.rgb = mix(diffuseColor.rgb, uDirtCol * (0.7 + 0.6 * gw.b), gDirt * 0.8);
        float gR = length(vGp.yz);
        diffuseColor.rgb *= 1.0 - uRing * step(gR, 0.39) * (0.3 * smoothstep(0.55, 0.9, sin(gR * 150.0)) * step(0.2, gR) + 0.35 * (1.0 - smoothstep(0.0, 0.03, abs(gR - 0.33))));`,
      )
      .replace(
        "#include <roughnessmap_fragment>",
        `#include <roughnessmap_fragment>
        roughnessFactor = clamp(roughnessFactor * (0.75 + 0.55 * gw.b), 0.05, 1.0);
        roughnessFactor = mix(roughnessFactor, 0.34, gScr * 0.6);
        roughnessFactor = mix(roughnessFactor, 0.97, gDirt * 0.85);`,
      )
      .replace(
        "#include <metalnessmap_fragment>",
        `#include <metalnessmap_fragment>
        metalnessFactor = mix(metalnessFactor, 0.8, gScr * 0.6);
        metalnessFactor = mix(metalnessFactor, 0.0, gDirt * 0.85);`,
      );
  };
}

export function makeSuvV4(template: THREE.Object3D, paint: number, soft = false, tex: SuvV4Tex | null = null) {
  const group = new THREE.Group();
  const car = template.clone(true);
  group.add(car);
  group.updateMatrixWorld(true);
  const mk = (p: THREE.MeshStandardMaterialParameters) => new THREE.MeshStandardMaterial(p);
  const paintMat = mk({ color: paint, metalness: 0.12, roughness: 0.58 });
  const paintRim = mk({ color: paint, metalness: 0.12, roughness: 0.58 });
  const glass = mk({ color: 0x1a2226, roughness: 0.12, metalness: 0.2, transparent: true, opacity: 0.35, depthWrite: false });
  const chrome = mk({ color: 0x9a9da0, roughness: 0.42, metalness: 0.85 });
  const rubber = mk({ color: 0x1a1a1b, roughness: 0.92, metalness: 0 });
  const tyre = mk({ color: 0x1a1a1b, roughness: 0.92, metalness: 0 });
  const black = mk({ color: 0x17181a, roughness: 0.72, metalness: 0.15 });
  const metal = mk({ color: 0x232426, roughness: 0.55, metalness: 0.6 });
  const leather = mk({ color: 0x3b2c20, roughness: 0.82, metalness: 0 });
  const lamp = mk({ color: 0xe6e3d4, roughness: 0.2, metalness: 0.1, emissive: 0x2b2a22, emissiveIntensity: 0.4 });
  const tail = mk({ color: 0x8a0d08, roughness: 0.25, metalness: 0.1, emissive: 0x1a0504, emissiveIntensity: 0.35 });
  if (tex) {
    paintMat.normalMap = tex.paintNor;
    paintMat.normalScale.set(1.1, 1.1);
    paintRim.normalMap = tex.paintNor;
    paintRim.normalScale.set(1.1, 1.1);
    chrome.normalMap = tex.paintNor;
    chrome.normalScale.set(0.4, 0.4);
    metal.normalMap = tex.paintNor;
    metal.normalScale.set(0.4, 0.4);
    tyre.normalMap = tex.tread;
    tyre.normalScale.set(2.0, 2.0);
    leather.color.set(0x7a6a5c);
    leather.map = tex.leather;
    leather.normalMap = tex.leatherNor;
    leather.normalScale.set(0.8, 0.8);
    leather.roughness = 0.7;
    const body = (dirt: number, scratch: number, chip: number) => ({ wear: tex.wear, body: true, dirt, scratch, chip, dirtCol: 0x7b6a52 });
    wearShader(paintMat, body(1.0, 0.9, 0.55), "paint");
    wearShader(paintRim, { wear: tex.wear, body: false, dirt: 0.8, scratch: 0.7, chip: 0.4, dirtCol: 0x7b6a52 }, "rim");
    wearShader(chrome, body(0.55, 0.5, 0), "chrome");
    wearShader(metal, body(1.0, 0.6, 0), "metal");
    wearShader(tyre, { wear: tex.wear, body: false, dirt: 0.4, scratch: 0, chip: 0, dirtCol: 0x5d5043, rings: true }, "tyre");
    wearShader(rubber, body(0.6, 0, 0), "rubber");
    wearShader(black, body(0.7, 0, 0), "black");
  }
  const swap = (m: THREE.Material, wheel: boolean) => {
    const n = m.name;
    if (/khaki/.test(n)) return wheel ? paintRim : paintMat;
    if (/glass/.test(n)) return glass;
    if (/clear metal/.test(n)) return chrome;
    if (/rubber/.test(n)) return wheel ? tyre : rubber;
    if (/black plastic/.test(n)) return black;
    if (/black metal/.test(n)) return metal;
    if (/leather/.test(n)) return leather;
    if (/white light/.test(n)) return lamp;
    if (/red light/.test(n)) return tail;
    return m.clone();
  };
  const wheelMeshes: THREE.Mesh[] = [];
  car.traverse((o) => {
    const m = o as THREE.Mesh;
    if (!m.isMesh) return;
    m.castShadow = true;
    m.receiveShadow = true;
    const wheel = /wheel_/i.test(m.name);
    m.material = Array.isArray(m.material) ? m.material.map((x) => swap(x, wheel)) : swap(m.material, wheel);
    if (wheel) wheelMeshes.push(m);
  });
  const wheels: THREE.Object3D[] = [];
  const steered: THREE.Group[] = [];
  const box = new THREE.Box3();
  const c = new THREE.Vector3();
  for (const m of wheelMeshes) {
    box.setFromObject(m).getCenter(c);
    const front = c.z < 0;
    const spin = new THREE.Group();
    spin.position.copy(c);
    if (front) {
      const pivot = new THREE.Group();
      pivot.position.copy(c);
      spin.position.set(0, 0, 0);
      pivot.add(spin);
      group.add(pivot);
      steered.push(pivot);
    } else group.add(spin);
    group.updateMatrixWorld(true);
    spin.attach(m);
    wheels.push(spin);
  }
  if (soft) group.add(contactShadow(V4.track, V4.axleF, V4.axleR));
  return { group, wheels, steered, lampMat: new THREE.MeshStandardMaterial(), brakeMats: [tail], spinPerMetre: -1 / V4.wheelR };
}
