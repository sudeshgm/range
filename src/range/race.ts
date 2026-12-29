// @ts-nocheck
/**
 * "f1_v1" vehicle look for the Circuit cars: a procedural open-wheel Formula-style race car (no external asset, so
 * nothing to license), the Circuit default since 29 Dec 2026. `?racelook=default` restores the Kenney race.glb.
 * Visual only: the plant (plant.ts WHEELBASE 2.8 m, TRACK 1.6 m) is untouched; the visual axles sit at z = -1.4 / +1.4
 * and the wheel centres at x = +-0.8, where the plant puts them.
 *
 * Local frame as makeVehicle(): x = right, y = up (ground at 0), -z = forward.
 * Open slick tyres on centre-lock rims, exposed suspension, multi-element front wing with endplates, low flat nose,
 * monocoque with cockpit, halo and centre pylon, mirrors, driver helmet, sidepods with inlets, engine cover with
 * airbox and shark fin, rear wing with endplates, beam wing, diffuser and rain light.
 * No textures: every material is a plain colour, so no texture samplers are added.
 */
import * as THREE from "three";
import { mergeVertices } from "three/addons/utils/BufferGeometryUtils.js";

export type RaceLook = "default" | "f1_v1";
/** f1_v1 is the default Circuit car; ?racelook=default picks the old Kenney race.glb. */
export const RACE_LOOK_DEFAULT: RaceLook = "f1_v1";

export function readRaceLook(): RaceLook {
  try {
    const q = new URLSearchParams(window.location.search).get("racelook");
    if (q === "default" || q === "f1_v1") return q;
  } catch {
    /* no window (node) */
  }
  return RACE_LOOK_DEFAULT;
}

const AXLE_F = -1.4;
const AXLE_R = 1.4;
const HALF_TRACK = 0.8;
const WHEEL_R = 0.36;

/**
 * Loft along z through sections [z, halfWidth, yBottom, yTop, topHalfWidth?]. Flat-shaded.
 */
function loft(sections: number[][]) {
  const pos: number[] = [];
  const ring = (s: number[]) => {
    const [z, hw, yb, yt, thw = hw] = s;
    return [
      [-hw, yb, z],
      [hw, yb, z],
      [thw, yt, z],
      [-thw, yt, z],
    ];
  };
  const quad = (a, b, c, d) => pos.push(...a, ...b, ...c, ...a, ...c, ...d);
  for (let i = 0; i + 1 < sections.length; i++) {
    const A = ring(sections[i]);
    const B = ring(sections[i + 1]);
    quad(A[0], B[0], B[1], A[1]); // bottom
    quad(A[1], B[1], B[2], A[2]); // right
    quad(A[2], B[2], B[3], A[3]); // top
    quad(A[3], B[3], B[0], A[0]); // left
  }
  const F = ring(sections[0]);
  const R = ring(sections[sections.length - 1]);
  quad(F[0], F[1], F[2], F[3]);
  quad(R[1], R[0], R[3], R[2]);
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  const flat = g.toNonIndexed();
  flat.computeVertexNormals();
  return flat;
}


/**
 * Smooth loft: rounded cross-sections (superellipse-like ring of `seg` points) through sections
 * [z, halfWidth, yBottom, yTop, topHalfWidth?], resampled along z with Catmull-Rom so the surface curves.
 */
function smoothLoft(sections: number[][], seg = 20, perSpan = 4) {
  const pts = sections.map((s) => { const [z, hw, yb, yt, thw = hw] = s; return [z, hw, yb, yt, thw]; });
  const cr = (p0, p1, p2, p3, t) => 0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t * t * t);
  const rows: number[][] = [];
  for (let i = 0; i + 1 < pts.length; i++) {
    const p0 = pts[Math.max(0, i - 1)], p1 = pts[i], p2 = pts[i + 1], p3 = pts[Math.min(pts.length - 1, i + 2)];
    for (let k = 0; k < perSpan; k++) {
      const t = k / perSpan;
      rows.push([0, 1, 2, 3, 4].map((c) => cr(p0[c], p1[c], p2[c], p3[c], t)));
    }
  }
  rows.push(pts[pts.length - 1]);
  const pos: number[] = [];
  const ring = (r: number[]) => {
    const [z, hw, yb, yt, thw] = r;
    const out: number[][] = [];
    const yc = (yb + yt) / 2, hh = Math.max(1e-4, (yt - yb) / 2);
    for (let k = 0; k < seg; k++) {
      const a = (k / seg) * Math.PI * 2;
      const cx = Math.cos(a), sy = Math.sin(a);
      const e = 0.55; // exponent < 1 -> fuller, rounded corners
      const ux = Math.sign(cx) * Math.pow(Math.abs(cx), e);
      const uy = Math.sign(sy) * Math.pow(Math.abs(sy), e);
      const wdt = uy > 0 ? hw + (thw - hw) * uy : hw;
      out.push([ux * wdt, yc + uy * hh, z]);
    }
    return out;
  };
  const R = rows.map(ring);
  for (let i = 0; i + 1 < R.length; i++) {
    for (let k = 0; k < seg; k++) {
      const k2 = (k + 1) % seg;
      const a = R[i][k], b = R[i][k2], c = R[i + 1][k], d = R[i + 1][k2];
      pos.push(...a, ...c, ...b, ...b, ...c, ...d);
    }
  }
  // caps
  for (const [ri, flip] of [[0, false], [R.length - 1, true]] as const) {
    const r = rows[ri];
    const c = [0, (r[2] + r[3]) / 2, r[0]];
    for (let k = 0; k < seg; k++) {
      const a = R[ri][k], b = R[ri][(k + 1) % seg];
      if (flip) pos.push(...c, ...a, ...b);
      else pos.push(...c, ...b, ...a);
    }
  }
  // v2: weld coincident vertices so the normals are smooth across the surface (no faceted look)
  const g = mergeVertices(new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)), 1e-4);
  g.computeVertexNormals();
  return g;
}

/** Wing element: aerofoil-like section extruded across x, with a slight spanwise arch. */
function wingElement(span: number, chord: number, thick: number, camber: number) {
  const prof: number[][] = [];
  const N = 14;
  for (let i = 0; i <= N; i++) {
    const t = i / N;
    const z = (t - 0.5) * chord;
    const yt = thick * Math.sqrt(Math.max(0, 1 - Math.pow(2 * t - 1, 2))) * (1 - 0.3 * t) + camber * Math.sin(Math.PI * t);
    prof.push([z, yt]);
  }
  for (let i = N; i >= 0; i--) {
    const t = i / N;
    const z = (t - 0.5) * chord;
    const yb = -thick * 0.45 * Math.sqrt(Math.max(0, 1 - Math.pow(2 * t - 1, 2))) + camber * Math.sin(Math.PI * t) * 0.8;
    prof.push([z, yb]);
  }
  const shape = new THREE.Shape();
  prof.forEach(([z, y], i) => (i ? shape.lineTo(z, y) : shape.moveTo(z, y)));
  shape.closePath();
  const g = new THREE.ExtrudeGeometry(shape, { depth: span, bevelEnabled: false, curveSegments: 4 });
  g.rotateY(-Math.PI / 2);
  g.translate(span / 2, 0, 0);
  g.computeVertexNormals();
  return g;
}

/** Tyre as a lathe: flat tread, rounded shoulders, bulged sidewall, bead. Axis along x after rotation. */
function tyreGeometry(width: number) {
  const R = WHEEL_R;
  const hw = width / 2;
  const rimR = R * 0.6;
  const p: THREE.Vector2[] = [];
  p.push(new THREE.Vector2(rimR, -hw + 0.01));
  p.push(new THREE.Vector2(R * 0.8, -hw));
  p.push(new THREE.Vector2(R * 0.93, -hw + 0.004));
  p.push(new THREE.Vector2(R * 0.985, -hw + 0.03));
  p.push(new THREE.Vector2(R, -hw + 0.07));
  p.push(new THREE.Vector2(R, hw - 0.07));
  p.push(new THREE.Vector2(R * 0.985, hw - 0.03));
  p.push(new THREE.Vector2(R * 0.93, hw - 0.004));
  p.push(new THREE.Vector2(R * 0.8, hw));
  p.push(new THREE.Vector2(rimR, hw - 0.01));
  const g = new THREE.LatheGeometry(p, 48);
  g.rotateZ(-Math.PI / 2);
  return g;
}

export function makeF1(paint: number, v2 = false) {
  const group = new THREE.Group();
  const body = new THREE.MeshPhysicalMaterial({ color: paint, metalness: 0.35, roughness: 0.3, clearcoat: 1, clearcoatRoughness: 0.08, side: THREE.DoubleSide });
  const carbon = new THREE.MeshStandardMaterial({ color: 0x141517, roughness: 0.45, metalness: 0.25, side: THREE.DoubleSide });
  const carbonGloss = new THREE.MeshPhysicalMaterial({ color: 0x1b1c1f, roughness: 0.3, metalness: 0.3, clearcoat: 0.8, side: THREE.DoubleSide });
  const dark = new THREE.MeshStandardMaterial({ color: 0x0a0a0b, roughness: 0.75, metalness: 0.1, side: THREE.DoubleSide });
  const tyre = new THREE.MeshStandardMaterial({ color: 0x161616, roughness: 0.95, metalness: 0 });
  const rim = new THREE.MeshStandardMaterial({ color: 0x26272a, roughness: 0.35, metalness: 0.8 });
  const metal = new THREE.MeshStandardMaterial({ color: 0x9a9ea4, roughness: 0.3, metalness: 0.9 });
  const helmet = new THREE.MeshPhysicalMaterial({ color: 0xf2f2ee, roughness: 0.2, metalness: 0.1, clearcoat: 1 });
  const visor = new THREE.MeshPhysicalMaterial({ color: 0x1a1d24, roughness: 0.05, metalness: 0.6, clearcoat: 1 });
  const rain = new THREE.MeshStandardMaterial({ color: 0x6a0a08, roughness: 0.2, metalness: 0.1, emissive: 0x1a0504, emissiveIntensity: 0.35 });
  if (v2) {
    // glossy clear-coat paint in the driver colour; satin carbon, machined metal rims
    body.metalness = 0.08;
    body.roughness = 0.22;
    body.clearcoat = 1;
    body.clearcoatRoughness = 0.03;
    body.envMapIntensity = 1.6;
    carbon.roughness = 0.38;
    carbon.metalness = 0.15;
    carbonGloss.roughness = 0.22;
    carbonGloss.envMapIntensity = 1.4;
    rim.color.set(0xb4b8be); // machined alloy, reads as metal rather than a dark disc
    rim.roughness = 0.28;
    rim.metalness = 0.95;
    rim.side = THREE.DoubleSide; // one side's lathe faces inward; draw both so both rims read as metal
    metal.color.set(0xc4c8ce);
  }

  const add = (m: THREE.Mesh, parent: THREE.Object3D = group) => {
    m.castShadow = true;
    m.receiveShadow = true;
    parent.add(m);
    return m;
  };
  const bx = (w: number, h: number, d: number, mat: THREE.Material, x: number, y: number, z: number, parent?: THREE.Object3D) => {
    const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat);
    m.position.set(x, y, z);
    return add(m, parent);
  };
  const lf = (sections: number[][], mat: THREE.Material, x = 0) => {
    const m = new THREE.Mesh(v2 ? smoothLoft(sections) : loft(sections), mat);
    m.position.x = x;
    return add(m);
  };
  const rod = (a: number[], b: number[], r: number, mat: THREE.Material) => {
    const va = new THREE.Vector3(...a);
    const vb = new THREE.Vector3(...b);
    const m = new THREE.Mesh(new THREE.CylinderGeometry(r, r, va.distanceTo(vb), 8), mat);
    m.position.copy(va).add(vb).multiplyScalar(0.5);
    m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), vb.clone().sub(va).normalize());
    return add(m);
  };

  // ---- floor, plank
  lf([[-1.45, 0.62, 0.03, 0.06], [1.55, 0.72, 0.03, 0.06], [1.95, 0.62, 0.03, 0.06]], carbon);
  bx(0.3, 0.01, 2.4, new THREE.MeshStandardMaterial({ color: 0x5a4632, roughness: 0.8 }), 0, 0.026, 0.0);

  // ---- nose: low, flat, narrow tip, rising back into the chassis
  lf([
    [-2.42, 0.07, 0.2, 0.27, 0.05],
    [-2.1, 0.1, 0.19, 0.31, 0.08],
    [-1.6, 0.15, 0.2, 0.4, 0.12],
    [-1.1, 0.22, 0.18, 0.5, 0.18],
    [-0.6, 0.3, 0.14, 0.58, 0.26],
  ], body);
  for (const sx of [-1, 1]) rod([sx * 0.05, 0.2, -2.3], [sx * 0.05, 0.1, -2.36], 0.016, carbon);

  // ---- front wing
  if (v2) {
    const we = (span: number, chord: number, thick: number, camber: number, mat: THREE.Material, y: number, z: number, tilt: number) => {
      const m = new THREE.Mesh(wingElement(span, chord, thick, camber), mat);
      m.position.set(0, y, z);
      m.rotation.x = tilt;
      return add(m);
    };
    we(1.8, 0.42, 0.03, 0.012, carbonGloss, 0.065, -2.5, 0.06);
    we(1.7, 0.2, 0.022, 0.02, body, 0.12, -2.38, 0.28);
    we(1.6, 0.14, 0.018, 0.018, body, 0.175, -2.29, 0.45);
    for (const sx of [-1, 1]) {
      // shaped endplate: rounded outline
      const sh = new THREE.Shape();
      sh.moveTo(-2.72, 0.03);
      sh.lineTo(-2.16, 0.03);
      sh.quadraticCurveTo(-2.14, 0.2, -2.22, 0.27);
      sh.lineTo(-2.6, 0.29);
      sh.quadraticCurveTo(-2.73, 0.27, -2.72, 0.03);
      const eg = new THREE.ExtrudeGeometry(sh, { depth: 0.018, bevelEnabled: true, bevelSize: 0.004, bevelThickness: 0.004, bevelSegments: 2 });
      eg.rotateY(-Math.PI / 2);
      const ep = new THREE.Mesh(eg, body);
      ep.position.x = sx * 0.9 - 0.009;
      add(ep);
      const flap = bx(0.02, 0.03, 0.26, carbon, sx * 0.9, 0.285, -2.36);
      void flap;
    }
  } else {
  bx(1.8, 0.022, 0.4, carbonGloss, 0, 0.07, -2.5);
  const f1 = bx(1.66, 0.016, 0.18, body, 0, 0.125, -2.37);
  f1.rotation.x = 0.25;
  const f2 = bx(1.56, 0.014, 0.12, body, 0, 0.18, -2.28);
  f2.rotation.x = 0.42;
  for (const sx of [-1, 1]) {
    bx(0.018, 0.22, 0.52, body, sx * 0.9, 0.16, -2.44);
    bx(0.02, 0.035, 0.3, carbon, sx * 0.9, 0.28, -2.36);
  }
  }

  // ---- monocoque and cockpit
  lf([
    [-0.6, 0.3, 0.12, 0.58, 0.26],
    [-0.2, 0.34, 0.1, 0.62, 0.3],
    [0.45, 0.34, 0.1, 0.6, 0.3],
    [0.8, 0.3, 0.1, 0.66, 0.24],
  ], body);
  bx(0.42, 0.02, 0.72, dark, 0, 0.6, -0.02); // cockpit opening
  for (const sx of [-1, 1]) bx(0.04, 0.06, 0.78, carbon, sx * 0.24, 0.63, -0.02);
  // headrest
  lf([[0.36, 0.2, 0.6, 0.7, 0.18], [0.62, 0.18, 0.62, 0.7, 0.16]], body);
  // helmet
  const head = new THREE.Mesh(new THREE.SphereGeometry(0.13, 20, 14), helmet);
  head.position.set(0, 0.7, 0.04);
  head.scale.set(1, 1.02, 1.12);
  add(head);
  const vis = new THREE.Mesh(new THREE.SphereGeometry(0.132, 18, 10, Math.PI / 2 - 0.85, 1.7, 1.0, 0.62), visor);
  vis.position.copy(head.position);
  vis.scale.copy(head.scale);
  add(vis);

  // ---- halo
  const halo = new THREE.Mesh(new THREE.TorusGeometry(0.31, 0.024, 10, 40, Math.PI * 1.2), carbonGloss);
  halo.rotation.x = Math.PI / 2;
  halo.rotation.z = -Math.PI * 0.1;
  halo.scale.set(1, 1.45, 1);
  halo.position.set(0, 0.84, -0.02);
  add(halo);
  rod([0, 0.6, -0.46], [0, 0.85, -0.45], 0.022, carbonGloss);
  for (const sx of [-1, 1]) rod([sx * 0.28, 0.62, 0.32], [sx * 0.29, 0.84, 0.26], 0.02, carbonGloss);

  // ---- mirrors
  for (const sx of [-1, 1]) {
    rod([sx * 0.28, 0.6, -0.4], [sx * 0.44, 0.66, -0.38], 0.011, carbon);
    bx(0.12, 0.05, 0.035, body, sx * 0.48, 0.67, -0.38);
  }

  // ---- sidepods
  for (const sx of [-1, 1]) {
    lf([
      [-0.62, 0.17, 0.1, 0.44, 0.15],
      [-0.3, 0.21, 0.08, 0.46, 0.19],
      [0.4, 0.2, 0.08, 0.42, 0.17],
      [1.1, 0.13, 0.1, 0.34, 0.1],
      [1.45, 0.06, 0.14, 0.28, 0.04],
    ], body, sx * 0.5);
    bx(0.25, 0.2, 0.02, dark, sx * 0.5, 0.28, -0.625); // inlet
    bx(0.012, 0.22, 0.42, carbon, sx * 0.66, 0.2, -0.95); // bargeboard
  }

  // ---- engine cover, airbox, shark fin
  lf([
    [0.45, 0.24, 0.3, 0.66, 0.12],
    [0.9, 0.22, 0.3, 0.64, 0.1],
    [1.5, 0.16, 0.32, 0.56, 0.07],
    [2.0, 0.09, 0.34, 0.46, 0.04],
  ], body);
  lf([[0.36, 0.1, 0.66, 0.86, 0.08], [0.62, 0.11, 0.66, 0.84, 0.09]], body);
  bx(0.13, 0.11, 0.01, dark, 0, 0.755, 0.355);
  bx(0.016, 0.22, 1.05, body, 0, 0.66, 1.3);

  // ---- rear wing, beam wing, endplates, crash structure, diffuser, rain light
  lf([[1.8, 0.08, 0.28, 0.44, 0.06], [2.2, 0.07, 0.3, 0.42, 0.05]], carbon);
  if (v2) {
    const rwe = (chord: number, thick: number, mat: THREE.Material, y: number, z: number, tilt: number) => {
      const m = new THREE.Mesh(wingElement(0.92, chord, thick, 0.02), mat);
      m.position.set(0, y, z);
      m.rotation.x = tilt;
      add(m);
    };
    rwe(0.24, 0.025, carbonGloss, 0.62, 2.08, -0.1);
    rwe(0.3, 0.026, body, 0.88, 2.08, -0.2);
    rwe(0.16, 0.02, body, 0.96, 2.19, -0.45);
  } else {
  bx(0.92, 0.025, 0.22, carbonGloss, 0, 0.62, 2.08);
  const rw = bx(0.92, 0.022, 0.28, body, 0, 0.88, 2.08);
  rw.rotation.x = -0.18;
  const rw2 = bx(0.92, 0.018, 0.14, body, 0, 0.96, 2.19);
  rw2.rotation.x = -0.42;
  }
  for (const sx of [-1, 1]) {
    if (v2) {
      // shaped rear-wing endplate: rounded top, cut-away trailing edge
      const es = new THREE.Shape();
      es.moveTo(1.84, 0.6);
      es.lineTo(2.2, 0.58);
      es.quadraticCurveTo(2.33, 0.6, 2.3, 0.74);
      es.lineTo(2.24, 0.97);
      es.quadraticCurveTo(2.22, 1.02, 2.14, 1.02);
      es.lineTo(1.9, 0.99);
      es.quadraticCurveTo(1.83, 0.97, 1.84, 0.88);
      es.closePath();
      const eg = new THREE.ExtrudeGeometry(es, { depth: 0.016, bevelEnabled: true, bevelSize: 0.004, bevelThickness: 0.003, bevelSegments: 2, curveSegments: 8 });
      eg.rotateY(-Math.PI / 2);
      const epm = new THREE.Mesh(eg, body);
      epm.position.x = sx * 0.47 + 0.008;
      add(epm);
    } else lf([[1.86, 0.01, 0.56, 1.02], [2.3, 0.01, 0.6, 1.0, 0.01]], body, sx * 0.47);
    rod([sx * 0.07, 0.46, 1.92], [sx * 0.07, 0.64, 2.06], 0.014, carbon);
  }
  lf([[1.7, 0.46, 0.04, 0.08], [2.08, 0.5, 0.04, 0.2]], carbon);
  for (const sx of [-0.32, -0.11, 0.11, 0.32]) bx(0.012, 0.12, 0.36, carbonGloss, sx, 0.11, 1.9);
  bx(0.07, 0.09, 0.025, rain, 0, 0.36, 2.21);

  // ---- suspension
  for (const sx of [-1, 1]) {
    const xo = sx * (HALF_TRACK - 0.14);
    rod([sx * 0.22, 0.18, AXLE_F - 0.2], [xo, 0.2, AXLE_F], 0.015, carbon);
    rod([sx * 0.22, 0.18, AXLE_F + 0.2], [xo, 0.2, AXLE_F], 0.015, carbon);
    rod([sx * 0.24, 0.42, AXLE_F - 0.18], [xo, 0.44, AXLE_F], 0.015, carbon);
    rod([sx * 0.24, 0.42, AXLE_F + 0.18], [xo, 0.44, AXLE_F], 0.015, carbon);
    rod([sx * 0.14, 0.2, AXLE_R - 0.25], [xo, 0.2, AXLE_R], 0.015, carbon);
    rod([sx * 0.14, 0.2, AXLE_R + 0.22], [xo, 0.2, AXLE_R], 0.015, carbon);
    rod([sx * 0.1, 0.46, AXLE_R - 0.22], [xo, 0.44, AXLE_R], 0.015, carbon);
    rod([sx * 0.1, 0.46, AXLE_R + 0.2], [xo, 0.44, AXLE_R], 0.015, carbon);
    rod([xo, 0.44, AXLE_F], [sx * 0.2, 0.2, AXLE_F + 0.28], 0.011, metal);
    rod([xo, 0.2, AXLE_R], [sx * 0.1, 0.5, AXLE_R - 0.32], 0.011, metal);
  }

  // ---- wheels
  const wheels: THREE.Object3D[] = [];
  const steered: THREE.Group[] = [];
  const mkWheel = (width: number) => {
    const spin = new THREE.Group();
    if (v2) {
      const t2 = new THREE.Mesh(tyreGeometry(width), tyre);
      add(t2, spin);
      for (const side of [-1, 1]) {
        // rim: dished disc with a lip, centre-lock nut and a ring of small holes (clean, no spokes)
        const rr = WHEEL_R * 0.6;
        const prof = [
          new THREE.Vector2(0.0, 0.0),
          new THREE.Vector2(rr * 0.35, -0.012),
          new THREE.Vector2(rr * 0.8, -0.006),
          new THREE.Vector2(rr * 0.97, 0.006),
          new THREE.Vector2(rr, 0.02),
        ];
        const rg = new THREE.LatheGeometry(prof, 40);
        rg.rotateZ(side > 0 ? -Math.PI / 2 : Math.PI / 2);
        const r = new THREE.Mesh(rg, rim);
        r.position.x = side * (width / 2 - 0.012);
        add(r, spin);
        const nut = new THREE.Mesh(new THREE.CylinderGeometry(0.034, 0.04, 0.03, 6), metal);
        nut.rotation.z = Math.PI / 2;
        nut.position.x = side * (width / 2 + 0.004);
        add(nut, spin);
        for (let k = 0; k < 8; k++) {
          const a = (k / 8) * Math.PI * 2 + 0.2;
          const hole = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.014, 0.006, 10), dark);
          hole.rotation.z = Math.PI / 2;
          hole.position.set(side * (width / 2 - 0.016), Math.cos(a) * rr * 0.62, Math.sin(a) * rr * 0.62);
          add(hole, spin);
        }
      }
      return spin;
    }
    const t = new THREE.Mesh(new THREE.CylinderGeometry(WHEEL_R, WHEEL_R, width, 40), tyre);
    t.rotation.z = Math.PI / 2;
    add(t, spin);
    for (const side of [-1, 1]) {
      const sh = new THREE.Mesh(new THREE.TorusGeometry(WHEEL_R - 0.03, 0.03, 8, 40), tyre);
      sh.rotation.y = Math.PI / 2;
      sh.position.x = side * (width / 2 - 0.004);
      add(sh, spin);
      const r = new THREE.Mesh(new THREE.CylinderGeometry(WHEEL_R * 0.58, WHEEL_R * 0.58, 0.012, 28), rim);
      r.rotation.z = Math.PI / 2;
      r.position.x = side * (width / 2 + 0.002);
      add(r, spin);
      const nut = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.032, 0.03, 12), metal);
      nut.rotation.z = Math.PI / 2;
      nut.position.x = side * (width / 2 + 0.012);
      add(nut, spin);
      for (let k = 0; k < 6; k++) {
        const a = (k / 6) * Math.PI * 2;
        const sp = bx(0.012, WHEEL_R * 0.46, 0.028, metal, side * (width / 2 + 0.01), Math.cos(a) * WHEEL_R * 0.28, Math.sin(a) * WHEEL_R * 0.28, spin);
        sp.rotation.x = -a;
      }
    }
    return spin;
  };
  for (const sx of [-1, 1]) {
    const pivot = new THREE.Group();
    pivot.position.set(sx * HALF_TRACK, WHEEL_R, AXLE_F);
    const fw = mkWheel(0.305);
    pivot.add(fw);
    group.add(pivot);
    steered.push(pivot);
    wheels.push(fw);
    const rear = mkWheel(0.405);
    rear.position.set(sx * HALF_TRACK, WHEEL_R, AXLE_R);
    group.add(rear);
    wheels.push(rear);
  }
  return { group, wheels, steered, lampMat: rain, brakeMats: [rain], spinPerMetre: 1 / WHEEL_R };
}
