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

export function makeF1(paint: number) {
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
    const m = new THREE.Mesh(loft(sections), mat);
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
  bx(1.8, 0.022, 0.4, carbonGloss, 0, 0.07, -2.5);
  const f1 = bx(1.66, 0.016, 0.18, body, 0, 0.125, -2.37);
  f1.rotation.x = 0.25;
  const f2 = bx(1.56, 0.014, 0.12, body, 0, 0.18, -2.28);
  f2.rotation.x = 0.42;
  for (const sx of [-1, 1]) {
    bx(0.018, 0.22, 0.52, body, sx * 0.9, 0.16, -2.44);
    bx(0.02, 0.035, 0.3, carbon, sx * 0.9, 0.28, -2.36);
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
  bx(0.92, 0.025, 0.22, carbonGloss, 0, 0.62, 2.08);
  const rw = bx(0.92, 0.022, 0.28, body, 0, 0.88, 2.08);
  rw.rotation.x = -0.18;
  const rw2 = bx(0.92, 0.018, 0.14, body, 0, 0.96, 2.19);
  rw2.rotation.x = -0.42;
  for (const sx of [-1, 1]) {
    lf([[1.86, 0.01, 0.56, 1.02], [2.3, 0.01, 0.6, 1.0, 0.01]], body, sx * 0.47);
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
