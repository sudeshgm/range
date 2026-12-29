// @ts-nocheck
/**
 * Circuit "circuit_v2" look (the Circuit default since 29 Dec 2026; `?circuitlook=default` restores the previous look).
 * Viewer graphics only: worlds.ts (layout, hazards, heights) and plant.ts are untouched and nothing here is read by
 * physics. Other worlds never call into this module.
 *
 *  - surroundings: instanced firs (woods-crown.ts crowns + the CC0 fir spray atlas) beyond the barriers, a grandstand and
 *    a pit building by the start straight, tyre stacks, distant hills and a treeline, greener grass
 *  - barriers: continuous steel guardrail on posts instead of the spaced concrete blocks; red/white kerbs at corners
 *  - ground poking through the road shoulder: terrain triangles that reach into the road corridor are dropped
 *  - lighting: the CC0 woods HDRI as environment light (paint reflects the sky), a procedural sky with clouds, soft
 *    contact shading under the cars, tuned sun / hemisphere / exposure
 *  - asphalt: fine roughness variation, anti-tiling, subtle rubbering along the racing line; grass run-off beyond the edge
 * No new textures: everything comes from public/assets. No route hints.
 */
import * as THREE from "three";
import { HDRLoader } from "three/addons/loaders/HDRLoader.js";
import { heightAt, projectGeom, type World } from "./worlds";
import { crownGeometry, crownMaterial, CROWNS } from "./woods-crown";

export type CircuitLook = "default" | "circuit_v2";
export const CIRCUIT_LOOK_DEFAULT: CircuitLook = "circuit_v2";

export function readCircuitLook(): CircuitLook {
  try {
    const q = new URLSearchParams(window.location.search).get("circuitlook");
    if (q === "default" || q === "circuit_v2") return q;
  } catch {
    /* no window */
  }
  return CIRCUIT_LOOK_DEFAULT;
}

function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const GRASS = `
vec3 c2grass(vec2 xz, sampler2D gm) {
  vec2 uvA = xz / 7.0;
  vec2 uvB = mat2(0.8, -0.6, 0.6, 0.8) * xz / 5.1 + vec2(0.37, 0.11);
  float bn = smoothstep(0.35, 0.65, c2fbm(xz * 0.03));
  vec3 g = mix(texture2D(gm, uvA), texture2D(gm, uvB), bn).rgb;
  g *= vec3(0.46, 1.12, 0.36) * (0.80 + 0.34 * c2fbm(xz * 0.015));
  // mowing bands running across the world, soft
  float mow = sin(xz.x * 0.11 + 0.6 * c2n(xz * 0.01)) * 0.5 + 0.5;
  g *= 0.94 + 0.10 * mow;
  return g;
}
`;

const NOISE = `
float c2h(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float c2n(vec2 p) {
  vec2 i = floor(p); vec2 f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(c2h(i), c2h(i + vec2(1, 0)), f.x), mix(c2h(i + vec2(0, 1)), c2h(i + vec2(1, 1)), f.x), f.y);
}
float c2fbm(vec2 p) { return 0.55 * c2n(p) + 0.3 * c2n(p * 2.3 + 7.1) + 0.15 * c2n(p * 5.1 + 3.7); }
`;

export class CircuitV2 {
  ready_ = false;
  env: THREE.Texture | null = null;
  contactTex: THREE.Texture | null = null;

  constructor(private v: any, private world: World) {}

  ready() {
    return this.ready_;
  }

  build() {
    const v = this.v;
    const w = this.world;
    this.fixTerrain();
    this.hideOldBarriers();
    this.addGuardrail();
    this.addKerbs();
    this.addScenery();
    this.addHills();
    this.addGroundFill();
    this.sky();
    this.lighting();
    Promise.all([
      v.tex("/assets/ground/asphalt_diff.jpg", true),
      v.tex("/assets/ground/asphalt_nor.jpg", false),
      v.tex("/assets/ground/grass_diff.jpg", true),
      v.tex("/assets/ground/grass_nor.jpg", false),
      new HDRLoader().loadAsync("/assets/woods/sky/woods_env_1k.hdr"),
    ])
      .then(([ad, an, gd, gn, hdr]) => {
        if (this.disposed || v.world !== w) {
          hdr.dispose();
          return;
        }
        this.roadMaterial(ad, an, gd, gn);
        this.grassMaterial(gd, gn);
        if (this.groundFill) {
          const fm = (this.groundFill.material as THREE.MeshStandardMaterial);
          fm.map = gd;
          fm.normalMap = gn;
          fm.color.setRGB(1, 1, 1);
          fm.onBeforeCompile = (shader: any) => {
            shader.vertexShader = shader.vertexShader
              .replace("#include <common>", "#include <common>\nvarying vec2 vWXZ;")
              .replace("#include <begin_vertex>", "#include <begin_vertex>\nvWXZ = (modelMatrix * vec4(position, 1.0)).xz;");
            shader.fragmentShader = shader.fragmentShader
              .replace("#include <common>", "#include <common>\nvarying vec2 vWXZ;\n" + NOISE + GRASS)
              .replace("#include <map_fragment>", "{ diffuseColor *= vec4(c2grass(vWXZ, map), 1.0); }");
          };
          fm.customProgramCacheKey = () => "circuit-v2-fill";
          fm.needsUpdate = true;
        }
        hdr.mapping = THREE.EquirectangularReflectionMapping;
        const pmrem = new THREE.PMREMGenerator(v.renderer);
        this.env = pmrem.fromEquirectangular(hdr).texture;
        pmrem.dispose();
        hdr.dispose();
        v.scene.environment = this.env;
        v.scene.environmentIntensity = 1.15;
        this.ready_ = true;
      })
      .catch((e) => {
        console.warn("circuit_v2 assets", e);
        this.ready_ = true;
      });
  }

  private disposed = false;

  dispose() {
    this.disposed = true;
    this.env?.dispose();
    this.contactTex?.dispose();
    this.distTex?.dispose();
  }

  // ---------------------------------------------------------------- ground poking through the shoulder
  distTex: THREE.DataTexture | null = null;
  distInfo = { minX: 0, minZ: 0, sx: 1, sz: 1 };

  /** Distance-to-centreline field over the terrain bounds, so the terrain shader can drop fragments under the corridor. */
  private buildDistField() {
    const w = this.world;
    const mesh = this.v.terrainMesh as THREE.Mesh;
    const pos = mesh.geometry.getAttribute("position");
    let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
    for (let i = 0; i < pos.count; i++) {
      minX = Math.min(minX, pos.getX(i)); maxX = Math.max(maxX, pos.getX(i));
      minZ = Math.min(minZ, pos.getZ(i)); maxZ = Math.max(maxZ, pos.getZ(i));
    }
    const N = 1024;
    const data = new Uint8Array(N * N);
    for (let j = 0; j < N; j++)
      for (let i = 0; i < N; i++) {
        const x = minX + ((i + 0.5) / N) * (maxX - minX);
        const z = minZ + ((j + 0.5) / N) * (maxZ - minZ);
        data[j * N + i] = Math.min(255, Math.round(projectGeom(w, x, z).dist * 4));
      }
    const t = new THREE.DataTexture(data, N, N, THREE.RedFormat, THREE.UnsignedByteType);
    t.minFilter = THREE.LinearFilter;
    t.magFilter = THREE.LinearFilter;
    t.needsUpdate = true;
    this.distTex = t;
    this.distInfo = { minX, minZ, sx: 1 / (maxX - minX), sz: 1 / (maxZ - minZ) };
  }

  private fixTerrain() {
    const w = this.world;
    const mesh = this.v.terrainMesh as THREE.Mesh | null;
    if (!mesh) return;
    this.buildDistField();
    return;
    const geo = mesh.geometry;
    const pos = geo.getAttribute("position");
    const idx = geo.getIndex();
    if (!idx) return;
    const reach = w.halfWidth + w.shoulder + 8;
    const inside = (x: number, z: number) => projectGeom(w, x, z).dist < reach + 0.5;
    const keep: number[] = [];
    for (let t = 0; t < idx.count; t += 3) {
      const ids = [idx.getX(t), idx.getX(t + 1), idx.getX(t + 2)];
      let hit = ids.some((i) => inside(pos.getX(i), pos.getZ(i)));
      const N = 6;
      for (let u = 0; u <= N && !hit; u++)
        for (let q = 0; q <= N - u && !hit; q++) {
          const a = u / N, b = q / N, c = 1 - a - b;
          const x = a * pos.getX(ids[0]) + b * pos.getX(ids[1]) + c * pos.getX(ids[2]);
          const z = a * pos.getZ(ids[0]) + b * pos.getZ(ids[1]) + c * pos.getZ(ids[2]);
          if (inside(x, z)) hit = true;
        }
      if (!hit) keep.push(ids[0], ids[1], ids[2]);
    }
    geo.setIndex(keep);
  }

  private hideOldBarriers() {
    for (const o of this.v.stage.children) {
      const m = o as THREE.InstancedMesh;
      if (!m.isInstancedMesh) continue;
      const p = (m.geometry as THREE.BoxGeometry).parameters;
      if (p && Math.abs(p.width - 0.26) < 1e-6 && Math.abs(p.height - 0.7) < 1e-6 && Math.abs(p.depth - 3.5) < 1e-6) m.visible = false;
    }
  }

  private stations(step: number) {
    const S = this.world.samples;
    const out: any[] = [];
    const n = S.length;
    for (let i = 0; i < n; i++) {
      const a = S[i];
      const b = S[(i + 1) % n];
      const len = Math.hypot(b.x - a.x, b.z - a.z) || step;
      const parts = Math.max(1, Math.round(len / step));
      for (let q = 0; q < parts; q++) {
        const u = q / parts;
        let lx = a.lx + (b.lx - a.lx) * u, lz = a.lz + (b.lz - a.lz) * u;
        const m = Math.hypot(lx, lz) || 1;
        out.push({ x: a.x + (b.x - a.x) * u, z: a.z + (b.z - a.z) * u, lx: lx / m, lz: lz / m, tx: a.tx, tz: a.tz });
      }
    }
    return out;
  }

  // ---------------------------------------------------------------- guardrail
  private addGuardrail() {
    const w = this.world;
    const st = this.stations(2.0);
    const n = st.length;
    const lat0 = w.halfWidth + 0.15;
    const pos: number[] = [], idx: number[] = [];
    for (const side of [-1, 1]) {
      for (let i = 0; i < n; i++) {
        const a = st[i], b = st[(i + 1) % n];
        const ax = a.x + a.lx * side * lat0, az = a.z + a.lz * side * lat0;
        const bx = b.x + b.lx * side * lat0, bz = b.z + b.lz * side * lat0;
        const ay = heightAt(w, ax, az), by = heightAt(w, bx, bz);
        // W-beam: lower lip, ridge, middle, ridge, upper lip (offsets toward the track)
        const prof = [[0.40, 0.0], [0.50, 0.08], [0.61, 0.0], [0.72, 0.08], [0.82, 0.0]];
        const inx = -a.lx * side, inz = -a.lz * side;
        for (let k = 0; k + 1 < prof.length; k++) {
          const [h0, o0] = prof[k], [h1, o1] = prof[k + 1];
          const base = pos.length / 3;
          pos.push(ax + inx * o0, ay + h0, az + inz * o0, bx + inx * o0, by + h0, bz + inz * o0);
          pos.push(ax + inx * o1, ay + h1, az + inz * o1, bx + inx * o1, by + h1, bz + inz * o1);
          idx.push(base, base + 1, base + 2, base + 1, base + 3, base + 2);
        }
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    g.setIndex(idx);
    g.computeVertexNormals();
    const rail = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color: 0xb4b9bd, roughness: 0.4, metalness: 0.8, side: THREE.DoubleSide }));
    rail.castShadow = true;
    rail.receiveShadow = true;
    rail.name = "circuit-guardrail";
    this.v.stage.add(rail);
    const postGeo = new THREE.BoxGeometry(0.1, 0.78, 0.14);
    const posts: THREE.Matrix4[] = [];
    const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), sc = new THREE.Vector3(1, 1, 1), pp = new THREE.Vector3();
    for (let i = 0; i < n; i += 2) {
      const a = st[i];
      for (const side of [-1, 1]) {
        const x = a.x + a.lx * side * (lat0 + 0.07), z = a.z + a.lz * side * (lat0 + 0.07);
        pp.set(x, heightAt(w, x, z) + 0.37, z);
        q.setFromAxisAngle(new THREE.Vector3(0, 1, 0), Math.atan2(-a.tx, -a.tz));
        posts.push(m4.compose(pp, q, sc).clone());
      }
    }
    const pm = new THREE.InstancedMesh(postGeo, new THREE.MeshStandardMaterial({ color: 0x8d9296, roughness: 0.55, metalness: 0.7 }), posts.length);
    posts.forEach((m, i) => pm.setMatrixAt(i, m));
    pm.castShadow = true;
    pm.name = "circuit-posts";
    this.v.stage.add(pm);
  }

  // ---------------------------------------------------------------- kerbs
  private addKerbs() {
    const w = this.world;
    const S = w.samples;
    const n = S.length;
    // corner zones: |curvature| above threshold, extended before and after (geometry only, no route hints)
    const zone = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      if (Math.abs(S[i].curvature) > 1 / 90) {
        for (let k = -8; k <= 13; k++) {
          const j = (i + k + n) % n;
          if (zone[j] === 0) zone[j] = Math.sign(S[i].curvature);
        }
      }
    }
    const pos: number[] = [], col: number[] = [], idx: number[] = [];
    const red = new THREE.Color(0xb3241d), white = new THREE.Color(0xe6e2da);
    // stations every ~0.75 m so each stripe is its own quad with flat colour
    const st: any[] = [];
    for (let i = 0; i < n; i++) {
      const a = S[i], b = S[(i + 1) % n];
      const len = Math.hypot(b.x - a.x, b.z - a.z);
      const parts = Math.max(1, Math.round(len / 0.75));
      for (let q = 0; q < parts; q++) {
        const u = q / parts;
        let lx = a.lx + (b.lx - a.lx) * u, lz = a.lz + (b.lz - a.lz) * u;
        const m = Math.hypot(lx, lz) || 1;
        st.push({ x: a.x + (b.x - a.x) * u, z: a.z + (b.z - a.z) * u, lx: lx / m, lz: lz / m, s: a.s + len * u, k: a.curvature, zone: zone[i] });
      }
    }
    const m2 = st.length;
    for (const which of ["in", "out"] as const) {
      for (let i = 0; i < m2; i++) {
        const a = st[i], b = st[(i + 1) % m2];
        if (a.zone === 0 || b.zone === 0) continue;
        // positive curvature = left turn; the left normal (lx, lz) points to the inside of a left turn
        const inside = a.zone;
        const side = which === "in" ? inside : -inside;
        if (which === "out" && Math.abs(a.k) < 1 / 60) continue;
        const width = which === "in" ? 1.0 : 0.7;
        // kerb sits on the road edge, inside the guardrail (rail at halfWidth + 0.15)
        const l0 = side * (w.halfWidth - width), l1 = side * (w.halfWidth + 0.05);
        const stripe = Math.floor(a.s / 1.5) % 2 === 0 ? red : white;
        const base = pos.length / 3;
        // sloped kerb: low lip on the track side, higher at the outer edge, plus a small vertical lip
        for (const smp of [a, b])
          for (const [lat, hgt] of [[l0, 0.018], [l1, 0.075]] as const) {
            const x = smp.x + smp.lx * lat, z = smp.z + smp.lz * lat;
            pos.push(x, heightAt(w, x, z) + hgt, z);
            col.push(stripe.r, stripe.g, stripe.b);
          }
        idx.push(base, base + 2, base + 1, base + 1, base + 2, base + 3);
        const b2 = pos.length / 3;
        const lip = stripe.clone().multiplyScalar(0.72);
        for (const smp of [a, b])
          for (const hgt of [0.004, 0.02]) {
            const x = smp.x + smp.lx * l0, z = smp.z + smp.lz * l0;
            pos.push(x, heightAt(w, x, z) + hgt, z);
            col.push(lip.r, lip.g, lip.b);
          }
        idx.push(b2, b2 + 2, b2 + 1, b2 + 1, b2 + 2, b2 + 3);
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
    g.setIndex(idx);
    g.computeVertexNormals();
    const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.65, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 }));
    m.receiveShadow = true;
    m.name = "circuit-kerbs";
    this.v.stage.add(m);
  }

  // ---------------------------------------------------------------- surroundings
  private clearOfTrack(x: number, z: number, margin: number) {
    return projectGeom(this.world, x, z).dist > this.world.halfWidth + margin;
  }

  private centre() {
    const S = this.world.samples;
    let cx = 0, cz = 0, far = 0;
    for (const s of S) { cx += s.x; cz += s.z; }
    cx /= S.length; cz /= S.length;
    for (const s of S) far = Math.max(far, Math.hypot(s.x - cx, s.z - cz));
    return { cx, cz, far };
  }

  private addScenery() {
    const v = this.v, w = this.world;
    const rng = mulberry32(91);
    const foliage = crownMaterial(true); // woods_v3 foliage shading: greener, less grey
    const stem = new THREE.MeshStandardMaterial({ color: 0x5a4a3a, roughness: 0.95 });
    void Promise.all([v.tex("/assets/woods/trees/fir_branch_diff.jpg", true), v.tex("/assets/woods/trees/fir_branch_alpha.jpg", false)]).then(([d, a]) => {
      for (const t of [d, a]) { t.wrapS = THREE.ClampToEdgeWrapping; t.wrapT = THREE.ClampToEdgeWrapping; }
      foliage.map = d;
      foliage.alphaMap = a;
      foliage.needsUpdate = true;
    });
    // keep trees out of the grandstand / pit building footprints (they were growing through the roofs)
    const pads = [this.pad(75, 1, w.halfWidth + 13, 40, 12), this.pad(45, -1, w.halfWidth + 15, 34, 12)];
    const inPad = (x: number, z: number) => pads.some((q) => Math.abs((x - q.x) * q.ax + (z - q.z) * q.az) < q.hl && Math.abs((x - q.x) * q.bx + (z - q.z) * q.bz) < q.hw);
    const geos = CROWNS.map((_, i) => crownGeometry(i));
    const lists: any[][] = CROWNS.map(() => []);
    const S = w.samples;
    let placed = 0;
    for (let tries = 0; tries < 8000 && placed < 420; tries++) {
      const s = S[Math.floor(rng() * S.length)];
      const side = rng() < 0.5 ? -1 : 1;
      const lat = side * (w.halfWidth + 10 + Math.pow(rng(), 1.3) * 90);
      const x = s.x + s.lx * lat + (rng() - 0.5) * 8, z = s.z + s.lz * lat + (rng() - 0.5) * 8;
      if (!this.clearOfTrack(x, z, 9) || inPad(x, z)) continue;
      const h = 8 + rng() * 9;
      const tint = new THREE.Color().setRGB(0.75 + rng() * 0.3, 0.85 + rng() * 0.2, 0.7 + rng() * 0.25).getHex();
      lists[placed % 2].push({ x, y: heightAt(w, x, z) - 0.1, z, s: h, ry: rng() * 6.28, tint });
      placed++;
    }
    const { cx, cz, far } = this.centre();
    for (let k = 0; k < 700; k++) {
      const a = rng() * Math.PI * 2;
      const r = far + 50 + rng() * 140;
      const x = cx + Math.cos(a) * r, z = cz + Math.sin(a) * r;
      if (!this.clearOfTrack(x, z, 12) || inPad(x, z)) continue;
      lists[k % 2].push({ x, y: heightAt(w, x, z) - 0.2, z, s: 10 + rng() * 8, ry: rng() * 6.28, tint: 0xd0dcc8 });
    }
    const dummy = new THREE.Object3D();
    lists.forEach((places, i) => {
      if (!places.length) return;
      const mesh = new THREE.InstancedMesh(geos[i], [foliage, stem], places.length);
      places.forEach((p, k) => {
        dummy.position.set(p.x, p.y, p.z);
        dummy.rotation.set(0, p.ry, 0);
        dummy.scale.set(p.s, p.s, p.s);
        dummy.updateMatrix();
        mesh.setMatrixAt(k, dummy.matrix);
        mesh.setColorAt(k, new THREE.Color(p.tint));
      });
      mesh.name = "circuit-trees";
      v.stage.add(mesh);
    });
    this.addBuildings();
  }

  /** Oriented footprint around a placed building: centre, along-track axis (ax, az), across axis (bx, bz), half sizes. */
  private pad(sm: number, side: number, lat: number, hl: number, hw: number) {
    const s = this.frame(sm);
    return { x: s.x + s.lx * side * lat, z: s.z + s.lz * side * lat, ax: s.tx, az: s.tz, bx: s.lx, bz: s.lz, hl, hw };
  }

  private frame(sm: number) {
    const S = this.world.samples;
    let best = S[0];
    for (const s of S) if (Math.abs(s.s - sm) < Math.abs(best.s - sm)) best = s;
    return best;
  }

  private addBuildings() {
    const v = this.v, w = this.world;
    const group = new THREE.Group();
    group.name = "circuit-buildings";
    const concrete = new THREE.MeshStandardMaterial({ color: 0xc9c5bc, roughness: 0.85 });
    const dark = new THREE.MeshStandardMaterial({ color: 0x3a3d42, roughness: 0.6, metalness: 0.3 });
    const roof = new THREE.MeshStandardMaterial({ color: 0x5b6168, roughness: 0.5, metalness: 0.5 });
    const seatCols = [0xc0392b, 0x2c5fa8, 0xd8d8d8];
    const box = (wd: number, h: number, d: number, mat: THREE.Material, x: number, y: number, z: number, parent: THREE.Object3D) => {
      const m = new THREE.Mesh(new THREE.BoxGeometry(wd, h, d), mat);
      m.position.set(x, y, z);
      m.castShadow = true;
      m.receiveShadow = true;
      parent.add(m);
      return m;
    };
    const place = (sm: number, side: number, lat: number) => {
      const s = this.frame(sm);
      const g = new THREE.Group();
      const x = s.x + s.lx * side * lat, z = s.z + s.lz * side * lat;
      g.position.set(x, heightAt(w, x, z), z);
      // local +z points away from the track. (A makeBasis() from the tangent and the outward normal is left-handed on
      // side +1, which collapsed the grandstand into a flat slab.)
      g.rotation.y = Math.atan2(s.lx * side, s.lz * side);
      group.add(g);
      return g;
    };
    // grandstand, outside the start straight
    const gs = place(75, 1, w.halfWidth + 13);
    // (place() already puts local +z away from the track, so the low front row faces the track)
    const rows = 9;
    for (let r = 0; r < rows; r++) {
      const y = 0.6 + r * 0.55;
      const z = r * 0.9;
      box(64, 0.55, 0.9, concrete, 0, y - 0.27, z, gs);
      box(62, 0.32, 0.42, new THREE.MeshStandardMaterial({ color: seatCols[r % 3], roughness: 0.6 }), 0, y + 0.16, z + 0.1, gs);
    }
    box(68, 0.3, 10.5, roof, 0, 8.2, 4.2, gs);
    for (const x of [-32, -16, 0, 16, 32]) box(0.3, 8.2, 0.3, dark, x, 4.1, 8.6, gs);
    box(68, 3.2, 0.3, concrete, 0, 1.6, 8.8, gs);
    // pit building opposite
    const pb = place(45, -1, w.halfWidth + 15);
    box(56, 6.2, 12, concrete, 0, 3.1, 0, pb);
    box(58, 0.4, 14, roof, 0, 6.4, 0, pb);
    for (let k = 0; k < 10; k++) box(4.2, 3.6, 0.15, dark, -25 + k * 5.5, 1.8, -6.05, pb);
    box(56, 1.0, 0.2, new THREE.MeshStandardMaterial({ color: 0x8f1d1d, roughness: 0.6 }), 0, 4.8, -6.05, pb);
    box(56, 1.0, 2.5, dark, 0, 7.1, -4.5, pb);
    // tyre stacks outside the guardrail
    const tyreGeo = new THREE.CylinderGeometry(0.36, 0.36, 0.24, 14);
    const tyreMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.9 });
    const stacks: any[] = [];
    const paint = [0xd8d8d8, 0xc0392b, 0x2c5fa8];
    for (const sm of [318, 372, 800, 880, 1040, 1470]) {
      const s = this.frame(sm);
      for (const side of [-1, 1]) {
        const lat = side * (w.halfWidth + 2.4);
        for (let k = 0; k < 4; k++) {
          const x = s.x + s.lx * lat + s.tx * k * 0.75, z = s.z + s.lz * lat + s.tz * k * 0.75;
          if (!this.clearOfTrack(x, z, 1.2)) continue;
          for (let h = 0; h < 3; h++) stacks.push({ x, y: heightAt(w, x, z) + 0.12 + h * 0.24, z, c: paint[(k + h) % 3] });
        }
      }
    }
    const tm = new THREE.InstancedMesh(tyreGeo, tyreMat, Math.max(1, stacks.length));
    const d = new THREE.Object3D();
    stacks.forEach((p, i) => {
      d.position.set(p.x, p.y, p.z);
      d.updateMatrix();
      tm.setMatrixAt(i, d.matrix);
      tm.setColorAt(i, new THREE.Color(p.c));
    });
    tm.count = stacks.length;
    tm.castShadow = true;
    tm.name = "circuit-tyres";
    v.stage.add(tm);
    v.stage.add(group);
    // soft contact shading on the grass at the foot of the buildings and tyre stacks
    const blob = this.contactMaterial();
    const put = (x: number, z: number, sx: number, sz: number, ry: number) => {
      const m = new THREE.Mesh(new THREE.PlaneGeometry(sx, sz), blob);
      m.rotation.set(-Math.PI / 2, ry, 0, "YXZ"); // lay flat, then yaw about the vertical axis
      m.position.set(x, heightAt(w, x, z) + 0.04, z);
      m.renderOrder = 1;
      m.name = "circuit-contact";
      v.stage.add(m);
    };
    // (no blob under the buildings: a flat 76 x 22 m plane cut through the rolling terrain and showed as dark patches on
    // the grass; the buildings cast real sun shadows instead)
    void put;
    for (let i = 0; i < stacks.length; i += 12) {
      const p0 = stacks[i];
      put(p0.x, p0.z, 3.2, 4.6, 0);
    }
  }

  private addHills() {
    const { cx, cz } = this.centre();
    const seg = 360;
    // rolling wooded hills: a nearer green ridge with a jagged treeline top, and a farther hazy blue ridge behind it
    const ridges = [
      { r0: 760, r1: 1100, base: 34, amps: [[3, 16, 0.7], [7, 10, 2.0], [13, 6, 1.1], [29, 3.5, 0.3], [61, 2.0, 1.7]], col: new THREE.Color(0x3f5e3c), top: new THREE.Color(0x55744a) },
      { r0: 1200, r1: 1700, base: 70, amps: [[2, 30, 2.4], [5, 18, 0.2], [11, 9, 1.9], [23, 4, 0.6]], col: new THREE.Color(0x5a7284), top: new THREE.Color(0x748a9a) },
    ];
    const pos: number[] = [], col: number[] = [], idx: number[] = [];
    for (const rg of ridges) {
      const start = pos.length / 3;
      for (let ring = 0; ring < 3; ring++)
        for (let i = 0; i <= seg; i++) {
          const a = (i / seg) * Math.PI * 2;
          const rad = ring === 0 ? rg.r0 : ring === 1 ? (rg.r0 + rg.r1) / 2 : rg.r1;
          const x = cx + Math.cos(a) * rad, z = cz + Math.sin(a) * rad;
          let top = rg.base;
          for (const [f, amp, ph] of rg.amps) top += amp * Math.sin(a * f + ph);
          const hgt = ring === 0 ? -10 : ring === 1 ? top : -12;
          pos.push(x, hgt, z);
          const c = ring === 1 ? rg.top : rg.col;
          col.push(c.r, c.g, c.b);
        }
      const stride = seg + 1;
      for (let ring = 0; ring < 2; ring++)
        for (let i = 0; i < seg; i++) {
          const a = start + ring * stride + i, b = a + 1, c = a + stride, d = c + 1;
          idx.push(a, c, b, b, c, d);
        }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
    g.setIndex(idx);
    g.computeVertexNormals();
    const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 1, side: THREE.DoubleSide }));
    m.name = "circuit-hills";
    this.v.stage.add(m);
    this.v.camera.far = 4000;
    this.v.camera.updateProjectionMatrix();
    this.v.eyeCam.far = 4000;
  }

  /**
   * The terrain mesh ends at a rectangle (about x -100..496, z -70..511); past its edge the sky showed as a pale band in
   * front of the distant treeline. A large grass plane just below the lowest terrain point fills everything beyond it.
   */
  private groundFill: THREE.Mesh | null = null;
  private addGroundFill() {
    const tm = this.v.terrainMesh as THREE.Mesh | null;
    if (!tm) return;
    tm.geometry.computeBoundingBox();
    const bb = tm.geometry.boundingBox!;
    const { cx, cz } = this.centre();
    const g = new THREE.PlaneGeometry(6000, 6000);
    g.rotateX(-Math.PI / 2);
    const mesh = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color: 0x6f8f55, roughness: 0.96 }));
    mesh.position.set(cx, bb.min.y - 0.2, cz);
    mesh.receiveShadow = true;
    mesh.name = "circuit-ground-fill";
    this.groundFill = mesh;
    this.v.stage.add(mesh);
  }

  private sky() {
    const dome = this.v.dome as THREE.Mesh | null;
    if (!dome) return;
    const mat = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      uniforms: { sunDir: { value: this.v.sunDir.clone() } },
      vertexShader: "varying vec3 vDir; void main(){ vDir = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
      fragmentShader: `
        varying vec3 vDir;
        uniform vec3 sunDir;
        ${NOISE}
        void main() {
          vec3 dir = normalize(vDir);
          float h = clamp(dir.y, 0.0, 1.0);
          vec3 horizon = vec3(0.52, 0.64, 0.78);
          vec3 zenith = vec3(0.05, 0.18, 0.52);
          vec3 col = mix(horizon, zenith, pow(smoothstep(0.0, 0.7, h), 0.8));
          float sd = max(dot(dir, normalize(sunDir)), 0.0);
          col += vec3(1.0, 0.93, 0.8) * (pow(sd, 900.0) * 2.0 + pow(sd, 6.0) * 0.18);
          if (dir.y > 0.01) {
            vec2 p = dir.xz / (dir.y + 0.18) * 1.6;
            float c = c2fbm(p) * 0.7 + c2fbm(p * 2.7 + 11.0) * 0.3;
            float cov = smoothstep(0.50, 0.64, c) * smoothstep(0.02, 0.16, dir.y);
            float shade = 0.78 + 0.22 * smoothstep(0.5, 0.75, c);
            col = mix(col, vec3(shade) * vec3(1.0, 0.99, 0.97), cov * 0.92);
          }
          gl_FragColor = vec4(col, 1.0);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }
      `,
    });
    dome.material = mat;
    dome.scale.setScalar(5);
  }

  private lighting() {
    const v = this.v;
    v.sun.intensity = 4.2;
    v.hemi.intensity = 0.3;
    v.sun.shadow.radius = 3;
    v.renderer.toneMappingExposure = 1.0;
    const fog = new THREE.Color(0xa9bfd2);
    v.scene.fog = new THREE.FogExp2(fog, 0.0013);
    v.scene.background = fog.clone();
  }

  // ---------------------------------------------------------------- materials
  private roadMaterial(ad: THREE.Texture, an: THREE.Texture, gd: THREE.Texture, gn: THREE.Texture) {
    const mesh = this.v.roadMesh as THREE.Mesh | null;
    if (!mesh) return;
    const w = this.world;
    const geo = mesh.geometry;
    const p = geo.getAttribute("position");
    const lat = new Float32Array(p.count);
    const ss = new Float32Array(p.count);
    for (let i = 0; i < p.count; i++) {
      const q = projectGeom(w, p.getX(i), p.getZ(i));
      lat[i] = q.lateral;
      ss[i] = q.s;
    }
    geo.setAttribute("aLat", new THREE.BufferAttribute(lat, 1));
    geo.setAttribute("aS", new THREE.BufferAttribute(ss, 1));
    const mat = mesh.material as THREE.MeshStandardMaterial;
    mat.map = ad;
    mat.normalMap = an;
    mat.color.setRGB(1, 1, 1);
    mat.roughness = 0.96;
    mat.onBeforeCompile = (shader: any) => {
      shader.uniforms.grassMap = { value: gd };
      shader.uniforms.uHW = { value: w.halfWidth };
      shader.vertexShader = shader.vertexShader
        .replace("#include <common>", "#include <common>\nattribute float aLat; attribute float aS; varying float vLat; varying float vS; varying vec2 vWXZ;")
        .replace("#include <begin_vertex>", "#include <begin_vertex>\nvLat = aLat; vS = aS; vWXZ = position.xz;");
      shader.fragmentShader = shader.fragmentShader
         .replace("#include <common>", "#include <common>\nuniform sampler2D grassNor; uniform sampler2D grassMap; uniform float uHW; varying float vLat; varying float vS; varying vec2 vWXZ;\n" + NOISE + GRASS)
        .replace(
          "#include <map_fragment>",
          `
          {
            vec2 uvA = vMapUv;
            vec2 uvB = mat2(0.8, -0.6, 0.6, 0.8) * vMapUv * 0.73 + vec2(0.37, 0.11);
            float bn = smoothstep(0.35, 0.65, c2fbm(vWXZ * 0.035));
            vec4 asphalt = mix(texture2D(map, uvA), texture2D(map, uvB), bn);
            asphalt.rgb *= 0.86 + 0.28 * c2fbm(vWXZ * 0.012);
            diffuseColor *= asphalt;
          }
        `,
        )
        .replace(
          "#include <roughnessmap_fragment>",
          `
          float roughnessFactor = roughness;
          {
            float fine = c2n(vWXZ * 3.1) * 0.5 + c2n(vWXZ * 0.7) * 0.5;
            roughnessFactor = clamp(roughness + (fine - 0.5) * 0.22 - 0.10, 0.55, 1.0);
            roughnessFactor = mix(roughnessFactor, 0.96, smoothstep(uHW + 0.9, uHW + 1.6, abs(vLat)));
          }
        `,
        )
        .replace(
          "#include <color_fragment>",
          `
          #include <color_fragment>
          {
            float alat = abs(vLat);
            float wander = (c2fbm(vec2(vS * 0.012, 3.0)) - 0.5) * 3.2;
            float band = exp(-pow((vLat - wander) / 1.5, 2.0));
            float onRoad = 1.0 - smoothstep(uHW - 0.6, uHW + 0.1, alat);
            diffuseColor.rgb *= 1.0 - 0.16 * band * onRoad;
            float grass = smoothstep(uHW + 0.9, uHW + 1.6, alat);
            vec3 g = c2grass(vWXZ, grassMap);
diffuseColor.rgb = mix(diffuseColor.rgb, g, grass);
          }
        `,
        );
    };
    mat.onBeforeCompile = ((prev: any) => (shader: any, renderer: any) => {
      prev(shader, renderer);
      shader.uniforms.grassNor = { value: gn };
      shader.fragmentShader = shader.fragmentShader
        .replace("#include <normal_fragment_maps>", `#ifdef USE_NORMALMAP_TANGENTSPACE
          vec3 mapN = texture2D( normalMap, vNormalMapUv ).xyz * 2.0 - 1.0;
          float gmix = smoothstep(uHW + 0.9, uHW + 1.6, abs(vLat));
          vec3 gN = texture2D(grassNor, vWXZ / 7.0).xyz * 2.0 - 1.0;
          mapN = mix(mapN, gN, gmix);
          mapN.xy *= normalScale;
          normal = normalize( tbn * mapN );
        #endif`);
    })(mat.onBeforeCompile);
    mat.customProgramCacheKey = () => "circuit-v2-road";
    mat.needsUpdate = true;
    void gn;
  }

  private grassMaterial(gd: THREE.Texture, gn: THREE.Texture) {
    const mesh = this.v.terrainMesh as THREE.Mesh | null;
    if (!mesh) return;
    const mat = mesh.material as THREE.MeshStandardMaterial;
    mat.map = gd;
    mat.normalMap = gn;
    mat.color.setRGB(1, 1, 1);
    mat.roughness = 0.96;
    mat.onBeforeCompile = (shader: any) => {
      shader.vertexShader = shader.vertexShader
        .replace("#include <common>", "#include <common>\nvarying vec2 vWXZ;")
        .replace("#include <begin_vertex>", "#include <begin_vertex>\nvWXZ = position.xz;");
      shader.uniforms.distMap = { value: this.distTex };
      shader.uniforms.distOrg = { value: new THREE.Vector2(this.distInfo.minX, this.distInfo.minZ) };
      shader.uniforms.distScale = { value: new THREE.Vector2(this.distInfo.sx, this.distInfo.sz) };
      shader.uniforms.uReach = { value: this.world.halfWidth + this.world.shoulder + 8 - 0.3 };
      shader.fragmentShader = shader.fragmentShader
        .replace("#include <common>", "#include <common>\nvarying vec2 vWXZ;\nuniform sampler2D distMap; uniform vec2 distOrg; uniform vec2 distScale; uniform float uReach;\n" + NOISE + GRASS)
        .replace("#include <clipping_planes_fragment>", "#include <clipping_planes_fragment>\n{ float dd = texture2D(distMap, (vWXZ - distOrg) * distScale).r * 63.75; if (dd < uReach) discard; }")
        .replace(
          "#include <map_fragment>",
          `
          {
            vec4 texel = vec4(c2grass(vWXZ, map), 1.0);
            diffuseColor *= texel;
          }
        `,
        );
    };
    mat.customProgramCacheKey = () => "circuit-v2-grass";
    mat.needsUpdate = true;
  }

  // ---------------------------------------------------------------- contact shading under cars
  private contactMaterial() {
    if (!this.contactTex) {
      const c = document.createElement("canvas");
      c.width = c.height = 128;
      const g = c.getContext("2d")!;
      const grd = g.createRadialGradient(64, 64, 8, 64, 64, 62);
      grd.addColorStop(0, "rgba(0,0,0,0.62)");
      grd.addColorStop(0.6, "rgba(0,0,0,0.28)");
      grd.addColorStop(1, "rgba(0,0,0,0)");
      g.fillStyle = grd;
      g.fillRect(0, 0, 128, 128);
      this.contactTex = new THREE.CanvasTexture(c);
    }
    return new THREE.MeshBasicMaterial({ map: this.contactTex, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2 });
  }

  addContact(carGroup: THREE.Group) {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(3.4, 6.4), this.contactMaterial());
    m.rotation.x = -Math.PI / 2;
    m.position.y = 0.03;
    m.renderOrder = 1;
    m.name = "circuit-contact";
    carGroup.add(m);
  }
}
