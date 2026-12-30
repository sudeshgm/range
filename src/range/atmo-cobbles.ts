// @ts-ignore -- @types/three is not installed in this checkout; Three.js is provided by the runtime bundle.
import * as THREE from "three";
import { projectGeom, type World } from "./worlds";

/**
 * Original procedural, visual-only Titan cobbles (v4 rework). No reference image pixels are used.
 * v4: irregular noise-displaced, flattened cobbles (rounded, lumpy, broken/angular and chipped variants),
 * patchy clustered placement with bare sand between patches, density falling off with camera distance.
 */
const VARIANTS = 6;
const LODS = 3;
const F = 35;
const MAX_DISTANCE = 34;
const BANDS = [
  // Negative offsets are inside the corridor: these are visual-only pebbles seated on the unchanged terrain.
  { a: -4, b: 0, cell: 0.19, d0: 24, d1: 24 },
  { a: 0, b: 3.5, cell: 0.19, d0: 24, d1: 22 },
  { a: 3.5, b: 8, cell: 0.23, d0: 20, d1: 11 },
  { a: 8, b: 15, cell: 0.36, d0: 9, d1: 3 },
  { a: 15, b: 24, cell: 0.75, d0: 2.5, d1: 0 },
];

function random(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hash3(ix: number, iy: number, iz: number, seed: number) {
  let h = Math.imul(ix, 374761393) + Math.imul(iy, 668265263) + Math.imul(iz, 1274126177) + Math.imul(seed, 1442695041);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}

/** Smooth value noise in [-1, 1]. */
function vnoise(x: number, y: number, z: number, seed: number) {
  const ix = Math.floor(x), iy = Math.floor(y), iz = Math.floor(z);
  const fx = x - ix, fy = y - iy, fz = z - iz;
  const sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy), sz = fz * fz * (3 - 2 * fz);
  let acc = 0;
  for (let dz = 0; dz < 2; dz++) for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
    const w = (dx ? sx : 1 - sx) * (dy ? sy : 1 - sy) * (dz ? sz : 1 - sz);
    acc += w * hash3(ix + dx, iy + dy, iz + dz, seed);
  }
  return acc * 2 - 1;
}

function fbm3(x: number, y: number, z: number, seed: number) {
  return 0.62 * vnoise(x, y, z, seed) + 0.27 * vnoise(x * 2.1 + 5.2, y * 2.1 + 1.3, z * 2.1 + 7.7, seed + 11)
    + 0.11 * vnoise(x * 4.3 + 9.1, y * 4.3 + 3.7, z * 4.3 + 2.9, seed + 23);
}

/** 2D patch noise in [0, 1] for clustered placement. */
function patchNoise(x: number, z: number) {
  const a = vnoise(x * 0.21, 0.37, z * 0.21, 5);
  const b = vnoise(x * 0.62 + 3.1, 1.9, z * 0.62 + 8.4, 9);
  const c = vnoise(x * 1.7 + 1.3, 4.2, z * 1.7 + 2.2, 13);
  return THREE.MathUtils.clamp(0.5 + 0.42 * a + 0.22 * b + 0.08 * c, 0, 1);
}

type VariantSpec = {
  kind: "round" | "lumpy" | "broken" | "chip";
  dims: [number, number, number];
  rough: number;
};

const SPECS: VariantSpec[] = [
  { kind: "round", dims: [1.0, 0.76, 0.86], rough: 0.08 },
  { kind: "lumpy", dims: [1.0, 0.68, 0.80], rough: 0.15 },
  { kind: "broken", dims: [1.0, 0.70, 0.84], rough: 0.10 },
  { kind: "round", dims: [0.86, 0.78, 1.0], rough: 0.10 },
  { kind: "chip", dims: [1.0, 0.62, 0.9], rough: 0.11 },
  { kind: "broken", dims: [0.92, 0.66, 1.0], rough: 0.12 },
];

/** Height/width aspect of the unscaled variant geometry (used for burial). */
export function titanCobbleAspect(variant: number) {
  return SPECS[variant % VARIANTS]!.dims[1];
}

export function makeRoundedTitanCobble(variant: number, lod: number): THREE.BufferGeometry {
  const spec = SPECS[variant % VARIANTS]!;
  const detail = [2, 1, 0][lod]!;
  const src = new THREE.IcosahedronGeometry(1, detail);
  const g = src.index ? src.toNonIndexed() : src;
  const pos = g.attributes.position as THREE.BufferAttribute;
  const seed = 17 + variant * 31;
  const rng = random(101 + variant * 7);
  // Cutting planes for broken / chipped stones (fracture faces).
  const planes: { n: THREE.Vector3; d: number }[] = [];
  const nPlanes = spec.kind === "broken" ? 3 : spec.kind === "chip" ? 1 : 0;
  for (let i = 0; i < nPlanes; i++) {
    const a = rng() * Math.PI * 2;
    const y = (rng() - 0.3) * 0.9;
    const n = new THREE.Vector3(Math.cos(a), y, Math.sin(a)).normalize();
    planes.push({ n, d: (spec.kind === "chip" ? 0.62 : 0.66) + rng() * 0.14 });
  }
  const p = new THREE.Vector3();
  const cut = new Float32Array(pos.count);
  for (let i = 0; i < pos.count; i++) {
    p.fromBufferAttribute(pos, i).normalize();
    const nx = p.x, ny = p.y, nz = p.z;
    // Low-frequency asymmetry + mid-frequency lumps + small roughness
    let r = 1 + 0.16 * fbm3(nx * 1.1 + 2, ny * 1.1, nz * 1.1 + 4, seed);
    r += spec.rough * fbm3(nx * 3.2, ny * 3.2 + 3, nz * 3.2, seed + 5);
    r += 0.025 * vnoise(nx * 7.5, ny * 7.5, nz * 7.5, seed + 9);
    let x = nx * r * spec.dims[0] * 0.5;
    let y = ny * r * spec.dims[1] * 0.5;
    let z = nz * r * spec.dims[2] * 0.5;
    // Fracture cuts: clamp along plane, in the stretched space
    let wasCut = 0;
    for (const pl of planes) {
      const q = new THREE.Vector3(x / (spec.dims[0] * 0.5), y / (spec.dims[1] * 0.5), z / (spec.dims[2] * 0.5));
      const s = q.dot(pl.n);
      if (s > pl.d) {
        q.addScaledVector(pl.n, pl.d - s);
        x = q.x * spec.dims[0] * 0.5;
        y = q.y * spec.dims[1] * 0.5;
        z = q.z * spec.dims[2] * 0.5;
        wasCut = 1;
      }
    }
    cut[i] = wasCut;
    // Slightly flattened underside (settled, partly buried stones)
    if (y < -0.22 * spec.dims[1] * 0.5) y = -0.22 * spec.dims[1] * 0.5 + (y + 0.22 * spec.dims[1] * 0.5) * 0.45;
    pos.setXYZ(i, x, y, z);
  }
  g.computeVertexNormals();
  // Spherical UVs from the undisplaced direction, with a per-variant offset.
  const uvs = new Float32Array(pos.count * 2);
  const nrm = g.attributes.normal as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
    const u = Math.atan2(z, x) / (Math.PI * 2) + 0.5 + variant * 0.17;
    const rr = Math.hypot(x, y, z) || 1;
    uvs[i * 2] = u * 1.6;
    uvs[i * 2 + 1] = (Math.asin(THREE.MathUtils.clamp(y / rr, -1, 1)) / Math.PI + 0.5) * 1.6 + variant * 0.11;
  }
  g.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
  // Soft contact darkening toward the buried base (no hard dark rim).
  g.computeBoundingBox();
  const box = g.boundingBox!;
  const colors = new Float32Array(pos.count * 3);
  for (let i = 0; i < pos.count; i++) {
    const t = (pos.getY(i) - box.min.y) / Math.max(1e-6, box.max.y - box.min.y);
    let ao = 0.74 + 0.26 * THREE.MathUtils.smoothstep(t, 0.0, 0.55);
    if (cut[i]) ao *= 0.97;
    colors[i * 3] = colors[i * 3 + 1] = colors[i * 3 + 2] = ao;
  }
  g.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  void nrm;
  g.computeBoundingSphere();
  return g;
}
type Tile = {
  center: THREE.Vector3;
  radius: number;
  sides: THREE.Sphere[];
  parts: Float32Array[];
  count: number;
};

export class TitanCobbleField {
  private readonly group = new THREE.Group();
  private readonly meshes: THREE.InstancedMesh[] = [];
  private readonly counts = new Int32Array(VARIANTS * LODS);
  private readonly tris = new Float64Array(LODS);
  private contact: THREE.InstancedMesh;
  private contactCount = 0;
  private readonly tiles = new Map<number, Tile>();
  private readonly tileBounds: THREE.Sphere[] = [];
  private readonly hazards = new Map<string, World["hazards"]>();
  private readonly step = 4;
  private readonly frustum = new THREE.Frustum();
  private readonly matrix = new THREE.Matrix4();
  private readonly camPos = new THREE.Vector3();
  private readonly lastProj = new THREE.Matrix4();
  private readonly lastView = new THREE.Matrix4();
  private valid = false;
  private previousHook: THREE.Scene["onBeforeRender"];
  private hook: THREE.Scene["onBeforeRender"];

  constructor(
    private readonly v: any,
    private readonly w: World,
    private readonly material: THREE.Material,
    private readonly ground: (x: number, z: number, d: number) => number,
  ) {
    this.group.name = "titan-cobble-field";
    v.stage.add(this.group);
    for (let i = 0; i < w.samples.length; i += this.step) {
      const a = w.samples[i]!;
      const end = w.samples[(i + this.step) % w.samples.length]!;
      const center = new THREE.Vector3((a.x + end.x) / 2, a.roadH, (a.z + end.z) / 2);
      this.tileBounds.push(new THREE.Sphere(center, w.halfWidth + 24 + 16));
    }
    for (const h of w.hazards) {
      const key = Math.floor(h.x / 8) + "," + Math.floor(h.z / 8);
      let arr = this.hazards.get(key);
      if (!arr) this.hazards.set(key, (arr = []));
      arr.push(h);
    }
    for (let l = 0; l < LODS; l++) {
      for (let k = 0; k < VARIANTS; k++) {
        const mesh = this.makeMesh(makeRoundedTitanCobble(k, l), material, [512, 1024, 1024][l]!, "titan-cobble-lod" + l);
        this.tris[l] = (mesh.geometry.index ? mesh.geometry.index.count : mesh.geometry.attributes.position!.count) / 3;
        mesh.receiveShadow = true;
        this.meshes.push(mesh);
      }
    }

    const dg = new THREE.BufferGeometry();
    dg.setAttribute("position", new THREE.Float32BufferAttribute([
      -0.5, 0, -0.5,
      -0.5, 0, 0.5,
      0.5, 0, -0.5,
      0.5, 0, 0.5,
    ], 3));
    dg.setIndex([0, 1, 2, 2, 1, 3]);
    dg.computeBoundingSphere();
    const dm = new THREE.MeshBasicMaterial({
      color: 0x3a2614,
      transparent: true,
      opacity: 0.34,
      depthWrite: false,
      fog: false,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -4,
    });
    dm.onBeforeCompile = (shader: { vertexShader: string; fragmentShader: string }) => {
      shader.vertexShader = "varying vec2 vContact;\nvarying float vContactDist;\n" + shader.vertexShader;
      shader.vertexShader = shader.vertexShader.replace(
        "#include <begin_vertex>",
        "#include <begin_vertex>\nvContact = position.xz * 2.0;",
      );
      shader.vertexShader = shader.vertexShader.replace(
        "#include <project_vertex>",
        "#include <project_vertex>\nvContactDist = length(mvPosition.xyz);",
      );
      shader.fragmentShader = "varying vec2 vContact;\nvarying float vContactDist;\n" + shader.fragmentShader;
      shader.fragmentShader = shader.fragmentShader.replace(
        "#include <alphamap_fragment>",
        "#include <alphamap_fragment>\n" +
        "diffuseColor.a *= (1.0 - smoothstep(0.18, 1.0, length(vContact))) * (1.0 - smoothstep(8.0, 18.0, vContactDist));",
      );
    };
    dm.customProgramCacheKey = () => "titan-contact-ao-v3";
    this.contact = this.makeMesh(dg, dm, 4096, "titan-contact");
    this.contact.renderOrder = 1;

    this.previousHook = v.scene.onBeforeRender;
    this.hook = (...args: Parameters<THREE.Scene["onBeforeRender"]>) => {
      this.previousHook.apply(v.scene, args);
      this.update(args[2]);
    };
    v.scene.onBeforeRender = this.hook;
  }

  private makeMesh(g: THREE.BufferGeometry, m: THREE.Material, cap: number, name: string) {
    const mesh = new THREE.InstancedMesh(g, m, cap);
    mesh.name = name;
    mesh.count = 0;
    mesh.frustumCulled = false;
    mesh.castShadow = false;
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    if (name !== "titan-contact") {
      mesh.setColorAt(0, new THREE.Color(1, 1, 1));
      mesh.instanceColor!.setUsage(THREE.DynamicDrawUsage);
    }
    this.group.add(mesh);
    return mesh;
  }

  private grow(mesh: THREE.InstancedMesh, needed: number) {
    if (needed <= mesh.instanceMatrix.count) return mesh;
    let cap = mesh.instanceMatrix.count;
    while (cap < needed) cap *= 2;
    const next = this.makeMesh(mesh.geometry, mesh.material as THREE.Material, cap, mesh.name);
    next.instanceMatrix.array.set(mesh.instanceMatrix.array);
    if (mesh.instanceColor && next.instanceColor) next.instanceColor.array.set(mesh.instanceColor.array);
    next.receiveShadow = mesh.receiveShadow;
    next.renderOrder = mesh.renderOrder;
    this.group.remove(mesh);
    mesh.dispose();
    return next;
  }

  private makeTile(id: number): Tile {
    const w = this.w;
    const S = w.samples;
    const start = id * this.step;
    const end = Math.min(S.length, start + this.step);
    const rng = random(0x71a3 + id * 7919);
    const parts: number[][] = Array.from({ length: VARIANTS }, () => []);
    const dummy = new THREE.Object3D();
    const pos = new THREE.Vector3();
    const scale = new THREE.Vector3();
    const q = new THREE.Quaternion();
    const yawQ = new THREE.Quaternion();
    const slope = new THREE.Quaternion();
    const normal = new THREE.Vector3();
    const up = new THREE.Vector3(0, 1, 0);
    const tiltQ = new THREE.Quaternion();
    const tiltE = new THREE.Euler();
    let count = 0;

    for (let i = start; i < end; i++) {
      const a = S[i]!, b = S[(i + 1) % S.length]!;
      const len = Math.hypot(b.x - a.x, b.z - a.z);
      for (const side of [-1, 1]) {
        for (const band of BANDS) {
          const rows = Math.max(1, Math.round(len / band.cell));
          const cols = Math.max(1, Math.round((band.b - band.a) / band.cell));
          const da = len / rows, db = (band.b - band.a) / cols;
          for (let r = 0; r < rows; r++) {
            for (let c = 0; c < cols; c++) {
              const u = (r + 0.15 + rng() * 0.70) / rows;
              const e = band.a + (c + 0.15 + rng() * 0.70) * db;
              const tx = a.lx + (b.lx - a.lx) * u;
              const tz = a.lz + (b.lz - a.lz) * u;
              const lat = side * (w.halfWidth + e);
              const x = a.x + (b.x - a.x) * u + tx * lat;
              const z = a.z + (b.z - a.z) * u + tz * lat;

              // Patchy deposits: dense clusters separated by bare sand; small scattered pebbles elsewhere.
              const patch = patchNoise(x, z);
              const dense = THREE.MathUtils.smoothstep(patch, 0.47, 0.60);
              const cluster = dense;
              const base = THREE.MathUtils.lerp(band.d0, band.d1, (e - band.a) / (band.b - band.a));
              const probability = Math.min(0.97, base * (0.10 + 1.55 * dense) * da * db);
              if (rng() > probability) continue;

              const pick = rng();
              let size: number;
              if (pick < 0.42 - 0.12 * cluster) size = 0.05 + rng() * 0.035;
              else if (pick < 0.84 - 0.06 * cluster) size = 0.085 + rng() * 0.055;
              else size = 0.14 + rng() * 0.07;
              // Larger fluvial cobbles accumulate beside the corridor; distant deposits hold smaller pebbles.
              const lateralFade = THREE.MathUtils.smoothstep(e, 3, 20);
              size = 0.05 + (size - 0.05) * (1 - 0.48 * lateralFade);

              const pr = projectGeom(w, x, z);
              // Visual-only: the base follows heightAt; no collider or hazard is created.
              if (pr.dist > w.halfWidth + 25) continue;
              let blocked = false;
              const hx = Math.floor(x / 8), hz = Math.floor(z / 8);
              for (let ox = -1; ox <= 1 && !blocked; ox++) {
                for (let oz = -1; oz <= 1 && !blocked; oz++) {
                  const hs = this.hazards.get((hx + ox) + "," + (hz + oz));
                  if (!hs) continue;
                  for (const h of hs) {
                    if (Math.hypot(x - h.x, z - h.z) < h.radius + size * 0.5) {
                      blocked = true;
                      break;
                    }
                  }
                }
              }
              if (blocked) continue;

              const k = Math.min(VARIANTS - 1, Math.floor(rng() * VARIANTS));
              const rScale = 0.86 + rng() * 0.28;
              const rSquash = 0.82 + rng() * 0.34;
              const rWide = 0.82 + rng() * 0.36;
              const tiltA = (rng() - 0.5) * 0.36, tiltB = (rng() - 0.5) * 0.36;
              const y = this.ground(x, z, pr.dist);
              const eps = 0.12;
              const gx = (this.ground(x + eps, z, pr.dist) - y) / eps;
              const gz = (this.ground(x, z + eps, pr.dist) - y) / eps;
              normal.set(-gx, 1, -gz).normalize();
              slope.setFromUnitVectors(up, normal);
              const yaw = rng() * Math.PI * 2;
              yawQ.setFromAxisAngle(up, yaw);
              q.copy(slope).multiply(yawQ);
              tiltQ.setFromEuler(tiltE.set(tiltA, 0, tiltB));
              q.multiply(tiltQ);

              const aspect = titanCobbleAspect(k);
              const sx = size * rScale;
              const sz = size * rScale * rWide;
              // Geometry height is already a fraction of its width.
              const sy = size * rScale * rSquash;
              const height = size * rScale * aspect * rSquash;
              const burial = 0.18 + rng() * 0.30;
              pos.set(x, y, z).addScaledVector(normal, height * (0.5 - burial));
              scale.set(sx, sy, sz);
              dummy.matrix.compose(pos, q, scale);
              const arr = parts[k]!;
              for (let j = 0; j < 16; j++) arr.push(dummy.matrix.elements[j]!);

              const dep = 1;
              pos.set(x, y, z).addScaledVector(normal, 0.009);
              scale.set(sx * 1.7 * dep, 1, sz * 1.7 * dep);
              dummy.matrix.compose(pos, q, scale);
              for (let j = 0; j < 16; j++) arr.push(dummy.matrix.elements[j]!);

              arr.push(0.86 + rng() * 0.18, size * rScale, rng());
              count++;
            }
          }
        }
      }
    }
    const bound = this.tileBounds[id]!;
    return {
      center: bound.center,
      radius: bound.radius,
      sides: [],
      parts: parts.map((p) => new Float32Array(p)),
      count,
    };
  }

  private visible(x: number, y: number, z: number, r: number) {
    const ps = this.frustum.planes;
    for (let i = 0; i < 6; i++) {
      const p = ps[i]!;
      if (p.normal.x * x + p.normal.y * y + p.normal.z * z + p.constant < -r) return false;
    }
    return true;
  }

  update(camera: THREE.Camera) {
    const cam = camera as THREE.PerspectiveCamera;
    if (this.valid && this.lastProj.equals(cam.projectionMatrix) && this.lastView.equals(cam.matrixWorldInverse)) return;
    this.lastProj.copy(cam.projectionMatrix);
    this.lastView.copy(cam.matrixWorldInverse);
    this.valid = true;
    cam.getWorldPosition(this.camPos);
    const cp = this.camPos;
    this.matrix.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse);
    this.frustum.setFromProjectionMatrix(this.matrix, cam.coordinateSystem, cam.reversedDepth);
    this.counts.fill(0);
    this.contactCount = 0;

    for (let id = 0; id < this.tileBounds.length; id++) {
      const b = this.tileBounds[id]!;
      if (b.center.distanceTo(cp) > MAX_DISTANCE + b.radius) continue;
      if (!this.visible(b.center.x, b.center.y, b.center.z, b.radius + 8)) continue;
      let tile = this.tiles.get(id);
      if (tile) {
        this.tiles.delete(id);
        this.tiles.set(id, tile);
      } else {
        tile = this.makeTile(id);
        this.tiles.set(id, tile);
        if (this.tiles.size > 40) this.tiles.delete(this.tiles.keys().next().value!);
      }

      for (let k = 0; k < VARIANTS; k++) {
        const arr = tile.parts[k]!;
        for (let o = 0; o < arr.length; o += F) {
          const x = arr[o + 12]!, y = arr[o + 13]!, z = arr[o + 14]!;
          const dx = x - cp.x, dy = y - cp.y, dz = z - cp.z;
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 > MAX_DISTANCE * MAX_DISTANCE) continue;
          const size = arr[o + 33]!;
          const priority = arr[o + 34]!;
          const d = Math.sqrt(d2);
          const importance = 0.62 * priority + 0.38 * ((size - 0.05) / 0.15);
          const reach = Math.min(MAX_DISTANCE, 9 + 25 * Math.pow(THREE.MathUtils.clamp(importance, 0, 1), 0.8));
          if (d >= reach || !this.visible(x, y, z, size)) continue;

          const lod = d < 2.5 + 27 * size ? 0 : d < 6 + 48 * size ? 1 : 2;
          const mi = lod * VARIANTS + k;
          const idx = this.counts[mi]++;
          let mesh = this.meshes[mi]!;
          if (idx >= mesh.instanceMatrix.count) {
            mesh = this.meshes[mi] = this.grow(mesh, idx + 1);
          }
          const ma = mesh.instanceMatrix.array as Float32Array;
          const mo = idx * 16;
          const fade = 1 - THREE.MathUtils.smoothstep(d, reach * 0.78, reach);
          for (let j = 0; j < 16; j++) ma[mo + j] = arr[o + j]!;
          if (fade < 1) {
            for (let j = 0; j < 12; j++) if (j % 4 !== 3) ma[mo + j] *= fade;
            ma[mo + 13] = arr[o + 29]! + (y - arr[o + 29]!) * fade;
          }
          const ca = mesh.instanceColor!.array as Float32Array;
          const c = arr[o + 32]!;
          ca[idx * 3] = c;
          ca[idx * 3 + 1] = c * 0.985;
          ca[idx * 3 + 2] = c * 0.955;

          if (d < 24) {
            const ci = this.contactCount++;
            if (ci >= this.contact.instanceMatrix.count) this.contact = this.grow(this.contact, ci + 1);
            const dm = this.contact.instanceMatrix.array as Float32Array;
            for (let j = 0; j < 16; j++) dm[ci * 16 + j] = arr[o + 16 + j]!;
          }
        }
      }
    }

    for (let i = 0; i < this.meshes.length; i++) this.upload(this.meshes[i]!, this.counts[i]!);
    this.upload(this.contact, this.contactCount);
  }

  private upload(mesh: THREE.InstancedMesh, count: number) {
    mesh.count = count;
    mesh.visible = count > 0;
    if (!count) return;
    const a = mesh.instanceMatrix;
    a.clearUpdateRanges();
    a.addUpdateRange(0, count * 16);
    a.needsUpdate = true;
    if (mesh.instanceColor) {
      const c = mesh.instanceColor;
      c.clearUpdateRanges();
      c.addUpdateRange(0, count * 3);
      c.needsUpdate = true;
    }
  }

  dispose() {
    if (this.v.scene.onBeforeRender === this.hook) this.v.scene.onBeforeRender = this.previousHook;
    this.tiles.clear();
    this.group.traverse((o: THREE.Object3D) => {
      if ((o as THREE.InstancedMesh).isInstancedMesh) (o as THREE.InstancedMesh).dispose();
    });
  }
}
