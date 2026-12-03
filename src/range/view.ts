// @ts-nocheck
import * as THREE from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import type { CameraMode, DriverId } from "./types";
import { DRIVERS } from "./drivers";
import { basis, type Car } from "./plant";
import { heightAt, projectGeom, type World } from "./worlds";

export type ViewCar = Pick<Car, "id" | "x" | "z" | "yaw" | "h" | "pitch" | "roll" | "v" | "wheel" | "brake">;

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

function ribbon(world: World, half: number, lift: number) {
  const n = world.samples.length;
  const pos = new Float32Array(n * 2 * 3);
  const idx: number[] = [];
  for (let i = 0; i < n; i++) {
    const s = world.samples[i]!;
    const lx = s.x + s.lx * half;
    const lz = s.z + s.lz * half;
    const rx = s.x - s.lx * half;
    const rz = s.z - s.lz * half;
    const yl = heightAt(world, lx, lz) + lift;
    const yr = heightAt(world, rx, rz) + lift;
    pos.set([lx, yl, lz], i * 6);
    pos.set([rx, yr, rz], i * 6 + 3);
  }
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    const a = i * 2;
    const b = i * 2 + 1;
    const c = j * 2;
    const d = j * 2 + 1;
    idx.push(a, c, b, b, c, d);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  return geo;
}

function makeCar(paint: number, stripe: boolean) {
  const group = new THREE.Group();
  const bodyMat = new THREE.MeshPhysicalMaterial({
    color: paint,
    metalness: 0.55,
    roughness: 0.42,
    clearcoat: 0.4,
    clearcoatRoughness: 0.4,
  });
  const body = new THREE.Mesh(new THREE.BoxGeometry(1.74, 0.62, 4.2), bodyMat);
  body.position.set(0, 0.7, 0.05);
  body.castShadow = true;
  group.add(body);

  const hood = new THREE.Mesh(new THREE.BoxGeometry(1.66, 0.16, 1.35), bodyMat);
  hood.position.set(0, 0.92, -1.15);
  hood.rotation.x = -0.16;
  hood.castShadow = true;
  group.add(hood);

  const glass = new THREE.MeshPhysicalMaterial({
    color: 0x14171a,
    metalness: 0.05,
    roughness: 0.12,
    transparent: true,
    opacity: 0.82,
  });
  const cabin = new THREE.Mesh(new THREE.BoxGeometry(1.52, 0.52, 1.55), glass);
  cabin.position.set(0, 1.16, 0.2);
  cabin.castShadow = true;
  group.add(cabin);

  if (stripe) {
    const band = new THREE.Mesh(
      new THREE.BoxGeometry(0.12, 0.04, 3.6),
      new THREE.MeshStandardMaterial({ color: 0xa68456, roughness: 0.45, metalness: 0.4 }),
    );
    band.position.set(0, 1.02, -0.15);
    group.add(band);
  }

  const lampMat = new THREE.MeshStandardMaterial({
    color: 0x2a1210,
    emissive: 0x000000,
    roughness: 0.5,
  });
  for (const x of [-0.55, 0.55]) {
    const lamp = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.08, 0.06), lampMat);
    lamp.position.set(x, 0.78, 2.12);
    group.add(lamp);
  }

  const wheelGeo = new THREE.CylinderGeometry(0.33, 0.33, 0.24, 18);
  wheelGeo.rotateZ(Math.PI / 2);
  const tire = new THREE.MeshStandardMaterial({ color: 0x171717, roughness: 0.9, metalness: 0.04 });
  const spots: [number, number, number, boolean][] = [
    [-0.86, 0.33, -1.32, true],
    [0.86, 0.33, -1.32, true],
    [-0.86, 0.33, 1.32, false],
    [0.86, 0.33, 1.32, false],
  ];
  const wheels: THREE.Mesh[] = [];
  const steered: THREE.Group[] = [];
  for (const [x, y, z, front] of spots) {
    const mesh = new THREE.Mesh(wheelGeo, tire);
    mesh.castShadow = true;
    mesh.name = "wheel";
    if (front) {
      const pivot = new THREE.Group();
      pivot.position.set(x, y, z);
      pivot.add(mesh);
      group.add(pivot);
      steered.push(pivot);
    } else {
      mesh.position.set(x, y, z);
      group.add(mesh);
    }
    wheels.push(mesh);
  }
  return { group, wheels, steered, lampMat };
}

export class CourseView {
  readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera: THREE.PerspectiveCamera;
  private readonly stage = new THREE.Group();
  private readonly sun: THREE.DirectionalLight;
  private readonly hemi: THREE.HemisphereLight;
  private dome: THREE.Mesh | null = null;
  private cars = new Map<DriverId, ReturnType<typeof makeCar>>();
  private spin = new Map<DriverId, number>();
  private focus = new THREE.Vector3();
  private look = new THREE.Vector3();
  private desired = new THREE.Vector3();
  private sunDir = new THREE.Vector3(0.4, 0.6, 0.2);
  private orbitYaw = 0;
  private orbitLift = 0;
  private ready = false;
  private world: World | null = null;
  private pmrem: THREE.PMREMGenerator;
  private envTex: THREE.Texture | null = null;

  constructor(canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: false,
      preserveDrawingBuffer: true,
    });
    this.renderer.setPixelRatio(Math.min(1.25, window.devicePixelRatio || 1));
    this.renderer.setSize(canvas.clientWidth || 1280, canvas.clientHeight || 720, false);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.shadowMap.enabled = true;
    this.camera = new THREE.PerspectiveCamera(42, 16 / 9, 0.15, 900);
    this.camera.position.set(0, 8, 24);
    this.scene.add(this.stage);
    this.sun = new THREE.DirectionalLight(0xfff2e2, 5.2);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(1024, 1024);
    this.sun.shadow.bias = -0.00025;
    this.sun.shadow.normalBias = 0.04;
    const s = 55;
    this.sun.shadow.camera.left = -s;
    this.sun.shadow.camera.right = s;
    this.sun.shadow.camera.top = s;
    this.sun.shadow.camera.bottom = -s;
    this.sun.shadow.camera.near = 2;
    this.sun.shadow.camera.far = 220;
    this.scene.add(this.sun);
    this.scene.add(this.sun.target);
    this.hemi = new THREE.HemisphereLight(0xd5dbe2, 0x4a382c, 0.85);
    this.scene.add(this.hemi);
    this.pmrem = new THREE.PMREMGenerator(this.renderer);
    this.envTex = this.pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environment = this.envTex;
  }

  setSize(width: number, height: number) {
    const w = Math.max(2, width);
    const h = Math.max(2, height);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / Math.max(1, h);
    this.camera.updateProjectionMatrix();
  }

  setWorld(world: World) {
    this.clearStage();
    this.scene.background = new THREE.Color(world.horizon);
    this.scene.fog = new THREE.FogExp2(new THREE.Color(world.horizon), world.fog);
    this.renderer.toneMappingExposure = world.exposure;
    this.sun.color.set(world.sunColor);
    this.sunDir.set(world.sun[0], world.sun[1], world.sun[2]).normalize();
    this.hemi.color.set(world.zenith);
    this.hemi.groundColor.set(world.soilA[0], world.soilA[1], world.soilA[2]);

    const domeGeo = new THREE.SphereGeometry(520, 32, 16);
    const domeMat = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      uniforms: {
        horizon: { value: new THREE.Color(world.horizon) },
        zenith: { value: new THREE.Color(world.zenith) },
        sunDir: { value: this.sunDir.clone() },
        sunColor: { value: new THREE.Color(world.sunColor) },
      },
      vertexShader: `
        varying vec3 vDir;
        void main() {
          vDir = position;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: `
        varying vec3 vDir;
        uniform vec3 horizon;
        uniform vec3 zenith;
        uniform vec3 sunDir;
        uniform vec3 sunColor;
        void main() {
          vec3 dir = normalize(vDir);
          float h = clamp(dir.y, 0.0, 1.0);
          vec3 col = mix(horizon, zenith, smoothstep(0.0, 0.62, h));
          float sun = pow(max(dot(dir, normalize(sunDir)), 0.0), 1200.0);
          float glow = pow(max(dot(dir, normalize(sunDir)), 0.0), 5.0);
          col += sunColor * sun * 1.4;
          col += sunColor * glow * 0.28;
          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });
    this.dome = new THREE.Mesh(domeGeo, domeMat);
    this.dome.frustumCulled = false;
    this.dome.renderOrder = -1;
    this.scene.add(this.dome);

    this.stage.add(this.terrain(world));
    this.stage.add(this.corridor(world));

    const paint = new THREE.MeshStandardMaterial({ color: 0xe6e0d6, roughness: 0.55 });
    const edge = 0.16;
    for (const side of [-1, 1]) {
      const g = this.offsetStrip(world, side * (world.halfWidth - 0.55), edge, 0.06);
      const m = new THREE.Mesh(g, paint);
      m.receiveShadow = true;
      this.stage.add(m);
    }

    this.addHazards(world);
    if (world.id === "hellas") this.addRegolith(world);
    if (world.trees) this.addTrees(world);
    if (world.wall != null && world.id === "circuit") this.addBarriers(world);
    this.addFinish(world);

    this.cars.clear();
    this.spin.clear();
    for (const d of DRIVERS) {
      const built = makeCar(d.paint, d.id === "apex");
      this.stage.add(built.group);
      this.cars.set(d.id, built);
      this.spin.set(d.id, 0);
    }
    this.currentWorld(world);
    this.ready = true;
  }

  private currentWorld(world: World) {
    this.world = world;
  }

  private terrain(world: World) {
    let minX = Infinity;
    let maxX = -Infinity;
    let minZ = Infinity;
    let maxZ = -Infinity;
    for (const s of world.samples) {
      minX = Math.min(minX, s.x);
      maxX = Math.max(maxX, s.x);
      minZ = Math.min(minZ, s.z);
      maxZ = Math.max(maxZ, s.z);
    }
    const pad = 70;
    minX -= pad;
    maxX += pad;
    minZ -= pad;
    maxZ += pad;
    const seg = 56;
    return this.terrainWorld(world, minX, maxX, minZ, maxZ, seg);
  }

  private terrainWorld(world: World, minX: number, maxX: number, minZ: number, maxZ: number, seg: number) {
    const geo = new THREE.BufferGeometry();
    const nx = seg + 1;
    const nz = seg + 1;
    const pos = new Float32Array(nx * nz * 3);
    const colors = new Float32Array(nx * nz * 3);
    const tint = new THREE.Color();
    const spanX = maxX - minX;
    const spanZ = maxZ - minZ;
    for (let j = 0; j < nz; j++) {
      for (let i = 0; i < nx; i++) {
        const x = minX + (i / seg) * spanX;
        const z = minZ + (j / seg) * spanZ;
        const y = heightAt(world, x, z);
        const k = j * nx + i;
        pos[k * 3] = x;
        pos[k * 3 + 1] = y;
        pos[k * 3 + 2] = z;
        const q = projectGeom(world, x, z);
        const drop = q.roadH - y;
        const n = (Math.sin(x * 0.07) * Math.cos(z * 0.055) + 1) * 0.5;
        const bowl = drop > 0.12 ? Math.min(0.62, (drop - 0.12) * 0.55) : 0;
        const a = q.dist < world.halfWidth + 0.3 ? world.road : n > 0.45 ? world.soilA : world.soilB;
        const shade = 1 - bowl;
        tint.setRGB(a[0] * shade, a[1] * shade, a[2] * shade);
        colors[k * 3] = tint.r;
        colors[k * 3 + 1] = tint.g;
        colors[k * 3 + 2] = tint.b;
      }
    }
    const idx: number[] = [];
    for (let j = 0; j < seg; j++) {
      for (let i = 0; i < seg; i++) {
        const a = j * nx + i;
        idx.push(a, a + nx, a + 1, a + 1, a + nx, a + nx + 1);
      }
    }
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geo.setIndex(idx);
    geo.computeVertexNormals();
    const mesh = new THREE.Mesh(
      geo,
      new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 1, metalness: 0 }),
    );
    mesh.receiveShadow = true;
    return mesh;
  }

  private corridor(world: World) {
    const stations: { x: number; z: number; lx: number; lz: number }[] = [];
    const n = world.samples.length;
    const along = 1.15;
    for (let i = 0; i < n; i++) {
      const a = world.samples[i]!;
      const b = world.samples[(i + 1) % n]!;
      const len = Math.hypot(b.x - a.x, b.z - a.z) || along;
      const parts = Math.max(1, Math.round(len / along));
      for (let k = 0; k < parts; k++) {
        const u = k / parts;
        let lx = a.lx + (b.lx - a.lx) * u;
        let lz = a.lz + (b.lz - a.lz) * u;
        const m = Math.hypot(lx, lz) || 1;
        lx /= m;
        lz /= m;
        stations.push({
          x: a.x + (b.x - a.x) * u,
          z: a.z + (b.z - a.z) * u,
          lx,
          lz,
        });
      }
    }
    const reach = world.halfWidth + world.shoulder + 8;
    const step = 1.05;
    const cols = Math.max(2, Math.round((reach * 2) / step) + 1);
    const rows = stations.length;
    const pos = new Float32Array(rows * cols * 3);
    const colors = new Float32Array(rows * cols * 3);
    const tint = new THREE.Color();
    for (let r = 0; r < rows; r++) {
      const s = stations[r]!;
      for (let c = 0; c < cols; c++) {
        const lat = -reach + (c / (cols - 1)) * reach * 2;
        const x = s.x + s.lx * lat;
        const z = s.z + s.lz * lat;
        const y = heightAt(world, x, z);
        const k = r * cols + c;
        pos[k * 3] = x;
        pos[k * 3 + 1] = y;
        pos[k * 3 + 2] = z;
        const q = projectGeom(world, x, z);
        const drop = q.roadH - y;
        const grain = (Math.sin(x * 0.21 + z * 0.07) * Math.cos(z * 0.17) + 1) * 0.5;
        const bowl = drop > 0.1 ? Math.min(0.88, (drop - 0.1) * 0.85) : 0;
        const lip = y > q.roadH + 0.1 && drop < 0.08 && q.dist < world.halfWidth + 2 ? 0.22 : 0;
        const on = q.dist < world.halfWidth;
        const base = on ? world.road : grain > 0.55 ? world.soilB : world.soilA;
        const shade = Math.min(1.15, 1 - bowl + lip);
        const wob = 0.9 + grain * 0.16;
        tint.setRGB(base[0] * shade * wob, base[1] * shade * wob, base[2] * shade * wob);
        colors[k * 3] = tint.r;
        colors[k * 3 + 1] = tint.g;
        colors[k * 3 + 2] = tint.b;
      }
    }
    const idx: number[] = [];
    for (let r = 0; r < rows; r++) {
      const r2 = (r + 1) % rows;
      for (let c = 0; c < cols - 1; c++) {
        const a = r * cols + c;
        const b = r2 * cols + c;
        const d = a + 1;
        const e = b + 1;
        idx.push(a, b, d, d, b, e);
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geo.setIndex(idx);
    geo.computeVertexNormals();
    const mesh = new THREE.Mesh(
      geo,
      new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness: world.id === "circuit" ? 0.78 : 0.96,
        metalness: 0,
        polygonOffset: true,
        polygonOffsetFactor: -1,
        polygonOffsetUnits: -1,
      }),
    );
    mesh.receiveShadow = true;
    return mesh;
  }

  private offsetStrip(world: World, lateral: number, width: number, lift: number) {
    const n = world.samples.length;
    const pos = new Float32Array(n * 2 * 3);
    const idx: number[] = [];
    const hw = width / 2;
    for (let i = 0; i < n; i++) {
      const s = world.samples[i]!;
      for (const [k, side] of [[0, -1], [1, 1]] as const) {
        const lat = lateral + side * hw;
        const x = s.x + s.lx * lat;
        const z = s.z + s.lz * lat;
        const y = heightAt(world, x, z) + lift;
        pos[(i * 2 + k) * 3] = x;
        pos[(i * 2 + k) * 3 + 1] = y;
        pos[(i * 2 + k) * 3 + 2] = z;
      }
    }
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      const a = i * 2;
      const b = i * 2 + 1;
      const c = j * 2;
      const d = j * 2 + 1;
      idx.push(a, c, b, b, c, d);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geo.setIndex(idx);
    geo.computeVertexNormals();
    return geo;
  }

  private addHazards(world: World) {
    const stones = world.hazards.filter((h) => h.kind === "stone");
    if (!stones.length) return;
    const geo = new THREE.DodecahedronGeometry(1, 0);
    const mat = new THREE.MeshStandardMaterial({
      color: world.id === "hellas" ? 0x2a211e : 0x6a5a4e,
      roughness: 0.94,
      metalness: 0.03,
    });
    const mesh = new THREE.InstancedMesh(geo, mat, stones.length);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    const dummy = new THREE.Object3D();
    const color = new THREE.Color();
    stones.forEach((h, i) => {
      const y = heightAt(world, h.x, h.z);
      const sc = h.radius * 0.72;
      dummy.position.set(h.x, y + sc * 0.15, h.z);
      dummy.scale.set(sc, sc * 0.62, sc * 0.9);
      dummy.rotation.set(h.x * 0.2, h.z * 0.15, h.depth);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
      if (world.id === "hellas") color.setRGB(0.18 + (i % 4) * 0.03, 0.1, 0.08);
      else color.setRGB(0.42, 0.36, 0.3);
      mesh.setColorAt(i, color);
    });
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    this.stage.add(mesh);
  }

  private addRegolith(world: World) {
    const rng = mulberry32(19);
    const count = 380;
    const geo = new THREE.DodecahedronGeometry(1, 0);
    const mat = new THREE.MeshStandardMaterial({ color: 0x3a2a26, roughness: 0.95, metalness: 0.02 });
    const mesh = new THREE.InstancedMesh(geo, mat, count);
    mesh.castShadow = true;
    const dummy = new THREE.Object3D();
    const color = new THREE.Color();
    let n = 0;
    const samples = world.samples;
    for (let i = 0; i < count * 5 && n < count; i++) {
      const s = samples[Math.floor(rng() * samples.length)]!;
      const side = rng() < 0.5 ? -1 : 1;
      const lat = side * (world.halfWidth + 1.2 + rng() * 26);
      const x = s.x + s.lx * lat + s.tx * (rng() - 0.5) * 8;
      const z = s.z + s.lz * lat + s.tz * (rng() - 0.5) * 8;
      const q = projectGeom(world, x, z);
      if (q.dist < world.halfWidth + 0.6) continue;
      const sc = 0.12 + rng() * (rng() < 0.08 ? 1.1 : 0.42);
      const y = heightAt(world, x, z);
      dummy.position.set(x, y + sc * 0.28, z);
      dummy.scale.set(sc * (0.75 + rng() * 0.5), sc * (0.32 + rng() * 0.45), sc * (0.7 + rng() * 0.4));
      dummy.rotation.set(rng() * 2, rng() * 3, rng());
      dummy.updateMatrix();
      mesh.setMatrixAt(n, dummy.matrix);
      const g = 0.16 + rng() * 0.14;
      color.setRGB(g + 0.08, g * 0.55, g * 0.38);
      mesh.setColorAt(n, color);
      n++;
    }
    mesh.count = n;
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    this.stage.add(mesh);
  }

  private addTrees(world: World) {
    const rng = mulberry32(5);
    const spots: { x: number; z: number; h: number; r: number }[] = [];
    let minX = Infinity;
    let maxX = -Infinity;
    let minZ = Infinity;
    let maxZ = -Infinity;
    for (const s of world.samples) {
      minX = Math.min(minX, s.x);
      maxX = Math.max(maxX, s.x);
      minZ = Math.min(minZ, s.z);
      maxZ = Math.max(maxZ, s.z);
    }
    for (let i = 0; i < 1600 && spots.length < 520; i++) {
      const x = minX - 10 + rng() * (maxX - minX + 20);
      const z = minZ - 10 + rng() * (maxZ - minZ + 20);
      const q = projectGeom(world, x, z);
      if (q.dist < world.halfWidth + 2.4 || q.dist > 34) continue;
      spots.push({ x, z, h: 7 + rng() * 9, r: 1.1 + rng() * 0.9 });
    }
    if (!spots.length) return;
    const trunkGeo = new THREE.CylinderGeometry(0.12, 0.2, 1, 5);
    trunkGeo.translate(0, 0.5, 0);
    const coneGeo = new THREE.ConeGeometry(1, 1, 6);
    coneGeo.translate(0, 0.5, 0);
    const trunkMat = new THREE.MeshStandardMaterial({ color: 0x3a3228, roughness: 1 });
    const leafMat = new THREE.MeshStandardMaterial({ color: 0x243328, roughness: 1 });
    const trunks = new THREE.InstancedMesh(trunkGeo, trunkMat, spots.length);
    const leaves = new THREE.InstancedMesh(coneGeo, leafMat, spots.length);
    trunks.castShadow = true;
    leaves.castShadow = true;
    const dummy = new THREE.Object3D();
    const color = new THREE.Color();
    spots.forEach((s, i) => {
      const y = heightAt(world, s.x, s.z);
      dummy.position.set(s.x, y, s.z);
      dummy.scale.set(1, s.h * 0.38, 1);
      dummy.rotation.set(0, 0, 0);
      dummy.updateMatrix();
      trunks.setMatrixAt(i, dummy.matrix);
      dummy.position.set(s.x, y + s.h * 0.34, s.z);
      dummy.scale.set(s.r, s.h * 0.72, s.r);
      dummy.updateMatrix();
      leaves.setMatrixAt(i, dummy.matrix);
      color.setRGB(0.12 + (i % 5) * 0.015, 0.18 + (i % 4) * 0.02, 0.11);
      leaves.setColorAt(i, color);
    });
    trunks.instanceMatrix.needsUpdate = true;
    leaves.instanceMatrix.needsUpdate = true;
    if (leaves.instanceColor) leaves.instanceColor.needsUpdate = true;
    this.stage.add(trunks);
    this.stage.add(leaves);
  }

  private addBarriers(world: World) {
    const n = world.samples.length;
    const count = Math.floor(n / 3) * 2;
    const geo = new THREE.BoxGeometry(0.26, 0.7, 3.5);
    const mat = new THREE.MeshStandardMaterial({ color: 0xc5c1b8, roughness: 0.7, metalness: 0.05 });
    const mesh = new THREE.InstancedMesh(geo, mat, count);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    const dummy = new THREE.Object3D();
    let k = 0;
    for (let i = 0; i < n; i += 3) {
      const s = world.samples[i]!;
      for (const side of [-1, 1]) {
        const lat = side * (world.halfWidth + 0.15);
        const x = s.x + s.lx * lat;
        const z = s.z + s.lz * lat;
        const y = heightAt(world, x, z) + 0.36;
        dummy.position.set(x, y, z);
        dummy.rotation.set(0, Math.atan2(-s.tx, -s.tz), 0);
        dummy.updateMatrix();
        mesh.setMatrixAt(k++, dummy.matrix);
      }
    }
    mesh.count = k;
    mesh.instanceMatrix.needsUpdate = true;
    this.stage.add(mesh);
  }

  private addFinish(world: World) {
    let best = 0;
    let bestD = Infinity;
    for (let i = 0; i < world.samples.length; i++) {
      const d = Math.abs(world.samples[i]!.s - 48);
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
    const s = world.samples[best]!;
    const mat = new THREE.MeshStandardMaterial({ color: 0xd8d2c8, roughness: 0.55 });
    const dark = new THREE.MeshStandardMaterial({ color: 0x2a2826, roughness: 0.6 });
    for (const side of [-1, 1]) {
      const x = s.x + s.lx * side * (world.halfWidth + 0.4);
      const z = s.z + s.lz * side * (world.halfWidth + 0.4);
      const y = heightAt(world, x, z);
      const post = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.08, 2.4, 8), dark);
      post.position.set(x, y + 1.2, z);
      post.castShadow = true;
      this.stage.add(post);
    }
    const span = world.halfWidth * 2 + 0.8;
    const bar = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.08, span), mat);
    const yb = heightAt(world, s.x, s.z) + 2.35;
    bar.position.set(s.x, yb, s.z);
    bar.rotation.y = Math.atan2(-s.lx, -s.lz);
    this.stage.add(bar);
  }

  orbitBy(dyaw: number, dlift: number) {
    this.orbitYaw += dyaw;
    this.orbitLift = Math.max(-2.4, Math.min(10, this.orbitLift + dlift));
  }

  setOrbit(yaw: number, lift = 0) {
    this.orbitYaw = yaw;
    this.orbitLift = lift;
  }

  getOrbit() {
    return this.orbitYaw;
  }

  sync(cars: ViewCar[], focusId: DriverId, mode: CameraMode, dt: number) {
    if (!this.ready) return;
    let focus: ViewCar | undefined;
    for (const car of cars) {
      const built = this.cars.get(car.id);
      if (!built) continue;
      const y = car.h + 0.02;
      built.group.position.set(car.x, y, car.z);
      built.group.rotation.order = "YXZ";
      built.group.rotation.y = car.yaw;
      built.group.rotation.x = car.pitch;
      built.group.rotation.z = -car.roll;
      const spin = (this.spin.get(car.id) ?? 0) + (car.v / 0.33) * dt;
      this.spin.set(car.id, spin);
      for (const w of built.wheels) w.rotation.x = spin;
      for (const s of built.steered) s.rotation.y = car.wheel;
      built.lampMat.emissive.setHex(car.brake > 0.25 ? 0x9a2a18 : 0x000000);
      if (car.id === focusId) focus = car;
    }
    if (!focus) focus = cars[0];
    if (!focus) return;
    const b = basis(focus.yaw);
    const ground = (x: number, z: number) => (this.world ? heightAt(this.world, x, z) : 0);
    const c = Math.cos(this.orbitYaw);
    const s = Math.sin(this.orbitYaw);
    const ox = -b.fx * c + b.lx * s;
    const oz = -b.fz * c + b.lz * s;
    if (mode === "onboard") {
      const fx = b.fx * c + b.lx * s;
      const fz = b.fz * c + b.lz * s;
      this.desired.set(focus.x + b.fx * 0.4, focus.h + 1.25, focus.z + b.fz * 0.4);
      this.look.set(focus.x + fx * 24, focus.h + 1.05 - focus.pitch * 6 + this.orbitLift * 0.2, focus.z + fz * 24);
      this.camera.position.lerp(this.desired, 1 - Math.exp(-dt * 8));
      this.camera.lookAt(this.look);
    } else if (mode === "high") {
      this.desired.set(focus.x + ox * 16, focus.h + 16 + this.orbitLift, focus.z + oz * 16);
      this.camera.position.lerp(this.desired, 1 - Math.exp(-dt * 4));
      this.camera.lookAt(focus.x - ox * 6, focus.h + 0.6, focus.z - oz * 6);
    } else {
      const dist = 12 + Math.max(0, this.orbitLift) * 0.35;
      this.desired.set(focus.x + ox * dist, focus.h + 5.2 + this.orbitLift, focus.z + oz * dist);
      const gy = ground(this.desired.x, this.desired.z);
      if (this.desired.y < gy + 1.3) this.desired.y = gy + 1.3;
      this.camera.position.lerp(this.desired, 1 - Math.exp(-dt * 4));
      this.camera.lookAt(focus.x - ox * (6 + Math.max(0, this.orbitLift) * 0.45), focus.h + 0.4, focus.z - oz * (6 + Math.max(0, this.orbitLift) * 0.45));
    }
    if (this.dome) this.dome.position.copy(this.camera.position);
    this.sun.position.set(focus.x + this.sunDir.x * 80, this.sunDir.y * 90 + 20, focus.z + this.sunDir.z * 80);
    this.sun.target.position.set(focus.x, focus.h, focus.z);
    this.sun.target.updateMatrixWorld();
  }

  render() {
    this.renderer.render(this.scene, this.camera);
  }

  dispose() {
    this.clearStage();
    this.envTex?.dispose();
    this.pmrem.dispose();
    this.renderer.dispose();
  }

  private clearStage() {
    const dump: THREE.Object3D[] = [];
    this.stage.traverse((obj) => dump.push(obj));
    for (const obj of dump) {
      const mesh = obj as THREE.Mesh;
      mesh.geometry?.dispose?.();
      const mat = mesh.material;
      if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
      else mat?.dispose?.();
    }
    this.stage.clear();
    if (this.dome) {
      this.dome.geometry.dispose();
      (this.dome.material as THREE.Material).dispose();
      this.scene.remove(this.dome);
      this.dome = null;
    }
  }
}

