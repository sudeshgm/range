import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { RGBELoader } from "three/examples/jsm/loaders/RGBELoader.js";
import { heightAt, projectGeom } from "./worlds.ts";
import type { World } from "./worlds.ts";
import type { Car } from "./plant.ts";

const ROOT = "/assets/woods";

export interface HillclimbHost {
  readonly scene: THREE.Scene;
  readonly renderer: THREE.WebGLRenderer;
  readonly camera: THREE.PerspectiveCamera;
  readonly eyeCam: THREE.PerspectiveCamera;
  readonly sun: THREE.DirectionalLight;
  readonly sunDir: THREE.Vector3;
  readonly hemi: THREE.HemisphereLight;
  dome: THREE.Mesh | null;
}

export function isHillclimbWorld(world: World): boolean {
  return world.id === "hillclimb";
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hash2(x: number, z: number): number {
  const s = Math.sin(x * 127.1 + z * 311.7) * 43758.5453123;
  return s - Math.floor(s);
}

function vnoise(x: number, z: number): number {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);
  const a = hash2(ix, iz);
  const b = hash2(ix + 1, iz);
  const c = hash2(ix, iz + 1);
  const d = hash2(ix + 1, iz + 1);
  return (a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uz;
}

function fbm(x: number, z: number): number {
  return (
    0.55 * vnoise(x, z) +
    0.30 * vnoise(x * 2.13 + 7.1, z * 2.13 - 3.4) +
    0.15 * vnoise(x * 4.41 - 11.2, z * 4.41 + 5.7)
  );
}

function makeDustTexture(): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext("2d")!;
  const g = ctx.createRadialGradient(64, 64, 6, 64, 64, 60);
  g.addColorStop(0, "rgba(218, 198, 166, 0.52)");
  g.addColorStop(0.45, "rgba(205, 184, 152, 0.25)");
  g.addColorStop(1, "rgba(195, 175, 145, 0.0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export class HillclimbScene {
  private readonly disposables: { dispose(): void }[] = [];
  private readonly group = new THREE.Group();
  private skyDome: THREE.Mesh | null = null;
  private dustMesh: THREE.InstancedMesh | null = null;
  private readonly dustBase: { x: number; y: number; z: number; s: number }[] = [];
  private readyResolve!: () => void;
  private readonly readyPromise: Promise<void>;
  private pending = 0;

  constructor(
    private readonly host: HillclimbHost,
    private readonly world: World,
  ) {
    this.readyPromise = new Promise<void>((res) => {
      this.readyResolve = res;
    });
  }

  build() {
    const { scene, renderer, sun, hemi, sunDir } = this.host;
    this.group.name = "hillclimb";
    scene.add(this.group);

    // Bright overcast mountain daylight (getty_uphill.jpg feel)
    sunDir.set(0.45, 0.72, -0.52).normalize();
    sun.color.setHex(0xfff4e0);
    sun.intensity = 2.6;
    hemi.color.setHex(0xd4e2f0);
    hemi.groundColor.setHex(0x6b5c49);
    hemi.intensity = 1.05;
    scene.fog = new THREE.FogExp2(0xcbd6e2, 0.0020);
    renderer.toneMappingExposure = 1.12;

    this.skyDome = this.buildSkyDome();
    this.group.add(this.skyDome);
    this.host.dome = this.skyDome;
    this.loadEnv();

    const tl = new THREE.TextureLoader();
    const loadTex = (url: string, srgb: boolean, repeat?: [number, number]) => {
      this.pending++;
      const t = tl.load(url, () => this.doneOne(), undefined, () => this.doneOne());
      if (srgb) t.colorSpace = THREE.SRGBColorSpace;
      if (repeat) {
        t.wrapS = t.wrapT = THREE.RepeatWrapping;
        t.repeat.set(repeat[0], repeat[1]);
      }
      t.anisotropy = 4;
      this.disposables.push(t);
      return t;
    };

    const rockDiff = loadTex(`${ROOT}/ground/stone_diff.jpg`, true, [48, 48]);
    const rockNor = loadTex(`${ROOT}/ground/stone_nor.jpg`, false, [48, 48]);
    const rockOrm = loadTex(`${ROOT}/ground/stone_rough.jpg`, false, [48, 48]);
    const firDiff = loadTex(`${ROOT}/trees/fir_diff.jpg`, true);
    const firAlpha = loadTex(`${ROOT}/trees/fir_alpha.jpg`, false);
    const branchDiff = loadTex(`${ROOT}/trees/fir_branch_diff.jpg`, true);
    const branchAlpha = loadTex(`${ROOT}/trees/fir_branch_alpha.jpg`, false);

    this.buildTerrain(rockDiff, rockNor, rockOrm);
    this.buildConifers(firDiff, firAlpha);
    this.buildScrubCards(branchDiff, branchAlpha);
    this.buildRocks(rockDiff, rockNor);
    this.loadRockGlb();
    this.dustMesh = this.buildDustPlume();
    this.group.add(this.dustMesh);

    if (this.pending === 0) this.readyResolve();
  }

  whenReady(): Promise<void> {
    return this.readyPromise;
  }

  private doneOne() {
    this.pending = Math.max(0, this.pending - 1);
    if (this.pending === 0) this.readyResolve();
  }

  private loadEnv() {
    this.pending++;
    const pmrem = new THREE.PMREMGenerator(this.host.renderer);
    pmrem.compileEquirectangularShader();
    new RGBELoader().load(
      `${ROOT}/sky/woods_env_1k.hdr`,
      (hdr: THREE.DataTexture) => {
        const env = pmrem.fromEquirectangular(hdr).texture;
        hdr.dispose();
        pmrem.dispose();
        this.host.scene.environment = env;
        this.host.scene.environmentIntensity = 0.82;
        this.disposables.push(env);
        this.doneOne();
      },
      undefined,
      () => {
        pmrem.dispose();
        this.doneOne();
      },
    );
  }

  private buildSkyDome(): THREE.Mesh {
    const geo = new THREE.SphereGeometry(760, 32, 20);
    const pos = geo.attributes.position as THREE.BufferAttribute;
    const cols = new Float32Array(pos.count * 3);
    const horizon = new THREE.Color(0xdce4ee);
    const mid = new THREE.Color(0xb8c9dc);
    const zenith = new THREE.Color(0x90a9c4);
    const sunHalo = new THREE.Color(0xf6f0e4);
    const c = new THREE.Color();
    const sunDir = new THREE.Vector3(0.45, 0.72, -0.52).normalize();
    const v = new THREE.Vector3();
    for (let i = 0; i < pos.count; i++) {
      v.fromBufferAttribute(pos, i).normalize();
      const t = Math.max(0, v.y);
      c.copy(horizon).lerp(mid, Math.min(1, t * 2.1)).lerp(zenith, Math.pow(t, 1.35));
      const sd = Math.max(0, v.dot(sunDir));
      c.lerp(sunHalo, Math.pow(sd, 5) * 0.42);
      cols[i * 3] = c.r;
      cols[i * 3 + 1] = c.g;
      cols[i * 3 + 2] = c.b;
    }
    geo.setAttribute("color", new THREE.BufferAttribute(cols, 3));
    const mat = new THREE.MeshBasicMaterial({
      vertexColors: true,
      side: THREE.BackSide,
      depthWrite: false,
      fog: false,
    });
    this.disposables.push(geo, mat);
    const mesh = new THREE.Mesh(geo, mat);
    mesh.renderOrder = -10;
    return mesh;
  }

  private buildTerrain(diff: THREE.Texture, nor: THREE.Texture, orm: THREE.Texture) {
    const size = 560;
    const segs = 230;
    const geo = new THREE.PlaneGeometry(size, size, segs, segs);
    geo.rotateX(-Math.PI / 2);
    const pos = geo.attributes.position as THREE.BufferAttribute;
    const cols = new Float32Array(pos.count * 3);

    const trackCol = new THREE.Color(0xcab292);
    const rutCol = new THREE.Color(0x9d866b);
    const sandyFace = new THREE.Color(0xe2ca9e);
    const scrubCol = new THREE.Color(0x6e6a4a);
    const darkSlope = new THREE.Color(0x5b5544);
    const c = new THREE.Color();

    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const z = pos.getZ(i);
      const y = heightAt(this.world, x, z);
      pos.setY(i, y);

      const p = projectGeom(this.world, x, z);
      const ad = Math.abs(p.dist);
      const n = fbm(x * 0.045, z * 0.045);
      const fine = fbm(x * 0.22 + 3, z * 0.22 - 5);

      const trackT = Math.max(0, Math.min(1, 1 - (ad - (this.world.halfWidth - 0.6)) / 4.2));
      const rut = Math.exp(-Math.pow((ad - 1.15) / 0.55, 2));
      const faceT =
        p.s >= 225 && p.s <= 276
          ? Math.max(0, Math.min(1, 1 - Math.abs(p.s - 250) / 26))
          : 0;

      c.copy(scrubCol).lerp(darkSlope, n * 0.72);
      const tr = trackCol.clone().lerp(rutCol, rut * 0.42 + fine * 0.14);
      tr.lerp(sandyFace, faceT * 0.78);
      c.lerp(tr, trackT);
      if (faceT > 0.05 && ad < 24) {
        c.lerp(sandyFace, faceT * 0.55 * (1 - ad / 24));
      }
      const jitter = 0.90 + fine * 0.20;
      cols[i * 3] = Math.min(1, c.r * jitter);
      cols[i * 3 + 1] = Math.min(1, c.g * jitter);
      cols[i * 3 + 2] = Math.min(1, c.b * jitter);
    }

    geo.setAttribute("color", new THREE.BufferAttribute(cols, 3));
    geo.computeVertexNormals();

    const mat = new THREE.MeshStandardMaterial({
      map: diff,
      normalMap: nor,
      normalScale: new THREE.Vector2(0.85, 0.85),
      roughnessMap: orm,
      roughness: 0.92,
      metalness: 0.0,
      vertexColors: true,
    });
    this.disposables.push(geo, mat);
    const mesh = new THREE.Mesh(geo, mat);
    mesh.receiveShadow = true;
    this.group.add(mesh);
  }

  private buildConifers(firDiff: THREE.Texture, firAlpha: THREE.Texture) {
    const rng = mulberry32(4109);
    const trees: { x: number; y: number; z: number; h: number; r: number; rot: number }[] = [];
    for (let i = 0; i < 1800 && trees.length < 440; i++) {
      const x = (rng() - 0.5) * 440;
      const z = (rng() - 0.5) * 440;
      let minD2 = 1e9;
      let nearS = 0;
      for (let j = 0; j < this.world.samples.length; j += 2) {
        const sp = this.world.samples[j]!;
        const dx = x - sp.x, dz = z - sp.z;
        const d2 = dx * dx + dz * dz;
        if (d2 < minD2) { minD2 = d2; nearS = sp.s; }
      }
      const ad = Math.sqrt(minD2);
      if (ad < this.world.halfWidth + 5.8) continue;
      if (nearS > 224 && nearS < 280 && ad < 22) continue;
      if (ad > 105) continue;
      const h = 7.5 + rng() * 9.5;
      const r = 1.9 + rng() * 1.5;
      trees.push({ x, y: heightAt(this.world, x, z) - 1.6, z, h, r, rot: rng() * Math.PI * 2 });
    }

    const trunkGeo = new THREE.CylinderGeometry(0.14, 0.34, 1, 6);
    trunkGeo.translate(0, 0.5, 0);
    const trunkMat = new THREE.MeshStandardMaterial({ color: 0x4b3b2c, roughness: 0.95 });
    const trunks = new THREE.InstancedMesh(trunkGeo, trunkMat, trees.length);
    trunks.castShadow = true;
    trunks.receiveShadow = true;

    const tierGeo = new THREE.ConeGeometry(1, 1, 8, 1, true);
    tierGeo.translate(0, 0.5, 0);
    const tierMat = new THREE.MeshStandardMaterial({
      map: firDiff,
      alphaMap: firAlpha,
      alphaTest: 0.28,
      color: 0x4f6642,
      roughness: 0.88,
      side: THREE.DoubleSide,
    });
    const TIERS = 5;
    const foliage = new THREE.InstancedMesh(tierGeo, tierMat, trees.length * TIERS);
    foliage.castShadow = true;
    foliage.receiveShadow = true;

    const dummy = new THREE.Object3D();
    const col = new THREE.Color();
    for (let i = 0; i < trees.length; i++) {
      const t = trees[i]!;
      dummy.position.set(t.x, t.y, t.z);
      dummy.rotation.set(0, t.rot, 0);
      dummy.scale.set(1, t.h * 0.62, 1);
      dummy.updateMatrix();
      trunks.setMatrixAt(i, dummy.matrix);

      for (let k = 0; k < TIERS; k++) {
        const frac = k / TIERS;
        const y0 = t.y + t.h * (0.18 + frac * 0.58);
        const rad = t.r * (1.08 - frac * 0.68);
        const th = t.h * (0.36 - frac * 0.04);
        dummy.position.set(t.x, y0, t.z);
        dummy.rotation.set(0, t.rot + k * 1.15, 0);
        dummy.scale.set(rad, th, rad);
        dummy.updateMatrix();
        const idx = i * TIERS + k;
        foliage.setMatrixAt(idx, dummy.matrix);
        const shade = 0.78 + (k * 0.06) + (rng() - 0.5) * 0.16;
        col.setRGB(0.28 * shade, 0.39 * shade, 0.23 * shade);
        foliage.setColorAt(idx, col);
      }
    }
    trunks.instanceMatrix.needsUpdate = true;
    foliage.instanceMatrix.needsUpdate = true;
    if (foliage.instanceColor) foliage.instanceColor.needsUpdate = true;

    this.disposables.push(trunkGeo, trunkMat, tierGeo, tierMat);
    this.group.add(trunks, foliage);
  }

  private buildScrubCards(branchDiff: THREE.Texture, branchAlpha: THREE.Texture) {
    const rng = mulberry32(9917);
    const bushes: { x: number; y: number; z: number; sx: number; sy: number; rot: number }[] = [];
    for (let i = 0; i < 1600 && bushes.length < 480; i++) {
      const x = (rng() - 0.5) * 400;
      const z = (rng() - 0.5) * 400;
      const p = projectGeom(this.world, x, z);
      const ad = Math.abs(p.dist);
      if (ad < this.world.halfWidth + 1.0 || ad > 58) continue;
      if (p.s > 234 && p.s < 268 && ad < 12) continue;
      bushes.push({
        x,
        y: heightAt(this.world, x, z) - 0.12,
        z,
        sx: 0.7 + rng() * 1.2,
        sy: 0.45 + rng() * 0.65,
        rot: rng() * Math.PI,
      });
    }

    const plane = new THREE.PlaneGeometry(1, 1);
    plane.translate(0, 0.45, 0);
    const mat = new THREE.MeshStandardMaterial({
      map: branchDiff,
      alphaMap: branchAlpha,
      alphaTest: 0.35,
      color: 0x73754d,
      roughness: 0.92,
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.InstancedMesh(plane, mat, bushes.length * 2);
    mesh.receiveShadow = true;
    const dummy = new THREE.Object3D();
    const col = new THREE.Color();
    for (let i = 0; i < bushes.length; i++) {
      const b = bushes[i]!;
      const tint = 0.78 + rng() * 0.35;
      col.setRGB(0.42 * tint, 0.44 * tint, 0.27 * tint);
      for (let k = 0; k < 2; k++) {
        dummy.position.set(b.x, b.y, b.z);
        dummy.rotation.set((rng() - 0.5) * 0.18, b.rot + k * (Math.PI / 2), (rng() - 0.5) * 0.18);
        dummy.scale.set(b.sx, b.sy, 1);
        dummy.updateMatrix();
        mesh.setMatrixAt(i * 2 + k, dummy.matrix);
        mesh.setColorAt(i * 2 + k, col);
      }
    }
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    this.disposables.push(plane, mat);
    this.group.add(mesh);
  }

  private buildRocks(diff: THREE.Texture, nor: THREE.Texture) {
    const rng = mulberry32(7331);
    const rocks: { x: number; y: number; z: number; sx: number; sy: number; sz: number; rx: number; ry: number; rz: number; pale: number }[] = [];

    for (const h of this.world.hazards) {
      rocks.push({
        x: h.x,
        y: heightAt(this.world, h.x, h.z) - h.radius * 0.24,
        z: h.z,
        sx: h.radius * 1.15,
        sy: h.radius * 0.72,
        sz: h.radius * 1.05,
        rx: rng() * Math.PI,
        ry: rng() * Math.PI,
        rz: rng() * Math.PI,
        pale: 0.72 + rng() * 0.25,
      });
    }

    for (let i = 0; i < 1400 && rocks.length < 860; i++) {
      const s = rng() * this.world.length;
      const idx = Math.floor((s / this.world.length) * this.world.samples.length) % this.world.samples.length;
      const sp = this.world.samples[idx]!;
      const side = rng() < 0.5 ? -1 : 1;
      const d = side * (this.world.halfWidth - 0.4 + rng() * 24);
      const x = sp.x - sp.tz * d;
      const z = sp.z + sp.tx * d;
      const onFace = s >= 228 && s <= 272;
      const base = onFace ? 0.18 + rng() * 0.42 : 0.14 + rng() * 0.38;
      rocks.push({
        x,
        y: heightAt(this.world, x, z) - base * 0.30,
        z,
        sx: base * (0.9 + rng() * 0.6),
        sy: base * (0.45 + rng() * 0.45),
        sz: base * (0.8 + rng() * 0.6),
        rx: rng() * Math.PI,
        ry: rng() * Math.PI,
        rz: rng() * Math.PI,
        pale: onFace ? 0.90 + rng() * 0.22 : 0.62 + rng() * 0.30,
      });
    }

    const geo = new THREE.IcosahedronGeometry(1, 2);
    const p = geo.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < p.count; i++) {
      const vx = p.getX(i), vy = p.getY(i), vz = p.getZ(i);
      const n = 0.78 + 0.38 * hash2(vx * 5.3 + vy * 2.1, vz * 4.7 - vy * 3.1);
      p.setXYZ(i, vx * n, vy * n, vz * n);
    }
    geo.computeVertexNormals();

    const mat = new THREE.MeshStandardMaterial({
      map: diff,
      normalMap: nor,
      roughness: 0.94,
      metalness: 0.0,
    });
    const mesh = new THREE.InstancedMesh(geo, mat, rocks.length);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    const dummy = new THREE.Object3D();
    const col = new THREE.Color();
    for (let i = 0; i < rocks.length; i++) {
      const r = rocks[i]!;
      dummy.position.set(r.x, r.y, r.z);
      dummy.rotation.set(r.rx, r.ry, r.rz);
      dummy.scale.set(r.sx, r.sy, r.sz);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
      col.setRGB(0.68 * r.pale, 0.61 * r.pale, 0.50 * r.pale);
      mesh.setColorAt(i, col);
    }
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    this.disposables.push(geo, mat);
    this.group.add(mesh);
  }

  private loadRockGlb() {
    this.pending++;
    new GLTFLoader().load(
      `${ROOT}/models/rock_moss_set_01.glb`,
      (gltf: { scene: THREE.Object3D }) => {
        const meshes: THREE.Mesh[] = [];
        gltf.scene.traverse((o: THREE.Object3D) => {
          if ((o as THREE.Mesh).isMesh) meshes.push(o as THREE.Mesh);
        });
        const src = meshes[0];
        if (src) {
          const rng = mulberry32(5501);
          const count = 48;
          const im = new THREE.InstancedMesh(src.geometry, src.material, count);
          im.castShadow = true;
          im.receiveShadow = true;
          const dummy = new THREE.Object3D();
          for (let i = 0; i < count; i++) {
            const s = 100 + rng() * 200;
            const idx = Math.floor((s / this.world.length) * this.world.samples.length) % this.world.samples.length;
            const sp = this.world.samples[idx]!;
            const side = i % 2 === 0 ? -1 : 1;
            const d = side * (this.world.halfWidth + 1.5 + rng() * 14);
            const x = sp.x - sp.tz * d;
            const z = sp.z + sp.tx * d;
            const sc = 0.8 + rng() * 1.4;
            dummy.position.set(x, heightAt(this.world, x, z) - 0.25 * sc, z);
            dummy.rotation.set(0, rng() * Math.PI * 2, 0);
            dummy.scale.setScalar(sc);
            dummy.updateMatrix();
            im.setMatrixAt(i, dummy.matrix);
          }
          im.instanceMatrix.needsUpdate = true;
          this.group.add(im);
          this.disposables.push(src.geometry);
        }
        this.doneOne();
      },
      undefined,
      () => this.doneOne(),
    );
  }

  private buildDustPlume(): THREE.InstancedMesh {
    const tex = makeDustTexture();
    const geo = new THREE.PlaneGeometry(1.15, 1.15);
    const mat = new THREE.MeshBasicMaterial({
      map: tex,
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    for (let i = 0; i < 16; i++) {
      const side = i % 2 === 0 ? -0.78 : 0.78;
      const tier = Math.floor(i / 2);
      this.dustBase.push({
        x: side + ((tier % 3) - 1) * 0.16,
        y: 0.32 + tier * 0.14,
        z: 2.35 + tier * 0.32,
        s: 0.75 + tier * 0.20,
      });
    }
    const mesh = new THREE.InstancedMesh(geo, mat, this.dustBase.length);
    mesh.frustumCulled = false;
    this.disposables.push(tex, geo, mat);
    return mesh;
  }

  updateDust(cars: readonly Car[], focusId?: string) {
    if (!this.dustMesh) return;
    const focus = cars.find((c) => c.id === focusId) ?? cars[0];
    if (!focus) {
      this.dustMesh.visible = false;
      return;
    }
    const active = focus.pitch > 0.22 || Math.abs(focus.v) > 2.5;
    this.dustMesh.visible = active;
    if (!active) return;

    const intensity = Math.min(1, Math.max(0.25, Math.abs(focus.v) / 6 + focus.pitch * 0.9));
    const dummy = new THREE.Object3D();
    const quat = new THREE.Quaternion().setFromEuler(new THREE.Euler(focus.pitch, focus.yaw, 0, "YXZ"));
    const v = new THREE.Vector3();
    for (let i = 0; i < this.dustBase.length; i++) {
      const b = this.dustBase[i]!;
      v.set(b.x, b.y, b.z).applyQuaternion(quat);
      dummy.position.set(focus.x + v.x, focus.h + v.y, focus.z + v.z);
      dummy.quaternion.copy(this.host.camera.quaternion);
      dummy.scale.setScalar(b.s * intensity);
      dummy.updateMatrix();
      this.dustMesh.setMatrixAt(i, dummy.matrix);
    }
    this.dustMesh.instanceMatrix.needsUpdate = true;
  }

  dispose() {
    this.host.scene.remove(this.group);
    if (this.host.dome === this.skyDome) this.host.dome = null;
    for (const d of this.disposables) d.dispose();
  }
}
