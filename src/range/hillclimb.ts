// @ts-nocheck
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { RGBELoader } from "three/examples/jsm/loaders/RGBELoader.js";
import { heightAt, projectGeom } from "./worlds.ts";
import { CROWNS, crownGeometry, crownMaterial } from "./woods-crown.ts";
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
  return a + (b - a) * ux + (c + (d - c) * ux - (a + (b - a) * ux)) * uz;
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
  g.addColorStop(0, "rgba(222, 202, 170, 0.48)");
  g.addColorStop(0.45, "rgba(208, 188, 156, 0.22)");
  g.addColorStop(1, "rgba(195, 175, 145, 0.0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/** Partly-cloudy bright mountain sky (getty_uphill.jpg blue-white alpine clouds, no forest canopy). */
function makeAlpineSkyTexture(): THREE.CanvasTexture {
  const W = 512, H = 256;
  const c = document.createElement("canvas");
  c.width = W;
  c.height = H;
  const ctx = c.getContext("2d")!;
  const img = ctx.createImageData(W, H);
  const d = img.data;
  for (let y = 0; y < H; y++) {
    const v = 1 - y / (H - 1); // 1 = zenith, 0 = nadir
    const elev = Math.max(0, (v - 0.48) / 0.52); // 0 at horizon, 1 at zenith
    // Blue-grey overcast/partly-cloudy sky gradient
    const skyR = 198 - elev * 104;
    const skyG = 216 - elev * 64;
    const skyB = 238 - elev * 14;
    for (let x = 0; x < W; x++) {
      const a = (x / W) * Math.PI * 2;
      const cx = Math.cos(a) * (2.6 - elev * 1.4);
      const cz = Math.sin(a) * (2.6 - elev * 1.4);
      const n1 = fbm(cx * 1.3 + 4.2, cz * 1.3 - 1.7 + elev * 2.5);
      const n2 = fbm(cx * 3.1 - 2.4, cz * 3.1 + 5.1 + elev * 4.0);
      const cloud = Math.max(0, Math.min(1, (n1 * 0.72 + n2 * 0.28 - 0.42) * 2.6)) * Math.sin(Math.min(1, elev * 1.3) * Math.PI * 0.85);
      const r = Math.min(255, skyR * (1 - cloud * 0.78) + 244 * cloud * 0.78);
      const g = Math.min(255, skyG * (1 - cloud * 0.78) + 247 * cloud * 0.78);
      const b = Math.min(255, skyB * (1 - cloud * 0.78) + 252 * cloud * 0.78);
      const idx = (y * W + x) * 4;
      d[idx] = r;
      d[idx + 1] = g;
      d[idx + 2] = b;
      d[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  return tex;
}

/** Fine tapered alpine grass & scrub blades (natural muted green/olive/straw, zero thick green strips). */
function makeGrassTuftTexture(): { diff: THREE.CanvasTexture; alpha: THREE.CanvasTexture } {
  const dc = document.createElement("canvas");
  const ac = document.createElement("canvas");
  dc.width = ac.width = 128;
  dc.height = ac.height = 128;
  const dctx = dc.getContext("2d")!;
  const actx = ac.getContext("2d")!;
  dctx.fillStyle = "#4c5c32";
  dctx.fillRect(0, 0, 128, 128);
  actx.fillStyle = "#000000";
  actx.fillRect(0, 0, 128, 128);

  const rng = mulberry32(2026);
  for (let i = 0; i < 64; i++) {
    const bx = 18 + rng() * 92;
    const h = 36 + rng() * 76;
    const bend = (rng() - 0.5) * 48;
    const bw = 1.4 + rng() * 1.8;
    const shade = 0.70 + rng() * 0.45;
    const dry = rng() > 0.72;
    const r = Math.min(255, Math.round((dry ? 115 : 68 + rng() * 24) * shade));
    const g = Math.min(255, Math.round((dry ? 104 : 90 + rng() * 28) * shade));
    const b = Math.min(255, Math.round((dry ? 60 : 44 + rng() * 16) * shade));

    const drawBlade = (ctx: CanvasRenderingContext2D, fill: string) => {
      ctx.fillStyle = fill;
      ctx.beginPath();
      ctx.moveTo(bx - bw, 127);
      ctx.quadraticCurveTo(bx + bend * 0.45 - bw * 0.4, 127 - h * 0.55, bx + bend, 127 - h);
      ctx.quadraticCurveTo(bx + bend * 0.45 + bw * 0.4, 127 - h * 0.55, bx + bw, 127);
      ctx.closePath();
      ctx.fill();
    };
    drawBlade(dctx, `rgb(${r},${g},${b})`);
    drawBlade(actx, "#ffffff");
  }
  const diff = new THREE.CanvasTexture(dc);
  diff.colorSpace = THREE.SRGBColorSpace;
  const alpha = new THREE.CanvasTexture(ac);
  return { diff, alpha };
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

    // Bright partly-cloudy mountain daylight with soft sun (getty_uphill.jpg)
    sunDir.set(0.45, 0.76, -0.46).normalize();
    sun.color.setHex(0xfff4e0);
    sun.intensity = 2.75;
    hemi.color.setHex(0xcce2f5);
    hemi.groundColor.setHex(0x706246);
    hemi.intensity = 1.25;
    scene.fog = new THREE.FogExp2(0xccdae6, 0.0011);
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

    const rockDiff = loadTex(`${ROOT}/ground/stone_diff.jpg`, true, [52, 52]);
    const rockNor = loadTex(`${ROOT}/ground/stone_nor.jpg`, false, [52, 52]);
    const rockRough = loadTex(`${ROOT}/ground/stone_rough.jpg`, false, [52, 52]);
    const branchDiff = loadTex(`${ROOT}/trees/fir_branch_diff.jpg`, true);
    const branchAlpha = loadTex(`${ROOT}/trees/fir_branch_alpha.jpg`, false);
    for (const t of [branchDiff, branchAlpha]) {
      t.wrapS = THREE.ClampToEdgeWrapping;
      t.wrapT = THREE.ClampToEdgeWrapping;
    }

    this.buildTerrain(rockDiff, rockNor, rockRough);
    this.buildDistantRidgeline();
    this.buildConifers(branchDiff, branchAlpha);
    this.buildGrassAndScrub();
    this.buildSmoothRocks(rockDiff, rockNor);
    this.loadHeroRocksGlb();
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
      (hdr) => {
        const env = pmrem.fromEquirectangular(hdr).texture;
        hdr.dispose();
        pmrem.dispose();
        this.host.scene.environment = env;
        this.host.scene.environmentIntensity = 0.85;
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
    const skyTex = makeAlpineSkyTexture();
    const geo = new THREE.SphereGeometry(760, 32, 20);
    const mat = new THREE.MeshBasicMaterial({
      map: skyTex,
      side: THREE.BackSide,
      depthWrite: false,
      fog: false,
    });
    this.disposables.push(skyTex, geo, mat);
    const mesh = new THREE.Mesh(geo, mat);
    mesh.renderOrder = -10;
    return mesh;
  }

  private buildDistantRidgeline() {
    const segs = 128;
    const rings = 4;
    const pos: number[] = [];
    const cols: number[] = [];
    const idx: number[] = [];
    const baseCol = new THREE.Color(0x46613e);
    const ridgeCol = new THREE.Color(0x5f7b6e);
    const mistCol = new THREE.Color(0x9cb4c8);
    const c = new THREE.Color();

    for (let r = 0; r <= rings; r++) {
      const rf = r / rings;
      const rad = 290 + rf * 340;
      for (let i = 0; i <= segs; i++) {
        const a = (i / segs) * Math.PI * 2;
        const x = Math.cos(a) * rad;
        const z = Math.sin(a) * rad;
        const ridgeWave =
          Math.sin(a * 3 + 0.6) * 26 +
          Math.sin(a * 7 - 1.2) * 14 +
          Math.cos(a * 11 + 2.1) * 7 +
          fbm(x * 0.008, z * 0.008) * 32;
        const y = r === 0 ? -18 : 22 + rf * 82 + ridgeWave * Math.sin(rf * Math.PI * 0.85);
        pos.push(x, y, z);
        c.copy(baseCol).lerp(ridgeCol, rf * 0.65).lerp(mistCol, Math.pow(rf, 1.35) * 0.68);
        cols.push(c.r, c.g, c.b);
      }
    }
    const stride = segs + 1;
    for (let r = 0; r < rings; r++) {
      for (let i = 0; i < segs; i++) {
        const a = r * stride + i;
        const b = a + stride;
        idx.push(a, b, a + 1, a + 1, b, b + 1);
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute("color", new THREE.Float32BufferAttribute(cols, 3));
    geo.setIndex(idx);
    geo.computeVertexNormals();
    const mat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.96,
      metalness: 0,
    });
    this.disposables.push(geo, mat);
    this.group.add(new THREE.Mesh(geo, mat));
  }

  private buildTerrain(diff: THREE.Texture, nor: THREE.Texture, rough: THREE.Texture) {
    const size = 640;
    const segs = 152; // ~46k tris, smooth & lean
    const geo = new THREE.PlaneGeometry(size, size, segs, segs);
    geo.rotateX(-Math.PI / 2);
    const pos = geo.attributes.position as THREE.BufferAttribute;
    const cols = new Float32Array(pos.count * 3);

    const trackCol = new THREE.Color(0xcab696);   // dusty tan worn dirt path
    const rutCol = new THREE.Color(0x978369);     // compacted wheel ruts
    const sandyFace = new THREE.Color(0xdec498);  // 44 deg golden sandy-rock cliff face
    const grassLush = new THREE.Color(0x436d28);  // lush hillside green grass
    const grassMid = new THREE.Color(0x647a3b);   // olive-green alpine grass
    const rustScrub = new THREE.Color(0x845534);  // warm rust heather scrub
    const brownDirt = new THREE.Color(0x7c644b);  // brown dirt & loose scree
    const c = new THREE.Color();

    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const z = pos.getZ(i);
      const y = heightAt(this.world, x, z);
      pos.setY(i, y);

      const p = projectGeom(this.world, x, z);
      const ad = Math.abs(p.dist);
      const n1 = fbm(x * 0.040, z * 0.040);
      const n2 = fbm(x * 0.11 + 13.7, z * 0.11 - 8.3);
      const fine = fbm(x * 0.25 - 4.2, z * 0.25 + 6.1);

      const trackT = Math.max(0, Math.min(1, 1 - (ad - (this.world.halfWidth - 0.8)) / 2.6));
      const rut = Math.exp(-Math.pow((ad - 1.15) / 0.55, 2));
      const faceT =
        p.s >= 225 && p.s <= 276
          ? Math.max(0, Math.min(1, 1 - Math.abs(p.s - 250) / 26))
          : 0;

      // Rich green grass + brown dirt/scree + warm rust scrub mosaic (matches getty_uphill.jpg)
      c.copy(brownDirt);
      const grassMask = Math.max(0, Math.min(1, (n1 - 0.28) * 2.4));
      c.lerp(grassLush, grassMask * (0.68 + 0.32 * n2));
      const midMask = Math.max(0, Math.min(1, (n2 - 0.42) * 2.2));
      c.lerp(grassMid, midMask * 0.58);
      const rustMask = Math.max(0, Math.min(1, (fine - 0.54) * 2.8)) * (1 - grassMask * 0.45);
      c.lerp(rustScrub, rustMask * 0.52);

      const tr = trackCol.clone().lerp(rutCol, rut * 0.42 + fine * 0.14);
      tr.lerp(sandyFace, faceT * 0.78);
      c.lerp(tr, trackT);
      if (faceT > 0.05 && ad < 22) {
        c.lerp(sandyFace, faceT * 0.62 * (1 - ad / 22));
      }

      const jitter = 0.89 + fine * 0.22;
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
      roughnessMap: rough,
      roughness: 0.92,
      metalness: 0.0,
      vertexColors: true,
    });
    this.disposables.push(geo, mat);
    const mesh = new THREE.Mesh(geo, mat);
    mesh.receiveShadow = true;
    this.group.add(mesh);
  }

  private buildConifers(branchDiff: THREE.Texture, branchAlpha: THREE.Texture) {
    // woods_v2 / woods_v3 3D conifer crowns (woods-crown.ts), rich deep pine-green lighting
    const foliageMat = crownMaterial(true);
    foliageMat.map = branchDiff;
    foliageMat.alphaMap = branchAlpha;
    foliageMat.needsUpdate = true;
    const stemMat = new THREE.MeshStandardMaterial({ color: 0x524030, roughness: 0.94 });
    const mats = [foliageMat, stemMat];
    this.disposables.push(foliageMat, stemMat);

    const rng = mulberry32(4109);
    const nearLists: any[][] = CROWNS.map(() => []);
    const farLists: any[][] = CROWNS.map(() => []);

    const minRoadDist = (x: number, z: number) => {
      let minD2 = 1e9, nearS = 0;
      for (let j = 0; j < this.world.samples.length; j += 2) {
        const s2 = this.world.samples[j]!;
        const dx = x - s2.x, dz = z - s2.z;
        const d2 = dx * dx + dz * dz;
        if (d2 < minD2) { minD2 = d2; nearS = s2.s; }
      }
      return { ad: Math.sqrt(minD2), nearS };
    };

    // 1. Dense green stands flanking both sides of the climb & ridge (castShadow = true, <= 185 trees)
    for (let i = 0; i < this.world.samples.length; i += 2) {
      const sp = this.world.samples[i]!;
      const onClimb = sp.s >= 65 && sp.s <= 330;
      const onFace = sp.s > 232 && sp.s < 268;
      for (const side of [-1, 1]) {
        const layers = onFace ? 1 : onClimb ? 2 : 1;
        for (let l = 0; l < layers; l++) {
          if (rng() > (onFace ? 0.35 : onClimb ? 0.72 : 0.42)) continue;
          const off = (onFace ? 16.5 : 5.8 + l * 7.2) + rng() * 6.0;
          const x = sp.x + sp.lx * side * off + (rng() - 0.5) * 3.0;
          const z = sp.z + sp.lz * side * off + (rng() - 0.5) * 3.0;
          const { ad, nearS } = minRoadDist(x, z);
          if (ad < this.world.halfWidth + 2.6) continue;
          if (nearS > 228 && nearS < 274 && ad < 16.0) continue;
          if (nearLists[0]!.length + nearLists[1]!.length >= 130) break;
          const v = Math.floor(rng() * CROWNS.length);
          nearLists[v]!.push({
            x,
            y: heightAt(this.world, x, z) - 1.5,
            z,
            h: 8.5 + rng() * 8.5,
            r: 0.95 + rng() * 0.35,
            rot: rng() * Math.PI * 2,
            tiltX: (rng() - 0.5) * 0.06,
            tiltZ: (rng() - 0.5) * 0.06,
            shade: 0.78 + rng() * 0.34,
          });
        }
      }
    }

    // 2. Outer hillside forest cover (castShadow = false to keep shadow-pass tris lean, <= 115 trees)
    for (let i = 0; i < 800 && farLists[0]!.length + farLists[1]!.length < 90; i++) {
      const x = (rng() - 0.5) * 460;
      const z = (rng() - 0.5) * 460;
      const { ad, nearS } = minRoadDist(x, z);
      if (ad < this.world.halfWidth + 15 || ad > 140) continue;
      if (nearS > 226 && nearS < 276 && ad < 22) continue;
      const v = Math.floor(rng() * CROWNS.length);
      farLists[v]!.push({
        x,
        y: heightAt(this.world, x, z) - 1.7,
        z,
        h: 9.5 + rng() * 10.5,
        r: 1.0 + rng() * 0.35,
        rot: rng() * Math.PI * 2,
        tiltX: (rng() - 0.5) * 0.06,
        tiltZ: (rng() - 0.5) * 0.06,
        shade: 0.72 + rng() * 0.36,
      });
    }

    const dummy = new THREE.Object3D();
    const col = new THREE.Color();
    const geos = CROWNS.map((_, v) => crownGeometry(v));
    for (const g of geos) this.disposables.push(g);

    const emit = (lists: any[][], castShadow: boolean) => {
      for (let v = 0; v < CROWNS.length; v++) {
        const arr = lists[v]!;
        if (arr.length === 0) continue;
        const im = new THREE.InstancedMesh(geos[v]!, mats, arr.length);
        im.castShadow = castShadow;
        im.receiveShadow = true;
        for (let i = 0; i < arr.length; i++) {
          const t = arr[i]!;
          dummy.position.set(t.x, t.y, t.z);
          dummy.rotation.set(t.tiltX, t.rot, t.tiltZ);
          dummy.scale.set(t.h * t.r, t.h, t.h * t.r);
          dummy.updateMatrix();
          im.setMatrixAt(i, dummy.matrix);
          // Rich deep pine-forest green (matches getty_uphill.jpg conifers)
          col.setRGB(0.56 * t.shade, 0.76 * t.shade, 0.46 * t.shade);
          im.setColorAt(i, col);
        }
        im.instanceMatrix.needsUpdate = true;
        if (im.instanceColor) im.instanceColor.needsUpdate = true;
        this.group.add(im);
      }
    };
    emit(nearLists, true);
    emit(farLists, false);
  }

  private buildGrassAndScrub() {
    const { diff, alpha } = makeGrassTuftTexture();
    this.disposables.push(diff, alpha);
    const rng = mulberry32(9917);
    const tufts: { x: number; y: number; z: number; sx: number; sy: number; rot: number; kind: number }[] = [];

    for (let i = 0; i < 1800 && tufts.length < 780; i++) {
      const s = rng() * this.world.length;
      const idx = Math.floor((s / this.world.length) * this.world.samples.length) % this.world.samples.length;
      const sp = this.world.samples[idx]!;
      const side = rng() < 0.5 ? -1 : 1;
      const onFace = s > 228 && s < 272;
      const off = (onFace ? 11.5 : 0.7) + Math.pow(rng(), 1.35) * 26;
      const d = side * (this.world.halfWidth + off);
      const x = sp.x + sp.lx * d + (rng() - 0.5) * 1.6;
      const z = sp.z + sp.lz * d + (rng() - 0.5) * 1.6;
      tufts.push({
        x,
        y: heightAt(this.world, x, z) - 0.14,
        z,
        sx: 0.75 + rng() * 1.25,
        sy: 0.40 + rng() * 0.65,
        rot: rng() * Math.PI,
        kind: rng(),
      });
    }

    const plane = new THREE.PlaneGeometry(1, 1);
    plane.translate(0, 0.45, 0);
    const mat = new THREE.MeshStandardMaterial({
      map: diff,
      alphaMap: alpha,
      alphaTest: 0.35,
      roughness: 0.92,
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.InstancedMesh(plane, mat, tufts.length * 3);
    mesh.receiveShadow = true;
    const dummy = new THREE.Object3D();
    const col = new THREE.Color();
    for (let i = 0; i < tufts.length; i++) {
      const b = tufts[i]!;
      const tint = 0.78 + rng() * 0.32;
      if (b.kind < 0.62) {
        col.setRGB(0.58 * tint, 0.76 * tint, 0.42 * tint);
      } else if (b.kind < 0.84) {
        col.setRGB(0.76 * tint, 0.74 * tint, 0.48 * tint);
      } else {
        col.setRGB(0.78 * tint, 0.52 * tint, 0.34 * tint);
      }
      for (let k = 0; k < 3; k++) {
        dummy.position.set(b.x, b.y, b.z);
        dummy.rotation.set((rng() - 0.5) * 0.22, b.rot + k * (Math.PI / 3), (rng() - 0.5) * 0.22);
        dummy.scale.set(b.sx, b.sy, 1);
        dummy.updateMatrix();
        mesh.setMatrixAt(i * 3 + k, dummy.matrix);
        mesh.setColorAt(i * 3 + k, col);
      }
    }
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    this.disposables.push(plane, mat);
    this.group.add(mesh);
  }

  private buildSmoothRocks(diff: THREE.Texture, nor: THREE.Texture) {
    // Smooth rounded boulders (hazards) + loose hillside scree cobbles (~380 instances × 60 tris = ~23k tris!)
    const rng = mulberry32(7331);
    const stones: { x: number; y: number; z: number; sx: number; sy: number; sz: number; rx: number; ry: number; rz: number; pale: number }[] = [];

    for (const h of this.world.hazards) {
      stones.push({
        x: h.x,
        y: heightAt(this.world, h.x, h.z) - h.radius * 0.30,
        z: h.z,
        sx: h.radius * 1.10,
        sy: h.radius * 0.65,
        sz: h.radius * 1.00,
        rx: rng() * Math.PI,
        ry: rng() * Math.PI,
        rz: rng() * Math.PI,
        pale: 0.72 + rng() * 0.25,
      });
    }

    for (let i = 0; i < 520 && stones.length < 380; i++) {
      const s = rng() * this.world.length;
      const idx = Math.floor((s / this.world.length) * this.world.samples.length) % this.world.samples.length;
      const sp = this.world.samples[idx]!;
      const side = rng() < 0.5 ? -1 : 1;
      const d = side * (this.world.halfWidth - 0.1 + rng() * 18);
      const x = sp.x + sp.lx * d;
      const z = sp.z + sp.lz * d;
      const onFace = s >= 228 && s <= 272;
      const base = onFace ? 0.14 + rng() * 0.24 : 0.12 + rng() * 0.22;
      stones.push({
        x,
        y: heightAt(this.world, x, z) - base * 0.36,
        z,
        sx: base * (0.9 + rng() * 0.5),
        sy: base * (0.45 + rng() * 0.35),
        sz: base * (0.85 + rng() * 0.5),
        rx: rng() * Math.PI,
        ry: rng() * Math.PI,
        rz: rng() * Math.PI,
        pale: onFace ? 0.92 + rng() * 0.20 : 0.68 + rng() * 0.28,
      });
    }

    const geo = new THREE.SphereGeometry(1, 7, 5);
    const p = geo.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < p.count; i++) {
      const vx = p.getX(i), vy = p.getY(i), vz = p.getZ(i);
      const n = 0.85 + 0.26 * hash2(vx * 4.3 + vy * 2.1, vz * 3.7 - vy * 2.9);
      p.setXYZ(i, vx * n, vy * n, vz * n);
    }
    geo.computeVertexNormals();

    const mat = new THREE.MeshStandardMaterial({
      map: diff,
      normalMap: nor,
      roughness: 0.92,
      metalness: 0.0,
    });
    const mesh = new THREE.InstancedMesh(geo, mat, stones.length);
    mesh.receiveShadow = true;
    const dummy = new THREE.Object3D();
    const col = new THREE.Color();
    for (let i = 0; i < stones.length; i++) {
      const r = stones[i]!;
      dummy.position.set(r.x, r.y, r.z);
      dummy.rotation.set(r.rx, r.ry, r.rz);
      dummy.scale.set(r.sx, r.sy, r.sz);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
      col.setRGB(0.68 * r.pale, 0.62 * r.pale, 0.52 * r.pale);
      mesh.setColorAt(i, col);
    }
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    this.disposables.push(geo, mat);
    this.group.add(mesh);
  }

  private loadHeroRocksGlb() {
    // 22 hero CC0 scanned boulders (rock_moss_set_01.glb) flanking the main climb & 44 deg face (keeps total tris <= 1.2M!)
    this.pending++;
    new GLTFLoader().load(
      `${ROOT}/models/rock_moss_set_01.glb`,
      (gltf) => {
        const meshes: THREE.Mesh[] = [];
        gltf.scene.traverse((o) => {
          if ((o as THREE.Mesh).isMesh) meshes.push(o as THREE.Mesh);
        });
        const src = meshes[0];
        if (src) {
          const rng = mulberry32(5501);
          const count = 10;
          const im = new THREE.InstancedMesh(src.geometry, src.material, count);
          im.castShadow = false;
          im.receiveShadow = true;
          const dummy = new THREE.Object3D();
          for (let i = 0; i < count; i++) {
            const s = 95 + (i / count) * 185 + (rng() - 0.5) * 6;
            const idx = Math.floor((s / this.world.length) * this.world.samples.length) % this.world.samples.length;
            const sp = this.world.samples[idx]!;
            const side = i % 2 === 0 ? -1 : 1;
            const d = side * (this.world.halfWidth + 2.2 + rng() * 9.5);
            const x = sp.x + sp.lx * d;
            const z = sp.z + sp.lz * d;
            const sc = 0.8 + rng() * 0.95;
            dummy.position.set(x, heightAt(this.world, x, z) - 0.30 * sc, z);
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
