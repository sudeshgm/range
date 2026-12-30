// @ts-nocheck
import * as THREE from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import type { CameraMode, DriverId } from "./types";
import { DRIVERS } from "./drivers";
import { basis, type Car } from "./plant";
import { heightAt, projectGeom, type World } from "./worlds";
import { readWoodsLook, WoodsV2, type WoodsLook } from "./woods";
import { loadSuvV4Tex, makeSuvV2, makeSuvV4, readSuvLook, SUV_V4_URL, type SuvLook, type SuvV4Tex } from "./suv";
import { makeF1, readRaceLook, type RaceLook } from "./race";
import { CircuitV2, readCircuitLook, type CircuitLook } from "./circuit-scene";
import { isSpaceWorld, SpaceScene } from "./space";
import { AtmoScene, isAtmoWorld } from "./atmo";
import { HillclimbScene, isHillclimbWorld } from "./hillclimb";

export type ViewCar = Pick<Car, "id" | "x" | "z" | "yaw" | "h" | "pitch" | "roll" | "v" | "wheel" | "brake">;

/**
 * Hellas look. "nasa": Perseverance-derived ground (mars_rocky terrain, mars_bedrock road), the Navcam sky photo and
 * the 360 deg horizon band (public/assets/{ground,sky}/mars_*, credit NASA/JPL-Caltech), no rust tint and no
 * procedural sun disc. "classic": Poly Haven slabs + rust tint and the gradient dome. "nasa_v2" (opt-in): the nasa
 * look plus four more Mastcam-Z ground materials (dust, dark sand, light-toned bedrock, pebble lag) blended over the
 * terrain by a baked splat map and a macro albedo from HiRISE (MARS_NASA_V2). `?marslook=classic|nasa|nasa_v2`
 * overrides the default. gpu_jobs/mars-three/mars_scene.py mirrors MARS_NASA / MARS_NASA_V2 number for number
 * (MARS_LOOK env).
 */
export type MarsLook = "nasa" | "classic" | "nasa_v2";
export const MARS_LOOK_DEFAULT: MarsLook = "nasa";
export const MARS_NASA = {
  terrain: "mars_rocky", // terrain mesh, tile 7 m
  road: "mars_bedrock", // corridor mesh, tile 6 m, fading into the terrain set past the road edge
  // MeshStandardMaterial.color (linear): exposure + white balance for the warm Hellas sun / hemisphere light, so the
  // lit ground lands near the Navcam hills' brightness and hue (~145,120,98 display). Not the classic rust tint.
  albedoGain: [0.17, 0.2, 0.245] as [number, number, number],
  // MeshStandardMaterial.envMapIntensity on the ground: the RoomEnvironment probe (shared with the cars) otherwise
  // adds a flat grazing-angle sheen that washes the photo texture out. mars_scene.py scales its tables by it.
  envIntensity: 0.4,
  normalScale: 1.0,
  roadBlend: [0.6, 2.6] as [number, number], // metres past halfWidth: bedrock -> terrain set inside the corridor
  sunAzPhoto: 164.0, // Navcam-measured sun azimuth in the sky photo; rotated onto world.sun
  bandEl: [20, -12] as [number, number], // mars_horizon.jpg / _a.png top / bottom elevation, degrees
  fog: [0.4044, 0.3487, 0.2851] as [number, number, number], // mean opaque band colour at el -1..+1, display values
};

/**
 * nasa_v2 ground layers (scripts/mars-world/make_mars_v2_ground.py, make_mars_v2_splat.py; credits in
 * public/assets/CREDITS.md). Atlases mars_v2_{diff.jpg,nor.png,rough.jpg} stack the layers top to bottom (1024 px
 * each) and become array textures. Splat a = dust, sand, bedrock weights, splat b = pebble weight + macro value; one
 * texel per splatRes metres, texel 0 on the terrain grid origin (samples min - 70 m). Terrain set (mars_rocky) keeps
 * 1 - sum(weights); the corridor's road set takes the layers at roadK x their weight. mars_scene.py NASA_V2.
 */
export const MARS_NASA_V2 = {
  layers: ["dust", "sand", "bedrock", "pebble"],
  tiles: [8.0, 9.0, 8.0, 5.0] as [number, number, number, number], // metres per repeat (world xz / tile)
  splatRes: 0.5,
  macro: [0.8, 1.2] as [number, number], // albedo factor = lo + (hi - lo) * splat b green
  roadK: 0.55,
  detail: 0.7, // the terrain set's own normal relief stays on top of the layers: mapN.xy += detail * S * terrain normal
};

function readMarsLook(): MarsLook {
  try {
    const q = new URLSearchParams(window.location.search).get("marslook");
    if (q === "nasa" || q === "classic" || q === "nasa_v2") return q;
  } catch {
    /* no window (node) */
  }
  return MARS_LOOK_DEFAULT;
}

/**
 * The horizon band photo (mars_horizon.jpg) is a stitch of Navcam frames. Below the skyline each frame keeps its own
 * exposure and vignette, so the hill face shows hard vertical seams and flat dark steps (worst where the terrain edge
 * sits below the horizon: chase and overview cameras). Viewer only: under the skyline (from 10 px below the crest, full
 * strength from 60 px) the colour is replaced by a wide horizontal blur of itself, so the seams become soft gradients;
 * the skyline and the first rows under it are untouched. The headless renderer (mars_scene.py) keeps the raw photo.
 * Returns null (caller keeps the raw texture) if the pixels cannot be read.
 */
function softenBandSeams(color: THREE.Texture, alpha: THREE.Texture): THREE.Texture | null {
  try {
    const ci = color.image as CanvasImageSource & { width: number; height: number };
    const ai = alpha.image as CanvasImageSource & { width: number; height: number };
    const W = ci.width;
    const H = ci.height;
    if (!W || !H || ai.width !== W || ai.height !== H) return null;
    const read = (img: CanvasImageSource) => {
      const c = document.createElement("canvas");
      c.width = W;
      c.height = H;
      const g = c.getContext("2d", { willReadFrequently: true })!;
      g.drawImage(img, 0, 0);
      return { c, g, d: g.getImageData(0, 0, W, H) };
    };
    const col = read(ci);
    const alp = read(ai).d.data;
    // alpha-weighted horizontal box blur, circular in x, two passes of radius R (separable sliding sums)
    const R = 48;
    const rgb = new Float32Array(W * H * 3);
    const wgt = new Float32Array(W * H);
    for (let i = 0; i < W * H; i++) {
      const a = alp[i * 4]! / 255;
      wgt[i] = a;
      rgb[i * 3] = col.d.data[i * 4]! * a;
      rgb[i * 3 + 1] = col.d.data[i * 4 + 1]! * a;
      rgb[i * 3 + 2] = col.d.data[i * 4 + 2]! * a;
    }
    const pass = (src: Float32Array, n: number) => {
      const dst = new Float32Array(src.length);
      const k = 1 / (2 * R + 1);
      for (let y = 0; y < H; y++) {
        for (let ch = 0; ch < n; ch++) {
          let sum = 0;
          for (let x = -R; x <= R; x++) sum += src[(y * W + ((x + W) % W)) * n + ch]!;
          for (let x = 0; x < W; x++) {
            dst[(y * W + x) * n + ch] = sum * k;
            sum += src[(y * W + ((x + R + 1) % W)) * n + ch]! - src[(y * W + ((x - R + W) % W)) * n + ch]!;
          }
        }
      }
      return dst;
    };
    const brgb = pass(pass(rgb, 3), 3);
    const bw = pass(pass(wgt, 1), 1);
    const out = col.d;
    for (let x = 0; x < W; x++) {
      let crest = -1;
      for (let y = 0; y < H; y++) {
        if (alp[(y * W + x) * 4]! > 128) {
          crest = y;
          break;
        }
      }
      if (crest < 0) continue;
      for (let y = crest + 10; y < H; y++) {
        const i = y * W + x;
        const t = Math.min(1, (y - crest - 10) / 50);
        const w = t * t * (3 - 2 * t);
        const b = bw[i]!;
        if (b < 0.05) continue;
        for (let ch = 0; ch < 3; ch++) {
          const blurred = brgb[i * 3 + ch]! / b;
          out.data[i * 4 + ch] = out.data[i * 4 + ch]! * (1 - w) + blurred * w;
        }
      }
    }
    col.g.putImageData(out, 0, 0);
    const tex = new THREE.CanvasTexture(col.c);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.colorSpace = THREE.NoColorSpace;
    tex.generateMipmaps = false;
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    return tex;
  } catch (err) {
    console.warn("mars horizon seam softening skipped", err);
    return null;
  }
}

/** Photo azimuth = world atan2(z, x) + this offset (degrees), so the sky photo's sun sits over world.sun. */
function skyAzOffset(world: World) {
  return MARS_NASA.sunAzPhoto - (Math.atan2(world.sun[2], world.sun[0]) * 180) / Math.PI;
}

const DIR_TO_UV = `
  uniform float azOff;
  float azU(vec3 d) { return fract((degrees(atan(d.z, d.x)) + azOff + 180.0) / 360.0); }
  float elDeg(vec3 d) { return degrees(asin(clamp(d.y, -1.0, 1.0))); }
`;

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

function makeVehicle(paint: number, kind: "rover" | "suv" | "race") {
  const group = new THREE.Group();
  const bodyMat = new THREE.MeshPhysicalMaterial({
    color: paint,
    metalness: kind === "race" ? 0.72 : 0.4,
    roughness: kind === "rover" ? 0.68 : 0.36,
    clearcoat: kind === "race" ? 0.65 : 0.2,
    clearcoatRoughness: 0.35,
  });
  const dark = new THREE.MeshStandardMaterial({ color: 0x1a1c1e, roughness: 0.72, metalness: 0.25 });
  const glass = new THREE.MeshPhysicalMaterial({
    color: 0x9aafb6,
    metalness: 0.08,
    roughness: 0.06,
    transparent: true,
    opacity: 0.5,
  });
  const lampMat = new THREE.MeshStandardMaterial({ color: 0x2a1210, emissive: 0x000000, roughness: 0.5 });
  const wheels: THREE.Mesh[] = [];
  const steered: THREE.Group[] = [];
  const radius = kind === "race" ? 0.36 : kind === "suv" ? 0.42 : 0.31;
  const wheelGeo = new THREE.CylinderGeometry(radius, radius, kind === "race" ? 0.32 : 0.28, 16);
  wheelGeo.rotateZ(Math.PI / 2);
  const tire = new THREE.MeshStandardMaterial({ color: 0x141414, roughness: 0.92 });
  const placeWheel = (x: number, y: number, z: number, front: boolean) => {
    const mesh = new THREE.Mesh(wheelGeo, tire);
    mesh.castShadow = true;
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
  };
  const add = (mesh: THREE.Mesh) => {
    mesh.castShadow = true;
    group.add(mesh);
    return mesh;
  };

  if (kind === "rover") {
    add(box(1.72, 0.26, 2.55, bodyMat, 0, 0.7, 0));
    add(box(1.1, 0.2, 1.7, dark, 0, 0.48, 0.05));
    const panel = add(box(1.3, 0.04, 1.45, new THREE.MeshStandardMaterial({ color: 0x243044, metalness: 0.55, roughness: 0.35 }), 0, 0.88, 0.1));
    void panel;
    const mast = add(new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.05, 1.05, 8), dark));
    mast.position.set(0.1, 1.4, 0.45);
    add(box(0.32, 0.14, 0.22, bodyMat, 0.1, 1.95, 0.28));
    add(box(0.16, 0.08, 0.1, dark, 0.1, 1.95, 0.12));
    for (const x of [-0.98, 0.98]) {
      for (const z of [-0.95, 0.05, 0.95]) placeWheel(x, 0.31, z, z < -0.4);
    }
  } else if (kind === "suv") {
    add(box(1.88, 0.58, 4.5, bodyMat, 0, 0.88, 0.05));
    add(box(1.72, 0.62, 2.05, glass, 0, 1.42, 0.35));
    const hood = add(box(1.78, 0.16, 1.2, bodyMat, 0, 1.08, -1.5));
    hood.rotation.x = -0.1;
    const spare = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.32, 0.16, 14), tire);
    spare.rotation.x = Math.PI / 2;
    spare.position.set(0, 1.05, 2.28);
    add(spare);
    for (const x of [-0.98, 0.98]) {
      placeWheel(x, 0.42, -1.5, true);
      placeWheel(x, 0.42, 1.45, false);
    }
  } else {
    add(box(0.78, 0.36, 2.7, bodyMat, 0, 0.4, 0.15));
    add(box(0.26, 0.14, 1.45, bodyMat, 0, 0.3, -1.75));
    add(box(1.9, 0.05, 0.42, bodyMat, 0, 0.2, -2.4));
    add(box(0.55, 0.22, 1.15, bodyMat, -0.62, 0.36, 0.15));
    add(box(0.55, 0.22, 1.15, bodyMat, 0.62, 0.36, 0.15));
    add(box(1.4, 0.045, 0.55, bodyMat, 0, 0.98, 1.85));
    add(box(0.05, 0.55, 0.08, dark, -0.38, 0.7, 1.85));
    add(box(0.05, 0.55, 0.08, dark, 0.38, 0.7, 1.85));
    const halo = new THREE.Mesh(new THREE.TorusGeometry(0.26, 0.028, 8, 18, Math.PI), dark);
    halo.rotation.z = Math.PI;
    halo.rotation.y = Math.PI / 2;
    halo.position.set(0, 0.72, -0.2);
    add(halo);
    for (const x of [-1.02, 1.02]) {
      placeWheel(x, 0.36, -1.45, true);
      placeWheel(x, 0.36, 1.25, false);
    }
  }

  for (const x of kind === "race" ? [-0.28, 0.28] : [-0.55, 0.55]) {
    const lamp = add(box(kind === "race" ? 0.16 : 0.22, 0.06, 0.05, lampMat, x, kind === "rover" ? 0.72 : 0.85, kind === "race" ? 1.55 : 1.9));
    void lamp;
  }
  group.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (mesh.isMesh) mesh.castShadow = true;
  });
  return { group, wheels, steered, lampMat, brakeMats: [] as THREE.MeshStandardMaterial[] };
}

function box(w: number, h: number, d: number, mat: THREE.Material, x: number, y: number, z: number) {
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat);
  mesh.position.set(x, y, z);
  return mesh;
}

function clamp01(v: number, lo: number, hi: number) {
  return Math.max(lo, Math.min(hi, v));
}

export class CourseView {
  readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera: THREE.PerspectiveCamera;
  private readonly stage = new THREE.Group();
  private readonly sun: THREE.DirectionalLight;
  private readonly hemi: THREE.HemisphereLight;
  private dome: THREE.Mesh | null = null;
  // spinPerMetre (suv_v2 only): wheels roll by distance travelled, angle = ds / wheel radius
  private cars = new Map<DriverId, ReturnType<typeof makeVehicle> & { spinPerMetre?: number }>();
  private rolled = new Map<DriverId, { x: number; z: number }>();
  private vehicleTemplates = new Map<string, THREE.Group>();
  private spin = new Map<DriverId, number>();
  /** Trace rovers beyond DRIVERS (ltf, hydra_mdp_turn, ...): id -> paint. */
  private extraCars = new Map<DriverId, number>();
  private hidden = new Set<DriverId>();
  /** Ids of cars passed to the last sync(); other mounted models are unused and stay hidden at the origin. */
  private syncedCars = new Set<DriverId>();
  /** Mounted models placed by sync(); freshly (re)mounted models stay hidden until the next sync(). */
  private placedCars = new WeakSet<THREE.Object3D>();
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
  private terrainMesh: THREE.Mesh | null = null;
  private roadMesh: THREE.Mesh | null = null;
  private dressGen = 0;
  private rockGeo: THREE.BufferGeometry | null = null;
  private shrubGeo: THREE.BufferGeometry | null = null;
  private fernGeo: THREE.BufferGeometry | null = null;
  private rockMat: THREE.Material | null = null;
  private shrubMat: THREE.Material | null = null;
  private fernMat: THREE.Material | null = null;
  private hillGeo: THREE.BufferGeometry | null = null;
  private hillMat: THREE.Material | null = null;
  private pebbleGeo: THREE.BufferGeometry | null = null;
  private pebbleMat: THREE.Material | null = null;
  private bushGeo: THREE.BufferGeometry | null = null;
  private bushMat: THREE.Material | null = null;
  private readonly keepGeo = new Set<THREE.BufferGeometry>();
  private readonly keepMat = new Set<THREE.Material>();
  private eyeRenderer: THREE.WebGLRenderer | null = null;
  private readonly eyeCam = new THREE.PerspectiveCamera(62, 16 / 9, 0.15, 800);
  private eyeFocus: ViewCar | null = null;
  private groundReady = false;
  private skyReady = false;
  private readonly texCache = new Map<string, THREE.Texture>();
  readonly marsLook: MarsLook = readMarsLook();
  /** Underwood look: "woods_v2" (default), "default" (original) or "woods_v3" (src/range/woods.ts); `?woodslook=` overrides. */
  readonly woodsLook: WoodsLook = readWoodsLook();
  /** Underwood cars: "suv_v4" (default: CC0 GAZ-67 open jeep, src/range/suv.ts), "default" (Kenney truck.glb), "suv_v2" (procedural SUV) or "suv_v3" (the muddy off-road SUV); `?suvlook=` overrides. */
  readonly suvLook: SuvLook = readSuvLook();
  /** Circuit cars: "f1_v1" (default: procedural open-wheel F1-style car, src/range/race.ts) or "default" (Kenney race.glb); ?racelook= overrides. */
  readonly raceLook: RaceLook = readRaceLook();
  /** Circuit scene: "circuit_v2" (default: surroundings, guardrail, kerbs, sky/HDRI lighting, asphalt detail; src/range/circuit-scene.ts) or "default" (the previous Circuit look); `?circuitlook=` overrides. */
  readonly circuitLook: CircuitLook = readCircuitLook();
  private circuit: CircuitV2 | null = null;
  suvV4Tex: SuvV4Tex | null = null;
  private woods: WoodsV2 | null = null;
  private eyeV3 = false;
  /** moon / europa (src/range/space.ts): the airless-world scene; null on every other world. */
  private space: SpaceScene | null = null;
  /** titan / venus (src/range/atmo.ts): thick-atmosphere scenes; null on every other world. */
  private atmo: AtmoScene | null = null;
  /** hillclimb (src/range/hillclimb.ts): steep Earth hill-climb scene; null on every other world. */
  private hillclimb: HillclimbScene | null = null;
  /** Sun shadows on the eye camera outside woods_v3 (space worlds only). */
  private eyeShadows = false;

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
    void this.preloadAssets();
  }

  setSize(width: number, height: number) {
    const w = Math.max(2, width);
    const h = Math.max(2, height);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / Math.max(1, h);
    this.camera.updateProjectionMatrix();
  }

  setWorld(world: World) {
    this.syncedCars.clear();
    this.clearStage();
    this.woods?.dispose();
    this.woods = null;
    this.circuit?.dispose();
    this.circuit = null;
    this.space?.dispose();
    this.space = null;
    this.atmo?.dispose();
    this.atmo = null;
    this.hillclimb?.dispose();
    this.hillclimb = null;
    const woodsV2 = this.woodsV2(world);
    this.applyRenderLook(this.woodsV3(world));
    if (isSpaceWorld(world)) {
      this.setSpaceWorld(world);
      return;
    }
    if (isAtmoWorld(world)) {
      this.setAtmoWorld(world);
      return;
    }
    if (isHillclimbWorld(world)) {
      this.setHillclimbWorld(world);
      return;
    }
    this.camera.far = 900;
    this.camera.updateProjectionMatrix();
    this.eyeCam.far = 800;
    // woods_v2 swaps the light probe and dims the sun; every other look uses the constructor values
    this.scene.environment = this.envTex;
    this.scene.environmentIntensity = 1;
    this.sun.intensity = 5.2;
    const nasa = this.nasaLook(world);
    const fogColor = new THREE.Color(world.horizon);
    // nasa: fog fades to the photo horizon colour. fog_fragment mixes after the colour-space conversion, so store the
    // display values as-is (LinearSRGBColorSpace = no conversion), exactly what the port does.
    if (nasa) fogColor.setRGB(MARS_NASA.fog[0], MARS_NASA.fog[1], MARS_NASA.fog[2], THREE.LinearSRGBColorSpace);
    this.scene.background = fogColor.clone();
    this.scene.fog = new THREE.FogExp2(fogColor, world.fog);
    this.renderer.toneMappingExposure = world.exposure;
    this.sun.color.set(world.sunColor);
    this.sunDir.set(world.sun[0], world.sun[1], world.sun[2]).normalize();
    if (world.id === "hellas") {
      this.hemi.color.set("#f0b090");
      this.hemi.groundColor.set("#9a4528");
      this.hemi.intensity = 0.55;
    } else {
      this.hemi.color.set(world.zenith);
      this.hemi.groundColor.set(world.soilA[0], world.soilA[1], world.soilA[2]);
      this.hemi.intensity = 0.85;
    }

    const domeGeo = new THREE.SphereGeometry(520, 32, 16);
    const domeMat = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      uniforms: {
        horizon: { value: new THREE.Color(world.horizon) },
        zenith: { value: new THREE.Color(world.zenith) },
        sunDir: { value: this.sunDir.clone() },
        sunColor: { value: new THREE.Color(world.sunColor) },
        skyMap: { value: null },
        useSky: { value: 0 },
        azOff: { value: skyAzOffset(world) },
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
        uniform sampler2D skyMap;
        uniform float useSky;
        ${DIR_TO_UV}
        void main() {
          vec3 dir = normalize(vDir);
          if (useSky > 0.5) {
            // nasa look: Navcam sky photo (raw display values; it carries its own sun glow, so no procedural sun)
            gl_FragColor = vec4(texture2D(skyMap, vec2(azU(dir), 0.5 + elDeg(dir) / 180.0)).rgb, 1.0);
            return;
          }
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
    if (nasa) this.addSky(world, this.dome);

    this.stage.add(this.terrain(world));
    this.stage.add(this.corridor(world));

    const paint = new THREE.MeshStandardMaterial({ color: 0xe6e0d6, roughness: 0.55 });
    const edge = 0.16;
    // woods_v2: an unpaved forest track has no painted edge lines (the verge carries the edge)
    for (const side of woodsV2 ? [] : [-1, 1]) {
      const g = this.offsetStrip(world, side * (world.halfWidth - 0.55), edge, 0.06);
      const m = new THREE.Mesh(g, paint);
      m.receiveShadow = true;
      this.stage.add(m);
    }

    this.addHazards(world);
    if (world.id === "hellas") this.addRegolith(world);
    if (world.trees && !woodsV2) this.addTrees(world);
    if (!woodsV2) this.addFords(world);
    if (world.wall != null && world.id === "circuit") this.addBarriers(world);
    this.addFinish(world);
    if (woodsV2) {
      this.woods = new WoodsV2(this, world);
      this.woods.build();
    }
    if (world.id === "circuit" && this.circuitLook === "circuit_v2") {
      this.circuit = new CircuitV2(this, world);
      this.circuit.build();
    }

    this.cars.clear();
    this.spin.clear();
    this.rolled.clear();
    this.mountCars(world);
    this.currentWorld(world);
    this.ready = true;
    void this.dress(world);
    this.applyLibrary();
  }

  /** Moon / Europa: space.ts builds the stage (black sky, sun, ground, sky body, rocks, LRV / rover). */
  private setSpaceWorld(world: World) {
    this.space = new SpaceScene(this, world);
    this.currentWorld(world);
    this.space.build();
    this.addFinish(world);
    this.cars.clear();
    this.spin.clear();
    this.rolled.clear();
    this.mountCars(world);
    this.ready = true;
    void this.dress(world);
    this.applyLibrary();
  }

  /** Titan / Venus: atmo.ts builds the stage (haze sky, fog, ground, cobbles/slabs, custom rovers). */
  private setAtmoWorld(world: World) {
    this.atmo = new AtmoScene(this, world);
    this.currentWorld(world);
    this.atmo.build();
    this.addFinish(world);
    this.cars.clear();
    this.spin.clear();
    this.rolled.clear();
    this.mountCars(world);
    this.ready = true;
    void this.dress(world);
    this.applyLibrary();
  }

  /** Hillclimb: hillclimb.ts builds the stage (mountain sky, conifer hillside, 44 deg sandy-rock face, GAZ-67). */
  private setHillclimbWorld(world: World) {
    this.hillclimb = new HillclimbScene(this, world);
    this.currentWorld(world);
    this.hillclimb.build();
    this.addFinish(world);
    this.cars.clear();
    this.spin.clear();
    this.rolled.clear();
    this.mountCars(world);
    this.ready = true;
    void this.dress(world);
    this.applyLibrary();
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
    const muds = new Float32Array(nx * nz);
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
        const shade = Math.max(0.28, 1 - bowl * 0.85);
        tint.setRGB(shade, shade, shade);
        colors[k * 3] = tint.r;
        colors[k * 3 + 1] = tint.g;
        colors[k * 3 + 2] = tint.b;
        muds[k] = q.ground === 1 ? 0.85 : q.ground === 2 ? 0.4 : 0;
      }
    }
    const uvs = new Float32Array(nx * nz * 2);
    const tile = world.id === "hellas" ? 7 : 14;
    for (let k = 0; k < nx * nz; k++) {
      uvs[k * 2] = pos[k * 3]! / tile;
      uvs[k * 2 + 1] = pos[k * 3 + 2]! / tile;
    }
    const idx: number[] = [];
    for (let j = 0; j < seg; j++) {
      for (let i = 0; i < seg; i++) {
        const a = j * nx + i;
        const cx = (pos[a * 3]! + pos[(a + 1) * 3]! + pos[(a + nx) * 3]!) / 3;
        const cz = (pos[a * 3 + 2]! + pos[(a + 1) * 3 + 2]! + pos[(a + nx) * 3 + 2]!) / 3;
        if (projectGeom(world, cx, cz).dist < world.halfWidth + world.shoulder + 1.5) continue;
        idx.push(a, a + nx, a + 1, a + 1, a + nx, a + nx + 1);
      }
    }
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geo.setAttribute("aMud", new THREE.BufferAttribute(muds, 1));
    geo.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
    geo.setIndex(idx);
    geo.computeVertexNormals();
    const mesh = new THREE.Mesh(
      geo,
      new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 1, metalness: 0 }),
    );
    mesh.receiveShadow = true;
    mesh.name = "terrain";
    this.terrainMesh = mesh;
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
    const muds = new Float32Array(rows * cols);
    const dists = new Float32Array(rows * cols);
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
        const bowl = drop > 0.08 ? Math.min(1, (drop - 0.08) * 1.15) : 0;
        const lip = y > q.roadH + 0.08 ? 0.18 : 0;
        const shade = Math.max(0.04, 1 - bowl * 0.96 + lip);
        tint.setRGB(shade, shade, shade);
        colors[k * 3] = tint.r;
        colors[k * 3 + 1] = tint.g;
        colors[k * 3 + 2] = tint.b;
        muds[k] = q.ground === 1 ? 1 : q.ground === 2 ? 0.45 : 0;
        dists[k] = q.dist;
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
    const uvs = new Float32Array(rows * cols * 2);
    const tile = world.id === "hellas" ? 6 : 8;
    for (let k = 0; k < rows * cols; k++) {
      uvs[k * 2] = pos[k * 3]! / tile;
      uvs[k * 2 + 1] = pos[k * 3 + 2]! / tile;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geo.setAttribute("aMud", new THREE.BufferAttribute(muds, 1));
    geo.setAttribute("aDist", new THREE.BufferAttribute(dists, 1));
    geo.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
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
    mesh.name = "road";
    this.roadMesh = mesh;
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
      const sc = h.radius;
      dummy.position.set(h.x, y + sc * 0.35, h.z);
      dummy.scale.set(sc, sc * 0.7, sc);
      dummy.rotation.set(h.x * 0.2, h.z * 0.15, h.depth);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
      if (world.id === "hellas") color.setRGB(0.18 + (i % 4) * 0.03, 0.1, 0.08);
      else color.setRGB(0.42, 0.36, 0.3);
      mesh.setColorAt(i, color);
    });
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    mesh.name = "stand-stone";
    this.stage.add(mesh);
    this.addProps(world);
  }

  private addProps(world: World) {
    if (this.woodsV2(world)) return; // woods_v2 draws the physics logs with the scanned trunk (woods.ts placeModels)
    const bark = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.92 });
    void this.tex("/assets/ground/bark_diff.jpg", true).then((t) => {
      bark.map = t;
      bark.needsUpdate = true;
    });
    void this.tex("/assets/ground/bark_nor.jpg", false).then((t) => {
      bark.normalMap = t;
      bark.needsUpdate = true;
    });
    for (const h of world.hazards) {
      if (h.kind !== "log") continue;
      const geo = new THREE.CylinderGeometry(h.radius, h.radius * 1.08, (h.span ?? 1.2) * 2, 8);
      geo.rotateZ(Math.PI / 2);
      const mesh = new THREE.Mesh(geo, bark);
      mesh.position.set(h.x, heightAt(world, h.x, h.z) + h.radius, h.z);
      mesh.rotation.y = h.yaw ?? 0;
      mesh.castShadow = true;
      this.stage.add(mesh);
    }
  }

  private addFords(world: World) {
    if (world.id !== "underwood") return;
    const n = world.samples.length;
    const spans: { a: number; b: number }[] = [];
    let start = -1;
    for (let i = 0; i < n; i++) {
      const wet = world.samples[i]!.ground === 2;
      if (wet && start < 0) start = i;
      if (!wet && start >= 0) {
        spans.push({ a: start, b: i - 1 });
        start = -1;
      }
    }
    if (start >= 0) spans.push({ a: start, b: n - 1 });
    const mat = new THREE.MeshStandardMaterial({
      color: 0x8a5a32,
      roughness: 0.06,
      metalness: 0.2,
      transparent: true,
      opacity: 0.88,
    });
    const reach = world.halfWidth + 0.8;
    for (const span of spans) {
      if (span.b <= span.a) continue;
      const rows = span.b - span.a + 1;
      const pos = new Float32Array(rows * 2 * 3);
      for (let r = 0; r < rows; r++) {
        const s = world.samples[span.a + r]!;
        for (const side of [-1, 1]) {
          const x = s.x + s.lx * side * reach;
          const z = s.z + s.lz * side * reach;
          const y = heightAt(world, x, z) + 0.04;
          const k = r * 2 + (side < 0 ? 0 : 1);
          pos[k * 3] = x;
          pos[k * 3 + 1] = y;
          pos[k * 3 + 2] = z;
        }
      }
      const idx: number[] = [];
      for (let r = 0; r < rows - 1; r++) {
        const a = r * 2;
        idx.push(a, a + 2, a + 1, a + 1, a + 2, a + 3);
      }
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      geo.setIndex(idx);
      geo.computeVertexNormals();
      const mesh = new THREE.Mesh(geo, mat);
      mesh.name = "ford";
      this.stage.add(mesh);
    }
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
    mesh.name = "stand-stone";
    this.stage.add(mesh);
  }

  private addTrees(world: World) {
    const rng = mulberry32(5);
    const spots: { x: number; z: number; h: number; r: number }[] = [];
    for (let i = 0; i < 1400 && spots.length < 160; i++) {
      const s = world.samples[Math.floor(rng() * world.samples.length)]!;
      const side = rng() < 0.5 ? -1 : 1;
      const lat = side * (world.halfWidth + 2.4 + rng() * 14);
      const x = s.x + s.lx * lat + s.tx * (rng() - 0.5) * 3;
      const z = s.z + s.lz * lat + s.tz * (rng() - 0.5) * 3;
      const q = projectGeom(world, x, z);
      if (q.dist < world.halfWidth + 2.2) continue;
      spots.push({ x, z, h: 7 + rng() * 6, r: 0.11 + rng() * 0.1 });
    }
    if (!spots.length) return;
    const trunkGeo = new THREE.CylinderGeometry(1, 1.15, 1, 6);
    trunkGeo.translate(0, 0.5, 0);
    const trunkMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.94 });
    void this.tex("/assets/ground/bark_diff.jpg", true).then((t) => {
      t.wrapS = THREE.RepeatWrapping;
      t.wrapT = THREE.RepeatWrapping;
      trunkMat.map = t;
      trunkMat.needsUpdate = true;
    });
    void this.tex("/assets/ground/bark_nor.jpg", false).then((t) => {
      t.wrapS = THREE.RepeatWrapping;
      t.wrapT = THREE.RepeatWrapping;
      trunkMat.normalMap = t;
      trunkMat.needsUpdate = true;
    });
    const trunks = new THREE.InstancedMesh(trunkGeo, trunkMat, spots.length);
    trunks.castShadow = true;
    const dummy = new THREE.Object3D();
    spots.forEach((s, i) => {
      const y = heightAt(world, s.x, s.z);
      dummy.position.set(s.x, y, s.z);
      dummy.scale.set(s.r, s.h, s.r);
      dummy.rotation.set((rng() - 0.5) * 0.08, rng() * 6, (rng() - 0.5) * 0.08);
      dummy.updateMatrix();
      trunks.setMatrixAt(i, dummy.matrix);
    });
    trunks.instanceMatrix.needsUpdate = true;
    trunks.name = "stand-tree";
    this.stage.add(trunks);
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

  sync(cars: ViewCar[], focusId: DriverId, mode: CameraMode, dt: number, time = 0) {
    if (!this.ready) return;
    this.woods?.tick(time); // woods_v2 river ripples (visual clock only)
    this.space?.tick(cars);
    this.atmo?.tick(cars, time);
    this.hillclimb?.updateDust(cars, 1 / 60);
    let focus: ViewCar | undefined;
    for (const car of cars) {
      const built = this.cars.get(car.id);
      if (!built) continue;
      this.placedCars.add(built.group);
      const y = car.h + 0.02;
      built.group.position.set(car.x, y, car.z);
      built.group.rotation.order = "YXZ";
      built.group.rotation.y = car.yaw;
      built.group.rotation.x = car.pitch;
      built.group.rotation.z = -car.roll;
      let spin: number;
      if (built.spinPerMetre !== undefined) {
        // visual only: ds = car displacement along its heading since the last frame (read from the state, never written)
        const last = this.rolled.get(car.id);
        let ds = 0;
        if (last) {
          const dx = car.x - last.x;
          const dz = car.z - last.z;
          const b = basis(car.yaw);
          if (dx * dx + dz * dz < 25) ds = dx * b.fx + dz * b.fz; // a reset / teleport does not spin the wheels
        }
        this.rolled.set(car.id, { x: car.x, z: car.z });
        spin = ((this.spin.get(car.id) ?? 0) + ds * built.spinPerMetre) % (Math.PI * 2);
      } else {
        spin = (this.spin.get(car.id) ?? 0) + (car.v / 0.33) * dt;
      }
      this.spin.set(car.id, spin);
      for (const w of built.wheels) w.rotation.x = spin;
      for (const s of built.steered) s.rotation.y = car.wheel;
      built.lampMat.emissive.setHex(car.brake > 0.25 ? 0x9a2a18 : 0x000000);
      for (const mat of built.brakeMats) {
        mat.emissive.setHex(car.brake > 0.25 ? 0xff3a22 : 0x1a0504);
        mat.emissiveIntensity = car.brake > 0.25 ? 3 : 0.35;
      }
      if (car.id === focusId) focus = car;
    }
    this.syncedCars = new Set(cars.map((car) => car.id));
    this.updateCarVisibility();
    if (!focus) focus = cars[0];
    this.eyeFocus = focus ?? null;
    if (!focus) return;
    const b = basis(focus.yaw);
    const ground = (x: number, z: number) => (this.world ? heightAt(this.world, x, z) : 0);
    const c = Math.cos(this.orbitYaw);
    const s = Math.sin(this.orbitYaw);
    const ox = -b.fx * c + b.lx * s;
    const oz = -b.fz * c + b.lz * s;
    if (mode === "field") {
      // Frame every visible rover: look straight down the course from above their centroid.
      let cx = 0;
      let cz = 0;
      let n = 0;
      for (const car of cars) {
        if (this.hidden.has(car.id)) continue;
        cx += car.x;
        cz += car.z;
        n++;
      }
      if (n === 0) {
        cx = focus.x;
        cz = focus.z;
        n = 1;
      }
      cx /= n;
      cz /= n;
      let spread = 0;
      for (const car of cars) if (!this.hidden.has(car.id)) spread = Math.max(spread, Math.hypot(car.x - cx, car.z - cz));
      const lift = clamp01(14 + spread * 1.7, 22, 900);
      this.desired.set(cx + ox * lift * 0.55, ground(cx, cz) + lift, cz + oz * lift * 0.55);
      this.camera.position.lerp(this.desired, 1 - Math.exp(-dt * 2.5));
      this.camera.lookAt(cx, ground(cx, cz), cz);
    } else if (mode === "onboard") {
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
      const hillCam = this.world?.id === "hillclimb";
      const camY = hillCam ? focus.h - Math.sin(focus.pitch) * dist * 0.62 + 3.6 + this.orbitLift : focus.h + 5.2 + this.orbitLift;
      this.desired.set(focus.x + ox * dist, camY, focus.z + oz * dist);
      const gy = ground(this.desired.x, this.desired.z);
      if (this.desired.y < gy + (hillCam ? 1.8 : 1.3)) this.desired.y = gy + (hillCam ? 1.8 : 1.3);
      this.camera.position.lerp(this.desired, 1 - Math.exp(-dt * 4));
      const lookY = hillCam ? focus.h + Math.sin(focus.pitch) * 6.5 + 1.4 : focus.h + 0.4;
      this.camera.lookAt(focus.x - ox * (6 + Math.max(0, this.orbitLift) * 0.45), lookY, focus.z - oz * (6 + Math.max(0, this.orbitLift) * 0.45));
    }
    if (this.dome) this.dome.position.copy(this.camera.position);
    this.sun.position.set(focus.x + this.sunDir.x * 80, this.sunDir.y * 90 + 20, focus.z + this.sunDir.z * 80);
    this.sun.target.position.set(focus.x, focus.h, focus.z);
    this.sun.target.updateMatrixWorld();
  }

  render() {
    this.renderer.render(this.scene, this.camera);
    this.renderEye();
  }

  attachEye(canvas: HTMLCanvasElement) {
    this.eyeRenderer?.dispose();
    this.eyeRenderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: false,
      preserveDrawingBuffer: true,
    });
    this.eyeRenderer.outputColorSpace = THREE.SRGBColorSpace;
    this.eyeRenderer.toneMapping = this.eyeV3 ? THREE.AgXToneMapping : THREE.ACESFilmicToneMapping;
    this.eyeRenderer.shadowMap.enabled = this.eyeV3 || this.eyeShadows;
    this.eyeRenderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
  }

  private renderEye() {
    const eye = this.eyeRenderer;
    const focus = this.eyeFocus;
    const world = this.world;
    if (!eye || !focus || !world) return;
    const canvas = eye.domElement;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (w < 4 || h < 4) return;
    if (canvas.width !== Math.floor(w * eye.getPixelRatio()) || canvas.height !== Math.floor(h * eye.getPixelRatio())) {
      eye.setSize(w, h, false);
    }
    eye.toneMappingExposure = this.renderer.toneMappingExposure;
    const b = basis(focus.yaw);
    this.eyeCam.aspect = w / h;
    if (world.id === "hillclimb") {
      // hillclimb only: the eye mount (1.05 m ahead, 1.45 m up) and its aim (40 m ahead at +0.85 m, the flat-ground
      // eye pose) are fixed to the jeep and tilted with it by car.pitch, so on the steep climb the frame shows the
      // bonnet exactly as on flat Underwood, never the windshield header.
      const cp = Math.cos(focus.pitch), sp = Math.sin(focus.pitch);
      this.eyeCam.position.set(focus.x + b.fx * (1.05 * cp - 1.45 * sp), focus.h + 1.05 * sp + 1.45 * cp, focus.z + b.fz * (1.05 * cp - 1.45 * sp));
      this.eyeCam.up.set(-b.fx * sp, cp, -b.fz * sp);
      this.eyeCam.lookAt(focus.x + b.fx * (40 * cp - 0.85 * sp), focus.h + 40 * sp + 0.85 * cp, focus.z + b.fz * (40 * cp - 0.85 * sp));
    } else {
      this.eyeCam.position.set(focus.x + b.fx * 1.05, focus.h + 1.45, focus.z + b.fz * 1.05);
      this.eyeCam.up.set(0, 1, 0);
      this.eyeCam.lookAt(focus.x + b.fx * 40, focus.h + 0.85 - focus.pitch * 10, focus.z + b.fz * 40);
    }
    this.eyeCam.updateProjectionMatrix();
    if (this.dome) this.dome.position.copy(this.eyeCam.position);
    eye.render(this.scene, this.eyeCam);
    if (this.dome) this.dome.position.copy(this.camera.position);
  }

  captureEye(): string | null {
    const canvas = this.eyeRenderer?.domElement;
    if (!canvas || canvas.width < 8 || canvas.height < 8) return null;
    try {
      return canvas.toDataURL("image/jpeg", 0.72);
    } catch {
      return null;
    }
  }

  dispose() {
    this.clearStage();
    this.envTex?.dispose();
    this.pmrem.dispose();
    this.eyeRenderer?.dispose();
    this.renderer.dispose();
  }

  private async tex(url: string, color: boolean) {
    const hit = this.texCache.get(url);
    if (hit) return hit;
    const texture = await new THREE.TextureLoader().loadAsync(url);
    texture.wrapS = THREE.RepeatWrapping;
    texture.wrapT = THREE.RepeatWrapping;
    texture.colorSpace = color ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    texture.anisotropy = 8;
    this.texCache.set(url, texture);
    return texture;
  }

  private applyTex(mesh: THREE.Mesh | null, diff: THREE.Texture, nor: THREE.Texture) {
    if (!mesh) return;
    const mat = mesh.material as THREE.MeshStandardMaterial;
    mat.map = diff;
    mat.normalMap = nor;
    mat.normalScale.set(1.15, 1.15);
    mat.roughness = 0.94;
    mat.color.setRGB(1, 1, 1);
    mat.needsUpdate = true;
  }

  private nasaLook(world: World) {
    return world.id === "hellas" && (this.marsLook === "nasa" || this.marsLook === "nasa_v2");
  }

  /** woods_v2 and woods_v3 share the woods scene (woods.ts); woods_v3 only adds the lighting / material upgrades. */
  private woodsV2(world: World) {
    return world.id === "underwood" && (this.woodsLook === "woods_v2" || this.woodsLook === "woods_v3");
  }

  private woodsV3(world: World) {
    return world.id === "underwood" && this.woodsLook === "woods_v3";
  }

  /**
   * woods_v3 only: sun shadows on the rover eye camera too (1024 map, PCF radius 4, own tighter bias), AgX tone mapping on both
   * renderers. Every other look gets the constructor values back (ACES, 1024 map, eye shadows off), so switching worlds
   * leaves no state behind.
   */
  private applyRenderLook(v3: boolean) {
    const size = 1024; // woods_v3 tried 2048: no visible gain on the eye frames, ~7% slower (noisy, loaded box)
    if (this.sun.shadow.mapSize.x !== size) {
      this.sun.shadow.mapSize.set(size, size);
      this.sun.shadow.map?.dispose();
      this.sun.shadow.map = null;
    }
    this.sun.shadow.bias = v3 ? -0.0002 : -0.00025;
    this.sun.shadow.normalBias = v3 ? 0.025 : 0.04;
    this.sun.shadow.radius = v3 ? 4 : 1;
    const tm = v3 ? THREE.AgXToneMapping : THREE.ACESFilmicToneMapping;
    this.renderer.toneMapping = tm;
    if (this.eyeRenderer) {
      this.eyeRenderer.toneMapping = tm;
      this.eyeRenderer.shadowMap.enabled = v3;
    }
    this.eyeV3 = v3;
    this.eyeShadows = false;
  }

  /** Sky photo + horizon band textures: raw display values (no colour-space decode), bilinear, no mips. */
  private async skyTex(url: string) {
    const hit = this.texCache.get(url);
    if (hit) return hit;
    const texture = await new THREE.TextureLoader().loadAsync(url);
    texture.wrapS = THREE.RepeatWrapping;
    texture.wrapT = THREE.ClampToEdgeWrapping;
    texture.colorSpace = THREE.NoColorSpace;
    texture.generateMipmaps = false;
    texture.minFilter = THREE.LinearFilter;
    texture.magFilter = THREE.LinearFilter;
    this.texCache.set(url, texture);
    return texture;
  }

  /**
   * nasa look: the dome samples the sky photo, and a horizon band cylinder (child of the dome, so it follows the
   * camera) composites the 360 deg hill strip over it. The band is drawn right after the dome with no depth test,
   * i.e. at infinity, so every terrain or prop pixel covers it. Both are direction-sampled in the fragment shader,
   * which is what mars_scene.py _sky_nasa() does for rays that miss the world.
   */
  private addSky(world: World, dome: THREE.Mesh) {
    const [top, bot] = MARS_NASA.bandEl;
    const r = 480;
    const y0 = r * Math.tan(((bot - 2) * Math.PI) / 180);
    const y1 = r * Math.tan(((top + 2) * Math.PI) / 180);
    const geo = new THREE.CylinderGeometry(r, r, y1 - y0, 96, 1, true);
    geo.translate(0, (y0 + y1) / 2, 0);
    const mat = new THREE.ShaderMaterial({
      side: THREE.DoubleSide,
      depthTest: false,
      depthWrite: false,
      transparent: false, // stays in the opaque list, ordered by renderOrder right after the dome
      blending: THREE.CustomBlending,
      blendSrc: THREE.SrcAlphaFactor,
      blendDst: THREE.OneMinusSrcAlphaFactor,
      uniforms: {
        bandMap: { value: null },
        bandAlpha: { value: null },
        ready: { value: 0 },
        azOff: { value: skyAzOffset(world) },
        elTop: { value: top },
        elBot: { value: bot },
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
        uniform sampler2D bandMap;
        uniform sampler2D bandAlpha;
        uniform float ready;
        uniform float elTop;
        uniform float elBot;
        ${DIR_TO_UV}
        void main() {
          vec3 dir = normalize(vDir);
          float el = elDeg(dir);
          if (ready < 0.5 || el > elTop || el < elBot) discard;
          vec2 uv = vec2(azU(dir), (el - elBot) / (elTop - elBot));
          gl_FragColor = vec4(texture2D(bandMap, uv).rgb, texture2D(bandAlpha, uv).r);
        }
      `,
    });
    const band = new THREE.Mesh(geo, mat);
    band.frustumCulled = false;
    band.renderOrder = -0.5;
    band.name = "mars-horizon";
    dome.add(band);
    const domeMat = dome.material as THREE.ShaderMaterial;
    // band colour and alpha are separate files: a browser decoding an RGBA image un-premultiplies it, which left a
    // bright fringe on the crests (mars_scene.py reads the same two files)
    void Promise.all([
      this.skyTex("/assets/sky/mars_sky.jpg"),
      this.skyTex("/assets/sky/mars_horizon.jpg"),
      this.skyTex("/assets/sky/mars_horizon_a.png"),
    ])
      .then(([sky, hills, hillsA]) => {
        if (this.dome !== dome) return;
        domeMat.uniforms.skyMap.value = sky;
        domeMat.uniforms.useSky.value = 1;
        mat.uniforms.bandMap.value = softenBandSeams(hills, hillsA) ?? hills;
        mat.uniforms.bandAlpha.value = hillsA;
        mat.uniforms.ready.value = 1;
        this.skyReady = true;
      })
      .catch((err) => console.warn("mars sky", err));
  }

  /**
   * nasa look ground. map + normalMap + roughnessMap, no rust tint, albedo gain via material colour. With `blend`
   * (the corridor mesh) the road set fades into the terrain set (sampled at uv * 6/7, i.e. the terrain mesh's 7 m
   * tile) by smoothstep(roadBlend) on the vertex distance from the centreline; mars_scene.py _ground_nasa() ports it.
   */
  private applyNasa(
    mesh: THREE.Mesh | null,
    set: [THREE.Texture, THREE.Texture, THREE.Texture],
    blend: { set: [THREE.Texture, THREE.Texture, THREE.Texture]; halfWidth: number; uvk: number } | null,
  ) {
    if (!mesh) return;
    const mat = mesh.material as THREE.MeshStandardMaterial;
    mat.map = set[0];
    mat.normalMap = set[1];
    mat.roughnessMap = set[2];
    mat.roughness = 1;
    mat.normalScale.set(MARS_NASA.normalScale, MARS_NASA.normalScale);
    mat.color.setRGB(MARS_NASA.albedoGain[0], MARS_NASA.albedoGain[1], MARS_NASA.albedoGain[2], THREE.LinearSRGBColorSpace);
    // explicit envMap (= scene.environment): with envMap null three uses scene.environmentIntensity instead
    mat.envMap = this.envTex;
    mat.envMapIntensity = MARS_NASA.envIntensity;
    if (blend) {
      const [lo, hi] = MARS_NASA.roadBlend;
      mat.onBeforeCompile = (shader) => {
        shader.uniforms.mapB = { value: blend.set[0] };
        shader.uniforms.norB = { value: blend.set[1] };
        shader.uniforms.rouB = { value: blend.set[2] };
        shader.uniforms.blendLo = { value: blend.halfWidth + lo };
        shader.uniforms.blendHi = { value: blend.halfWidth + hi };
        shader.uniforms.uvk = { value: blend.uvk };
        shader.vertexShader = shader.vertexShader
          .replace("#include <common>", "#include <common>\nattribute float aDist;\nvarying float vDist;")
          .replace("#include <begin_vertex>", "#include <begin_vertex>\nvDist = aDist;");
        shader.fragmentShader = shader.fragmentShader
          .replace(
            "#include <common>",
            `#include <common>
             uniform sampler2D mapB;
             uniform sampler2D norB;
             uniform sampler2D rouB;
             uniform float blendLo;
             uniform float blendHi;
             uniform float uvk;
             varying float vDist;`,
          )
          .replace(
            "#include <map_fragment>",
            `float wB = smoothstep(blendLo, blendHi, vDist);
             diffuseColor *= mix(texture2D(map, vMapUv), texture2D(mapB, vMapUv * uvk), wB);`,
          )
          .replace(
            "#include <roughnessmap_fragment>",
            `float roughnessFactor = roughness *
               mix(texture2D(roughnessMap, vRoughnessMapUv).g, texture2D(rouB, vRoughnessMapUv * uvk).g, wB);`,
          )
          .replace(
            "#include <normal_fragment_maps>",
            `vec3 mapN = mix(texture2D(normalMap, vNormalMapUv).xyz, texture2D(norB, vNormalMapUv * uvk).xyz, wB) * 2.0 - 1.0;
             mapN.xy *= normalScale;
             normal = normalize(tbn * mapN);`,
          );
      };
      mat.customProgramCacheKey = () => "mars-nasa-road";
    }
    mat.needsUpdate = true;
  }

  private async dressNasa(world: World, gen: number) {
    const load = (name: string) =>
      Promise.all([
        this.tex(`/assets/ground/${name}_diff.jpg`, true),
        this.tex(`/assets/ground/${name}_nor.png`, false),
        this.tex(`/assets/ground/${name}_rough.jpg`, false),
      ]) as Promise<[THREE.Texture, THREE.Texture, THREE.Texture]>;
    const [terrain, road] = await Promise.all([load(MARS_NASA.terrain), load(MARS_NASA.road)]);
    if (gen !== this.dressGen || this.world?.id !== world.id) return;
    this.applyNasa(this.terrainMesh, terrain, null);
    this.applyNasa(this.roadMesh, road, { set: terrain, halfWidth: world.halfWidth, uvk: 6 / 7 });
    this.groundReady = true;
  }

  private v2Arrays: Promise<[THREE.DataArrayTexture, THREE.DataArrayTexture]> | null = null;

  /**
   * nasa_v2 layer atlases -> two array textures (one layer per 1024 px band): albedo (sRGB, alpha unused) and normal
   * RGB + roughness in alpha (linear). The images carry no alpha (a browser premultiplies decoded RGBA); packing
   * happens here on raw bytes. Rows are flipped per layer so a layer samples like an image texture with flipY, the
   * convention mars_scene.py uses for every texture.
   */
  private layerArraysV2() {
    if (this.v2Arrays) return this.v2Arrays;
    const bitmap = async (url: string) => {
      const blob = await (await fetch(url)).blob();
      return createImageBitmap(blob, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
    };
    const pixels = (bm: ImageBitmap) => {
      const c = document.createElement("canvas");
      c.width = bm.width;
      c.height = bm.height;
      const g = c.getContext("2d", { willReadFrequently: true })!;
      g.drawImage(bm, 0, 0);
      return g.getImageData(0, 0, bm.width, bm.height).data;
    };
    this.v2Arrays = Promise.all([
      bitmap("/assets/ground/mars_v2_diff.jpg"),
      bitmap("/assets/ground/mars_v2_nor.png"),
      bitmap("/assets/ground/mars_v2_rough.jpg"),
    ]).then(([d, n, r]) => {
      const size = d.width;
      const layers = Math.round(d.height / size);
      const D = pixels(d);
      const N = pixels(n);
      const R = pixels(r);
      const alb = new Uint8Array(size * size * 4 * layers);
      const nor = new Uint8Array(size * size * 4 * layers);
      for (let l = 0; l < layers; l++) {
        for (let row = 0; row < size; row++) {
          const src = (l * size + (size - 1 - row)) * size * 4;
          const dst = (l * size + row) * size * 4;
          for (let i = 0; i < size * 4; i += 4) {
            alb[dst + i] = D[src + i]!;
            alb[dst + i + 1] = D[src + i + 1]!;
            alb[dst + i + 2] = D[src + i + 2]!;
            alb[dst + i + 3] = 255;
            nor[dst + i] = N[src + i]!;
            nor[dst + i + 1] = N[src + i + 1]!;
            nor[dst + i + 2] = N[src + i + 2]!;
            nor[dst + i + 3] = R[src + i]!;
          }
        }
      }
      const make = (data: Uint8Array, color: boolean) => {
        const t = new THREE.DataArrayTexture(data, size, size, layers);
        t.format = THREE.RGBAFormat;
        t.type = THREE.UnsignedByteType;
        t.colorSpace = color ? THREE.SRGBColorSpace : THREE.NoColorSpace;
        t.wrapS = THREE.RepeatWrapping;
        t.wrapT = THREE.RepeatWrapping;
        t.magFilter = THREE.LinearFilter;
        t.minFilter = THREE.LinearMipmapLinearFilter;
        t.generateMipmaps = true;
        t.anisotropy = 8;
        t.needsUpdate = true;
        return t;
      };
      return [make(alb, true), make(nor, false)] as [THREE.DataArrayTexture, THREE.DataArrayTexture];
    });
    return this.v2Arrays;
  }

  /** Splat textures: LinearFilter, no mips, clamped (mars_scene.py _tex_clamp). */
  private async splatTex(url: string) {
    const hit = this.texCache.get(url);
    if (hit) return hit;
    const t = await new THREE.TextureLoader().loadAsync(url);
    t.wrapS = THREE.ClampToEdgeWrapping;
    t.wrapT = THREE.ClampToEdgeWrapping;
    t.colorSpace = THREE.NoColorSpace;
    t.magFilter = THREE.LinearFilter;
    t.minFilter = THREE.LinearFilter;
    t.generateMipmaps = false;
    this.texCache.set(url, t);
    return t;
  }

  /**
   * nasa_v2 ground: the nasa material (map / normalMap / roughnessMap, gain, env intensity) plus the four layers.
   * Terrain mesh: set * (1 - S) + sum_i w_i layer_i, S = sum_i w_i. Corridor mesh: road set * (1 - k S) + k sum
   * mixed into that terrain mix by smoothstep(roadBlend) as in applyNasa. Albedo then * macro. Normals: base relief plus layer relief (added, not averaged); the rest are mixed raw,
   * then decoded. mars_scene.py _ground_nasa() + _layers_v2() port it.
   */
  private applyNasaV2(
    mesh: THREE.Mesh | null,
    set: [THREE.Texture, THREE.Texture, THREE.Texture],
    blend: { set: [THREE.Texture, THREE.Texture, THREE.Texture]; halfWidth: number; uvk: number } | null,
    v2: { alb: THREE.DataArrayTexture; nor: THREE.DataArrayTexture; a: THREE.Texture; b: THREE.Texture; box: number[] },
  ) {
    if (!mesh) return;
    const mat = mesh.material as THREE.MeshStandardMaterial;
    mat.map = set[0];
    mat.normalMap = set[1];
    mat.roughnessMap = set[2];
    mat.roughness = 1;
    mat.normalScale.set(MARS_NASA.normalScale, MARS_NASA.normalScale);
    mat.color.setRGB(MARS_NASA.albedoGain[0], MARS_NASA.albedoGain[1], MARS_NASA.albedoGain[2], THREE.LinearSRGBColorSpace);
    mat.envMap = this.envTex;
    mat.envMapIntensity = MARS_NASA.envIntensity;
    const [lo, hi] = MARS_NASA.roadBlend;
    const T = MARS_NASA_V2.tiles;
    mat.onBeforeCompile = (shader) => {
      shader.uniforms.splatA = { value: v2.a };
      shader.uniforms.splatB = { value: v2.b };
      shader.uniforms.layAlb = { value: v2.alb };
      shader.uniforms.layNor = { value: v2.nor };
      shader.uniforms.layTile = { value: new THREE.Vector4(T[0], T[1], T[2], T[3]) };
      shader.uniforms.splatBox = { value: new THREE.Vector4(v2.box[0], v2.box[1], v2.box[2], v2.box[3]) };
      shader.uniforms.macroRange = { value: new THREE.Vector2(MARS_NASA_V2.macro[0], MARS_NASA_V2.macro[1]) };
      shader.uniforms.roadK = { value: MARS_NASA_V2.roadK };
      if (blend) {
        shader.uniforms.mapB = { value: blend.set[0] };
        shader.uniforms.norB = { value: blend.set[1] };
        shader.uniforms.rouB = { value: blend.set[2] };
        shader.uniforms.blendLo = { value: blend.halfWidth + lo };
        shader.uniforms.blendHi = { value: blend.halfWidth + hi };
        shader.uniforms.uvk = { value: blend.uvk };
      }
      shader.vertexShader = shader.vertexShader
        .replace(
          "#include <common>",
          `#include <common>\nvarying vec2 vXZ;${blend ? "\nattribute float aDist;\nvarying float vDist;" : ""}`,
        )
        .replace("#include <begin_vertex>", `#include <begin_vertex>\nvXZ = position.xz;${blend ? "\nvDist = aDist;" : ""}`);
      const layers = `
        vec2 sUv = (vXZ - splatBox.xy) * splatBox.zw;
        vec4 spB = texture2D(splatB, sUv);
        vec4 sp = vec4(texture2D(splatA, sUv).rgb, spB.r);
        float sS = sp.x + sp.y + sp.z + sp.w;
        vec3 q0 = vec3(vXZ / layTile.x, 0.0);
        vec3 q1 = vec3(vXZ / layTile.y, 1.0);
        vec3 q2 = vec3(vXZ / layTile.z, 2.0);
        vec3 q3 = vec3(vXZ / layTile.w, 3.0);
        vec3 lA = sp.x * texture(layAlb, q0).rgb + sp.y * texture(layAlb, q1).rgb
                + sp.z * texture(layAlb, q2).rgb + sp.w * texture(layAlb, q3).rgb;
        vec4 lN = sp.x * texture(layNor, q0) + sp.y * texture(layNor, q1) + sp.z * texture(layNor, q2) + sp.w * texture(layNor, q3);
        float macroF = macroRange.x + (macroRange.y - macroRange.x) * spB.g;`;
      shader.fragmentShader = shader.fragmentShader
        .replace(
          "#include <common>",
          `#include <common>
           uniform sampler2D splatA;
           uniform sampler2D splatB;
           uniform highp sampler2DArray layAlb;
           uniform highp sampler2DArray layNor;
           uniform vec4 layTile;
           uniform vec4 splatBox;
           uniform vec2 macroRange;
           uniform float roadK;
           varying vec2 vXZ;${
             blend
               ? `
           uniform sampler2D mapB;
           uniform sampler2D norB;
           uniform sampler2D rouB;
           uniform float blendLo;
           uniform float blendHi;
           uniform float uvk;
           varying float vDist;`
               : ""
           }`,
        )
        .replace(
          "#include <map_fragment>",
          blend
            ? `${layers}
               float wB = smoothstep(blendLo, blendHi, vDist);
               vec3 cR = texture2D(map, vMapUv).rgb * (1.0 - roadK * sS) + roadK * lA;
               vec3 cT = texture2D(mapB, vMapUv * uvk).rgb * (1.0 - sS) + lA;
               diffuseColor.rgb *= mix(cR, cT, wB) * macroF;`
            : `${layers}
               diffuseColor.rgb *= (texture2D(map, vMapUv).rgb * (1.0 - sS) + lA) * macroF;`,
        )
        .replace(
          "#include <roughnessmap_fragment>",
          blend
            ? `float roughnessFactor = roughness * mix(
                 texture2D(roughnessMap, vRoughnessMapUv).g * (1.0 - roadK * sS) + roadK * lN.a,
                 texture2D(rouB, vRoughnessMapUv * uvk).g * (1.0 - sS) + lN.a, wB);`
            : `float roughnessFactor = roughness * (texture2D(roughnessMap, vRoughnessMapUv).g * (1.0 - sS) + lN.a);`,
        )
        .replace(
          "#include <normal_fragment_maps>",
          blend
            ? `vec3 nRd = texture2D(normalMap, vNormalMapUv).xyz;
               vec3 nTr = texture2D(norB, vNormalMapUv * uvk).xyz;
               vec3 mR = vec3((nRd.xy * 2.0 - 1.0) * (1.0 - 0.5 * roadK * sS) + roadK * (2.0 * lN.xy - sS),
                              (nRd.z * (1.0 - roadK * sS) + roadK * lN.z) * 2.0 - 1.0);
               vec3 mT = vec3((nTr.xy * 2.0 - 1.0) * (1.0 - sS + ${MARS_NASA_V2.detail.toFixed(3)} * sS) + (2.0 * lN.xy - sS),
                              (nTr.z * (1.0 - sS) + lN.z) * 2.0 - 1.0);
               vec3 mapN = mix(mR, mT, wB);
               mapN.xy *= normalScale;
               normal = normalize(tbn * mapN);`
            : `vec3 nTr = texture2D(normalMap, vNormalMapUv).xyz;
               vec3 mapN = vec3((nTr.xy * 2.0 - 1.0) * (1.0 - sS + ${MARS_NASA_V2.detail.toFixed(3)} * sS) + (2.0 * lN.xy - sS),
                                (nTr.z * (1.0 - sS) + lN.z) * 2.0 - 1.0);
               mapN.xy *= normalScale;
               normal = normalize(tbn * mapN);`,
        );
    };
    mat.customProgramCacheKey = () => (blend ? "mars-nasa-v2-road" : "mars-nasa-v2-terrain");
    mat.needsUpdate = true;
  }

  private async dressNasaV2(world: World, gen: number) {
    const load = (name: string) =>
      Promise.all([
        this.tex(`/assets/ground/${name}_diff.jpg`, true),
        this.tex(`/assets/ground/${name}_nor.png`, false),
        this.tex(`/assets/ground/${name}_rough.jpg`, false),
      ]) as Promise<[THREE.Texture, THREE.Texture, THREE.Texture]>;
    const [terrain, road, arrays, a, b] = await Promise.all([
      load(MARS_NASA.terrain),
      load(MARS_NASA.road),
      this.layerArraysV2(),
      this.splatTex("/assets/ground/mars_v2_splat_a.png"),
      this.splatTex("/assets/ground/mars_v2_splat_b.png"),
    ]);
    if (gen !== this.dressGen || this.world?.id !== world.id) return;
    // splat texel 0 sits on the terrain grid origin: samples min - 70 m (terrain(), mars_scene.py Renderer._grid)
    let minX = Infinity;
    let minZ = Infinity;
    for (const s of world.samples) {
      minX = Math.min(minX, s.x);
      minZ = Math.min(minZ, s.z);
    }
    const r = MARS_NASA_V2.splatRes;
    const img = a.image as { width: number; height: number };
    const box = [minX - 70 - 0.5 * r, minZ - 70 - 0.5 * r, 1 / (img.width * r), 1 / (img.height * r)];
    const v2 = { alb: arrays[0], nor: arrays[1], a, b, box };
    this.applyNasaV2(this.terrainMesh, terrain, null, v2);
    this.applyNasaV2(this.roadMesh, road, { set: terrain, halfWidth: world.halfWidth, uvk: 6 / 7 }, v2);
    this.groundReady = true;
  }

  /** True once the current world's ground (and, for the nasa look, sky + horizon) textures are in. */
  isDressed() {
    const world = this.world;
    if (!world) return false;
    if (this.woodsV2(world)) return this.groundReady && Boolean(this.woods?.ready());
    if (this.circuit) return this.groundReady && this.circuit.ready();
    if (this.space) return this.space.ready();
    if (this.atmo) return this.atmo.ready();
    if (this.hillclimb) return true;
    if (!this.nasaLook(world)) return this.groundReady;
    return this.groundReady && this.skyReady;
  }

  private async dress(world: World) {
    const gen = ++this.dressGen;
    this.groundReady = false;
    if (this.space) {
      try {
        await this.space.dress(gen);
      } catch (err) {
        console.warn("space ground textures", err);
      }
      return;
    }
    if (this.hillclimb) {
      this.groundReady = true;
      return;
    }
    if (this.atmo) {
      try {
        await this.atmo.dress(gen);
      } catch (err) {
        console.warn("atmo ground textures", err);
      }
      return;
    }
    if (this.nasaLook(world)) {
      try {
        if (this.marsLook === "nasa_v2") await this.dressNasaV2(world, gen);
        else await this.dressNasa(world, gen);
      } catch (err) {
        console.warn("mars ground textures", err);
      }
      return;
    }
    if (this.woodsV2(world)) {
      try {
        await this.woods?.dress(gen);
      } catch (err) {
        console.warn("woods ground textures", err);
      }
      return;
    }
    const ground = world.id === "circuit" ? "grass" : world.id === "hellas" ? "slabs" : "forest";
    const road = world.id === "circuit" ? "asphalt" : ground;
    const relief = ground;
    const roadRelief = road;
    try {
      const [gd, gn, rd, rn] = await Promise.all([
        this.tex(`/assets/ground/${ground}_diff.jpg`, true),
        this.tex(`/assets/ground/${relief}_nor.jpg`, false),
        this.tex(`/assets/ground/${road}_diff.jpg`, true),
        this.tex(`/assets/ground/${roadRelief}_nor.jpg`, false),
      ]);
      if (gen !== this.dressGen || this.world?.id !== world.id) return;
      this.applyTex(this.terrainMesh, gd, gn);
      this.applyTex(this.roadMesh, rd, rn);
      // circuit_v2 loads its own textures concurrently; keep its roughness whichever finishes last
      if (this.circuit) {
        for (const mesh of [this.terrainMesh, this.roadMesh]) {
          if (mesh) (mesh.material as THREE.MeshStandardMaterial).roughness = 0.96;
        }
      }
      if (world.id === "hellas") {
        this.rust(this.terrainMesh);
        this.rust(this.roadMesh);
      }
      this.groundReady = true;
      if (world.id === "underwood") {
        const [mud, leaves] = await Promise.all([
          this.tex("/assets/ground/mud_diff.jpg", true),
          this.tex("/assets/ground/leaves_diff.jpg", true),
        ]);
        if (gen !== this.dressGen || this.world?.id !== world.id) return;
        this.mixForest(this.terrainMesh, mud, leaves);
        this.mixForest(this.roadMesh, mud, leaves);
      }
    } catch (err) {
      console.warn("ground textures", err);
    }
  }

  private rust(mesh: THREE.Mesh | null) {
    if (!mesh) return;
    const mat = mesh.material as THREE.MeshStandardMaterial;
    mat.onBeforeCompile = (shader) => {
      shader.fragmentShader = shader.fragmentShader.replace(
        "#include <map_fragment>",
        `#include <map_fragment>
         {
           float moss = diffuseColor.g - max(diffuseColor.r, diffuseColor.b);
           diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * vec3(1.15, 0.62, 0.45), clamp(moss * 8.0, 0.0, 1.0));
           diffuseColor.rgb *= vec3(1.22, 0.7, 0.5);
         }`,
      );
    };
    mat.customProgramCacheKey = () => "mars-rust";
    mat.needsUpdate = true;
  }

  private mixForest(mesh: THREE.Mesh | null, mud: THREE.Texture, leaves: THREE.Texture) {
    if (!mesh) return;
    const mat = mesh.material as THREE.MeshStandardMaterial;
    mat.onBeforeCompile = (shader) => {
      shader.uniforms.mudMap = { value: mud };
      shader.uniforms.leafMap = { value: leaves };
      shader.vertexShader = shader.vertexShader
        .replace("#include <common>", "#include <common>\nattribute float aMud;\nvarying float vMud;")
        .replace("#include <begin_vertex>", "#include <begin_vertex>\nvMud = aMud;");
      shader.fragmentShader = shader.fragmentShader
        .replace(
          "#include <common>",
          "#include <common>\nuniform sampler2D mudMap;\nuniform sampler2D leafMap;\nvarying float vMud;",
        )
        .replace(
          "#include <map_fragment>",
          `#include <map_fragment>
           {
             vec3 mudC = texture2D(mudMap, vMapUv * 0.7).rgb;
             vec3 leafC = texture2D(leafMap, vMapUv * 1.4).rgb;
             float n = fract(sin(dot(floor(vMapUv * 5.0), vec2(12.9898, 78.233))) * 43758.5453);
             diffuseColor.rgb = mix(diffuseColor.rgb, leafC, smoothstep(0.2, 0.85, n) * (1.0 - vMud) * 0.75);
             diffuseColor.rgb = mix(diffuseColor.rgb, mudC, clamp(vMud, 0.0, 1.0));
           }`,
        );
    };
    mat.customProgramCacheKey = () => "forest-mix";
    mat.needsUpdate = true;
  }

  private remember(root: THREE.Object3D) {
    root.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh) return;
      this.keepGeo.add(mesh.geometry);
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      for (const mat of mats) this.keepMat.add(mat);
    });
  }

  private baked(mesh: THREE.Mesh) {
    mesh.updateWorldMatrix(true, false);
    const geo = mesh.geometry.clone();
    geo.applyMatrix4(mesh.matrixWorld);
    geo.computeBoundingBox();
    const box = geo.boundingBox!;
    const size = new THREE.Vector3();
    const center = new THREE.Vector3();
    box.getSize(size);
    box.getCenter(center);
    const s = 1 / Math.max(size.x, size.y, size.z, 1e-4);
    geo.translate(-center.x, -box.min.y, -center.z);
    geo.scale(s, s, s);
    this.keepGeo.add(geo);
    return geo;
  }

  private vehicleKind(world: World) {
    if (world.id === "moon") return "lrv"; // space.ts makeLRV (procedural)
    if (world.id === "europa") return "europa_rover"; // space.ts makeEuropaRover (procedural)
    if (world.id === "titan") return "titan_rover"; // atmo.ts makeTitanRover (procedural)
    if (world.id === "venus") return "venus_rover"; // atmo.ts makeVenusRover (procedural)
    return world.id === "hellas" ? "rover" : world.id === "underwood" || world.id === "hillclimb" ? "truck" : "race";
  }

  private mountCars(world: World) {
    if (this.space && this.space.world === world) {
      this.space.mountCars();
      return;
    }
    if (this.atmo && this.atmo.world === world) {
      this.atmo.mountCars();
      return;
    }
    const kind = this.vehicleKind(world);
    const template = this.vehicleTemplates.get(kind);
    const fallback = kind === "truck" ? "suv" : kind;
    const all: { id: DriverId; paint: number }[] = [...DRIVERS.map((d) => ({ id: d.id, paint: d.paint }))];
    if (world.id === "hellas") for (const [id, paint] of this.extraCars) all.push({ id, paint });
    for (const d of all) {
      const prev = this.cars.get(d.id);
      if (prev) this.stage.remove(prev.group);
      const built =
        kind === "race" && this.raceLook === "f1_v1"
          ? makeF1(d.paint, this.circuitLook === "circuit_v2")
          : kind === "truck" && this.suvLook === "suv_v4" && this.vehicleTemplates.has("suv_v4")
          ? makeSuvV4(this.vehicleTemplates.get("suv_v4")!, d.paint, this.woodsLook === "woods_v3", this.suvV4Tex)
          : kind === "truck" && (this.suvLook === "suv_v2" || this.suvLook === "suv_v3")
            ? makeSuvV2(d.paint, this.suvLook === "suv_v3")
            : template
              ? this.fromTemplate(template, d.paint, kind === "rover" ? 0.12 : 0.62)
              : makeVehicle(d.paint, fallback);
      if (this.circuit && kind === "race") this.circuit.addContact(built.group);
      this.stage.add(built.group);
      built.group.visible = false;
      this.cars.set(d.id, built);
      if (!this.spin.has(d.id)) this.spin.set(d.id, 0);
    }
  }

  /** Mount a rover for every trace key the built-in drivers do not cover. */
  ensureCars(extra: { id: DriverId; paint: number }[]) {
    const fresh = extra.some((e) => !this.extraCars.has(e.id));
    for (const e of extra) this.extraCars.set(e.id, e.paint);
    if (fresh && this.world && this.ready) this.mountCars(this.world);
  }

  setHidden(ids: DriverId[]) {
    this.hidden = new Set(ids);
    this.updateCarVisibility();
  }

  private updateCarVisibility() {
    for (const [id, built] of this.cars) {
      built.group.visible = this.syncedCars.has(id) && this.placedCars.has(built.group) && !this.hidden.has(id);
    }
  }

  /** CSS-pixel position over the canvas of a point above a car (call after render). */
  project(x: number, y: number, z: number): { x: number; y: number; ok: boolean } {
    const v = new THREE.Vector3(x, y, z).project(this.camera);
    const el = this.renderer.domElement;
    const w = el.clientWidth || 1280;
    const h = el.clientHeight || 720;
    return { x: (v.x * 0.5 + 0.5) * w, y: (-v.y * 0.5 + 0.5) * h, ok: v.z > -1 && v.z < 1 };
  }

  private splitPackedWheels(root: THREE.Object3D) {
    const meshes: THREE.Mesh[] = [];
    root.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (mesh.isMesh && !/wheel/i.test(mesh.name)) meshes.push(mesh);
    });
    for (const mesh of meshes) {
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      const wheelMatIndex = mats.findIndex((m) => /wheel/i.test(m.name ?? ""));
      if (wheelMatIndex >= 0) this.carveWheels(mesh, wheelMatIndex);
    }
  }

  private carveWheels(mesh: THREE.Mesh, wheelMatIndex: number) {
    const geo = mesh.geometry;
    const index = geo.getIndex();
    const pos = geo.getAttribute("position");
    if (!index || !pos || !mesh.parent) return;
    const groups = geo.groups.length ? geo.groups.slice() : [{ start: 0, count: index.count, materialIndex: 0 }];
    const wheelGroup = groups.find((g) => g.materialIndex === wheelMatIndex);
    if (!wheelGroup) return;
    const triCount = Math.floor(wheelGroup.count / 3);
    const cents: { t: number; x: number; y: number; z: number }[] = [];
    for (let t = 0; t < triCount; t++) {
      const base = wheelGroup.start + t * 3;
      const i0 = index.getX(base);
      const i1 = index.getX(base + 1);
      const i2 = index.getX(base + 2);
      cents.push({
        t,
        x: (pos.getX(i0) + pos.getX(i1) + pos.getX(i2)) / 3,
        y: (pos.getY(i0) + pos.getY(i1) + pos.getY(i2)) / 3,
        z: (pos.getZ(i0) + pos.getZ(i1) + pos.getZ(i2)) / 3,
      });
    }
    const seeds: { x: number; y: number; z: number; n: number }[] = [];
    const reach = 0.45 * 0.45;
    for (const c of cents) {
      let hit: (typeof seeds)[number] | null = null;
      for (const s of seeds) {
        const dx = c.x - s.x;
        const dy = c.y - s.y;
        const dz = c.z - s.z;
        if (dx * dx + dy * dy + dz * dz < reach) {
          hit = s;
          break;
        }
      }
      if (!hit) seeds.push({ x: c.x, y: c.y, z: c.z, n: 1 });
      else {
        const n = hit.n + 1;
        hit.x = (hit.x * hit.n + c.x) / n;
        hit.y = (hit.y * hit.n + c.y) / n;
        hit.z = (hit.z * hit.n + c.z) / n;
        hit.n = n;
      }
    }
    const big = seeds.filter((s) => s.n > 80);
    if (big.length < 2) return;
    const owners = cents.map((c) => {
      let best = 0;
      let bestD = Infinity;
      for (let i = 0; i < big.length; i++) {
        const s = big[i]!;
        const d = (c.x - s.x) ** 2 + (c.y - s.y) ** 2 + (c.z - s.z) ** 2;
        if (d < bestD) {
          bestD = d;
          best = i;
        }
      }
      return best;
    });
    const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    const wheelMat = mats[wheelMatIndex]!;
    if (wheelMat instanceof THREE.MeshStandardMaterial) {
      wheelMat.metalness = 0.35;
      wheelMat.roughness = 0.62;
    }
    const attrNames = ["position", "normal", "uv"] as const;
    for (let w = 0; w < big.length; w++) {
      const tris = cents.filter((_, i) => owners[i] === w);
      const count = tris.length * 3;
      if (!count) continue;
      const wheelGeo = new THREE.BufferGeometry();
      for (const name of attrNames) {
        const src = geo.getAttribute(name);
        if (!src) continue;
        const data = new Float32Array(count * src.itemSize);
        let o = 0;
        for (const tri of tris) {
          const base = wheelGroup.start + tri.t * 3;
          for (let k = 0; k < 3; k++) {
            const vi = index.getX(base + k);
            for (let c = 0; c < src.itemSize; c++) data[o++] = src.getComponent(vi, c);
          }
        }
        wheelGeo.setAttribute(name, new THREE.BufferAttribute(data, src.itemSize));
      }
      wheelGeo.computeBoundingBox();
      const box = wheelGeo.boundingBox!;
      const center = box.getCenter(new THREE.Vector3());
      wheelGeo.translate(-center.x, -center.y, -center.z);
      const wheel = new THREE.Mesh(wheelGeo, wheelMat);
      wheel.name = "wheel";
      wheel.castShadow = true;
      center.applyMatrix4(mesh.matrix);
      wheel.position.copy(center);
      wheel.quaternion.copy(mesh.quaternion);
      wheel.scale.copy(mesh.scale);
      mesh.parent.add(wheel);
      this.keepGeo.add(wheelGeo);
    }
    const kept: number[] = [];
    geo.clearGroups();
    for (const g of groups) {
      if (g.materialIndex === wheelMatIndex) continue;
      const start = kept.length;
      for (let i = 0; i < g.count; i++) kept.push(index.getX(g.start + i));
      geo.addGroup(start, g.count, g.materialIndex);
    }
    geo.setIndex(kept);
  }

  private prepareVehicle(scene: THREE.Group, target: number) {
    scene.rotation.y = Math.PI;
    scene.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(scene);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    const s = target / Math.max(size.x, size.z, 0.01);
    const holder = new THREE.Group();
    scene.scale.setScalar(s);
    scene.position.set(-center.x * s, -box.min.y * s, -center.z * s);
    holder.add(scene);
    holder.updateMatrixWorld(true);
    this.splitPackedWheels(scene);
    const wheels: THREE.Object3D[] = [];
    scene.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh && /wheel/i.test(obj.name)) wheels.push(obj);
    });
    for (const wheel of wheels) {
      const wp = new THREE.Vector3();
      const ws = new THREE.Vector3();
      wheel.getWorldPosition(wp);
      wheel.getWorldScale(ws);
      holder.worldToLocal(wp);
      const pivot = new THREE.Group();
      pivot.name = wheel.name;
      pivot.position.copy(wp);
      wheel.parent?.remove(wheel);
      wheel.position.set(0, 0, 0);
      wheel.rotation.set(0, 0, 0);
      wheel.scale.copy(ws);
      pivot.add(wheel);
      holder.add(pivot);
    }
    holder.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (mesh.isMesh) this.keepGeo.add(mesh.geometry);
    });
    return holder;
  }

  private fromTemplate(template: THREE.Group, paint: number, tintAmount = 0.62) {
    const group = template.clone(true);
    const tint = new THREE.Color(paint);
    group.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh || /wheel/i.test(mesh.name)) return;
      const src = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      const next = src.map((mat) => {
        const copy = mat.clone();
        if (copy instanceof THREE.MeshStandardMaterial) copy.color.lerp(tint, tintAmount);
        return copy;
      });
      mesh.material = next.length === 1 ? next[0]! : next;
    });
    const wheels: THREE.Mesh[] = [];
    const steered: THREE.Group[] = [];
    group.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (mesh.isMesh && /wheel/i.test(mesh.name)) wheels.push(mesh);
      if (obj.type === "Group" && /front/i.test(obj.name)) steered.push(obj as THREE.Group);
    });
    const lampMat = new THREE.MeshStandardMaterial({ color: 0x2a1210, emissive: 0x000000 });
    return { group, wheels, steered, lampMat, brakeMats: [] as THREE.MeshStandardMaterial[] };
  }

  private preloadAssets() {
    const loader = new GLTFLoader();
    const fail = (label: string) => (err: unknown) => {
      console.error(label, err);
      (window as unknown as { __assetError?: string }).__assetError = label + " " + String(err);
    };
    void loader.loadAsync("/assets/scenery/moon_rock_01/moon_rock_01_1k.gltf").then((gltf) => {
      const mesh = gltf.scene.getObjectByName("moon_rock_01_LOD2") as THREE.Mesh | undefined;
      if (!mesh?.isMesh) return;
      this.remember(gltf.scene);
      this.rockGeo = this.baked(mesh);
      this.rockMat = mesh.material as THREE.Material;
      this.applyLibrary();
    }).catch(fail("rock"));
    void loader.loadAsync("/assets/scenery/shrub_02/shrub_02_1k.gltf").then((gltf) => {
      const mesh = gltf.scene.getObjectByName("shrub_02_a") as THREE.Mesh | undefined;
      if (!mesh?.isMesh) return;
      this.remember(gltf.scene);
      this.shrubGeo = this.baked(mesh);
      this.shrubMat = mesh.material as THREE.Material;
      this.applyLibrary();
    }).catch(fail("shrub"));
    void loader.loadAsync("/assets/scenery/fern_02/fern_02_1k.gltf").then((gltf) => {
      const mesh = gltf.scene.getObjectByName("fern_02_a") as THREE.Mesh | undefined;
      if (!mesh?.isMesh) return;
      this.remember(gltf.scene);
      this.fernGeo = this.baked(mesh);
      this.fernMat = mesh.material as THREE.Material;
      this.applyLibrary();
    }).catch(fail("fern"));
    const scanned: [string, string, "hill" | "pebble" | "bush"][] = [
      ["/assets/scenery/rock_face_01/rock_face_01_1k.gltf", "rock_face_01", "hill"],
      ["/assets/scenery/rock_07/rock_07_1k.gltf", "rock_07", "pebble"],
      ["/assets/scenery/shrub_03/shrub_03_1k.gltf", "shrub_03_a", "bush"],
    ];
    for (const [url, node, slot] of scanned) {
      void loader.loadAsync(url).then((gltf) => {
        const mesh = gltf.scene.getObjectByName(node) as THREE.Mesh | undefined;
        if (!mesh?.isMesh) return;
        this.remember(gltf.scene);
        const geo = this.baked(mesh);
        const mat = mesh.material as THREE.Material;
        if (slot === "hill") {
          this.hillGeo = geo;
          this.hillMat = mat;
        } else if (slot === "pebble") {
          this.pebbleGeo = geo;
          this.pebbleMat = mat;
        } else {
          this.bushGeo = geo;
          this.bushMat = mat;
        }
        this.applyLibrary();
      }).catch(fail(slot));
    }
    const cars: [string, string, number][] = [
      ["rover", "/assets/cars/curiosity.glb", 3.1],
      ["truck", "/assets/cars/truck.glb", 4.4],
      ["race", "/assets/cars/race.glb", 4.6],
    ];
    if (this.suvLook === "suv_v4")
      void Promise.all([loader.loadAsync(SUV_V4_URL), loadSuvV4Tex()]).then(([gltf, tex]) => {
        this.suvV4Tex = tex;
        this.vehicleTemplates.set("suv_v4", gltf.scene);
        if (this.world && this.vehicleKind(this.world) === "truck") this.mountCars(this.world);
      }).catch(fail("suv_v4"));
    for (const [kind, url, length] of cars) {
      void loader.loadAsync(url).then((gltf) => {
        this.vehicleTemplates.set(kind, this.prepareVehicle(gltf.scene, length));
        if (this.world && this.vehicleKind(this.world) === kind) this.mountCars(this.world);
      }).catch(fail(kind));
    }
  }

  private addHills(world: World) {
    const geo = this.pebbleGeo;
    const mat = this.pebbleMat;
    if (!geo || !mat) return;
    let cx = 0;
    let cz = 0;
    for (const s of world.samples) {
      cx += s.x;
      cz += s.z;
    }
    cx /= world.samples.length;
    cz /= world.samples.length;
    let far = 0;
    for (const s of world.samples) far = Math.max(far, Math.hypot(s.x - cx, s.z - cz));
    const rng = mulberry32(3);
    const places: { x: number; y: number; z: number; s: number; ry: number; flat?: number; wide?: number; deep?: number }[] = [];
    for (let i = 0; i < 7; i++) {
      const size = 12 + rng() * 10;
      const dist = far + world.halfWidth + 18 + size * 0.65;
      const ang = (i / 7) * Math.PI * 2 + rng() * 0.3;
      const x = cx + Math.cos(ang) * dist;
      const z = cz + Math.sin(ang) * dist;
      const y = heightAt(world, x, z);
      for (let k = 0; k < 4; k++) {
        const spin = rng() * Math.PI * 2;
        const rad = k === 0 ? 0 : size * (0.22 + rng() * 0.2);
        places.push({
          x: x + Math.cos(spin) * rad,
          z: z + Math.sin(spin) * rad,
          y: y - size * 0.32,
          s: size * (k === 0 ? 1 : 0.62 + rng() * 0.28),
          ry: rng() * 6,
          flat: 0.8 + rng() * 0.35,
          wide: 0.85 + rng() * 0.4,
          deep: 0.85 + rng() * 0.4,
        });
      }
    }
    this.scatter("photo-hill", geo, mat, places);
  }

  private scatter(
    name: string,
    geo: THREE.BufferGeometry,
    mat: THREE.Material,
    places: { x: number; y: number; z: number; s: number; ry: number; flat?: number; wide?: number; deep?: number; tint?: number }[],
  ) {
    if (!places.length) return;
    const mesh = new THREE.InstancedMesh(geo, mat, places.length);
    mesh.name = name;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    const dummy = new THREE.Object3D();
    const color = new THREE.Color();
    places.forEach((p, i) => {
      dummy.position.set(p.x, p.y, p.z);
      dummy.rotation.set(0, p.ry, 0);
      dummy.scale.set(p.s * (p.wide ?? 1), p.s * (p.flat ?? 1), p.s * (p.deep ?? 1));
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
      color.setHex(p.tint ?? 0xffffff);
      mesh.setColorAt(i, color);
    });
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    this.stage.add(mesh);
  }

  private applyLibrary() {
    const world = this.world;
    if (!world) return;
    if (this.atmo) {
      this.atmo.addRocks();
      return;
    }
    if (this.space) {
      this.space.addRocks();
      (window as unknown as { __assets?: unknown }).__assets = { rock: Boolean(this.rockGeo), shrub: Boolean(this.shrubGeo), fern: Boolean(this.fernGeo), world: world.id };
      return;
    }
    const drop: THREE.Object3D[] = [];
    if (this.rockGeo) {
      this.stage.traverse((obj) => {
        if (obj.name === "stand-stone" || obj.name === "photo-stone" || obj.name === "photo-hill") drop.push(obj);
      });
    }
    if (this.hillGeo) {
      this.stage.traverse((obj) => {
        if (obj.name === "photo-hill") drop.push(obj);
      });
    }
    if ((this.shrubGeo || this.bushGeo) && world.trees) {
      this.stage.traverse((obj) => {
        if (obj.name === "photo-plant" || obj.name === "photo-bush") drop.push(obj);
      });
    }
    for (const obj of drop) {
      obj.parent?.remove(obj);
      const mesh = obj as THREE.Mesh;
      if (mesh.geometry && !this.keepGeo.has(mesh.geometry)) mesh.geometry.dispose?.();
    }
    if (world.id === "hellas") this.addHills(world);
    const stoneGeo = world.id === "underwood" && this.pebbleGeo ? this.pebbleGeo : this.rockGeo;
    const stoneMat = world.id === "underwood" && this.pebbleMat ? this.pebbleMat : this.rockMat;
    if (stoneGeo && stoneMat) {
      const stones = world.hazards.filter((h) => h.kind === "stone");
      const places = stones.map((h) => ({
        x: h.x,
        y: heightAt(world, h.x, h.z),
        z: h.z,
        s: world.id === "underwood" ? h.radius * 2.4 : h.radius * 2,
        flat: world.id === "underwood" ? 0.85 : 0.65,
        ry: h.x * 0.7,
      }));
      if (world.id === "hellas" && this.pebbleGeo && this.pebbleMat) {
        const rng = mulberry32(19);
        const rocks: { x: number; y: number; z: number; s: number; ry: number; flat?: number; wide?: number; deep?: number }[] = [];
        for (let i = 0; i < 80; i++) {
          const s = world.samples[Math.floor(rng() * world.samples.length)]!;
          const side = rng() < 0.5 ? -1 : 1;
          const lat = side * (world.halfWidth + 2 + rng() * 22);
          const x = s.x + s.lx * lat + s.tx * (rng() - 0.5) * 4;
          const z = s.z + s.lz * lat + s.tz * (rng() - 0.5) * 4;
          if (projectGeom(world, x, z).dist < world.halfWidth + 1.6) continue;
          const scale = 0.7 + rng() * 1.8;
          rocks.push({
            x,
            y: heightAt(world, x, z) - scale * 0.3,
            z,
            s: scale,
            ry: rng() * 6,
            flat: 0.75 + rng() * 0.4,
            wide: 0.85 + rng() * 0.4,
            deep: 0.85 + rng() * 0.4,
          });
        }
        this.scatter("photo-stone", this.pebbleGeo, this.pebbleMat, rocks);
      }
      this.scatter("photo-stone", stoneGeo, stoneMat, places);
    }
    if (this.woodsV2(world)) this.woods?.addPlants();
    else if (world.trees && ((this.bushGeo && this.bushMat) || (this.shrubGeo && this.shrubMat))) {
      const geo = this.bushGeo ?? this.shrubGeo!;
      const mat = this.bushMat ?? this.shrubMat!;
      const rng = mulberry32(5);
      const plants: { x: number; y: number; z: number; s: number; ry: number }[] = [];
      for (const h of world.hazards) {
        if (h.kind !== "bush") continue;
        plants.push({ x: h.x, y: heightAt(world, h.x, h.z), z: h.z, s: 0.85 + (h.x % 0.3), ry: h.z });
      }
      for (let i = 0; i < 500 && plants.length < 80; i++) {
        const s = world.samples[Math.floor(rng() * world.samples.length)]!;
        const side = rng() < 0.5 ? -1 : 1;
        const lat = side * (world.halfWidth + 1.5 + rng() * 8);
        const x = s.x + s.lx * lat;
        const z = s.z + s.lz * lat;
        const q = projectGeom(world, x, z);
        if (q.dist < world.halfWidth + 1.3) continue;
        plants.push({ x, y: heightAt(world, x, z), z, s: 0.7 + rng() * 0.7, ry: rng() * 6 });
      }
      this.scatter("photo-bush", geo, mat, plants);
      if (this.fernGeo && this.fernMat) {
        const ferns: { x: number; y: number; z: number; s: number; ry: number }[] = [];
        for (let i = 0; i < 400 && ferns.length < 40; i++) {
          const s = world.samples[Math.floor(rng() * world.samples.length)]!;
          const side = rng() < 0.5 ? -1 : 1;
          const lat = side * (world.halfWidth + 1.1 + rng() * 5);
          const x = s.x + s.lx * lat;
          const z = s.z + s.lz * lat;
          if (projectGeom(world, x, z).dist < world.halfWidth + 0.8) continue;
          ferns.push({ x, y: heightAt(world, x, z), z, s: 0.55 + rng() * 0.45, ry: rng() * 6 });
        }
        this.scatter("photo-plant", this.fernGeo, this.fernMat, ferns);
      }
    }
    (window as unknown as { __assets?: unknown }).__assets = {
      rock: Boolean(this.rockGeo),
      shrub: Boolean(this.shrubGeo),
      fern: Boolean(this.fernGeo),
      world: world.id,
    };
  }

  private clearStage() {
    const dump: THREE.Object3D[] = [];
    this.stage.traverse((obj) => dump.push(obj));
    for (const obj of dump) {
      const mesh = obj as THREE.Mesh;
      const mat = mesh.material;
      const dropMat = (m: THREE.Material) => {
        if (!this.keepMat.has(m)) m.dispose();
      };
      if (mesh.geometry && !this.keepGeo.has(mesh.geometry)) mesh.geometry.dispose?.();
      if (Array.isArray(mat)) mat.forEach(dropMat);
      else if (mat) dropMat(mat);
    }
    this.stage.clear();
    if (this.dome) {
      for (const child of this.dome.children) {
        const m = child as THREE.Mesh;
        m.geometry?.dispose();
        (m.material as THREE.Material | undefined)?.dispose();
      }
      this.dome.geometry.dispose();
      (this.dome.material as THREE.Material).dispose();
      this.scene.remove(this.dome);
      this.dome = null;
    }
    this.skyReady = false;
  }
}

