// @ts-nocheck
/**
 * Underwood "woods_v2" look (viewer only; `?woodslook=woods_v2`, default stays "default" = the original look, which
 * renders exactly as before). Everything here is visual: no geometry the physics reads (worlds.ts heightAt, hazards,
 * ground types, plant.ts) is touched. What it draws:
 *  - forest floor (quilted needle litter + moss + stony patches) on the terrain and the corridor verge;
 *  - the track: muddy / stony detail photo sets at native scale under a 12 m x 24 m macro atlas (wandering wheel ruts,
 *    berms, puddle basins); puddles flood further in the physics mud zones (ground 1), the physics fords (ground 2)
 *    get a river-stone bed and a water film;
 *  - a stream that crosses the road exactly at the two physics fords and is visual-only everywhere off the road;
 *  - conifer impostors (Poly Haven fir_sapling_medium baked to 4-view cards) in three layers (tall trunk + crown,
 *    young firs, saplings), bark trunks, ferns / shrubs, fallen logs, stumps, dead branches, mossy rocks;
 *  - the Niederwihl Forest HDRI as dome (far tree line, hazed to the fog colour) and as the image-based light probe,
 *    overcast sun, forest fog.
 * Visual-only solids (logs, stumps, rocks, trees) sit past halfWidth + 1.6 m, beyond the physics wall (1.4 m), so
 * nothing solid-looking appears on ground the rover can drive; nothing encodes the centreline.
 * Assets and licences: public/assets/woods/ASSETS.md. Build: scripts/woods/woods_assets.py, scripts/woods/bake.mjs.
 */
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { heightAt, projectGeom, type World } from "./worlds";

export type WoodsLook = "default" | "woods_v2";
export const WOODS_LOOK_DEFAULT: WoodsLook = "default";

export function readWoodsLook(): WoodsLook {
  try {
    const q = new URLSearchParams(window.location.search).get("woodslook");
    if (q === "default" || q === "woods_v2") return q;
  } catch {
    /* no window (node) */
  }
  return WOODS_LOOK_DEFAULT;
}

const A = "/assets/woods";
export const WOODS_V2 = {
  fog: [0.6441, 0.6416, 0.5795] as [number, number, number], // woods.json sky.fog (display values)
  fogDensity: 0.017,
  exposure: 0.95,
  sun: { color: "#fff0dc", intensity: 2.1 },
  hemi: { sky: "#cfd6d2", ground: "#3a3020", intensity: 0.55 },
  envIntensity: 0.35, // ground only: the bright overcast probe otherwise washes the floor out at grazing angles
  floorTile: 3.0,
  sets: { mud: 2.25, stone: 2.0, bed: 2.9, moss: 1.3 },
  track: { width: 12, length: 24 },
};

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

// value noise, identical in JS and GLSL (patch masks drive both the shader and the prop placement)
function hash2(x: number, y: number) {
  const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453;
  return s - Math.floor(s);
}
function vnoise(x: number, y: number) {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const a = hash2(ix, iy);
  const b = hash2(ix + 1, iy);
  const c = hash2(ix, iy + 1);
  const d = hash2(ix + 1, iy + 1);
  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
}
/** Stony-patch mask on the forest floor (0..1), same formula as GLSL stoneMask(). */
function stoneMask(x: number, z: number) {
  const n = vnoise(x * 0.045 + 17.0, z * 0.045 - 5.0) * 0.75 + vnoise(x * 0.19, z * 0.19) * 0.25;
  return Math.min(1, Math.max(0, (n - 0.66) / 0.08));
}
const GLSL_NOISE = `
  float wHash(vec2 p) { return fract(sin(p.x * 127.1 + p.y * 311.7) * 43758.5453); }
  float wNoise(vec2 p) {
    vec2 i = floor(p); vec2 f = fract(p); vec2 u = f * f * (3.0 - 2.0 * f);
    float a = wHash(i), b = wHash(i + vec2(1.0, 0.0)), c = wHash(i + vec2(0.0, 1.0)), d = wHash(i + vec2(1.0, 1.0));
    return a + (b - a) * u.x + (c - a) * u.y + (a - b - c + d) * u.x * u.y;
  }
  float stoneMask(vec2 w) {
    float n = wNoise(w * 0.045 + vec2(17.0, -5.0)) * 0.75 + wNoise(w * 0.19) * 0.25;
    return clamp((n - 0.66) / 0.08, 0.0, 1.0);
  }
  vec3 blendN(vec3 a, vec3 b) { return normalize(vec3(a.xy + b.xy, a.z * b.z)); }
  vec3 unpackN(vec4 t) { return t.xyz * 2.0 - 1.0; }
`;

/** Shared floor shading (terrain + corridor verge): needle litter at two scales (anti-tiling), moss, stony patches. */
const GLSL_FLOOR = `
  void woodsFloor(vec2 w, out vec3 col, out vec3 nrm, out float rough) {
    float n1 = wNoise(w * 0.06);
    float n2 = wNoise(w * 0.23 + 3.1);
    vec2 r = mat2(0.8, -0.6, 0.6, 0.8) * w;
    vec4 fa = texture2D(floorMap, w / floorTile);
    vec4 fb = texture2D(floorMap, r / (floorTile * 2.37) + 0.31);
    float ab = smoothstep(0.3, 0.7, wNoise(w * 0.11 + 9.0));
    col = mix(fa.rgb, fb.rgb, ab * 0.6);
    nrm = normalize(mix(unpackN(texture2D(floorNor, w / floorTile)), unpackN(texture2D(floorNor, r / (floorTile * 2.37) + 0.31)), ab * 0.6));
    rough = mix(texture2D(floorRough, w / floorTile).g, 0.92, 0.3);
    float mw = smoothstep(0.38, 0.62, n1 * 0.7 + n2 * 0.3);
    col = mix(col, texture2D(mossMap, w / mossTile).rgb * vec3(0.85, 1.0, 0.8), mw * 0.85);
    nrm = normalize(mix(nrm, unpackN(texture2D(mossNor, w / mossTile)), mw * 0.85));
    float sw = stoneMask(w);
    col = mix(col, texture2D(stoneMap, w / stoneTile).rgb * vec3(0.9, 0.92, 0.9), sw);
    nrm = normalize(mix(nrm, unpackN(texture2D(stoneNor, w / stoneTile)), sw));
    rough = mix(rough, texture2D(stoneRough, w / stoneTile).g, sw);
    col *= 0.82 + 0.3 * n2;
    // shaded floor under a closed canopy: darker and less saturated than the open-sky scans
    col = mix(vec3(dot(col, vec3(0.3, 0.55, 0.15))), col, 0.85) * vec3(0.44, 0.45, 0.38);
  }
`;

type Place = { x: number; y: number; z: number; s: number; ry: number; flat?: number; wide?: number; deep?: number; tint?: number };

export class WoodsV2 {
  private readonly v: any;
  private readonly world: World;
  private stream: { x: number; z: number; hw: number; ford: boolean }[][] = [];
  private envDone = false;
  private envP: Promise<void> = Promise.resolve();
  private skyDone = false;
  private groundDone = false;
  private modelsDone = false;
  private plantsDone = false;
  private gone = false;

  constructor(view: any, world: World) {
    this.v = view;
    this.world = world;
  }

  dispose() {
    this.gone = true;
  }

  ready() {
    return this.envDone && this.skyDone && this.groundDone && this.modelsDone && this.plantsDone;
  }

  /** Synchronous part of setWorld: lights, fog, dome, stream, trees. */
  build() {
    const v = this.v;
    const fog = new THREE.Color().setRGB(WOODS_V2.fog[0], WOODS_V2.fog[1], WOODS_V2.fog[2], THREE.LinearSRGBColorSpace);
    v.scene.background = fog.clone();
    v.scene.fog = new THREE.FogExp2(fog, WOODS_V2.fogDensity);
    v.renderer.toneMappingExposure = WOODS_V2.exposure;
    v.sun.color.set(WOODS_V2.sun.color);
    v.sun.intensity = WOODS_V2.sun.intensity;
    v.hemi.color.set(WOODS_V2.hemi.sky);
    v.hemi.groundColor.set(WOODS_V2.hemi.ground);
    v.hemi.intensity = WOODS_V2.hemi.intensity;
    this.loadSky();
    this.loadEnv();
    this.traceStreams();
    this.addStreams();
    this.addTrees();
    this.loadModels();
    this.addPlants();
  }

  private stale() {
    return this.gone || this.v.world !== this.world;
  }

  // ------------------------------------------------------------------------------------------------------------ sky
  private loadSky() {
    const dome = this.v.dome;
    void this.v
      .skyTex(`${A}/sky/woods_sky.jpg`)
      .then((t: THREE.Texture) => {
        if (this.stale() || this.v.dome !== dome) return;
        const m = dome.material as THREE.ShaderMaterial;
        m.uniforms.skyMap.value = t;
        m.uniforms.useSky.value = 1;
        m.uniforms.azOff.value = 0;
        this.skyDone = true;
      })
      .catch((e: unknown) => console.warn("woods sky", e));
  }

  private loadEnv() {
    const v = this.v;
    const apply = (env: THREE.Texture) => {
      if (this.stale()) return;
      v.scene.environment = env;
      this.envDone = true;
    };
    if (v.woodsEnv) return apply(v.woodsEnv);
    this.envP = new THREE.TextureLoader()
      .loadAsync(`${A}/sky/woods_env.jpg`)
      .then((t) => {
        t.mapping = THREE.EquirectangularReflectionMapping;
        t.colorSpace = THREE.SRGBColorSpace;
        v.woodsEnv = v.pmrem.fromEquirectangular(t).texture;
        t.dispose();
        apply(v.woodsEnv);
      })
      .catch((e: unknown) => console.warn("woods env", e));
  }

  // --------------------------------------------------------------------------------------------------------- ground
  /** Replaces dress() for this look: terrain = forest floor, corridor = track atlas + detail sets + verge + fords. */
  async dress(gen: number) {
    const v = this.v;
    const t = (p: string, c: boolean) => v.tex(`${A}/ground/${p}`, c);
    const [fd, fn, fr, md, mn, mr, sd, sn, sr, od, on, bd, bn, tn, tm, tt] = await Promise.all([
      t("floor_diff.jpg", true), t("floor_nor.jpg", false), t("floor_rough.jpg", false),
      t("mud_diff.jpg", true), t("mud_nor.jpg", false), t("mud_rough.jpg", false),
      t("stone_diff.jpg", true), t("stone_nor.jpg", false), t("stone_rough.jpg", false),
      t("moss_diff.jpg", true), t("moss_nor.jpg", false),
      t("bed_diff.jpg", true), t("bed_nor.jpg", false),
      t("track_nor.jpg", false), t("track_mask.jpg", false), t("track_tint.jpg", false),
    ]);
    await this.envP;
    if (gen !== v.dressGen || this.stale()) return;
    const W = WOODS_V2;
    const common = {
      floorMap: { value: fd }, floorNor: { value: fn }, floorRough: { value: fr }, floorTile: { value: W.floorTile },
      mossMap: { value: od }, mossNor: { value: on }, mossTile: { value: W.sets.moss },
      stoneMap: { value: sd }, stoneNor: { value: sn }, stoneRough: { value: sr }, stoneTile: { value: W.sets.stone },
    };
    const head = `
      uniform sampler2D floorMap; uniform sampler2D floorNor; uniform sampler2D floorRough; uniform float floorTile;
      uniform sampler2D mossMap; uniform sampler2D mossNor; uniform float mossTile;
      uniform sampler2D stoneMap; uniform sampler2D stoneNor; uniform sampler2D stoneRough; uniform float stoneTile;
      varying vec2 vWXZ;
      ${GLSL_NOISE}
      ${GLSL_FLOOR}
    `;
    const prep = (mesh: THREE.Mesh | null) => {
      if (!mesh) return null;
      const mat = mesh.material as THREE.MeshStandardMaterial;
      mat.map = fd; // enables vMapUv / USE_MAP (sampled by the custom code instead)
      mat.normalMap = fn; // enables tbn (derivative frame of the world-xz uv)
      mat.roughnessMap = fr;
      mat.roughness = 1;
      mat.metalness = 0;
      mat.color.setRGB(1, 1, 1);
      mat.envMap = v.scene.environment; // explicit, so envMapIntensity applies (null envMap = scene intensity)
      mat.envMapIntensity = W.envIntensity;
      return mat;
    };
    const vtx = (shader: any, extra = "", body = "") => {
      shader.vertexShader = shader.vertexShader
        .replace("#include <common>", `#include <common>\nvarying vec2 vWXZ;\n${extra}`)
        .replace("#include <begin_vertex>", `#include <begin_vertex>\nvWXZ = (modelMatrix * vec4(position, 1.0)).xz;\n${body}`);
    };
    // terrain: forest floor only
    const tmat = prep(v.terrainMesh);
    if (tmat) {
      tmat.onBeforeCompile = (shader: any) => {
        Object.assign(shader.uniforms, common);
        vtx(shader);
        shader.fragmentShader = shader.fragmentShader
          .replace("#include <common>", `#include <common>\n${head}\nvec3 wN; float wR;`)
          .replace("#include <map_fragment>", `{ vec3 c; woodsFloor(vWXZ, c, wN, wR); diffuseColor.rgb *= c; }`)
          .replace("#include <roughnessmap_fragment>", `float roughnessFactor = wR;`)
          .replace("#include <normal_fragment_maps>", `normal = normalize(tbn * wN);`);
      };
      tmat.customProgramCacheKey = () => "woods-v2-floor";
      tmat.needsUpdate = true;
    }
    // corridor: track + verge + fords
    const road = v.roadMesh as THREE.Mesh | null;
    if (road) {
      this.trackAttributes(road);
      const cmat = prep(road)!;
      const L = this.world.length / Math.max(1, Math.round(this.world.length / W.track.length));
      cmat.onBeforeCompile = (shader: any) => {
        Object.assign(shader.uniforms, common, {
          mudMap: { value: md }, mudNor: { value: mn }, mudRough: { value: mr }, mudTile: { value: W.sets.mud },
          bedMap: { value: bd }, bedNor: { value: bn }, bedTile: { value: W.sets.bed },
          trackNor: { value: tn }, trackMask: { value: tm }, trackTint: { value: tt },
          trackW: { value: W.track.width }, trackL: { value: L }, halfW: { value: this.world.halfWidth },
        });
        vtx(
          shader,
          "attribute vec4 aTrack;\nattribute float aMud;\nvarying vec4 vTrack;\nvarying float vMudW;",
          "vTrack = aTrack;\nvMudW = aMud;",
        );
        shader.fragmentShader = shader.fragmentShader
          .replace(
            "#include <common>",
            `#include <common>
             ${head}
             uniform sampler2D mudMap; uniform sampler2D mudNor; uniform sampler2D mudRough; uniform float mudTile;
             uniform sampler2D bedMap; uniform sampler2D bedNor; uniform float bedTile;
             uniform sampler2D trackNor; uniform sampler2D trackMask; uniform sampler2D trackTint;
             uniform float trackW; uniform float trackL; uniform float halfW;
             varying vec4 vTrack; varying float vMudW;
             vec3 wN; float wR;`,
          )
          .replace(
            "#include <map_fragment>",
            `{
               vec2 w = vWXZ;
               float lat = vTrack.x;
               vec2 tuv = vec2(clamp(lat / trackW + 0.5, 0.002, 0.998), vTrack.y / trackL);
               vec4 mk = texture2D(trackMask, tuv);
               vec3 tint = texture2D(trackTint, tuv).rgb * 2.0;
               vec3 tn = unpackN(texture2D(trackNor, tuv));
               // macro normal: atlas tangent frame (lateral, along) -> world-xz uv frame
               vec2 L2 = vTrack.zw; vec2 T2 = vec2(-L2.y, L2.x);
               tn = normalize(vec3(tn.x * L2 + tn.y * T2, tn.z));
               float mudW = smoothstep(0.35, 1.0, vMudW + (wNoise(w * 0.35) - 0.5) * 0.5);
               float fordW = 1.0 - smoothstep(0.0, 0.14, abs(vMudW - 0.45));
               float n3 = wNoise(w * 0.13 + 5.0);
               // detail sets
               vec3 mudC = texture2D(mudMap, w / mudTile).rgb;
               vec3 mudN = unpackN(texture2D(mudNor, w / mudTile));
               float mudR = texture2D(mudRough, w / mudTile).g;
               vec3 stC = texture2D(stoneMap, w / stoneTile).rgb;
               vec3 stN = unpackN(texture2D(stoneNor, w / stoneTile));
               float dryMix = smoothstep(0.35, 0.65, wNoise(w * 0.09 + 2.0)) * 0.55 + 0.2;
               vec3 dryC = mix(stC * vec3(0.95, 0.9, 0.85), mudC * 1.25, dryMix);
               vec3 dryN = normalize(mix(stN, mudN, dryMix));
               vec3 bedC = texture2D(bedMap, w / bedTile).rgb * 0.7;
               vec3 bedN = unpackN(texture2D(bedNor, w / bedTile));
               vec3 col = mix(dryC, mudC * 0.85, mudW);
               vec3 dn = normalize(mix(dryN, mudN, mudW));
               float rgh = mix(mix(0.9, mudR, 0.5), mudR * 0.8, mudW);
               col *= tint;
               float rut = mk.g;
               col *= mix(1.0, 0.72, rut * (0.35 + 0.65 * mudW));
               // puddles: flood the basin map to a threshold (lower = more water in the mud zones)
               float thr = mix(0.78, 0.42, mudW) + (n3 - 0.5) * 0.25;
               float water = smoothstep(thr, thr + 0.07, mk.r);
               float wet = max(rut * (0.25 + 0.5 * mudW), smoothstep(thr - 0.2, thr, mk.r) * 0.6);
               // fords: river-stone bed, everything wet, water over the low middle
               col = mix(col, bedC, fordW * 0.75);
               dn = normalize(mix(dn, bedN, fordW * 0.75));
               wet = max(wet, fordW);
               water = max(water, fordW * smoothstep(halfW + 0.4, halfW - 1.2, abs(lat)) * 0.85);
               col *= mix(1.0, 0.62, wet);
               rgh = mix(rgh, 0.35, wet);
               col = mix(col, vec3(0.11, 0.095, 0.07), water * 0.8);
               rgh = mix(rgh, 0.05, water);
               dn = normalize(mix(blendN(tn, dn), vec3(0.0, 0.0, 1.0), water * 0.9));
               // verge: the forest floor creeps in from the road edge, then takes over
               vec3 fc; vec3 fnrm; float fr;
               woodsFloor(w, fc, fnrm, fr);
               float verge = max(mk.b, smoothstep(halfW + 0.2, halfW + 1.4, abs(lat)));
               verge = max(verge * (1.0 - fordW * 0.6), step(trackW * 0.5 - 0.05, abs(lat)));
               col = mix(col, fc, verge);
               wN = normalize(mix(dn, fnrm, verge));
               wR = mix(rgh, fr, verge);
               diffuseColor.rgb *= col;
             }`,
          )
          .replace("#include <roughnessmap_fragment>", `float roughnessFactor = wR;`)
          .replace("#include <normal_fragment_maps>", `normal = normalize(tbn * wN);`);
      };
      cmat.customProgramCacheKey = () => "woods-v2-track";
      cmat.needsUpdate = true;
    }
    v.groundReady = true;
    this.groundDone = true;
  }

  /**
   * aTrack = (lateral m, distance along the loop m, lateral unit x, z) per corridor vertex. The corridor is built as
   * `rows` stations x `cols` columns from -reach..+reach; the closing triangles (last row -> row 0) are re-pointed
   * at a duplicate of row 0 carrying s = length so the along-road coordinate does not jump back to 0.
   */
  private trackAttributes(mesh: THREE.Mesh) {
    const w = this.world;
    const geo = mesh.geometry as THREE.BufferGeometry;
    if (geo.getAttribute("aTrack")) return;
    const reach = w.halfWidth + w.shoulder + 8;
    const cols = Math.max(2, Math.round((reach * 2) / 1.05) + 1);
    const pos = geo.getAttribute("position") as THREE.BufferAttribute;
    const rows = pos.count / cols;
    const names = Object.keys(geo.attributes);
    const grown: Record<string, Float32Array> = {};
    for (const n of names) {
      const a = geo.getAttribute(n) as THREE.BufferAttribute;
      const arr = new Float32Array((rows + 1) * cols * a.itemSize);
      arr.set(a.array as Float32Array);
      arr.set((a.array as Float32Array).subarray(0, cols * a.itemSize), rows * cols * a.itemSize);
      grown[n] = arr;
    }
    const track = new Float32Array((rows + 1) * cols * 4);
    const cs = new Float64Array(rows + 1);
    const cx = (r: number) => (pos.getX(r * cols) + pos.getX(r * cols + cols - 1)) / 2;
    const cz = (r: number) => (pos.getZ(r * cols) + pos.getZ(r * cols + cols - 1)) / 2;
    for (let r = 1; r <= rows; r++) cs[r] = cs[r - 1]! + Math.hypot(cx(r % rows) - cx(r - 1), cz(r % rows) - cz(r - 1));
    const k = w.length / cs[rows]!;
    for (let r = 0; r <= rows; r++) {
      const rr = r % rows;
      let lx = pos.getX(rr * cols + cols - 1) - pos.getX(rr * cols);
      let lz = pos.getZ(rr * cols + cols - 1) - pos.getZ(rr * cols);
      const m = Math.hypot(lx, lz) || 1;
      lx /= m;
      lz /= m;
      for (let c = 0; c < cols; c++) {
        const i = (r * cols + c) * 4;
        track[i] = -reach + (c / (cols - 1)) * reach * 2;
        track[i + 1] = cs[r]! * k;
        track[i + 2] = lx;
        track[i + 3] = lz;
      }
    }
    const idx = Array.from(geo.getIndex()!.array as ArrayLike<number>);
    // closing strip: indices referring to row 0 from triangles that also touch row rows-1
    const last = (rows - 1) * cols;
    for (let t = 0; t < idx.length; t += 3) {
      const tri = [idx[t]!, idx[t + 1]!, idx[t + 2]!];
      if (!tri.some((i) => i >= last)) continue;
      for (let q = 0; q < 3; q++) if (tri[q]! < cols) idx[t + q] = tri[q]! + rows * cols;
    }
    const out = new THREE.BufferGeometry();
    for (const n of names) out.setAttribute(n, new THREE.BufferAttribute(grown[n]!, (geo.getAttribute(n) as THREE.BufferAttribute).itemSize));
    out.setAttribute("aTrack", new THREE.BufferAttribute(track, 4));
    out.setIndex(idx);
    mesh.geometry = out;
    geo.dispose();
  }

  // --------------------------------------------------------------------------------------------------------- stream
  /** Stream centrelines: one per physics ford (ground 2 span), crossing the road at the ford centre, meandering out
   * ~80 m each side and stopping before it would come near any other part of the road. */
  private traceStreams() {
    const w = this.world;
    const n = w.samples.length;
    const spans: [number, number][] = [];
    let start = -1;
    for (let i = 0; i < n; i++) {
      const wet = w.samples[i]!.ground === 2;
      if (wet && start < 0) start = i;
      if (!wet && start >= 0) {
        spans.push([start, i - 1]);
        start = -1;
      }
    }
    if (start >= 0) spans.push([start, n - 1]);
    const rng = mulberry32(71);
    for (const [a, b] of spans) {
      const mid = w.samples[Math.round((a + b) / 2)]!;
      const half = ((b - a + 1) * 2) / 2; // span length / 2 in m (2 m samples)
      const pts: { x: number; z: number; hw: number; ford: boolean }[] = [];
      for (const side of [-1, 1]) {
        const branch: typeof pts = [];
        const p1 = rng() * 6;
        const p2 = rng() * 6;
        const skew = (rng() - 0.5) * 0.6;
        for (let t = 0; t <= 85; t += 1.5) {
          const along = skew * t + (t > 8 ? 7 * Math.sin(t / 16 + p1) + 3 * Math.sin(t / 6.5 + p2) : 0) * Math.min(1, (t - 8) / 12);
          const lat = side * t;
          const x = mid.x + mid.lx * lat + mid.tx * along;
          const z = mid.z + mid.lz * lat + mid.tz * along;
          const q = projectGeom(w, x, z);
          const far = Math.abs(q.s - mid.s) > half + 25 && Math.abs(q.s - mid.s) < w.length - half - 25;
          if (t > w.halfWidth + 4 && far && q.dist < w.halfWidth + 9) break; // approaching another stretch of road
          const onRoad = q.dist < w.halfWidth + 1.2 && !far;
          const hw = onRoad ? Math.min(half * 0.75, 6) : 1.1 + 0.9 * vnoise(t * 0.08 + p1, side) + (t < 14 ? (14 - t) * 0.25 : 0);
          branch.push({ x, z, hw, ford: onRoad });
        }
        if (side < 0) pts.push(...branch.reverse());
        else pts.push(...branch.slice(1));
      }
      this.stream.push(pts);
    }
  }

  /** distance from (x, z) to the nearest stream centreline minus its half-width (negative = in the water) */
  private streamGap(x: number, z: number) {
    let best = Infinity;
    for (const line of this.stream)
      for (const p of line) {
        const d = Math.hypot(x - p.x, z - p.z) - p.hw;
        if (d < best) best = d;
      }
    return best;
  }

  private groundY(x: number, z: number) {
    // visible ground: the corridor mesh follows heightAt closely; the coarse terrain grid is interpolated
    const w = this.world;
    const q = projectGeom(w, x, z);
    if (q.dist < w.halfWidth + w.shoulder + 7) return heightAt(w, x, z);
    const t = this.v.terrainMesh as THREE.Mesh | null;
    if (!t) return heightAt(w, x, z);
    const g = t.geometry as THREE.BufferGeometry;
    const p = g.getAttribute("position") as THREE.BufferAttribute;
    const nx = 57;
    const x0 = p.getX(0);
    const z0 = p.getZ(0);
    const dx = p.getX(1) - x0;
    const dz = p.getZ(nx) - z0;
    const fi = (x - x0) / dx;
    const fj = (z - z0) / dz;
    const i = Math.max(0, Math.min(55, Math.floor(fi)));
    const j = Math.max(0, Math.min(55, Math.floor(fj)));
    const u = fi - i;
    const vv = fj - j;
    const y = (a: number, b: number) => p.getY(b * nx + a);
    // triangles (a, a+nx, a+1) and (a+1, a+nx, a+nx+1)
    if (u + vv <= 1) return y(i, j) + (y(i + 1, j) - y(i, j)) * u + (y(i, j + 1) - y(i, j)) * vv;
    return y(i + 1, j + 1) + (y(i, j + 1) - y(i + 1, j + 1)) * (1 - u) + (y(i + 1, j) - y(i + 1, j + 1)) * (1 - vv);
  }

  private addStreams() {
    const v = this.v;
    const bedMat = new THREE.MeshStandardMaterial({ color: 0x8a8070, roughness: 0.55, metalness: 0, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 });
    const waterMat = new THREE.MeshStandardMaterial({
      color: 0x5a5440, roughness: 0.05, metalness: 0.0, transparent: true, opacity: 0.62, depthWrite: false,
      polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4, envMapIntensity: 1.2,
    });
    void Promise.all([v.tex(`${A}/ground/bed_diff.jpg`, true), v.tex(`${A}/ground/bed_nor.jpg`, false), v.tex(`${A}/ground/mud_nor.jpg`, false)]).then(([d, n, wn]) => {
      bedMat.map = d;
      bedMat.normalMap = n;
      bedMat.needsUpdate = true;
      waterMat.normalMap = wn;
      waterMat.normalScale.set(0.12, 0.12);
      waterMat.needsUpdate = true;
    });
    for (const line of this.stream) {
      for (const [mat, widen, lift, name] of [[bedMat, 1.0, 0.035, "woods-streambed"], [waterMat, 0.78, 0.07, "woods-water"]] as const) {
        const pos: number[] = [];
        const uv: number[] = [];
        const idx: number[] = [];
        let along = 0;
        for (let i = 0; i < line.length; i++) {
          const p = line[i]!;
          const a = line[Math.max(0, i - 1)]!;
          const b = line[Math.min(line.length - 1, i + 1)]!;
          let tx = b.x - a.x;
          let tz = b.z - a.z;
          const m = Math.hypot(tx, tz) || 1;
          tx /= m;
          tz /= m;
          if (i > 0) along += Math.hypot(p.x - line[i - 1]!.x, p.z - line[i - 1]!.z);
          const hw = p.hw * widen;
          for (const k of [-1, -0.5, 0, 0.5, 1]) {
            const x = p.x - tz * hw * k;
            const z = p.z + tx * hw * k;
            pos.push(x, this.groundY(x, z) + lift, z);
            uv.push((k * hw) / 2.9, along / 2.9);
          }
        }
        for (let i = 0; i < line.length - 1; i++)
          for (let k = 0; k < 4; k++) {
            const a = i * 5 + k;
            idx.push(a, a + 1, a + 5, a + 1, a + 6, a + 5); // counter-clockwise seen from above
          }
        const geo = new THREE.BufferGeometry();
        geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
        geo.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
        geo.setIndex(idx);
        geo.computeVertexNormals();
        const mesh = new THREE.Mesh(geo, mat);
        mesh.receiveShadow = true;
        mesh.name = name;
        v.stage.add(mesh);
      }
    }
  }

  // ---------------------------------------------------------------------------------------------------------- trees
  /** Positions off the road (past the physics wall), out of the stream, Poisson-ish via a 2 m occupancy grid. */
  private spots(seed: number, count: number, latMin: number, latMax: number, minGap: number, taken: Map<number, number[]>) {
    const w = this.world;
    const rng = mulberry32(seed);
    const out: { x: number; z: number; r: number }[] = [];
    const key = (x: number, z: number) => Math.floor(x / 4) * 65536 + Math.floor(z / 4);
    const free = (x: number, z: number, gap: number) => {
      for (let a = -1; a <= 1; a++)
        for (let b = -1; b <= 1; b++) {
          const arr = taken.get(key(x + a * 4, z + b * 4));
          if (!arr) continue;
          for (let i = 0; i < arr.length; i += 3) if (Math.hypot(arr[i]! - x, arr[i + 1]! - z) < Math.max(gap, arr[i + 2]!)) return false;
        }
      return true;
    };
    for (let g = 0; g < count * 8 && out.length < count; g++) {
      const s = w.samples[Math.floor(rng() * w.samples.length)]!;
      const side = rng() < 0.5 ? -1 : 1;
      const u = rng();
      const lat = side * (w.halfWidth + latMin + (latMax - latMin) * u * u * 0.6 + (latMax - latMin) * u * 0.4);
      const x = s.x + s.lx * lat + s.tx * (rng() - 0.5) * 2;
      const z = s.z + s.lz * lat + s.tz * (rng() - 0.5) * 2;
      if (projectGeom(w, x, z).dist < w.halfWidth + latMin) continue;
      if (this.streamGap(x, z) < 1.2) continue;
      if (!free(x, z, minGap)) continue;
      const k = key(x, z);
      const arr = taken.get(k);
      if (arr) arr.push(x, z, minGap);
      else taken.set(k, [x, z, minGap]);
      out.push({ x, z, r: rng() });
    }
    return out;
  }

  private impostorGeo(variant: number, meta: { halfH: number; halfW: number; minY: number }) {
    // 4 vertical cards at 0/45/90/135 deg, each textured with the view baked from that azimuth; base at y = 0, unit
    // = metres of the source model (scaled per instance)
    const pos: number[] = [];
    const uv: number[] = [];
    const nrm: number[] = [];
    const idx: number[] = [];
    const H = meta.halfH * 2;
    const hw = meta.halfW;
    const eps = 0.5 / 2048;
    for (let k = 0; k < 4; k++) {
      const az = (k * Math.PI) / 4;
      const rx = Math.cos(az);
      const rz = -Math.sin(az);
      const u0 = k * 0.25 + eps;
      const u1 = (k + 1) * 0.25 - eps;
      const v0 = 1 - (variant + 1) * 0.5 + eps;
      const v1 = 1 - variant * 0.5 - eps;
      const b = pos.length / 3;
      for (const [sx, sy, uu, vv] of [[-1, 0, u0, v0], [1, 0, u1, v0], [1, 1, u1, v1], [-1, 1, u0, v1]]) {
        pos.push(rx * hw * sx, sy * H + meta.minY, rz * hw * sx);
        uv.push(uu, vv);
        nrm.push(Math.sin(az), 0, Math.cos(az));
      }
      idx.push(b, b + 1, b + 2, b, b + 2, b + 3);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
    g.setAttribute("normal", new THREE.Float32BufferAttribute(nrm, 3));
    g.setIndex(idx);
    return g;
  }

  private addTrees() {
    const v = this.v;
    const w = this.world;
    const metas = [
      { halfH: 6.2948, halfW: 3.1474, minY: -0.0882, height: 8.826 },
      { halfH: 5.047, halfW: 2.5235, minY: -0.118, height: 7.795 },
    ];
    const mat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.88, metalness: 0, alphaTest: 0.45, side: THREE.DoubleSide });
    const depth = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, alphaTest: 0.45, side: THREE.DoubleSide });
    void Promise.all([v.tex(`${A}/trees/fir_diff.jpg`, true), v.tex(`${A}/trees/fir_alpha.jpg`, false), v.tex(`${A}/trees/fir_nor.jpg`, false)]).then(([d, a, n]) => {
      for (const t of [d, a, n]) {
        t.wrapS = THREE.ClampToEdgeWrapping;
        t.wrapT = THREE.ClampToEdgeWrapping;
      }
      mat.map = d;
      mat.alphaMap = a;
      mat.normalMap = n;
      mat.needsUpdate = true;
      depth.alphaMap = a;
      depth.needsUpdate = true;
    });
    const taken = new Map<number, number[]>();
    // tall stand: bare bark trunk 15-27 m with a crown on the upper half
    const tall = this.spots(101, 2600, 2.6, 60, 3.4, taken);
    // young firs and saplings filling in between, denser near the road edge
    const young = this.spots(202, 2400, 2.2, 45, 2.6, taken);
    const sap = this.spots(303, 900, 1.8, 14, 1.6, taken);
    const geos = metas.map((m, i) => this.impostorGeo(i, m));
    const lists: Place[][] = [[], []];
    const trunks: { x: number; y: number; z: number; h: number; r: number; ry: number }[] = [];
    const rng = mulberry32(404);
    const tint = (k: number) => {
      const c = new THREE.Color().setRGB(0.78 + 0.3 * k, 0.8 + 0.28 * k, 0.72 + 0.26 * rng(), THREE.SRGBColorSpace);
      return c.getHex();
    };
    for (const t of tall) {
      const vi = t.r < 0.55 ? 0 : 1;
      const H = 15 + rng() * 12;
      const y = this.groundY(t.x, t.z);
      trunks.push({ x: t.x, y, z: t.z, h: H * 0.8, r: 0.17 + rng() * 0.2, ry: rng() * 6 });
      const crownH = H * (0.42 + rng() * 0.12);
      const s = crownH / metas[vi]!.height;
      lists[vi]!.push({ x: t.x, y: y + H - crownH, z: t.z, s, ry: rng() * 6.28, tint: tint(rng()) });
    }
    for (const t of young) {
      const vi = t.r < 0.5 ? 0 : 1;
      const H = 4 + rng() * 8;
      lists[vi]!.push({ x: t.x, y: this.groundY(t.x, t.z) - 0.1, z: t.z, s: H / metas[vi]!.height, ry: rng() * 6.28, tint: tint(rng()) });
    }
    for (const t of sap) {
      const vi = t.r < 0.5 ? 0 : 1;
      const H = 1.2 + rng() * 2.6;
      lists[vi]!.push({ x: t.x, y: this.groundY(t.x, t.z) - 0.05, z: t.z, s: H / metas[vi]!.height, ry: rng() * 6.28, tint: tint(rng()) });
    }
    lists.forEach((places, i) => {
      const mesh = this.instanced(`woods-fir-${i}`, geos[i]!, mat, places);
      if (mesh) mesh.customDepthMaterial = depth;
    });
    // trunks
    const trunkGeo = new THREE.CylinderGeometry(0.85, 1.15, 1, 9, 1, true);
    trunkGeo.translate(0, 0.5, 0);
    const uvs = trunkGeo.getAttribute("uv") as THREE.BufferAttribute;
    for (let i = 0; i < uvs.count; i++) uvs.setXY(i, uvs.getX(i) * 2, uvs.getY(i) * 6);
    const bark = new THREE.MeshStandardMaterial({ color: 0xb8b0a4, roughness: 0.95 });
    void Promise.all([v.tex("/assets/ground/bark_diff.jpg", true), v.tex("/assets/ground/bark_nor.jpg", false)]).then(([d, n]) => {
      bark.map = d;
      bark.normalMap = n;
      bark.needsUpdate = true;
    });
    const tm = new THREE.InstancedMesh(trunkGeo, bark, trunks.length);
    tm.castShadow = true;
    tm.receiveShadow = true;
    const dummy = new THREE.Object3D();
    trunks.forEach((t, i) => {
      dummy.position.set(t.x, t.y - 0.2, t.z);
      dummy.rotation.set((rng() - 0.5) * 0.04, t.ry, (rng() - 0.5) * 0.04);
      dummy.scale.set(t.r, t.h, t.r);
      dummy.updateMatrix();
      tm.setMatrixAt(i, dummy.matrix);
    });
    tm.instanceMatrix.needsUpdate = true;
    tm.name = "woods-trunk";
    v.stage.add(tm);
    v.keepGeo.add(trunkGeo);
  }

  private instanced(name: string, geo: THREE.BufferGeometry, mat: THREE.Material, places: Place[]) {
    if (!places.length) return null;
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
    this.v.stage.add(mesh);
    return mesh;
  }

  // ---------------------------------------------------------------------------------------- models: logs, stumps, rocks
  private loadModels() {
    const v = this.v;
    const names = ["dead_tree_trunk", "dead_tree_trunk_02", "tree_stump_01", "rock_moss_set_01", "dry_branches_medium_01"];
    if (!v.woodsModels) {
      const loader = new GLTFLoader();
      v.woodsModels = Promise.all(
        names.map((n) =>
          loader.loadAsync(`${A}/models/${n}.glb`).then((gltf) => {
            const parts: { geo: THREE.BufferGeometry; mat: THREE.Material; size: THREE.Vector3 }[] = [];
            gltf.scene.updateMatrixWorld(true);
            gltf.scene.traverse((o: any) => {
              if (!o.isMesh) return;
              const geo = o.geometry.clone();
              geo.applyMatrix4(o.matrixWorld);
              geo.computeBoundingBox();
              const b = geo.boundingBox!;
              const c = b.getCenter(new THREE.Vector3());
              geo.translate(-c.x, -b.min.y, -c.z);
              geo.computeBoundingBox();
              const size = geo.boundingBox!.getSize(new THREE.Vector3());
              v.keepGeo.add(geo);
              v.keepMat.add(o.material);
              parts.push({ geo, mat: o.material, size });
            });
            return [n, parts] as const;
          }),
        ),
      ).then((all) => new Map(all));
    }
    void v.woodsModels
      .then((lib: Map<string, { geo: THREE.BufferGeometry; mat: THREE.Material; size: THREE.Vector3 }[]>) => {
        if (this.stale()) return;
        this.placeModels(lib);
        this.modelsDone = true;
      })
      .catch((e: unknown) => console.warn("woods models", e));
  }

  private placeModels(lib: Map<string, { geo: THREE.BufferGeometry; mat: THREE.Material; size: THREE.Vector3 }[]>) {
    const w = this.world;
    const rng = mulberry32(505);
    const taken = new Map<number, number[]>();
    const put = (name: string, part: number, places: Place[]) => {
      const p = lib.get(name)?.[part];
      if (p) this.instanced(`woods-${name}-${part}`, p.geo, p.mat, places);
    };
    // the two physics logs (hazard kind "log": radius r, half-length span, long axis = yaw), same footprint as the
    // default look's cylinders, drawn with the scanned trunk
    const logA = lib.get("dead_tree_trunk")?.[0];
    if (logA) {
      const phys: Place[] = [];
      for (const h of w.hazards) {
        if (h.kind !== "log") continue;
        const len = (h.span ?? 1.2) * 2;
        phys.push({ x: h.x, y: heightAt(w, h.x, h.z) - 0.04, z: h.z, s: 1, wide: len / logA.size.x, flat: (h.radius * 2.1) / logA.size.y, deep: (h.radius * 2.1) / logA.size.z, ry: h.yaw ?? 0 });
      }
      put("dead_tree_trunk", 0, phys);
    }
    // fallen logs along the verge, mostly parallel to the road, some angled into the stand
    for (const [name, count, scale] of [["dead_tree_trunk", 70, [1.0, 1.9]], ["dead_tree_trunk_02", 45, [0.9, 1.6]]] as const) {
      const places: Place[] = [];
      for (const s of this.spots(name.length * 31 + 7, count, 1.9, 16, 3.5, taken)) {
        const q = projectGeom(w, s.x, s.z);
        const yaw = Math.atan2(q.tz, q.tx);
        const ang = rng() < 0.6 ? (rng() - 0.5) * 0.5 : (rng() - 0.5) * 2.6;
        const k = scale[0] + rng() * (scale[1] - scale[0]);
        places.push({ x: s.x, y: this.groundY(s.x, s.z) - 0.06 * k, z: s.z, s: k, ry: -yaw + ang + (rng() < 0.5 ? Math.PI : 0), tint: 0xf0f0f0 });
      }
      put(name, 0, places);
    }
    // stumps
    {
      const places: Place[] = [];
      for (const s of this.spots(606, 60, 2.0, 22, 3, taken)) places.push({ x: s.x, y: this.groundY(s.x, s.z) - 0.05, z: s.z, s: 0.7 + rng() * 0.6, ry: rng() * 6.28 });
      put("tree_stump_01", 0, places);
    }
    // mossy rocks: clusters on the stony floor patches (same mask as the shader) plus some along the stream banks
    const rocks = lib.get("rock_moss_set_01") ?? [];
    if (rocks.length) {
      const per: Place[][] = rocks.map(() => []);
      const cand = this.spots(707, 900, 1.7, 30, 1.2, taken);
      let n = 0;
      for (const s of cand) {
        const stony = stoneMask(s.x, s.z);
        const bank = this.streamGap(s.x, s.z) < 2.5;
        if (stony < 0.3 && !bank && rng() > 0.06) continue;
        const k = rng() < 0.15 ? 0.45 + rng() * 0.5 : 0.12 + rng() * 0.25;
        const i = Math.floor(rng() * rocks.length);
        per[i]!.push({ x: s.x, y: this.groundY(s.x, s.z) - rocks[i]!.size.y * k * 0.3, z: s.z, s: k, ry: rng() * 6.28, flat: 0.8 + rng() * 0.4 });
        n++;
      }
      per.forEach((pl, i) => put("rock_moss_set_01", i, pl));
    }
    // dead branches on the verge (flat, < 0.35 m tall), never on the drivable track
    const br = lib.get("dry_branches_medium_01") ?? [];
    if (br.length) {
      const per: Place[][] = br.map(() => []);
      for (const s of this.spots(808, 260, 1.0, 12, 1.0, taken)) {
        const i = Math.floor(rng() * br.length);
        per[i]!.push({ x: s.x, y: this.groundY(s.x, s.z) - 0.03, z: s.z, s: 0.9 + rng() * 1.2, ry: rng() * 6.28 });
      }
      per.forEach((pl, i) => put("dry_branches_medium_01", i, pl));
    }
  }

  // --------------------------------------------------------------------------------------------- ferns and shrubs
  /** Undergrowth from the shared library (fern_02, shrub_02/03), called again from applyLibrary() as they load. */
  addPlants() {
    const v = this.v;
    const w = this.world;
    if (!(v.fernGeo && v.fernMat && (v.bushGeo || v.shrubGeo))) return;
    const drop: THREE.Object3D[] = [];
    v.stage.traverse((o: THREE.Object3D) => {
      if (o.name.startsWith("woods-plant")) drop.push(o);
    });
    for (const o of drop) o.parent?.remove(o);
    const rng = mulberry32(909);
    const taken = new Map<number, number[]>();
    // the physics bushes (hazard kind "bush") exactly as the default look draws them
    const bushGeo = v.bushGeo ?? v.shrubGeo;
    const bushMat = v.bushMat ?? v.shrubMat;
    const phys: Place[] = [];
    for (const h of w.hazards) if (h.kind === "bush") phys.push({ x: h.x, y: heightAt(w, h.x, h.z), z: h.z, s: 0.85 + (h.x % 0.3), ry: h.z });
    this.instanced("woods-plant-bush-phys", bushGeo, bushMat, phys);
    const ferns: Place[] = [];
    for (const s of this.spots(910, 1400, 1.0, 26, 0.9, taken)) {
      const edge = projectGeom(w, s.x, s.z).dist - w.halfWidth;
      const k = edge < 2 ? 0.8 + rng() * 0.6 : 1.0 + rng() * 1.0;
      ferns.push({ x: s.x, y: this.groundY(s.x, s.z) - 0.03, z: s.z, s: k, ry: rng() * 6.28, tint: new THREE.Color().setRGB(0.75 + 0.3 * rng(), 0.85 + 0.2 * rng(), 0.7 + 0.2 * rng()).getHex() });
    }
    this.instanced("woods-plant-fern", v.fernGeo, v.fernMat, ferns);
    const shrubs: Place[] = [];
    for (const s of this.spots(911, 500, 1.7, 30, 1.6, taken)) shrubs.push({ x: s.x, y: this.groundY(s.x, s.z) - 0.05, z: s.z, s: 1.0 + rng() * 1.8, ry: rng() * 6.28, tint: 0xd8e0c8 });
    this.instanced("woods-plant-bush", bushGeo, bushMat, shrubs);
    if (v.shrubGeo && v.shrubMat && v.bushGeo) {
      const more: Place[] = [];
      for (const s of this.spots(912, 300, 1.8, 30, 1.6, taken)) more.push({ x: s.x, y: this.groundY(s.x, s.z) - 0.05, z: s.z, s: 0.9 + rng() * 1.4, ry: rng() * 6.28 });
      this.instanced("woods-plant-shrub", v.shrubGeo, v.shrubMat, more);
    }
    this.plantsDone = true;
  }
}
