// @ts-nocheck
/**
 * Underwood "woods_v2" look (default Underwood look; `?woodslook=default` restores the original look, `?woodslook=woods_v3`
 * enables the v3 lighting/material upgrade). Everything here is visual: no geometry the physics reads (worlds.ts heightAt, hazards,
 * ground types, plant.ts) is touched. What it draws:
 *  - forest floor (quilted needle litter + moss + stony patches) on the terrain and the corridor verge;
 *  - the track: muddy / stony detail photo sets at native scale under a 12 m x 24 m macro atlas (wandering wheel ruts,
 *    berms, puddle basins); puddles flood further in the physics mud zones (ground 1), the physics fords (ground 2)
 *    get a river-stone bed and a water film;
 *  - a stream that crosses the road exactly at the two physics fords and is visual-only everywhere off the road;
 *  - 3D conifer crowns (woods-crown.ts: whorls of crossed fir-spray cards, coloured from the Poly Haven
 *    fir_sapling_medium scan) in three layers (tall trunk + crown, young firs, saplings), bark trunks, ferns / shrubs,
 *    fallen logs, stumps, dead branches, mossy rocks (placement: woods-layout.ts, shared with the Python port);
 *  - the Niederwihl Forest HDRI as dome (far tree line, hazed to the fog colour) and as the image-based light probe,
 *    overcast sun, forest fog.
 * Visual-only solids (logs, stumps, rocks, trees) sit past halfWidth + 1.6 m, beyond the physics wall (1.4 m), so
 * nothing solid-looking appears on ground the rover can drive; nothing encodes the centreline.
 * Assets and licences: public/assets/woods/ASSETS.md. Build: scripts/woods/woods_assets.py, scripts/woods/bake.mjs.
 */
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { HDRLoader } from "three/addons/loaders/HDRLoader.js";
import { heightAt, projectGeom, type World } from "./worlds";
import { fordWaters, layoutModels, layoutPebbles, layoutPlants, layoutTrees, spots, streamGap, traceStreams, vnoise, type FordWater, type LayoutPlace, type StreamPoint } from "./woods-layout";
import { CROWNS, crownGeometry, crownMaterial } from "./woods-crown";

export type WoodsLook = "default" | "woods_v2" | "woods_v3";
export const WOODS_LOOK_DEFAULT: WoodsLook = "woods_v2";

export function readWoodsLook(): WoodsLook {
  try {
    const q = new URLSearchParams(window.location.search).get("woodslook");
    if (q === "default" || q === "woods_v2" || q === "woods_v3") return q;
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

/**
 * woods_v3 overrides (lighting / material upgrade of the same scene; see the class comment). Only read when
 * `?woodslook=woods_v3`; woods_v2 keeps WOODS_V2 untouched.
 */
export const WOODS_V3 = {
  exposure: 0.95,
  sun: { color: "#ffe9cf", intensity: 2.6 },
  // fill: sky-coloured bounce from above, warm bounce from the floor; with the HDR probe it keeps sun-shadowed ground at
  // ~35-40% of the lit luminance (measured on the eye frames, linear) so the mud texture survives in shade
  hemi: { sky: "#b6d0a8", ground: "#86592f", intensity: 2.0 }, // pass 3: greener sky bounce, warmer floor bounce (shade was grey)
  envIntensity: 1.8, // scene.environment (HDR probe): props, trunks, car
  groundEnv: 2.2, // ground only
  groundSpec: 0.4, // ground indirect-specular scale: the strong diffuse fill must not turn into a pale mirror sheen at grazing angles
  aoK: 0.25, // scanned-AO strength on the ground (a strong fill light would otherwise be dimmed by the micro-AO)
  // river / ford water: reflection scale (on top of Fresnel), ripple slope, alpha of the thinnest water
  water: { refl: 0.3, ripple: 0.2, alpha0: 0.42 }, // pass 3: less mirror, more body
  fogDensity: 0.0125, // pass 3: was 0.0145 (the haze greyed everything beyond ~30 m)
  floorTile: 2.0, // v3/floor_*.jpg: 2048 px over 2.0 m (v2: 3.0 m)
};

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

/** woods_v3 floor: the same blend with the scanned AO (R) / roughness (G) maps (`*Rough` samplers carry the packed orm.jpg). */
const GLSL_FLOOR_V3 = (() => {
  const patch = (src: string, a: string, b: string) => {
    if (!src.includes(a)) throw new Error(`woods v3 floor patch: ${a}`);
    return src.replace(a, b);
  };
  let g = patch(GLSL_FLOOR, "rough = mix(texture2D(floorRough, w / floorTile).g, 0.92, 0.3);",
    `vec4 oa = texture2D(floorRough, w / floorTile);
    vec4 ob = texture2D(floorRough, r / (floorTile * 2.37) + 0.31);
    vec4 om = mix(oa, ob, ab * 0.6);
    rough = mix(om.g, 0.92, 0.2);
    gAO = om.r;`);
  g = patch(g, "nrm = normalize(mix(nrm, unpackN(texture2D(mossNor, w / mossTile)), mw * 0.85));",
    `nrm = normalize(mix(nrm, unpackN(texture2D(mossNor, w / mossTile)), mw * 0.85));
    gAO = mix(gAO, texture2D(mossOrm, w / mossTile).r, mw * 0.85);`);
  g = patch(g, "rough = mix(rough, texture2D(stoneRough, w / stoneTile).g, sw);",
    `vec4 so = texture2D(stoneRough, w / stoneTile);
    rough = mix(rough, so.g, sw);
    gAO = mix(gAO, so.r, sw);`);
  return "float gAO = 1.0;\n" + g;
})();

/**
 * Corridor-verge floor shading: same diffuse blend as GLSL_FLOOR, dropping redundant roughness and moss normal
 * samplers so the road shader stays <= 14 active WebGL texture units (headroom under the 16-unit WebGL limit).
 */
const GLSL_FLOOR_VERGE = `
  void woodsFloorVerge(vec2 w, out vec3 col, out vec3 nrm, out float rough) {
    float n1 = wNoise(w * 0.06);
    float n2 = wNoise(w * 0.23 + 3.1);
    vec2 r = mat2(0.8, -0.6, 0.6, 0.8) * w;
    vec4 fa = texture2D(floorMap, w / floorTile);
    vec4 fb = texture2D(floorMap, r / (floorTile * 2.37) + 0.31);
    float ab = smoothstep(0.3, 0.7, wNoise(w * 0.11 + 9.0));
    col = mix(fa.rgb, fb.rgb, ab * 0.6);
    nrm = normalize(mix(unpackN(texture2D(floorNor, w / floorTile)), unpackN(texture2D(floorNor, r / (floorTile * 2.37) + 0.31)), ab * 0.6));
    rough = 0.90;
    float mw = smoothstep(0.38, 0.62, n1 * 0.7 + n2 * 0.3);
    col = mix(col, texture2D(mossMap, w / mossTile).rgb * vec3(0.85, 1.0, 0.8), mw * 0.85);
    float sw = stoneMask(w);
    col = mix(col, texture2D(stoneMap, w / stoneTile).rgb * vec3(0.9, 0.92, 0.9), sw);
    nrm = normalize(mix(nrm, unpackN(texture2D(stoneNor, w / stoneTile)), sw));
    rough = mix(rough, 0.86, sw);
    col *= 0.82 + 0.3 * n2;
    // shaded floor under a closed canopy: darker and less saturated than the open-sky scans
    col = mix(vec3(dot(col, vec3(0.3, 0.55, 0.15))), col, 0.85) * vec3(0.44, 0.45, 0.38);
  }
`;

/** woods_v3 corridor-verge floor: derives soft verge AO from albedo luminance without extra ORM samplers. */
const GLSL_FLOOR_VERGE_V3 =
  "float gAO = 1.0;\n" +
  GLSL_FLOOR_VERGE.replace(
    "col = mix(vec3(dot(col, vec3(0.3, 0.55, 0.15))), col, 0.85) * vec3(0.44, 0.45, 0.38);",
    `col = mix(vec3(dot(col, vec3(0.3, 0.55, 0.15))), col, 0.85) * vec3(0.44, 0.45, 0.38);
    gAO = clamp(0.60 + dot(col, vec3(0.3, 0.55, 0.15)) * 1.8, 0.55, 1.0);`,
  );

type Place = { x: number; y: number; z: number; s: number; ry: number; flat?: number; wide?: number; deep?: number; tint?: number };

export class WoodsV2 {
  private readonly v: any;
  private readonly world: World;
  private stream: StreamPoint[][] = [];
  private envDone = false;
  private envP: Promise<void> = Promise.resolve();
  private skyDone = false;
  private groundDone = false;
  private modelsDone = false;
  private plantsDone = false;
  private gone = false;
  private riverTime = { value: 0 };
  private riverMat: THREE.MeshStandardMaterial | null = null;
  private v3Tex: Promise<unknown>[] = [];
  /** woods_v3 floor shader uniforms (shared by terrain and track): scanned-AO strength. */
  private readonly u3 = {
    uAOK: { value: WOODS_V3.aoK }, uSpK: { value: WOODS_V3.groundSpec },
    uRvRefl: { value: WOODS_V3.water.refl }, uRvRip: { value: WOODS_V3.water.ripple }, uRvA0: { value: WOODS_V3.water.alpha0 },
  };

  /** woods_v3: HDR probe, eye-camera sun shadows, AgX, scanned AO / roughness maps, wet sheen (view.ts applyRenderLook). */
  readonly v3: boolean;
  private readonly P: typeof WOODS_V2 & Partial<typeof WOODS_V3>;

  constructor(view: any, world: World) {
    this.v = view;
    this.world = world;
    this.v3 = view.woodsLook === "woods_v3";
    this.P = this.v3 ? { ...WOODS_V2, ...WOODS_V3 } : WOODS_V2;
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
    const P = this.P;
    v.scene.fog = new THREE.FogExp2(fog, P.fogDensity!);
    v.renderer.toneMappingExposure = P.exposure;
    v.sun.color.set(P.sun.color);
    v.sun.intensity = P.sun.intensity;
    v.hemi.color.set(P.hemi.sky);
    v.hemi.groundColor.set(P.hemi.ground);
    v.hemi.intensity = P.hemi.intensity;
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
      if (this.v3) v.scene.environmentIntensity = this.P.envIntensity!;
      this.envDone = true;
    };
    if (this.v3) {
      // woods_v3: the HDR (RGBE) Niederwihl probe, linear radiance, instead of the tone-mapped jpg
      if (v.woodsEnvHdr) return apply(v.woodsEnvHdr);
      this.envP = new HDRLoader()
        .loadAsync(`${A}/sky/woods_env_1k.hdr`)
        .then((t: THREE.DataTexture) => {
          t.mapping = THREE.EquirectangularReflectionMapping;
          v.woodsEnvHdr = v.pmrem.fromEquirectangular(t).texture;
          t.dispose();
          apply(v.woodsEnvHdr);
        })
        .catch((e: unknown) => console.warn("woods env hdr", e));
      return;
    }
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
    const v3 = this.v3;
    // woods_v3: 2k scans with their own AO / roughness (public/assets/woods/v3/, scripts/woods/woods_v3_assets.py); the
    // track atlas is shared. `*_orm.jpg` = R scanned AO, G scanned roughness, bound to the `*Rough` samplers.
    const t = (p: string, c: boolean) => v.tex(`${A}/${v3 && !p.startsWith("track") ? "v3" : "ground"}/${p}`, c);
    const ro = (n: string) => (v3 ? `${n}_orm.jpg` : `${n}_rough.jpg`);
    const [fd, fn, fr, md, mn, sd, sn, sr, od, on, bd, tn, tm, tt, oo] = await Promise.all([
      t("floor_diff.jpg", true), t("floor_nor.jpg", false), t(ro("floor"), false),
      t("mud_diff.jpg", true), t("mud_nor.jpg", false),
      t("stone_diff.jpg", true), t("stone_nor.jpg", false), t(ro("stone"), false),
      t("moss_diff.jpg", true), t("moss_nor.jpg", false),
      t("bed_diff.jpg", true),
      t("track_nor.jpg", false), t("track_mask.jpg", false), t("track_tint.jpg", false),
      v3 ? t("moss_orm.jpg", false) : Promise.resolve(null),
    ]);
    await this.envP;
    if (gen !== v.dressGen || this.stale()) return;
    const W = this.P;
    const common = {
      floorMap: { value: fd }, floorNor: { value: fn }, floorRough: { value: fr }, floorTile: { value: W.floorTile },
      mossMap: { value: od }, mossNor: { value: on }, mossTile: { value: W.sets.moss }, mossOrm: { value: oo },
      stoneMap: { value: sd }, stoneNor: { value: sn }, stoneRough: { value: sr }, stoneTile: { value: W.sets.stone },
      ...(v3 ? this.u3 : {}),
    };
    const head = `
      uniform sampler2D floorMap; uniform sampler2D floorNor; uniform sampler2D floorRough; uniform float floorTile;
      uniform sampler2D mossMap; uniform sampler2D mossNor; uniform float mossTile;
      uniform sampler2D stoneMap; uniform sampler2D stoneNor; uniform sampler2D stoneRough; uniform float stoneTile;
      varying vec2 vWXZ;
      ${v3 ? "uniform sampler2D mossOrm; uniform float uAOK; uniform float uSpK;" : ""}
      ${GLSL_NOISE}
      ${v3 ? GLSL_FLOOR_V3 : GLSL_FLOOR}
    `;
    // woods_v3: scanned AO multiplies the indirect light (fully) and the sun (half); wAO is set where wN / wR are
    const aoFrag = v3
      ? "#include <aomap_fragment>\nreflectedLight.indirectDiffuse *= mix(1.0, wAO, uAOK); reflectedLight.indirectSpecular *= mix(1.0, wAO, uAOK * 0.6) * uSpK * mix(1.0, 0.45, wWt); reflectedLight.directDiffuse *= mix(1.0, wAO, uAOK * 0.5);"
      : "#include <aomap_fragment>";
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
      mat.envMapIntensity = v3 ? this.P.groundEnv! : W.envIntensity;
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
          .replace("#include <common>", `#include <common>\n${head}\nvec3 wN; float wR;${v3 ? " float wAO = 1.0; float wWt = 0.0;" : ""}`)
          .replace("#include <map_fragment>", `{ vec3 c; woodsFloor(vWXZ, c, wN, wR); ${v3 ? "wAO = gAO;" : ""} diffuseColor.rgb *= c; }`)
          .replace("#include <aomap_fragment>", aoFrag)
          .replace("#include <roughnessmap_fragment>", `float roughnessFactor = wR;`)
          .replace("#include <normal_fragment_maps>", `normal = normalize(tbn * wN);`);
      };
      tmat.customProgramCacheKey = () => (v3 ? "woods-v3-floor" : "woods-v2-floor");
      tmat.needsUpdate = true;
    }
    // corridor: track + verge + fords (<= 11 custom samplers + 3 Three.js built-ins = 14 <= 16 WebGL limit)
    const road = v.roadMesh as THREE.Mesh | null;
    if (road) {
      this.trackAttributes(road);
      const cmat = prep(road)!;
      const L = this.world.length / Math.max(1, Math.round(this.world.length / W.track.length));
      const roadHead = `
        uniform sampler2D floorMap; uniform sampler2D floorNor; uniform float floorTile;
        uniform sampler2D mossMap; uniform float mossTile;
        uniform sampler2D stoneMap; uniform sampler2D stoneNor; uniform float stoneTile;
        uniform sampler2D mudMap; uniform sampler2D mudNor; uniform float mudTile;
        uniform sampler2D bedMap; uniform float bedTile;
        uniform sampler2D trackNor; uniform sampler2D trackMask; uniform sampler2D trackTint;
        uniform float trackW; uniform float trackL; uniform float halfW;
        varying vec2 vWXZ; varying vec4 vTrack; varying float vMudW;
        ${v3 ? "uniform float uAOK; uniform float uSpK;" : ""}
        ${GLSL_NOISE}
        ${v3 ? GLSL_FLOOR_VERGE_V3 : GLSL_FLOOR_VERGE}
      `;
      cmat.onBeforeCompile = (shader: any) => {
        Object.assign(shader.uniforms, {
          floorMap: { value: fd }, floorNor: { value: fn }, floorTile: { value: W.floorTile },
          mossMap: { value: od }, mossTile: { value: W.sets.moss },
          stoneMap: { value: sd }, stoneNor: { value: sn }, stoneTile: { value: W.sets.stone },
          mudMap: { value: md }, mudNor: { value: mn }, mudTile: { value: W.sets.mud },
          bedMap: { value: bd }, bedTile: { value: W.sets.bed },
          trackNor: { value: tn }, trackMask: { value: tm }, trackTint: { value: tt },
          trackW: { value: W.track.width }, trackL: { value: L }, halfW: { value: this.world.halfWidth },
          ...(v3 ? this.u3 : {}),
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
             ${roadHead}
             vec3 wN; float wR;${v3 ? " float wAO = 1.0; float wWt = 0.0;" : ""}`,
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
               // detail sets (mud roughness derived from albedo; ford cobbles reuse stoneNor to stay <= 14 samplers)
               vec3 mudC = texture2D(mudMap, w / mudTile).rgb;
               vec3 mudN = unpackN(texture2D(mudNor, w / mudTile));
               float mudL = dot(mudC, vec3(0.3, 0.55, 0.15));
               float mudR = clamp(0.76 + mudL * 0.22, 0.78, 0.94);
               vec3 stC = texture2D(stoneMap, w / stoneTile).rgb;
               vec3 stN = unpackN(texture2D(stoneNor, w / stoneTile));
               float dryMix = smoothstep(0.35, 0.65, wNoise(w * 0.09 + 2.0)) * 0.55 + 0.2;
               vec3 dryC = mix(stC * vec3(0.95, 0.9, 0.85), mudC * 1.25, dryMix);
               vec3 dryN = normalize(mix(stN, mudN, dryMix));
               vec3 bedC = texture2D(bedMap, w / bedTile).rgb * 0.7;
               vec3 bedN = unpackN(texture2D(stoneNor, w / bedTile));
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
               woodsFloorVerge(w, fc, fnrm, fr);
               float verge = max(mk.b, smoothstep(halfW + 0.2, halfW + 1.4, abs(lat)));
               verge = max(verge * (1.0 - fordW * 0.6), step(trackW * 0.5 - 0.05, abs(lat)));
               col = mix(col, fc, verge);
               wN = normalize(mix(dn, fnrm, verge));
               wR = mix(rgh, fr, verge);
               diffuseColor.rgb *= col;
             }`,
          )
          .replace("#include <roughnessmap_fragment>", `float roughnessFactor = wR;`)
          .replace("#include <normal_fragment_maps>", `normal = normalize(tbn * wN);`)
          .replace("#include <aomap_fragment>", aoFrag);
        if (v3) {
          const patch = (a: string, b: string) => {
            if (!shader.fragmentShader.includes(a)) throw new Error(`woods v3 track patch: ${a}`);
            shader.fragmentShader = shader.fragmentShader.replace(a, b);
          };
          patch(
            "float rgh = mix(mix(0.9, mudR, 0.5), mudR * 0.8, mudW);",
            "float rgh = mix(mix(0.9, mudR, 0.5), mudR * 0.8, mudW); float stAO = clamp(0.58 + dot(stC, vec3(0.3, 0.55, 0.15)) * 0.65, 0.52, 1.0); float mudAO = clamp(0.52 + mudL * 0.75, 0.48, 1.0); float bdAO = clamp(0.55 + dot(bedC, vec3(0.3, 0.55, 0.15)) * 0.85, 0.50, 1.0); float aoT = mix(mix(stAO, mudAO, dryMix), mudAO, mudW);",
          );
          patch("col = mix(col, bedC, fordW * 0.75);", "col = mix(col, bedC, fordW * 0.75); aoT = mix(aoT, bdAO, fordW * 0.75);");
          patch("col = mix(col, vec3(0.11, 0.095, 0.07), water * 0.8);", "col = mix(col, vec3(0.048, 0.046, 0.026), water * 0.85);"); // pass 3: puddles dark and brown-green, not pale
          patch("rgh = mix(rgh, 0.35, wet);", "rgh = mix(rgh, 0.2, wet);");
          patch("dn = normalize(mix(blendN(tn, dn), vec3(0.0, 0.0, 1.0), water * 0.9));", "dn = normalize(mix(blendN(tn, dn), vec3(0.0, 0.0, 1.0), water * 0.9)); dn = normalize(dn + water * vec3(wNoise(w * 11.0) - 0.5, wNoise(w * 11.0 + 7.0) - 0.5, 0.0) * 0.08); wWt = water;");
          patch("wR = mix(rgh, fr, verge);", "wR = mix(rgh, fr, verge); wAO = mix(aoT, gAO, verge);");
        }
      };
      cmat.customProgramCacheKey = () => (v3 ? "woods-v3-track" : "woods-v2-track");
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
    this.stream = traceStreams(this.world);
  }

  /** distance from (x, z) to the nearest stream centreline minus its half-width (negative = in the water) */
  private streamGap(x: number, z: number) {
    return streamGap(this.stream, x, z);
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

  /** Animated-water clock: view.ts sync() passes the race time (visual only). */
  tick(time: number) {
    this.riverTime.value = time;
    const env = this.v.scene.environment;
    if (env && this.riverMat && this.riverMat.envMap !== env) {
      this.riverMat.envMap = env;
      this.riverMat.needsUpdate = true;
    }
  }

  /**
   * River water: flat-shaded geometry, every look in the fragment shader. Per vertex aRiver = (flow direction x, z,
   * depth m) and aMask (0..1 coverage). Ripples are value noise advected along the flow by the race time; alpha rises
   * with depth and with Fresnel, so grazing views mirror the sky / trees (PMREM env, roughness 0.04) and steep views
   * show the stream bed through the water; foam streaks where it runs shallow.
   */
  private riverMaterial() {
    const m = new THREE.MeshStandardMaterial({
      color: 0xffffff, roughness: this.v3 ? 0.05 : 0.04, metalness: 0, transparent: true, depthWrite: false, envMapIntensity: this.v3 ? 0.55 : 0.75,
      polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4,
    });
    if (this.v3) m.customProgramCacheKey = () => "woods-v3-river";
    m.onBeforeCompile = (sh) => {
      sh.uniforms.uTime = this.riverTime;
      if (this.v3) Object.assign(sh.uniforms, { uRvRefl: this.u3.uRvRefl, uRvRip: this.u3.uRvRip, uRvA0: this.u3.uRvA0 });
      sh.uniforms.uFogRefl = { value: new THREE.Color().setRGB(WOODS_V2.fog[0], WOODS_V2.fog[1], WOODS_V2.fog[2], THREE.LinearSRGBColorSpace) };
      sh.vertexShader = sh.vertexShader
        .replace("#include <common>", "#include <common>\nattribute vec3 aRiver;\nattribute float aMask;\nvarying vec3 vRiver;\nvarying float vMask;\nvarying vec3 vRPos;")
        .replace("#include <begin_vertex>", "#include <begin_vertex>\nvRiver = aRiver; vMask = aMask; vRPos = (modelMatrix * vec4(transformed, 1.0)).xyz;");
      sh.fragmentShader = sh.fragmentShader
        .replace("#include <common>", `#include <common>
uniform float uTime;
uniform vec3 uFogRefl;
${this.v3 ? "uniform float uRvRefl; uniform float uRvRip; uniform float uRvA0;" : ""}
varying vec3 vRiver;
varying float vMask;
varying vec3 vRPos;
float rvh(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float rvn(vec2 p) {
  vec2 i = floor(p); vec2 f = fract(p); vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(rvh(i), rvh(i + vec2(1.0, 0.0)), u.x), mix(rvh(i + vec2(0.0, 1.0)), rvh(i + vec2(1.0, 1.0)), u.x), u.y);
}
// q = (along the flow, across it): crests lie across the flow and drift downstream, small ones faster
float rvRip(vec2 q) {
  return rvn(vec2(q.x * 2.2 - uTime * 1.6, q.y * 0.7)) * 0.5 + rvn(vec2(q.x * 5.5 - uTime * 2.7, q.y * 1.6 + 3.7)) * 0.32
       + rvn(vec2(q.x * 12.0 - uTime * 4.2, q.y * 4.0 - 1.3)) * 0.18;
}`)
        .replace("#include <color_fragment>", `#include <color_fragment>
  float rDep = vRiver.z;
  float rFres = 0.0;
  diffuseColor.rgb = ${this.v3
    ? "mix(vec3(0.05, 0.052, 0.024), vec3(0.006, 0.014, 0.008), smoothstep(0.0, 0.45, rDep))"
    : "mix(vec3(0.09, 0.1, 0.07), vec3(0.018, 0.028, 0.024), smoothstep(0.0, 0.25, rDep))"};`)
        .replace("#include <emissivemap_fragment>", `#include <emissivemap_fragment>
  // the mirrored forest is seen through the same haze as the forest itself: the env probe is un-hazed, so grazing
  // reflections are pulled towards the fog colour
  totalEmissiveRadiance += uFogRefl * rFres * ${this.v3 ? "0.07" : "0.2"};`)
        .replace("#include <aomap_fragment>", this.v3 ? "#include <aomap_fragment>\nreflectedLight.indirectSpecular *= uRvRefl;" : "#include <aomap_fragment>")
        .replace("#include <normal_fragment_maps>", `#include <normal_fragment_maps>
  {
    vec2 fd = normalize(vRiver.xy + vec2(1e-5, 0.0));
    vec2 fpp = vec2(-fd.y, fd.x);
    vec2 q = vec2(dot(vRPos.xz, fd), dot(vRPos.xz, fpp));
    float e = 0.05;
    float h0 = rvRip(q);
    vec2 g = vec2(rvRip(q + vec2(e, 0.0)) - h0, rvRip(q + vec2(0.0, e)) - h0) / e * ${this.v3 ? "uRvRip" : "0.03"};
    vec2 gw = fd * g.x + fpp * g.y;
    normal = normalize((viewMatrix * vec4(normalize(vec3(-gw.x, 1.0, -gw.y)), 0.0)).xyz);
    float fres = pow(1.0 - clamp(dot(normal, normalize(vViewPosition)), 0.0, 1.0), ${this.v3 ? "7.0" : "5.0"});
    rFres = fres;
    float body = ${this.v3 ? "uRvA0 + (0.97 - uRvA0) * smoothstep(0.02, 0.35, rDep)" : "0.55 + 0.37 * smoothstep(0.02, 0.2, rDep)"};
    // thin foam lines drawn out along the flow where it runs over the shallow lip
    float foam = smoothstep(0.82, 0.95, rvn(vec2(q.x * 0.3 - uTime * 0.9, q.y * 5.0))) * (1.0 - smoothstep(0.03, 0.09, rDep));
    diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.42, 0.42, 0.39), foam * ${this.v3 ? "0.22" : "0.4"});
    diffuseColor.a = vMask * clamp(max(mix(body, 1.0, fres), foam * 0.5), 0.0, 1.0);
  }`);
    };
    return m;
  }

  private addStreams() {
    const v = this.v;
    const w = this.world;
    const bedMat = new THREE.MeshStandardMaterial({ color: this.v3 ? 0x41392f : 0x5e564a, roughness: 0.42, metalness: 0, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 });
    // wet banks: dark soaked soil fading out 0.8 hw past the water's edge (vertex alpha)
    // (Lambert: a glossy GGX sheet catches the low backlight at grazing angles and reads as a pale path)
    const bankMat = new THREE.MeshLambertMaterial({
      color: 0xffffff, vertexColors: true, transparent: true, depthWrite: false,
      polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1,
    });
    const waterMat = this.riverMaterial();
    this.riverMat = waterMat;
    const gd = this.v3 ? "v3" : "ground";
    void Promise.all([v.tex(`${A}/${gd}/bed_diff.jpg`, true), v.tex(`${A}/${gd}/bed_nor.jpg`, false)]).then(([d, n]) => {
      bedMat.map = d;
      bedMat.normalMap = n;
      bedMat.needsUpdate = true;
    });
    const fords = fordWaters(w, this.stream, (x, z) => heightAt(w, x, z));
    this.stream.forEach((line, li) => {
      const ford = fords[li];
      // stream frame at each point: tangent, distance along, lateral offset from the ford (|lat| = t of traceStreams)
      const tan: [number, number][] = [];
      const lat: number[] = [];
      let along = 0;
      const alongs: number[] = [];
      for (let i = 0; i < line.length; i++) {
        const p = line[i]!;
        const a = line[Math.max(0, i - 1)]!;
        const b = line[Math.min(line.length - 1, i + 1)]!;
        const m = Math.hypot(b.x - a.x, b.z - a.z) || 1;
        tan.push([(b.x - a.x) / m, (b.z - a.z) / m]);
        if (i > 0) along += Math.hypot(p.x - line[i - 1]!.x, p.z - line[i - 1]!.z);
        alongs.push(along);
        lat.push(ford ? (p.x - ford.x) * ford.lx + (p.z - ford.z) * ford.lz : 1e9);
      }
      const flow = ford?.flow ?? 1;
      const ribbon = (name: string, mat: THREE.Material, ks: number[], lift: number, keep: (i: number) => boolean,
        extra?: (geo: THREE.BufferGeometry, rows: number[]) => void) => {
        const pos: number[] = [];
        const uv: number[] = [];
        const idx: number[] = [];
        const rows: number[] = [];
        const nk = ks.length;
        for (let i = 0; i < line.length; i++) {
          if (!keep(i) && !keep(i - 1)) continue;
          const p = line[i]!;
          const [tx, tz] = tan[i]!;
          for (const k of ks) {
            const x = p.x - tz * p.hw * k;
            const z = p.z + tx * p.hw * k;
            pos.push(x, this.groundY(x, z) + lift, z);
            uv.push((k * p.hw) / 2.9, alongs[i]! / 2.9);
          }
          rows.push(i);
        }
        for (let r = 0; r < rows.length - 1; r++) {
          if (rows[r + 1] !== rows[r]! + 1 || !keep(rows[r]!)) continue;
          for (let k = 0; k < nk - 1; k++) {
            const a = r * nk + k;
            idx.push(a, a + 1, a + nk, a + 1, a + nk + 1, a + nk); // counter-clockwise seen from above
          }
        }
        if (!idx.length) return;
        const geo = new THREE.BufferGeometry();
        geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
        geo.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
        geo.setIndex(idx);
        geo.computeVertexNormals();
        extra?.(geo, rows);
        const mesh = new THREE.Mesh(geo, mat);
        mesh.receiveShadow = mat !== this.riverMat; // water: reflections, not shadow-map stair steps
        mesh.name = name;
        v.stage.add(mesh);
        return mesh;
      };
      const all = () => true;
      // banks under everything (k in hw units), alpha: 0 at the outer edge, soaked at the waterline
      const bankK = [-1.8, -1.3, -0.9, 0, 0.9, 1.3, 1.8];
      const bankA = [0, 0.75, 0.85, 0.85, 0.85, 0.75, 0];
      ribbon("woods-streambank", bankMat, bankK, 0.025, all, (geo, rows) => {
        const col: number[] = [];
        for (let r = 0; r < rows.length; r++) for (const a of bankA) col.push(0.05, 0.04, 0.03, a);
        geo.setAttribute("color", new THREE.Float32BufferAttribute(col, 4));
      });
      ribbon("woods-streambed", bedMat, [-1, -0.5, 0, 0.5, 1], 0.035, all);
      // running water off the road (the ford grid below covers |lat| <= ford.lat)
      const off = (i: number) => i >= 0 && i < line.length && Math.abs(lat[i]!) >= (ford ? ford.lat - 0.5 : 0);
      const wk = [-0.85, -0.64, -0.42, 0, 0.42, 0.64, 0.85];
      ribbon("woods-water", waterMat, wk, 0.06, off, (geo, rows) => {
        const rv: number[] = [];
        const mk: number[] = [];
        for (const i of rows) {
          const [tx, tz] = tan[i]!;
          const dir = Math.sign(lat[i + 1 < line.length ? i + 1 : i]! - lat[i - 1 >= 0 ? i - 1 : i]!) || 1;
          for (const k of wk) {
            const kk = Math.abs(k) / 0.85;
            rv.push(tx * dir * flow, tz * dir * flow, 0.03 + 0.17 * (1 - kk * kk));
            mk.push(1 - THREE.MathUtils.smoothstep(kk, 0.55, 1.0));
          }
        }
        geo.setAttribute("aRiver", new THREE.Float32BufferAttribute(rv, 3));
        geo.setAttribute("aMask", new THREE.Float32BufferAttribute(mk, 1));
      });
      if (ford) this.addFordWater(ford, line, waterMat);
    });
    // wet stones on the banks and in the shallows
    const pebbles = layoutPebbles(w, this.stream);
    const geo = new THREE.IcosahedronGeometry(0.5, 1);
    const p = geo.getAttribute("position") as THREE.BufferAttribute;
    for (let i = 0; i < p.count; i++) {
      const f = 0.82 + 0.3 * vnoise(p.getX(i) * 4.1 + 3, p.getZ(i) * 4.1 + p.getY(i) * 2.3);
      p.setXYZ(i, p.getX(i) * f, Math.max(p.getY(i), -0.2) * f, p.getZ(i) * f);
    }
    geo.computeVertexNormals();
    const stoneMat = new THREE.MeshStandardMaterial({ color: 0x6d675d, roughness: 0.38, metalness: 0 });
    void v.tex(`${A}/${gd}/bed_diff.jpg`, true).then((d: THREE.Texture) => {
      stoneMat.map = d;
      stoneMat.needsUpdate = true;
    });
    this.instanced("woods-pebbles", geo, stoneMat, pebbles.map((q) => this.place(q)));
  }

  /**
   * Water filling the physics ford: a grid in the road frame at the ford (along -> a0..a1, across +-lat). Flat at the
   * still-water level over the dip, a thin running sheet (ground + 6 cm) where the stream crosses the higher road edge.
   * Coverage = stream ribbon (0.85 hw) or dip (ground below the level), faded at |lat| -> lat.
   */
  private addFordWater(f: FordWater, line: StreamPoint[], mat: THREE.Material) {
    const step = 0.5;
    const na = Math.round((f.a1 - f.a0) / step) + 1;
    const nl = Math.round((2 * f.lat) / step) + 1;
    const pos: number[] = [];
    const rv: number[] = [];
    const mk: number[] = [];
    const idx: number[] = [];
    for (let i = 0; i < na; i++)
      for (let j = 0; j < nl; j++) {
        const a = f.a0 + i * step;
        const l = -f.lat + j * step;
        const x = f.x + f.tx * a + f.lx * l;
        const z = f.z + f.tz * a + f.lz * l;
        const g = this.groundY(x, z);
        let k = Infinity;
        for (const p of line) k = Math.min(k, Math.hypot(x - p.x, z - p.z) / (0.85 * p.hw));
        const rib = 1 - THREE.MathUtils.smoothstep(k, 0.55, 1.0);
        const dip = THREE.MathUtils.smoothstep(f.level - g, 0.0, 0.04);
        const y = rib > 0 ? Math.max(f.level, g + 0.06) : f.level;
        pos.push(x, y, z);
        rv.push(f.lx * f.flow, f.lz * f.flow, Math.max(f.level - g, 0.04));
        const ends = THREE.MathUtils.smoothstep(a - f.a0, 0, 2.5) * THREE.MathUtils.smoothstep(f.a1 - a, 0, 2.5);
        mk.push(Math.max(rib, dip * ends) * (1 - THREE.MathUtils.smoothstep(Math.abs(l), f.lat - 1, f.lat)));
      }
    for (let i = 0; i < na - 1; i++)
      for (let j = 0; j < nl - 1; j++) {
        const a = i * nl + j;
        if (mk[a]! + mk[a + 1]! + mk[a + nl]! + mk[a + nl + 1]! <= 0) continue;
        idx.push(a, a + nl, a + 1, a + 1, a + nl, a + nl + 1);
      }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute("aRiver", new THREE.Float32BufferAttribute(rv, 3));
    geo.setAttribute("aMask", new THREE.Float32BufferAttribute(mk, 1));
    geo.setIndex(idx);
    geo.computeVertexNormals();
    const n = geo.getAttribute("normal") as THREE.BufferAttribute;
    for (let i = 0; i < n.count; i++) n.setXYZ(i, 0, 1, 0);
    const mesh = new THREE.Mesh(geo, mat);
    mesh.name = "woods-fordwater";
    this.v.stage.add(mesh);
  }

  // ---------------------------------------------------------------------------------------------------------- trees
  /** Positions off the road (past the physics wall), out of the stream, Poisson-ish via a 2 m occupancy grid. */
  private spots(seed: number, count: number, latMin: number, latMax: number, minGap: number, taken: Map<number, number[]>) {
    return spots(this.world, this.stream, seed, count, latMin, latMax, minGap, taken);
  }

  /**
   * The conifer stand (woods-layout.ts layoutTrees): tall firs = bark trunk + 3D crown on the upper part, young firs and
   * saplings = 3D crown down to the ground (thin stem inside). Crowns are woods-crown.ts meshes, scaled uniformly by the
   * crown height and tinted per tree; the old flat impostor cards (trees/fir_{diff,alpha,nor}.jpg) are no longer drawn.
   */
  private addTrees() {
    const v = this.v;
    const w = this.world;
    const foliage = crownMaterial(this.v3);
    const stem = new THREE.MeshStandardMaterial({ color: 0x6b5a48, roughness: 0.95 });
    const depth = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, alphaTest: 0.42, side: THREE.DoubleSide });
    void Promise.all([v.tex(`${A}/trees/fir_branch_diff.jpg`, true), v.tex(`${A}/trees/fir_branch_alpha.jpg`, false)]).then(([d, a]) => {
      for (const t of [d, a]) {
        t.wrapS = THREE.ClampToEdgeWrapping;
        t.wrapT = THREE.ClampToEdgeWrapping;
        t.anisotropy = 4;
      }
      foliage.map = d;
      foliage.alphaMap = a;
      foliage.needsUpdate = true;
      depth.alphaMap = a;
      depth.needsUpdate = true;
    });
    const trees = layoutTrees(w, this.stream);
    const geos = CROWNS.map((_, i) => crownGeometry(i));
    for (const g of geos) v.keepGeo.add(g);
    const lists: Place[][] = CROWNS.map(() => []);
    const trunks: { x: number; y: number; z: number; h: number; r: number; ry: number; tiltX: number; tiltZ: number }[] = [];
    for (const t of trees) {
      const y = this.groundY(t.x, t.z);
      // woods_v3: per-tree tint pulled towards the mean (0.93), so neighbouring crowns read as one stand, not patches
      const tt = this.v3 ? t.tint.map((c) => 0.93 + (c - 0.93) * 0.4) : t.tint;
      const tint = new THREE.Color().setRGB(tt[0]!, tt[1]!, tt[2]!, THREE.SRGBColorSpace).getHex();
      lists[t.variant]!.push({ x: t.x, y: y + t.crownY, z: t.z, s: t.crownH, ry: t.ry, tint });
      if (t.trunk) trunks.push({ x: t.x, y, z: t.z, ...t.trunk });
    }
    lists.forEach((places, i) => {
      const mesh = this.instanced(`woods-fir-${i}`, geos[i]!, [foliage, stem], places);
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
      stem.map = d;
      stem.needsUpdate = true;
    });
    if (this.v3) {
      // woods_v3 bark: darker, mossy, wetter at the foot (height above ground from the instance scale), fine vertical streaking
      bark.customProgramCacheKey = () => "woods-v3-bark";
      bark.onBeforeCompile = (shader: any) => {
        shader.vertexShader = shader.vertexShader
          .replace("#include <common>", "#include <common>\nvarying float vFoot;")
          .replace("#include <begin_vertex>", "#include <begin_vertex>\nvFoot = position.y * length(instanceMatrix[1].xyz);");
        shader.fragmentShader = shader.fragmentShader
          .replace("#include <common>", `#include <common>\nvarying float vFoot;\n${GLSL_NOISE}`)
          .replace("#include <map_fragment>", `#include <map_fragment>
  {
    float low = 1.0 - smoothstep(0.0, 2.2, vFoot);
    float mn = wNoise(vec2(vMapUv.x * 5.0, vFoot * 1.7)) * 0.65 + wNoise(vec2(vMapUv.x * 17.0, vFoot * 6.0)) * 0.35;
    float moss = low * smoothstep(0.35, 0.75, mn);
    diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * vec3(0.62, 0.8, 0.42), moss * 0.85);
    diffuseColor.rgb *= mix(0.55, 1.0, smoothstep(0.0, 0.7, vFoot)) * (0.85 + 0.3 * wNoise(vec2(vMapUv.x * 3.0, vFoot * 0.35)));
  }`);
      };
    }
    const tm = new THREE.InstancedMesh(trunkGeo, bark, trunks.length);
    tm.castShadow = true;
    tm.receiveShadow = true;
    const dummy = new THREE.Object3D();
    trunks.forEach((t, i) => {
      dummy.position.set(t.x, t.y - 0.2, t.z);
      dummy.rotation.set(t.tiltX, t.ry, t.tiltZ);
      dummy.scale.set(t.r, t.h, t.r);
      dummy.updateMatrix();
      tm.setMatrixAt(i, dummy.matrix);
    });
    tm.instanceMatrix.needsUpdate = true;
    tm.name = "woods-trunk";
    v.stage.add(tm);
    v.keepGeo.add(trunkGeo);
    if (this.v3) this.addContactAO(trunks.map((t) => ({ x: t.x, y: t.y, z: t.z, r: t.r * 3.2 })));
  }

  /**
   * woods_v3 contact shadows: a soft dark disc on the ground under each trunk (the screen-space AO the software
   * rasterizer cannot afford): radial alpha, multiplied into the ground, no depth write, fogged like everything else.
   */
  private addContactAO(spots: { x: number; y: number; z: number; r: number }[]) {
    if (!spots.length) return;
    const c = document.createElement("canvas");
    c.width = c.height = 64;
    const g = c.getContext("2d")!;
    const grad = g.createRadialGradient(32, 32, 0, 32, 32, 32);
    grad.addColorStop(0, "rgba(0,0,0,0.62)");
    grad.addColorStop(0.45, "rgba(0,0,0,0.3)");
    grad.addColorStop(1, "rgba(0,0,0,0)");
    g.fillStyle = grad;
    g.fillRect(0, 0, 64, 64);
    const tex = new THREE.CanvasTexture(c);
    const mat = new THREE.MeshBasicMaterial({
      map: tex, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4,
    });
    const geo = new THREE.PlaneGeometry(2, 2);
    geo.rotateX(-Math.PI / 2);
    const mesh = new THREE.InstancedMesh(geo, mat, spots.length);
    const d = new THREE.Object3D();
    spots.forEach((p, i) => {
      d.position.set(p.x, p.y + 0.05, p.z);
      d.scale.set(p.r, 1, p.r);
      d.updateMatrix();
      mesh.setMatrixAt(i, d.matrix);
    });
    mesh.instanceMatrix.needsUpdate = true;
    mesh.name = "woods-contact-ao";
    mesh.renderOrder = 1;
    mesh.frustumCulled = false;
    this.v.stage.add(mesh);
    this.v.keepGeo.add(geo);
  }

  private instanced(name: string, geo: THREE.BufferGeometry, mat: THREE.Material | THREE.Material[], places: Place[]) {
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
              if (this.v3) this.upgradeModelMaterial(n, o.material);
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
        if (this.v3) void Promise.all(this.v3Tex).then(() => (this.modelsDone = true));
        else this.modelsDone = true;
      })
      .catch((e: unknown) => console.warn("woods models", e));
  }

  /**
   * woods_v3: the glb's 512 px textures are swapped for the 1k Poly Haven ones (same UVs; scripts/woods/woods_v3_assets.py)
   * and the scan's own AO map is switched on. glTF UVs: flipY off.
   */
  private upgradeModelMaterial(name: string, mat: THREE.MeshStandardMaterial) {
    const load = (suffix: string, color: boolean) =>
      new THREE.TextureLoader().loadAsync(`${A}/v3/models/${name}_${suffix}.jpg`).then((t) => {
        t.flipY = false;
        t.wrapS = THREE.RepeatWrapping;
        t.wrapT = THREE.RepeatWrapping;
        t.colorSpace = color ? THREE.SRGBColorSpace : THREE.NoColorSpace;
        t.anisotropy = 8;
        return t;
      });
    const done = Promise.all([load("diff", true), load("nor", false), load("arm", false)])
      .then(([d, n, arm]) => {
        mat.map = d;
        mat.normalMap = n;
        mat.roughnessMap = arm;
        mat.metalnessMap = null;
        mat.metalness = 0;
        mat.aoMap = arm;
        mat.aoMapIntensity = 0.9;
        mat.envMapIntensity = 1.0;
        mat.needsUpdate = true;
      })
      .catch((e: unknown) => console.warn("woods v3 model textures", name, e));
    this.v3Tex.push(done);
  }

  private placeModels(lib: Map<string, { geo: THREE.BufferGeometry; mat: THREE.Material; size: THREE.Vector3 }[]>) {
    const w = this.world;
    const logA = lib.get("dead_tree_trunk")?.[0];
    const layout = layoutModels(w, this.stream, (x, z) => heightAt(w, x, z), {
      logA: logA ? { x: logA.size.x, y: logA.size.y, z: logA.size.z } : null,
      rockParts: (lib.get("rock_moss_set_01") ?? []).map((p) => ({ y: p.size.y })),
      branchParts: (lib.get("dry_branches_medium_01") ?? []).length,
    });
    for (const [key, parts] of Object.entries(layout)) {
      // the two physics logs are drawn with the scanned trunk (same footprint as the default look's cylinders)
      const name = key === "dead_tree_trunk_phys" ? "dead_tree_trunk" : key;
      parts.forEach((places, part) => {
        const p = lib.get(name)?.[part];
        if (p && places) this.instanced(`woods-${name}-${part}`, p.geo, p.mat, places.map((q) => this.place(q, key.startsWith("dead_tree_trunk") && !q.exact ? 0xf0f0f0 : undefined)));
      });
    }
  }

  /** woods-layout place -> instance: `exact` places carry their absolute height in yOff, others sit on groundY. */
  private place(q: LayoutPlace, tint?: number): Place {
    const y = q.exact ? q.yOff : this.groundY(q.x, q.z) + q.yOff;
    const t = q.tint ? new THREE.Color().setRGB(q.tint[0], q.tint[1], q.tint[2]).getHex() : tint;
    return { x: q.x, y, z: q.z, s: q.s, ry: q.ry, wide: q.wide, flat: q.flat, deep: q.deep, tint: t };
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
    const bushGeo = v.bushGeo ?? v.shrubGeo;
    const bushMat = v.bushMat ?? v.shrubMat;
    const more = Boolean(v.shrubGeo && v.shrubMat && v.bushGeo);
    const lay = layoutPlants(w, this.stream, (x, z) => heightAt(w, x, z), more);
    // the physics bushes (hazard kind "bush") exactly as the default look draws them
    this.instanced("woods-plant-bush-phys", bushGeo, bushMat, lay.phys.map((q) => this.place(q)));
    this.instanced("woods-plant-fern", v.fernGeo, v.fernMat, lay.ferns.map((q) => this.place(q)));
    this.instanced("woods-plant-bush", bushGeo, bushMat, lay.shrubs.map((q) => this.place(q, 0xd8e0c8)));
    if (more) this.instanced("woods-plant-shrub", v.shrubGeo, v.shrubMat, lay.extra.map((q) => this.place(q)));
    this.plantsDone = true;
  }
}
