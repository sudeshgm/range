/**
 * Moon and Europa scenes (viewer and the rover cameras, through scripts/woods/cam.ts ?world=). view.ts hands the whole
 * stage to SpaceScene when world.id is "moon" or "europa"; hellas / underwood / circuit never come here, so their looks are
 * untouched. Everything here is visual: physics reads worlds.ts heightAt / hazards and plant.ts only, and the ground
 * drawn near the route IS heightAt (every vertex), so what the cameras see is what the wheels drive on.
 *
 * Light (docs/WORLDS_MOON_EUROPA.md): no atmosphere, so no fog, no sky light, a black sky; one hard-shadowed sun; the only
 * fill is sunlight bounced off the ground (hemisphere light: black sky colour, ground colour = albedo x sun irradiance),
 * which is what lights shadowed rock faces on an airless body. Europa gets 1 / 5.2^2 = 1 / 27 of the lunar sunlight;
 * its camera exposure is set +3.0 EV over the Moon's, as a real camera would (exposure is a camera setting, not light).
 * Lunar regolith: lunar-Lambert photometric function (McEwen 1991) with Hapke's shadow-hiding opposition surge, so the
 * ground does not darken towards the limb like a Lambert surface and brightens around the antisolar point.
 * Sky bodies are drawn at infinity (no depth test, like the hellas horizon band), sized and placed for the site:
 * Earth 1.90 deg wide at 20.9 deg elevation in the west, 85 % lit; Jupiter 12.2 deg wide at 14.7 deg, 85 % lit.
 * No stars: the exposure that renders sunlit ground leaves them far below the noise floor (Apollo surface photos show none).
 *
 * Assets: public/assets/space/ (scripts/space/make_space_assets.py, NASA public-domain sources; ASSETS.md).
 */
import * as THREE from "three";
import { DRIVERS } from "./drivers";
import { basis } from "./plant";
import { heightAt, projectGeom, reliefOne, type Relief, type World } from "./worlds";
import type { DriverId } from "./types";

const A = "/assets/space";
/** PIA07782 map mean is ~0.33 linear; Jupiter's geometric albedo is 0.52 (NASA Jupiter fact sheet). */
const JUPITER_ALB = 0.52 / 0.33;

export function isSpaceWorld(world: World | { id: string }) {
  return world.id === "moon" || world.id === "europa";
}

/** Look constants per world (docs/WORLDS_MOON_EUROPA.md lists the sources). */
export const SPACE = {
  moon: {
    radius: 1737.4e3, // m, mean radius (NASA fact sheet)
    sunE: 1, // solar irradiance / 1 AU value (the Moon is at ~1 AU)
    sunI: 15, // three.js light intensity for 1 AU: the photographic scale shared by both worlds
    exposure: 0.38, // camera exposure: sunlit mare ground lands at ~0.45 display, like a well-exposed Apollo Hasselblad frame
    albedo: 0.095, // mare soil normal albedo 0.07-0.12 (Lunar Sourcebook ch. 9); 0.095 = Apollo 11 / 12 / 17 frames after the round-1 side-by-side
    tint: [1.03, 1.0, 0.96] as const, // lunar soil is only gently red-sloped; Apollo film scans read R/B 0.96-1.07 (round 1)
    texSat: 0.3, // share of the photo tile's own colour cast kept
    fade: [2, 12, 0.85, 0.8] as const, // photo-tile contrast / normal strength fade out between 2 m and 12 m from the camera (round 2)
    texClamp: [0.3, 0.35] as const, // soft limits of the tile's relative luminance: 1 - 0.45 .. 1 + 0.5
    craterStr: 0.4, // craterlet normal-map strength (was 0.85: at 14 deg sun a 12 deg rms slope turns half the ground black; round 3)
    texK: 0.3, // photo-tile contrast kept (round 3: Apollo 11 soil at 1-6 m is smooth and low-contrast; the bootprint crop is a disturbed, rougher patch)
    rockAlbedo: 0.16,
    trackDark: 0.9, // disturbed regolith (wheel and boot tracks) is darker: LROC NAC views of the Apollo sites
    phot: { lunar: 1, B0: 1.0, h: 0.06, k: 0.68 }, // McEwen L(g); Hapke B0, h (Helfenstein & Veverka 1987); k: flat ground ~ Lambert
    ambient: 0.002, // lens flare / scatter floor, fraction of the sun (shadows on Apollo film are not quite black)
    regolithTile: 0.45, // m: the photo tile (the Apollo 11 bootprint photo crop spans ~0.35 m of ground: the bootprint is ~0.32 m long)
    craterTile: 8, // m: craterlet normal tile
    far: 2700, // m: the ground mesh runs past the horizon (2.24 km for a 1.45 m eye on a 1737 km sphere)
  },
  europa: {
    radius: 1560.8e3,
    sunE: 1 / 27.04, // 5.2 AU
    sunI: 15,
    exposure: 0.38 * 2 ** 3.0, // +3.0 EV over the Moon: ice at 0.65 albedo under 1/27 sun is 0.20x the lunar regolith radiance (+2.3 EV equalises them); +0.7 EV more exposes for white ice, as a photographer would
    albedo: 0.58, // trailing hemisphere (75E) normal albedo ~0.55-0.6, darker than the leading side (0.65-0.7; Buratti & Veverka 1983) because of the radiolytic sulfur-rich dark material (Juno PIA25696 / Galileo PIA00502)
    tint: [1.04, 1.0, 0.9] as const,
    texSat: 0.4,
    fade: [10, 60, 0.3, 0.3] as const,
    texK: 0.55,
    craterStr: 0.3, // round 2: sub-metre craterlets far sparser than the Moon (young surface); the normal map is the Moon's equilibrium population, so scale it down
    texClamp: [0.5, 0.6] as const,
    nonIce: [0.74, 0.62, 0.5] as const, // reddish-brown lineae / chaos material relative to ice (Galileo SSI colour)
    rockAlbedo: 0.7,
    trackDark: 0.9,
    phot: { lunar: 0, B0: 0.5, h: 0.02, k: 1.0 }, // bright icy surface ~ Lambert; narrow opposition surge (Domingue et al. 1991)
    ambient: 0.002,
    regolithTile: 2.0,
    craterTile: 8,
    far: 2600,
  },
};

type Look = typeof SPACE.moon | typeof SPACE.europa;

function hash1(n: number) {
  const s = Math.sin(n * 127.1 + 311.7) * 43758.5453;
  return s - Math.floor(s);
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

/** Linear-space THREE.Color from raw components (no sRGB decode). */
function lin(r: number, g: number, b: number) {
  return new THREE.Color().setRGB(r, g, b, THREE.LinearSRGBColorSpace);
}

// ------------------------------------------------------------------------------------------------- photometric shader
const PHOT_PARS = `
  uniform vec3 uSunView;
  uniform float uLunar;
  uniform float uB0;
  uniform float uHh;
  uniform float uPhotK;
  uniform float uTrackDark;
  uniform float uMacro;
  uniform sampler2D uCraterNor;
  uniform float uCraterK;
  uniform sampler2D uLineae;
  uniform float uLinK;
  uniform vec3 uNonIce;
  uniform float uSat;
  uniform float uFadeA;
  uniform float uFadeB;
  uniform float uFadeTex;
  uniform float uFadeNor;
  uniform float uTexK;
  uniform float uCraterStr;
  uniform float uTexLo;
  uniform float uTexHi;
  float spFd = 0.0;
  varying vec2 vWorldXZ;
  varying vec3 vLane;
  float spHash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
  float spNoise(vec2 p) {
    vec2 i = floor(p); vec2 f = fract(p); vec2 u = f * f * (3.0 - 2.0 * f);
    float a = spHash(i), b = spHash(i + vec2(1.0, 0.0)), c = spHash(i + vec2(0.0, 1.0)), d = spHash(i + vec2(1.0, 1.0));
    return a + (b - a) * u.x + (c - a) * u.y + (a - b - c + d) * u.x * u.y;
  }
  // lunar-Lambert reflectance relative to Lambert: r = 2 L mu0 / (mu0 + mu) + (1 - L) mu0, returned divided by mu0
  float photFactor(vec3 n, vec3 l, vec3 v) {
    float mu0 = max(dot(n, l), 0.0);
    float mu = max(dot(n, v), 0.02);
    float cg = clamp(dot(l, v), -1.0, 1.0);
    float g = acos(cg);
    float gd = degrees(g);
    float L = uLunar * clamp(1.0 - 0.019 * gd + 2.42e-4 * gd * gd - 1.46e-6 * gd * gd * gd, 0.0, 1.0);
    float f = 2.0 * L / (mu0 + mu) + (1.0 - L);
    float B = 1.0 + uB0 / (1.0 + tan(min(g, 3.0) * 0.5) / uHh);
    return f * B * uPhotK;
  }
  // wheel tracks of earlier traverses in the lane (vLane.x = lateral, y = along, z = 1 on the route ribbon)
  float trackMask() {
    if (vLane.z < 0.5) return 0.0;
    float lat = vLane.x;
    float s = vLane.y;
    float m = 0.0;
    for (int k = 0; k < 3; k++) {
      float fk = float(k);
      float off = (fk - 1.0) * 1.15 + 0.35 * sin(s * (0.011 + fk * 0.004) + fk * 2.1);
      for (int w = 0; w < 2; w++) {
        float c = off + (float(w) * 2.0 - 1.0) * 0.915;
        float d = abs(lat - c);
        m = max(m, (1.0 - smoothstep(0.08, 0.14, d)) * (0.55 + 0.45 * spNoise(vec2(s * 0.7, fk * 7.0 + float(w)))));
      }
    }
    return m;
  }
`;

function photometric(mat: THREE.Material, look: Look, sunDir: THREE.Vector3, crater: THREE.Texture | null, key: string, lane = true) {
  const uniforms = {
    uSunView: { value: new THREE.Vector3() },
    uLunar: { value: look.phot.lunar },
    uB0: { value: look.phot.B0 },
    uHh: { value: look.phot.h },
    uPhotK: { value: look.phot.k },
    uTrackDark: { value: lane ? look.trackDark : 1 },
    uMacro: { value: 1 },
    uCraterNor: { value: crater },
    uCraterK: { value: crater ? 1 / look.craterTile : 0 },
    uLineae: { value: null as THREE.Texture | null },
    uLinK: { value: 0 },
    uNonIce: { value: new THREE.Vector3(1, 1, 1) },
    uSat: { value: look.texSat },
    uFadeA: { value: look.fade[0] },
    uFadeB: { value: look.fade[1] },
    uFadeTex: { value: look.fade[2] },
    uFadeNor: { value: look.fade[3] },
    uTexK: { value: look.texK },
    uCraterStr: { value: look.craterStr },
    uTexLo: { value: look.texClamp[0] },
    uTexHi: { value: look.texClamp[1] },
  };
  mat.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", "#include <common>\nattribute vec3 aLane;\nvarying vec2 vWorldXZ;\nvarying vec3 vLane;")
      .replace(
        "#include <worldpos_vertex>",
        "#include <worldpos_vertex>\nvWorldXZ = (modelMatrix * vec4(transformed, 1.0)).xz;\nvLane = aLane;",
      );
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", "#include <common>\n" + PHOT_PARS)
      .replace(
        "#include <map_fragment>",
        `spFd = smoothstep(uFadeA, uFadeB, length(vViewPosition));
         #ifdef USE_MAP
         {
           // anti-tiling: the photo tile blended with a rotated, rescaled copy of itself on a world-space noise mask
           vec2 uvB = mat2(0.8, -0.6, 0.6, 0.8) * vMapUv * 0.43 + vec2(0.37, 0.71);
           float nB = smoothstep(0.3, 0.7, spNoise(vWorldXZ * 0.21 + 3.0));
           vec4 tA = texture2D(map, vMapUv);
           vec4 tB = texture2D(map, uvB);
           vec4 tx = mix(tA, tB, nB);
           // film scans carry their colour cast: keep uSat of the chroma, and let the tile's pebble-scale contrast die
           // out with distance (a 0.45 m tile seen at 20 m is sub-pixel noise in a real photograph, not gravel)
           float lm = dot(tx.rgb, vec3(0.2126, 0.7152, 0.0722));
           // the bootprint photo has its own cast shadows and glints baked in (low sun): soft-limit them to about 0.6-1.45 x the tile mean (tanh, no plateaus)
           // so the scene's own sun does the shading (otherwise every pebble has two shadows, one of them in the wrong direction)
           float rl = lm / 0.214 - 1.0;
           rl = rl > 0.0 ? uTexHi * tanh(rl / uTexHi) : -uTexLo * tanh(-rl / uTexLo);
           tx.rgb *= (1.0 + rl) / max(lm / 0.214, 1e-3);
           lm = dot(tx.rgb, vec3(0.2126, 0.7152, 0.0722));
           tx.rgb = mix(vec3(lm), tx.rgb, uSat);
           tx.rgb = mix(vec3(0.214), tx.rgb, uTexK);
           tx.rgb = mix(tx.rgb, vec3(0.214), uFadeTex * spFd);
           diffuseColor *= tx;
         }
         #endif
         {
           // macro albedo variation (breaks the photo tile; +-7 %) and the darker disturbed regolith of wheel tracks
           float mac = 0.93 + 0.14 * (spNoise(vWorldXZ * 0.045) * 0.6 + spNoise(vWorldXZ * 0.17) * 0.4);
           diffuseColor.rgb *= mix(1.0, mac, uMacro);
           // soil grain: +-5 % at 1-3 cm (Apollo soil is fine-grained and low contrast at 1-6 m); fades with distance like the tile
           diffuseColor.rgb *= mix(1.0, 0.95 + 0.1 * (spNoise(vWorldXZ * 37.0) * 0.5 + spNoise(vWorldXZ * 131.0) * 0.5), uMacro * (1.0 - spFd));
           diffuseColor.rgb *= mix(1.0, uTrackDark, trackMask());
           if (uLinK > 0.0) {
             // Europa: patchy reddish-brown non-ice material (ice / non-ice mask from Galileo SSI colour, PIA01127)
             float m = texture2D(uLineae, vWorldXZ * uLinK).r;
             diffuseColor.rgb *= mix(vec3(1.0), uNonIce, smoothstep(0.3, 0.9, m) * 0.75);
           }
         }`,
      )
      .replace(
        "#include <normal_fragment_maps>",
        `${THREE.ShaderChunk.normal_fragment_maps.replace(/normalScale/g, "(normalScale * (1.0 - uFadeNor * spFd))")}
         if (uCraterK > 0.0) {
           // sub-metre craterlets (equilibrium population, make_space_assets.py), UDN-blended on top of the photo normal
           vec3 cn = texture2D(uCraterNor, vWorldXZ * uCraterK).xyz * 2.0 - 1.0;
           cn.xy *= uCraterStr * (1.0 - 0.5 * spFd);
           #ifdef USE_NORMALMAP_TANGENTSPACE
           normal = normalize(normal + tbn * vec3(cn.xy, 0.0));
           #endif
         }`,
      )
      .replace(
        "#include <lights_fragment_end>",
        `#include <lights_fragment_end>
         reflectedLight.directDiffuse *= photFactor(normal, normalize(uSunView), normalize(vViewPosition));`,
      );
  };
  mat.customProgramCacheKey = () => key;
  (mat as THREE.Material & { userData: Record<string, unknown> }).userData.phot = uniforms;
  return (mesh: THREE.Object3D) => {
    mesh.onBeforeRender = (_r, _s, camera) => {
      uniforms.uSunView.value.copy(sunDir).transformDirection(camera.matrixWorldInverse);
    };
  };
}

// ------------------------------------------------------------------------------------------------- Lunar Roving Vehicle
/**
 * The Apollo 15-17 Lunar Roving Vehicle, built from its published dimensions (NSSDC LRV page; LRV Operations Handbook,
 * Boeing LS006-002-2H, 1971): wheelbase 2.29 m, track 1.83 m, length 3.1 m, height 1.14 m, wheels 81.8 cm x 23 cm
 * woven zinc-coated steel wire with titanium chevrons over 50 % of the tread, 36 cm ground clearance, fibreglass
 * fenders, two seats, console and T-handle between them, LCRU and stowed high-gain antenna at the front. No NASA 3D
 * model of the LRV exists in nasa/NASA-3D-Resources, so it is modelled here (approximate shapes, real dimensions).
 * Front-wheel steering (one of the LRV's selectable modes); the wheels roll by distance (spinPerMetre).
 * Local axes as view.ts makeVehicle: -z forward, +x right, origin on the ground under the centre.
 */
export function makeLRV(paint: number, tyre: THREE.Texture | null) {
  const group = new THREE.Group();
  const alu = new THREE.MeshStandardMaterial({ color: 0xc4c6c8, metalness: 0.15, roughness: 0.55 });
  const aluDark = new THREE.MeshStandardMaterial({ color: 0x9a9da0, metalness: 0.1, roughness: 0.6 });
  const fender = new THREE.MeshStandardMaterial({ color: 0x8e98a2, metalness: 0.05, roughness: 0.55, side: THREE.DoubleSide });
  const blanket = new THREE.MeshStandardMaterial({ color: 0xe8e6e0, metalness: 0.0, roughness: 0.7 });
  const foil = new THREE.MeshStandardMaterial({ color: 0xc8a050, metalness: 0.3, roughness: 0.45 });
  const black = new THREE.MeshStandardMaterial({ color: 0x18191b, metalness: 0.2, roughness: 0.6 });
  const seat = new THREE.MeshStandardMaterial({ color: new THREE.Color(paint).lerp(new THREE.Color(0x9aa4b0), 0.55), roughness: 0.8 });
  const tyreMat = new THREE.MeshStandardMaterial({ color: 0xffffff, map: tyre, metalness: 0.1, roughness: 0.6, side: THREE.DoubleSide });
  const lampMat = new THREE.MeshStandardMaterial({ color: 0x202020, emissive: 0x000000 });
  const add = (mesh: THREE.Mesh, parent: THREE.Object3D = group) => {
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    parent.add(mesh);
    return mesh;
  };
  const box = (w: number, h: number, d: number, mat: THREE.Material, x: number, y: number, z: number, parent?: THREE.Object3D) => {
    const m = add(new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat), parent);
    m.position.set(x, y, z);
    return m;
  };
  const tube = (a: THREE.Vector3, b: THREE.Vector3, r: number, mat: THREE.Material, parent?: THREE.Object3D) => {
    const len = a.distanceTo(b);
    const m = add(new THREE.Mesh(new THREE.CylinderGeometry(r, r, len, 8), mat), parent);
    m.position.copy(a).add(b).multiplyScalar(0.5);
    m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize());
    return m;
  };
  const V = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z);
  const R = 0.409; // wheel radius (81.8 cm diameter)
  const W = 0.23;
  const half = 1.83 / 2;
  const axle = 2.29 / 2;
  // chassis: three aluminium sections, floor panel, side rails (bottom at the 36 cm ground clearance)
  box(1.14, 0.05, 2.6, aluDark, 0, 0.4, 0);
  for (const sx of [-1, 1]) tube(V(sx * 0.6, 0.46, -1.45), V(sx * 0.6, 0.46, 1.45), 0.025, alu);
  for (const z of [-1.45, -0.55, 0.45, 1.45]) tube(V(-0.6, 0.46, z), V(0.6, 0.46, z), 0.022, alu);
  // forward chassis: batteries and electronics under white dust covers / thermal blankets
  box(1.0, 0.22, 0.62, blanket, 0, 0.56, -1.12);
  box(0.42, 0.08, 0.4, foil, -0.25, 0.71, -1.2);
  // LCRU box and stowed (closed) high-gain umbrella antenna at the front right, TV camera at the front centre
  box(0.36, 0.26, 0.24, blanket, 0.38, 0.8, -1.38);
  tube(V(0.38, 0.93, -1.42), V(0.48, 0.86, -1.46), 0.018, alu);
  const hga = add(new THREE.Mesh(new THREE.ConeGeometry(0.11, 0.55, 12, 1, true), blanket));
  hga.position.set(0.5, 0.84, -1.46);
  hga.rotation.x = -1.45;
  box(0.14, 0.12, 0.2, black, 0, 0.78, -1.5);
  tube(V(-0.42, 0.7, -1.38), V(-0.42, 1.28, -1.38), 0.012, alu); // low-gain antenna (helix, as a rod)
  // console with the T-handle hand controller between the seats
  box(0.5, 0.32, 0.12, black, 0, 0.98, -0.62);
  box(0.5, 0.06, 0.16, alu, 0, 1.14, -0.6);
  tube(V(0, 0.5, -0.1), V(0, 0.86, -0.12), 0.02, black);
  box(0.12, 0.03, 0.03, black, 0, 0.87, -0.12);
  // two seats: tubular frames, nylon webbing (painted by driver), foot rests
  for (const sx of [-1, 1]) {
    const x = sx * 0.33;
    box(0.44, 0.03, 0.44, seat, x, 0.64, 0.15);
    const back = box(0.42, 0.34, 0.015, seat, x, 0.86, 0.4);
    back.rotation.x = -0.25;
    tube(V(x - 0.22, 0.45, 0.36), V(x - 0.22, 1.04, 0.46), 0.014, alu);
    tube(V(x + 0.22, 0.45, 0.36), V(x + 0.22, 1.04, 0.46), 0.014, alu);
    tube(V(x - 0.22, 1.04, 0.46), V(x + 0.22, 1.04, 0.46), 0.014, alu);
    tube(V(x - 0.22, 0.62, -0.07), V(x - 0.22, 0.62, 0.37), 0.012, alu);
    tube(V(x + 0.22, 0.62, -0.07), V(x + 0.22, 0.62, 0.37), 0.012, alu);
    box(0.4, 0.02, 0.28, aluDark, x, 0.46, -0.45);
  }
  // rear chassis: payload / tool pallet
  box(1.0, 0.36, 0.5, aluDark, 0, 0.66, 1.15);
  box(0.9, 0.06, 0.45, blanket, 0, 0.87, 1.15);
  // wheels: hub + woven wire tyre with chevrons; fenders; suspension arms
  const wheels: THREE.Mesh[] = [];
  const steered: THREE.Group[] = [];
  const tyreGeo = new THREE.CylinderGeometry(R, R, W, 40, 1, true);
  tyreGeo.rotateZ(Math.PI / 2);
  // inner frame: the bump-stop ring inside the wire mesh, and the spun-aluminium hub
  const rimGeo = new THREE.TorusGeometry(R * 0.66, 0.018, 6, 28);
  rimGeo.rotateY(Math.PI / 2);
  const hubGeo = new THREE.CylinderGeometry(0.12, 0.14, W * 0.8, 14);
  hubGeo.rotateZ(Math.PI / 2);
  const fenderGeo = new THREE.CylinderGeometry(R + 0.06, R + 0.06, W + 0.1, 20, 1, true, -1.25, 2.5);
  fenderGeo.rotateZ(Math.PI / 2);
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      const front = sz < 0;
      const pivot = new THREE.Group();
      pivot.position.set(sx * half, R, sz * axle);
      group.add(pivot);
      const wheel = new THREE.Mesh(tyreGeo, tyreMat);
      wheel.castShadow = true;
      wheel.receiveShadow = true;
      // hub (spun aluminium disc) and the inner frame, children of the spinning tyre
      add(new THREE.Mesh(hubGeo, alu), wheel);
      for (const side of [-1, 1]) {
        const ring = add(new THREE.Mesh(rimGeo, aluDark), wheel);
        ring.position.x = side * W * 0.3;
        for (let k = 0; k < 4; k++) {
          const spoke = box(0.014, R * 1.32, 0.04, alu, side * W * 0.3, 0, 0, wheel);
          spoke.rotation.x = (k * Math.PI) / 4;
        }
      }
      pivot.add(wheel);
      wheels.push(wheel);
      if (front) steered.push(pivot);
      const f = add(new THREE.Mesh(fenderGeo, fender), pivot);
      f.rotation.x = Math.PI / 2;
      // suspension: upper and lower arms (torsion-bar double wishbone) from the chassis to the hub
      for (const dy of [-0.06, 0.08]) tube(V(sx * 0.58, 0.46 + dy, sz * (axle - 0.18)), V(sx * (half - 0.14), R + dy, sz * axle), 0.02, alu);
    }
  }
  group.traverse((o) => {
    const m = o as THREE.Mesh;
    if (m.isMesh) m.castShadow = true;
  });
  return { group, wheels, steered, lampMat, brakeMats: [] as THREE.MeshStandardMaterial[], spinPerMetre: 1 / R };
}

// ------------------------------------------------------------------------------------------------- scene
const TRIM = new WeakMap<THREE.BufferGeometry, THREE.BufferGeometry>();

type Built = { group: THREE.Group; wheels: THREE.Object3D[]; steered: THREE.Object3D[]; lampMat: THREE.MeshStandardMaterial; brakeMats: THREE.MeshStandardMaterial[]; spinPerMetre?: number };

export class SpaceScene {
  // view is CourseView; its private members are used like woods.ts does
  private readonly v: any;
  readonly world: World;
  readonly look: Look;
  private readonly moon: boolean;
  private readonly sunDir: THREE.Vector3;
  private gone = false;
  private groundDone = false;
  private skyDone = false;
  private rocksDone = false;
  private groundMats: THREE.Material[] = [];
  private iceMat: THREE.MeshStandardMaterial | null = null;
  private dust = new Map<DriverId, THREE.Points>();
  private dustMat: THREE.PointsMaterial | null = null;
  private tyre: THREE.Texture | null = null;

  constructor(view: any, world: World) {
    this.v = view;
    this.world = world;
    this.moon = world.id === "moon";
    this.look = this.moon ? SPACE.moon : SPACE.europa;
    this.sunDir = new THREE.Vector3(world.sun[0], world.sun[1], world.sun[2]).normalize();
  }

  dispose() {
    this.gone = true;
    // give the shared sun shadow its constructor frustum back (view.ts: +-55 m, 1024 map); applyRenderLook resets bias / size
    const sh = this.v.sun.shadow;
    sh.camera.left = -55;
    sh.camera.right = 55;
    sh.camera.top = 55;
    sh.camera.bottom = -55;
    sh.camera.updateProjectionMatrix();
    if (sh.mapSize.x !== 1024) {
      sh.mapSize.set(1024, 1024);
      sh.map?.dispose();
      sh.map = null;
    }
  }

  private stale() {
    return this.gone || this.v.world !== this.world;
  }

  ready() {
    const cars = this.moon ? Boolean(this.tyre) : this.v.vehicleTemplates.has("rover");
    return this.groundDone && this.skyDone && this.rocksDone && cars;
  }

  /** Synchronous part of view.setWorld for an airless world. */
  build() {
    const v = this.v;
    const L = this.look;
    const sunI = L.sunI * L.sunE;
    v.scene.background = new THREE.Color(0, 0, 0);
    v.scene.fog = null;
    v.scene.environment = null;
    v.scene.environmentIntensity = 0;
    v.renderer.toneMappingExposure = L.exposure;
    v.sun.color.set(this.world.sunColor);
    v.sun.intensity = sunI;
    v.sunDir.copy(this.sunDir);
    // ground bounce: a vertical face in shadow sees the sunlit ground below the horizon (half its hemisphere)
    const elev = Math.max(0.05, this.sunDir.y);
    const g = L.albedo * sunI * elev;
    v.hemi.color.setRGB(0, 0, 0);
    v.hemi.groundColor.copy(lin(g * L.tint[0], g * L.tint[1], g * L.tint[2]));
    v.hemi.intensity = 1;
    const amb = new THREE.AmbientLight(0xffffff, sunI * L.ambient);
    amb.name = "space-ambient";
    v.stage.add(amb);
    // eye-camera sun shadows (hard shadows are the look of an airless world)
    v.eyeShadows = true;
    if (v.eyeRenderer) v.eyeRenderer.shadowMap.enabled = true;
    // Grazing sun (10-25 deg) makes a 110 m / 1024 map (11 cm texels) alias into camouflage blotches on the ground itself:
    // a tight 2048 map (+-24 m = 2.3 cm texels) with a larger normal bias instead (round 3 of the tuning pass)
    const sh = v.sun.shadow;
    sh.radius = 1;
    sh.mapSize.set(2048, 2048);
    sh.map?.dispose();
    sh.map = null;
    sh.camera.left = -24;
    sh.camera.right = 24;
    sh.camera.top = 24;
    sh.camera.bottom = -24;
    sh.camera.updateProjectionMatrix();
    sh.bias = -0.0003;
    sh.normalBias = 0.09;
    for (const cam of [v.camera, v.eyeCam]) {
      cam.far = 3200;
      cam.updateProjectionMatrix();
    }
    this.buildSky();
    this.buildGround();
    if (!this.moon) this.iceMaterial();
  }

  // ------------------------------------------------------------------------------------------------------- sky
  private buildSky() {
    const v = this.v;
    const dome = new THREE.Mesh(
      new THREE.SphereGeometry(520, 16, 8),
      new THREE.MeshBasicMaterial({ color: 0x000000, side: THREE.BackSide, depthWrite: false, toneMapped: false }),
    );
    dome.frustumCulled = false;
    dome.renderOrder = -1;
    v.dome = dome;
    v.scene.add(dome);
    const L = this.look;
    // sun disc (0.53 deg at 1 AU, 0.10 deg at 5.2 AU); far brighter than anything else: clips to white
    const sunR = 470 * Math.tan(((0.533 / (this.moon ? 1 : 5.2)) * Math.PI) / 360);
    const sun = new THREE.Mesh(new THREE.SphereGeometry(Math.max(sunR, 0.45), 16, 8), new THREE.MeshBasicMaterial({ color: lin(60, 58, 55), depthTest: false, depthWrite: false }));
    sun.position.copy(this.sunDir).multiplyScalar(470);
    sun.renderOrder = -0.9;
    sun.frustumCulled = false;
    dome.add(sun);
    const sky = this.world.sky!;
    const dir = new THREE.Vector3(sky.dir[0], sky.dir[1], sky.dir[2]).normalize();
    const r = 470 * Math.tan((sky.diameterDeg * Math.PI) / 360);
    // the body's spin axis in site axes (+y up, -z north): elevated by the site latitude above the north horizon
    const lat = ((this.moon ? 7 : 8) * Math.PI) / 180;
    const north = new THREE.Vector3(0, Math.sin(lat), -Math.cos(lat));
    // body frame: f towards the observer, n = body north projected perpendicular to f, e = n x f
    const f = dir.clone().negate();
    const nn = north.clone().sub(f.clone().multiplyScalar(north.dot(f))).normalize();
    const ee = new THREE.Vector3().crossVectors(nn, f).normalize();
    const uniforms = {
      map: { value: null as THREE.Texture | null },
      uSun: { value: this.sunDir.clone() },
      uF: { value: f },
      uN: { value: this.moon ? nn : north.clone().normalize() },
      uE: { value: ee },
      uK: { value: (L.sunI * L.sunE) / Math.PI },
      uLon0: { value: this.moon ? 0 : 2.15 },
      uAlb: { value: JUPITER_ALB },
    };
    const mat = new THREE.ShaderMaterial({
      uniforms,
      depthTest: false,
      depthWrite: false,
      vertexShader: `
        varying vec3 vN;
        void main() {
          vN = normalize(position);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }`,
      fragmentShader: this.moon
        ? `
        // Earth: the Apollo 17 full-disc photograph (AS17-148-22727, phase ~0) mapped orthographically onto the hemisphere
        // that faces the Moon, de-lit (photo / max(cos, 0.3)) and re-lit by the real sun direction (85 % lit gibbous).
        uniform sampler2D map; uniform vec3 uSun; uniform vec3 uF; uniform vec3 uN; uniform vec3 uE; uniform float uK;
        varying vec3 vN;
        void main() {
          vec3 n = normalize(vN);
          float mu = dot(n, uF);
          vec2 uv = vec2(dot(n, uE), dot(n, uN)) * 0.5 + 0.5;
          vec3 photo = texture2D(map, vec2(uv.x, uv.y)).rgb;
          vec3 alb = photo * 0.85 / max(mu, 0.3);
          float mu0 = max(dot(n, uSun), 0.0);
          gl_FragColor = vec4(alb * mu0 * uK * step(0.0, mu), 1.0);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }`
        : `
        // Jupiter: Cassini ISS global map (PIA07782), pole along Europa's spin axis (tidally locked, ~0 obliquity, so
        // Jupiter's equator is Europa's orbital plane), Minnaert limb darkening k = 0.9, lit by the sun (85 % lit).
        uniform sampler2D map; uniform vec3 uSun; uniform vec3 uF; uniform vec3 uN; uniform vec3 uE; uniform float uK; uniform float uLon0; uniform float uAlb;
        varying vec3 vN;
        void main() {
          vec3 n = normalize(vN);
          vec3 e0 = normalize(uF - uN * dot(uF, uN));
          vec3 e1 = cross(uN, e0);
          float lat = asin(clamp(dot(n, uN), -1.0, 1.0));
          float lon = atan(dot(n, e1), dot(n, e0)) + uLon0;
          vec2 uv = vec2(fract(lon / 6.28318 + 0.5), 0.5 + lat / 3.14159);
          vec3 alb = texture2D(map, uv).rgb * uAlb;
          float mu0 = max(dot(n, uSun), 0.0);
          float mu = max(dot(n, uF), 0.02);
          float minn = pow(mu0, 0.9) * pow(mu, -0.1);
          gl_FragColor = vec4(alb * minn * uK, 1.0);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }`,
    });
    const body = new THREE.Mesh(new THREE.SphereGeometry(r, 64, 48), mat);
    body.position.copy(dir).multiplyScalar(470);
    body.renderOrder = -0.8;
    body.frustumCulled = false;
    dome.add(body);
    const url = this.moon ? `${A}/moon/earth_disc.jpg` : `${A}/europa/jupiter.jpg`;
    void new THREE.TextureLoader()
      .loadAsync(url)
      .then((t) => {
        t.colorSpace = THREE.SRGBColorSpace;
        t.anisotropy = 4;
        if (!this.moon) t.wrapS = THREE.RepeatWrapping;
        if (this.stale() || v.dome !== dome) return;
        uniforms.map.value = t;
        this.skyDone = true;
      })
      .catch((e: unknown) => console.warn("space sky", e));
  }

  // ------------------------------------------------------------------------------------------------------- ground
  /** Route ribbon (heightAt every ~0.33 m out to 22 m), a 1 m grid over the relief region, a far ring to the horizon. */
  private buildGround() {
    const w = this.world;
    const L = this.look;
    const t0 = performance.now();
    const reach = 22;
    const S = w.samples;
    const n = S.length;
    // ---- ribbon
    const lats: number[] = [];
    {
      const half: number[] = [];
      let lat = 0;
      while (lat < reach) {
        half.push(lat);
        lat += lat < 9 ? 0.3 : 0.3 + (lat - 9) * 0.035;
      }
      half.push(reach);
      for (let i = half.length - 1; i > 0; i--) lats.push(-half[i]!);
      for (const h of half) lats.push(h);
    }
    const cols = lats.length;
    const sub = 6;
    const rows = n * sub;
    const pos = new Float32Array(rows * cols * 3);
    const lane = new Float32Array(rows * cols * 3);
    const col = new Float32Array(rows * cols * 3);
    for (let r = 0; r < rows; r++) {
      const i = Math.floor(r / sub);
      const u = (r % sub) / sub;
      const a = S[i]!;
      const b = S[(i + 1) % n]!;
      const bs = i + 1 === n ? a.s + Math.hypot(b.x - a.x, b.z - a.z) : b.s;
      const sx = a.x + (b.x - a.x) * u;
      const sz = a.z + (b.z - a.z) * u;
      let lx = a.lx + (b.lx - a.lx) * u;
      let lz = a.lz + (b.lz - a.lz) * u;
      const m = Math.hypot(lx, lz) || 1;
      lx /= m;
      lz /= m;
      const s = a.s + (bs - a.s) * u;
      for (let c = 0; c < cols; c++) {
        const lat = lats[c]!;
        const x = sx + lx * lat;
        const z = sz + lz * lat;
        const k = r * cols + c;
        pos[k * 3] = x;
        pos[k * 3 + 1] = heightAt(w, x, z);
        pos[k * 3 + 2] = z;
        lane[k * 3] = lat;
        lane[k * 3 + 1] = s;
        lane[k * 3 + 2] = Math.abs(lat) < w.halfWidth + 0.6 ? 1 : 0;
        this.albedoAt(x, z, col, k);
      }
    }
    const idx: number[] = [];
    for (let r = 0; r < rows; r++) {
      const r2 = (r + 1) % rows;
      for (let c = 0; c < cols - 1; c++) {
        const a = r * cols + c;
        const b = r2 * cols + c;
        idx.push(a, b, a + 1, a + 1, b, b + 1);
      }
    }
    // ---- grid over the relief region (worlds.ts buildSpace: sample bounds + 90 m), cells off the ribbon only
    let minX = Infinity;
    let maxX = -Infinity;
    let minZ = Infinity;
    let maxZ = -Infinity;
    for (const s of S) {
      minX = Math.min(minX, s.x);
      maxX = Math.max(maxX, s.x);
      minZ = Math.min(minZ, s.z);
      maxZ = Math.max(maxZ, s.z);
    }
    const pad = 90;
    minX -= pad;
    maxX += pad;
    minZ -= pad;
    maxZ += pad;
    const cell = 1;
    const gx = Math.ceil((maxX - minX) / cell) + 1;
    const gz = Math.ceil((maxZ - minZ) / cell) + 1;
    const gpos = new Float32Array(gx * gz * 3);
    const glane = new Float32Array(gx * gz * 3);
    const gcol = new Float32Array(gx * gz * 3);
    for (let j = 0; j < gz; j++) {
      for (let i = 0; i < gx; i++) {
        const x = minX + i * cell;
        const z = minZ + j * cell;
        const k = j * gx + i;
        gpos[k * 3] = x;
        gpos[k * 3 + 1] = heightAt(w, x, z);
        gpos[k * 3 + 2] = z;
        glane[k * 3] = 99;
        this.albedoAt(x, z, gcol, k);
      }
    }
    const gidx: number[] = [];
    for (let j = 0; j < gz - 1; j++) {
      for (let i = 0; i < gx - 1; i++) {
        const x = minX + (i + 0.5) * cell;
        const z = minZ + (j + 0.5) * cell;
        if (projectGeom(w, x, z).dist < reach - 1.2) continue;
        const a = j * gx + i;
        gidx.push(a, a + gx, a + 1, a + 1, a + gx, a + gx + 1);
      }
    }
    // ---- far ring: polar mesh from the region edge to past the horizon, with the planet's curvature (drop d^2 / 2R)
    const cx = (minX + maxX) / 2;
    const cz = (minZ + maxZ) / 2;
    const far = this.farRelief(cx, cz, minX, maxX, minZ, maxZ);
    const r0 = Math.min(maxX - minX, maxZ - minZ) / 2 - 4;
    const radial: number[] = [];
    for (let r = r0; r < L.far; r *= 1.03) radial.push(r);
    radial.push(L.far);
    const ang = 1440;
    const fpos = new Float32Array(radial.length * ang * 3);
    const flane = new Float32Array(radial.length * ang * 3);
    const fcol = new Float32Array(radial.length * ang * 3);
    const inRect = (x: number, z: number, m: number) => x > minX + m && x < maxX - m && z > minZ + m && z < maxZ - m;
    for (let a = 0; a < radial.length; a++) {
      for (let b = 0; b < ang; b++) {
        const th = (b / ang) * Math.PI * 2;
        const x = cx + Math.cos(th) * radial[a]!;
        const z = cz + Math.sin(th) * radial[a]!;
        const k = a * ang + b;
        let y = heightAt(w, x, z);
        if (!inRect(x, z, 0)) {
          // outside the relief region: base terrain + far craters / ridges; curvature from the region edge outwards
          const ex = Math.max(minX - x, 0, x - maxX);
          const ez = Math.max(minZ - z, 0, z - maxZ);
          const d = Math.hypot(ex, ez);
          // far relief fades in from the region edge (40 m for the Moon's craters, 400 m for Europa's ridge belts)
          const ramp = this.moon ? Math.min(1, d / 40) : THREE.MathUtils.smoothstep(d, 0, 400);
          y += far(x, z) * ramp - (d * d) / (2 * L.radius);
        }
        fpos[k * 3] = x;
        fpos[k * 3 + 1] = y;
        fpos[k * 3 + 2] = z;
        flane[k * 3] = 99;
        this.albedoAt(x, z, fcol, k);
      }
    }
    const fidx: number[] = [];
    for (let a = 0; a < radial.length - 1; a++) {
      for (let b = 0; b < ang; b++) {
        const b2 = (b + 1) % ang;
        const th = ((b + 0.5) / ang) * Math.PI * 2;
        const rr = (radial[a]! + radial[a + 1]!) / 2;
        const th0 = (b / ang) * Math.PI * 2;
        const th1 = ((b + 1) / ang) * Math.PI * 2;
        const corner = (t: number, q: number) => inRect(cx + Math.cos(t) * q, cz + Math.sin(t) * q, 1.5);
        if (corner(th0, radial[a]!) && corner(th1, radial[a]!) && corner(th0, radial[a + 1]!) && corner(th1, radial[a + 1]!) && inRect(cx + Math.cos(th) * rr, cz + Math.sin(th) * rr, 1.5)) continue;
        const p = a * ang + b;
        const q = a * ang + b2;
        fidx.push(p, q, p + ang, q, q + ang, p + ang);
      }
    }
    const mk = (p: Float32Array, l: Float32Array, c: Float32Array, ix: number[], uvTile: number, name: string) => {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(p, 3));
      geo.setAttribute("aLane", new THREE.BufferAttribute(l, 3));
      geo.setAttribute("color", new THREE.BufferAttribute(c, 3));
      const uv = new Float32Array((p.length / 3) * 2);
      for (let k = 0; k < p.length / 3; k++) {
        uv[k * 2] = p[k * 3]! / uvTile;
        uv[k * 2 + 1] = p[k * 3 + 2]! / uvTile;
      }
      geo.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
      geo.setIndex(ix);
      geo.computeVertexNormals();
      const { mat, hook } = this.groundMaterial(name === "space-far");
      const mesh = new THREE.Mesh(geo, mat);
      hook(mesh);
      mesh.receiveShadow = true;
      mesh.castShadow = name !== "space-far";
      mesh.name = name;
      mesh.frustumCulled = name !== "space-far";
      this.v.stage.add(mesh);
      return mesh;
    };
    const ribbonMesh = mk(pos, lane, col, idx, L.regolithTile, "space-ribbon");
    mk(gpos, glane, gcol, gidx, L.regolithTile, "space-grid");
    mk(fpos, flane, fcol, fidx, L.regolithTile, "space-far");
    this.v.roadMesh = ribbonMesh;
    this.v.terrainMesh = ribbonMesh;
    (window as unknown as { __spaceGround?: unknown }).__spaceGround = {
      ms: Math.round(performance.now() - t0),
      verts: (pos.length + gpos.length + fpos.length) / 3,
    };
  }

  /** Vertex albedo factor: Moon - bright immature ejecta of fresh craters; Europa - reddish-brown non-ice material along
   * ridge flanks and troughs (triple-band margins) and in the chaos patch. */
  private albedoAt(x: number, z: number, out: Float32Array, k: number) {
    const w = this.world;
    let r = 1;
    let g = 1;
    let b = 1;
    const list = w.reliefHash?.get(Math.floor(x / 16) * 8192 + Math.floor(z / 16));
    if (this.moon) {
      let br = 0;
      if (list) {
        for (const i of list) {
          const f = w.relief![i]!;
          if (f.kind !== "crater") continue;
          const fresh = Math.max(0, (f.d / (2 * f.r) - 0.04) / 0.16);
          if (fresh < 0.55) continue;
          const u = Math.hypot(x - f.x, z - f.z) / f.r;
          if (u > 3) continue;
          br = Math.max(br, fresh * fresh * (u < 1 ? 0.2 : 0.2 * Math.max(0, (3 - u) / 2)));
        }
      }
      r = g = b = 1 + br;
    } else {
      let red = 0;
      if (list) {
        for (const i of list) {
          const f = w.relief![i]!;
          if (f.kind !== "ridge") continue;
          const px = x - f.x;
          const pz = z - f.z;
          const t = px * f.dx + pz * f.dz;
          if (Math.abs(t) > f.len) continue;
          const d = Math.abs(-px * f.dz + pz * f.dx) / f.w;
          // dark margins just outside the ridge flanks (1.0-1.8 w) and in the central trough of a double ridge
          const margin = d > 0.9 && d < 2.2 ? 1 - Math.abs(d - 1.5) / 0.7 : 0;
          const trough = f.dbl && d < 0.2 ? 0.6 : 0;
          const big = Math.min(1, f.h / 1.5);
          red = Math.max(red, (margin * 0.85 + trough) * (0.35 + 0.65 * big));
        }
      }
      red = Math.min(1, red);
      const ni = SPACE.europa.nonIce;
      r = 1 + (ni[0] - 1) * red;
      g = 1 + (ni[1] - 1) * red;
      b = 1 + (ni[2] - 1) * red;
    }
    out[k * 3] = r;
    out[k * 3 + 1] = g;
    out[k * 3 + 2] = b;
  }

  /** Large features beyond the relief region: craters D 40-600 m (same equilibrium law) / Europa ridge belts. */
  private farRelief(cx: number, cz: number, minX: number, maxX: number, minZ: number, maxZ: number) {
    const rng = mulberry32(this.moon ? 211 : 223);
    const L = this.look;
    const feats: Relief[] = [];
    const outer = L.far + 300;
    const inside = (x: number, z: number, m: number) => x > minX - m && x < maxX + m && z > minZ - m && z < maxZ + m;
    if (this.moon) {
      const area = Math.PI * outer * outer;
      const d0 = 12;
      const d1 = 600;
      const total = Math.round(0.079 * area * (d0 ** -2 - d1 ** -2));
      for (let i = 0; i < total; i++) {
        const D = (d0 ** -2 - rng() * (d0 ** -2 - d1 ** -2)) ** -0.5;
        const a = rng() * Math.PI * 2;
        const rr = Math.sqrt(rng()) * outer;
        const x = cx + Math.cos(a) * rr;
        const z = cz + Math.sin(a) * rr;
        const young = rng() < 0.03;
        const fresh = young ? 0.55 + 0.45 * rng() : 0.45 * rng() ** 2;
        const dd = 0.04 + 0.16 * fresh;
        if (inside(x, z, D * 1.1)) continue;
        feats.push({ kind: "crater", x, z, r: D / 2, d: dd * D, rim: dd * D * (0.1 + 0.3 * fresh) });
      }
    } else {
      // ridge belts at the same three orientations: km-long double ridges 0.6-1.6 km wide and 20-120 m tall, flank
      // slopes ~5-15 deg (Galileo stereo of Conamara-type double ridges, ~100-300 m tall, Schenk & Pappalardo 2004),
      // plus metre-to-10 m ridges between them
      const sets = [0.35, 1.45, 2.35];
      for (let i = 0; i < 120; i++) {
        const ang = sets[i % 3]! + (rng() - 0.5) * 0.25;
        const a = rng() * Math.PI * 2;
        const rr = 450 + Math.sqrt(rng()) * (outer - 450);
        const x = cx + Math.cos(a) * rr;
        const z = cz + Math.sin(a) * rr;
        const big = i < 30;
        const len = big ? 1500 + rng() * 3000 : 200 + rng() * 900;
        const w = big ? 300 + rng() * 500 : 12 + rng() * 40;
        const h = big ? 15 + rng() * 60 : 2 + rng() * 7;
        feats.push({ kind: "ridge", x, z, dx: Math.cos(ang), dz: Math.sin(ang), len, w, h, dbl: rng() < 0.7 ? 1 : 0 });
      }
    }
    // spatial hash (200 m cells)
    const C = 200;
    const hash = new Map<number, Relief[]>();
    for (const f of feats) {
      let x0: number, x1: number, z0: number, z1: number;
      if (f.kind === "crater") {
        const e = f.r * 2.2;
        x0 = f.x - e; x1 = f.x + e; z0 = f.z - e; z1 = f.z + e;
      } else {
        const e = f.w * 1.6;
        const ax = f.dx * f.len;
        const az = f.dz * f.len;
        x0 = Math.min(f.x - ax, f.x + ax) - e; x1 = Math.max(f.x - ax, f.x + ax) + e;
        z0 = Math.min(f.z - az, f.z + az) - e; z1 = Math.max(f.z - az, f.z + az) + e;
      }
      for (let i = Math.floor(x0 / C); i <= Math.floor(x1 / C); i++) {
        for (let j = Math.floor(z0 / C); j <= Math.floor(z1 / C); j++) {
          const key = i * 8192 + j;
          let l = hash.get(key);
          if (!l) hash.set(key, (l = []));
          l.push(f);
        }
      }
    }
    return (x: number, z: number) => {
      const l = hash.get(Math.floor(x / C) * 8192 + Math.floor(z / C));
      if (!l) return 0;
      let h = 0;
      for (const f of l) h += reliefOne(f, x, z);
      return h;
    };
  }

  private groundMaterial(far = false) {
    const L = this.look;
    const mat = this.moon
      ? new THREE.MeshLambertMaterial({ vertexColors: true })
      : new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.62, metalness: 0 });
    // the photo textures average 0.5 display (0.214 linear): the colour carries the albedo
    const k = L.albedo / 0.214;
    mat.color.copy(lin(k * L.tint[0], k * L.tint[1], k * L.tint[2]));
    const hook = photometric(mat, L, this.sunDir, null, `space-${this.world.id}-ground`);
    // the far ring has no geometry for craters under ~12 m: it gets the craterlet normals scaled 15x (8 m -> 120 m tile)
    (mat as THREE.Material & { userData: Record<string, any> }).userData.far = far;
    this.groundMats.push(mat);
    return { mat, hook };
  }

  /** Asynchronous part: ground textures (and the craterlet / lineae maps). */
  async dress(gen: number) {
    const v = this.v;
    const tex = (u: string, color: boolean) => v.tex(u, color) as Promise<THREE.Texture>;
    const [diff, nor, crater, tyre] = this.moon
      ? await Promise.all([tex(`${A}/moon/regolith_diff.jpg`, true), tex(`${A}/moon/regolith_nor.jpg`, false), tex(`${A}/moon/craterlets_nor.jpg`, false), tex(`${A}/moon/lrv_tyre.png`, true)])
      : await Promise.all([tex(`${A}/europa/frost_diff.jpg`, true), tex(`${A}/europa/frost_nor.jpg`, false), tex(`${A}/moon/craterlets_nor.jpg`, false), Promise.resolve(null)]);
    const lineae = this.moon ? null : await tex(`${A}/europa/lineae_mask.jpg`, false);
    if (gen !== v.dressGen || this.stale()) return;
    for (const mat of this.groundMats) {
      const m = mat as THREE.MeshStandardMaterial;
      m.map = diff;
      m.normalMap = nor;
      m.normalScale.set(this.moon ? 0.55 : 0.8, this.moon ? 0.55 : 0.8);
      const u = (m as THREE.Material & { userData: Record<string, any> }).userData.phot;
      u.uCraterNor.value = crater;
      const far = (m as THREE.Material & { userData: Record<string, any> }).userData.far;
      u.uCraterK.value = this.moon ? (far ? 1 / 120 : 1 / this.look.craterTile) : far ? 0 : 1 / 6;
      if (lineae) {
        // one mask tile per 240 m: the Conamara pattern (~50 km across in PIA01127) is used ~200x scaled down
        u.uLineae.value = lineae;
        u.uLinK.value = 1 / 240;
        const ni = SPACE.europa.nonIce;
        u.uNonIce.value.set(ni[0], ni[1], ni[2]);
      }
      m.needsUpdate = true;
    }
    if (tyre) {
      tyre.repeat.set(3, 1);
      this.tyre = tyre;
      this.mountCars();
    }
    if (!this.moon && this.iceMat) {
      this.iceMat.map = diff;
      this.iceMat.normalMap = nor;
      this.iceMat.needsUpdate = true;
    }
    this.groundDone = true;
    v.groundReady = true;
  }

  private iceMaterial() {
    const L = SPACE.europa;
    const k = L.rockAlbedo / 0.214;
    this.iceMat = new THREE.MeshStandardMaterial({ color: lin(k * 0.97, k * 0.99, k), roughness: 0.45, metalness: 0 });
  }

  // ------------------------------------------------------------------------------------------------------- rocks
  /** Physics stones (hazards) and visual-only pebbles (D 4-30 cm, below the LRV's 36 cm clearance, off the lane). */
  addRocks() {
    const v = this.v;
    const w = this.world;
    const drop: THREE.Object3D[] = [];
    v.stage.traverse((o: THREE.Object3D) => {
      if (o.name === "space-stone" || o.name === "space-pebble") drop.push(o);
    });
    for (const o of drop) o.parent?.remove(o);
    const stones = w.hazards.filter((h) => h.kind === "stone");
    const dummy = new THREE.Object3D();
    if (this.moon) {
      if (!v.rockGeo || !v.rockMat) return;
      const mat = (v.rockMat as THREE.MeshStandardMaterial).clone();
      // the Poly Haven moon_rock_01 scan albedo (~0.35) scaled to a lunar basalt (~0.16)
      mat.color.copy(lin(SPACE.moon.rockAlbedo / 0.35, SPACE.moon.rockAlbedo / 0.35 * 0.97, SPACE.moon.rockAlbedo / 0.35 * 0.92));
      mat.envMapIntensity = 0;
      type P = { x: number; z: number; s: number; ry: number; flat: number; sink: number };
      // chunked by 48 m cell so frustum culling drops the far ones (thousands of instances in one mesh cannot be culled)
      const place = (list: P[], name: string, geo: THREE.BufferGeometry, cast = true) => {
        const cells = new Map<string, P[]>();
        for (const p of list) {
          const key = `${Math.floor(p.x / 48)},${Math.floor(p.z / 48)}`;
          const arr = cells.get(key);
          if (arr) arr.push(p);
          else cells.set(key, [p]);
        }
        for (const part of cells.values()) {
          const mesh = new THREE.InstancedMesh(geo, mat, part.length);
          part.forEach((p, i) => {
            dummy.position.set(p.x, heightAt(w, p.x, p.z) - p.s * p.sink, p.z);
            dummy.rotation.set(0, p.ry, 0);
            dummy.scale.set(p.s, p.s * p.flat, p.s);
            dummy.updateMatrix();
            mesh.setMatrixAt(i, dummy.matrix);
          });
          mesh.castShadow = cast;
          mesh.receiveShadow = true;
          mesh.name = name;
          mesh.instanceMatrix.needsUpdate = true;
          mesh.computeBoundingSphere();
          v.stage.add(mesh);
        }
      };
      // pebble shape: a low-poly lumpy ellipsoid (80 faces): thousands of them must stay cheap
      const pebGeo = new THREE.IcosahedronGeometry(0.5, 1);
      {
        const pp = pebGeo.attributes.position as THREE.BufferAttribute;
        for (let i = 0; i < pp.count; i++) {
          const x = pp.getX(i), y = pp.getY(i), z = pp.getZ(i);
          const j = 1 + 0.28 * (hash1(Math.round(x * 997) + Math.round(y * 463) * 7 + Math.round(z * 211) * 13) - 0.5);
          pp.setXYZ(i, x * j, y * j, z * j);
        }
        pebGeo.computeVertexNormals();
      }
      place(stones.map((h, i) => ({ x: h.x, z: h.z, s: h.radius * 2, ry: h.x * 0.7 + i, flat: 0.62 + hash1(i) * 0.25, sink: 0.12 })), "space-stone", v.rockGeo);
      const rng = mulberry32(97);
      const peb: { x: number; z: number; s: number; ry: number; flat: number; sink: number }[] = [];
      // visual-only rocks 3 cm < D < 0.5 m off the lane, N(>=D) as the hazard rocks in worlds.ts buildSpace (LRO NAC
      // Surveyor VI fit above 0.8 m, slope -2.5 below, tuned on Apollo 11/12/16 frame counts): ~2.2 /m^2 above 3 cm, 0.6 /m^2 above 5 cm, 0.1 /m^2 above 10 cm
      const nAt = (D: number) => (D >= 0.8 ? 2.7e-4 * D ** -3.68 : 2.7e-4 * 0.8 ** -3.68 * (D / 0.8) ** -2.5);
      const dA = 0.03;
      const dB = 0.5;
      const tries = Math.round((nAt(dA) - nAt(dB)) * w.length * 44);
      for (let i = 0; i < tries; i++) {
        const s = w.samples[Math.floor(rng() * w.samples.length)]!;
        const lat = (rng() * 2 - 1) * 22;
        const x = s.x + s.lx * lat + s.tx * (rng() - 0.5) * 2;
        const z = s.z + s.lz * lat + s.tz * (rng() - 0.5) * 2;
        const D = dA * (1 - rng() * (1 - (nAt(dB) / nAt(dA)))) ** (-1 / 2.5);
        if (D > 0.12 && projectGeom(w, x, z).dist < w.halfWidth + 0.4) continue; // pebbles (<12 cm, harmless) also lie on the lane, as on every Apollo traverse
        peb.push({ x, z, s: D, ry: rng() * 6, flat: 0.5 + rng() * 0.3, sink: 0.3 });
      }
      // rocks under 9 cm do not cast shadows: a 2.3 cm shadow-map texel turns their shadows into pixel blotches, and
      // the Apollo frames show them as small dark-faced stones with short shadows anyway
      place(peb.filter((q) => q.s >= 0.09), "space-pebble", pebGeo, true);
      place(peb.filter((q) => q.s < 0.09), "space-pebble", pebGeo, false);
    } else {
      const mat = this.iceMat!;
      const geo = new THREE.BoxGeometry(1, 1, 1, 3, 2, 3);
      const p = geo.attributes.position as THREE.BufferAttribute;
      for (let i = 0; i < p.count; i++) {
        const x = p.getX(i), y = p.getY(i), z = p.getZ(i);
        const j = 0.09 * (hash1(x * 13 + y * 7 + z * 3) - 0.5);
        p.setXYZ(i, x * (1 + j), y * (1 + j * 0.5), z * (1 - j));
      }
      geo.computeVertexNormals();
      const mesh = new THREE.InstancedMesh(geo, mat, stones.length);
      stones.forEach((h, i) => {
        // chaos blocks: tilted rafts of the pre-existing ridged crust, ~2 r across, 0.5-1.2 r tall
        const tall = h.radius * (0.5 + hash1(i * 3.1) * 0.7);
        dummy.position.set(h.x, heightAt(w, h.x, h.z) + tall * 0.35, h.z);
        dummy.rotation.set((hash1(i) - 0.5) * 0.5, hash1(i * 1.7) * 6.28, (hash1(i * 2.3) - 0.5) * 0.5);
        dummy.scale.set(h.radius * 1.9, tall, h.radius * (1.3 + hash1(i * 5.3) * 0.6));
        dummy.updateMatrix();
        mesh.setMatrixAt(i, dummy.matrix);
      });
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.name = "space-stone";
      mesh.instanceMatrix.needsUpdate = true;
      v.stage.add(mesh);
    }
    this.rocksDone = true;
  }

  // ------------------------------------------------------------------------------------------------------- cars
  mountCars() {
    const v = this.v;
    const template = this.moon ? null : v.vehicleTemplates.get("rover");
    for (const d of DRIVERS) {
      const prev = v.cars.get(d.id);
      if (prev) v.stage.remove(prev.group);
      let built: Built;
      if (this.moon) built = makeLRV(d.paint, this.tyre);
      else if (template) {
        built = v.fromTemplate(template, d.paint, 0.12);
        this.trimRover(built.group);
      }
      else built = makeLRV(d.paint, null); // placeholder until curiosity.glb is in
      v.stage.add(built.group);
      built.group.visible = !v.hidden.has(d.id);
      v.cars.set(d.id, built);
      if (!v.spin.has(d.id)) v.spin.set(d.id, 0);
    }
  }

  /**
   * The hypothetical Europa rover is curiosity.glb without its robotic arm / turret and remote-sensing mast: both sit
   * where the rover eye camera (1.05 m ahead, 1.45 m up) looks. Triangles in front of the body above the wheels and
   * everything above 1.3 m are dropped (group-local coordinates, -z forward); the cut geometry is shared per source.
   */
  private trimRover(group: THREE.Group) {
    group.updateMatrixWorld(true);
    const inv = new THREE.Matrix4().copy(group.matrixWorld).invert();
    const p = new THREE.Vector3();
    group.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (!mesh.isMesh) return;
      const src = mesh.geometry;
      let cut = TRIM.get(src);
      if (!cut) {
        const m = new THREE.Matrix4().multiplyMatrices(inv, mesh.matrixWorld);
        const pos = src.attributes.position as THREE.BufferAttribute;
        const index = src.index ? Array.from(src.index.array as ArrayLike<number>) : [...Array(pos.count).keys()];
        const keep: number[] = [];
        for (let t = 0; t < index.length; t += 3) {
          let cy = 0;
          let cz = 0;
          for (let k = 0; k < 3; k++) {
            p.fromBufferAttribute(pos, index[t + k]!).applyMatrix4(m);
            cy += p.y / 3;
            cz += p.z / 3;
          }
          if (cy > 1.3 || (cz < -0.85 && cy > 0.62)) continue;
          keep.push(index[t]!, index[t + 1]!, index[t + 2]!);
        }
        cut = src.clone();
        cut.setIndex(keep);
        TRIM.set(src, cut);
      }
      mesh.geometry = cut;
    });
  }

  /**
   * Ballistic dust (Moon only): regolith thrown off the rear of each wheel falls on vacuum parabolas under 1.62 m/s^2,
   * no drag. Drawn stateless from the car's present pose and speed (steady-state spray: a particle of age a left the
   * wheel where the wheel was a seconds ago, i.e. v * a behind), so the viewer and the camera page draw the same dust.
   */
  tick(cars: { id: DriverId; x: number; z: number; yaw: number; h: number; v: number }[]) {
    if (!this.moon) return;
    const v = this.v;
    const g = this.world.g;
    const N = 420;
    if (!this.dustMat) {
      const L = SPACE.moon;
      // sunlit dust grains: about the radiance of the sunlit ground (albedo x E x sin(elev) / pi x the lunar-Lambert gain)
      const c = (L.albedo * L.sunI * 0.9) / Math.PI;
      this.dustMat = new THREE.PointsMaterial({ color: lin(c * 1.05, c, c * 0.9), size: 0.045, sizeAttenuation: true, depthWrite: false });
    }
    for (const car of cars) {
      let pts = this.dust.get(car.id);
      if (!pts) {
        const geo = new THREE.BufferGeometry();
        geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(N * 4 * 3), 3));
        pts = new THREE.Points(geo, this.dustMat);
        pts.frustumCulled = false;
        pts.name = "space-dust";
        v.stage.add(pts);
        this.dust.set(car.id, pts);
      }
      const built = v.cars.get(car.id);
      const speed = Math.abs(car.v);
      pts.visible = speed > 0.4 && Boolean(built?.group.visible);
      if (!pts.visible) continue;
      const b = basis(car.yaw);
      const arr = (pts.geometry.attributes.position as THREE.BufferAttribute).array as Float32Array;
      let k = 0;
      for (const [wx, wz] of [[-0.915, -1.145], [0.915, -1.145], [-0.915, 1.145], [0.915, 1.145]] as const) {
        // wheel contact patch, rear edge (local -z forward)
        const ox = car.x + b.fx * (-wz - 0.3) + b.lx * -wx;
        const oz = car.z + b.fz * (-wz - 0.3) + b.lz * -wx;
        for (let i = 0; i < N; i++) {
          const h1 = hash1(i * 1.37 + wx * 3 + wz * 7);
          const h2 = hash1(i * 2.91 + 11 + wx);
          const h3 = hash1(i * 4.13 + 23 + wz);
          // launch speeds a fraction of the tread speed (the fenders catch the steepest, fastest spray): apex <= ~1 m
          const up = speed * (0.12 + 0.38 * h1 * h1);
          const fw = speed * (0.2 + 0.6 * h2); // forward component in the ground frame (< v: trails behind)
          const side = speed * (h3 - 0.5) * 0.35;
          const T = (2 * up) / g;
          const a = T * hash1(i * 7.77 + wx * 5 + wz * 3);
          const dxF = fw * a - speed * a; // relative to the moving wheel
          const y = up * a - 0.5 * g * a * a;
          const x = ox + b.fx * dxF + b.lx * side * a;
          const z = oz + b.fz * dxF + b.lz * side * a;
          arr[k++] = x;
          arr[k++] = car.h + 0.05 + Math.max(0, y);
          arr[k++] = z;
        }
      }
      (pts.geometry.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    }
  }
}
