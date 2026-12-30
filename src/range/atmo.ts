// @ts-nocheck
/**
 * Titan and Venus thick-atmosphere scenes (viewer and rover cameras, through scripts/woods/cam.ts ?world=titan|venus).
 * view.ts hands the stage to AtmoScene when world.id is "titan" or "venus"; hellas / underwood / circuit / moon / europa
 * never come here, so their visuals and physics remain bit-identical.
 *
 * Visual calibration (docs/WORLDS_TITAN_VENUS.md):
 *   Titan (1.47 bar N2/CH4, 94 K, ~0.1% Earth sunlight): desaturated muted ochre-tan photochemical haze, no visible Sun
 *     disk or Saturn, very diffuse skylight with faint soft shadows; dull brownish-grey organic sand matrix with pale
 *     grey-white rounded fluvial water-ice cobbles partially buried, linear organic dunes fading into haze.
 *   Venus (92 bar CO2, 462 C, ~2-3% Earth sunlight): dim, low-contrast yellow-amber overcast Rayleigh glow,
 *     no Sun disk, virtually shadowless, very short visibility; lighter warm yellow-brown platy layered basalt slabs
 *     with darker fine volcanic soil between them (tinted yellow-orange by the atmospheric light), ultra-flat plains.
 *
 * Assets: public/assets/atmo/ (scripts/space/make_atmo_assets.py; Poly Haven CC0 Earth-analogue scans + NASA/JPL
 * Magellan PIA00085 structural normal modulation; ASSETS.md). Every material uses <= 3 texture samplers (< 16 limit).
 */
import * as THREE from "three";
import { DRIVERS } from "./drivers";
import { TitanCobbleField, makeRoundedTitanCobble } from "./atmo-cobbles";
import { heightAt, projectGeom, type World } from "./worlds";
import type { DriverId } from "./types";

const A = "/assets/atmo";

export function isAtmoWorld(world: World | { id: string }): boolean {
  return world.id === "titan" || world.id === "venus";
}

type Built = {
  group: THREE.Group;
  wheels: THREE.Object3D[];
  steered: THREE.Object3D[];
  lampMat: THREE.MeshStandardMaterial;
  brakeMats: THREE.MeshStandardMaterial[];
  spinPerMetre: number;
  turbine?: THREE.Object3D;
};

/** Visual constants calibrated against Huygens DISR / Cassini (Titan) and Venera 13/14 / Magellan (Venus). */
export const ATMO = {
  titan: {
    radius: 2574.7e3, // m, Titan mean radius (NASA Saturnian satellite fact sheet)
    exposure: 1.06,
    fogColor: 0xbd9362, // muted dusty ochre-tan haze (calibrated to Huygens DISR PIA07232, desaturated)
    fogDensity: 0.0112, // allows distant linear dunes (~120-260 m) to read softly through thick haze
    skyHorizonHex: 0xbd9362, // exact linear match to fogColor
    skyZenithHex: 0xd6b07c, // pale dusty tan-ochre overcast zenith
    skyGlowHex: 0xe2be8c, // broad diffuse forward-scattered glow (no Sun disc)
    hemiSky: 0xe4c28e, // diffuse dusty ochre skylight
    hemiGround: 0x574837, // muted dark brownish-grey ground bounce
    hemiIntensity: 2.35,
    sunColor: 0xebd0a2,
    sunIntensity: 0.30, // faint soft directional component; Titan's light is mostly diffuse skylight
    castShadow: true,
    groundTile: 16,
    groundTint: 0xffffff, // v4: ground texture carries the brighter orange Huygens tone
    trackDarken: 1.0, // v5: no lane darkening on Titan (a darker lane reads as a road hint)
    rockTint: 0xffffff, // v4: cobble texture is close to the soil tone (low contrast)
  },
  venus: {
    radius: 6051.8e3, // m, Venus mean radius (NASA Venus fact sheet)
    exposure: 1.00,
    fogColor: 0xb88b43, // warm yellow-amber overcast, matched to Venera 13/14
    fogDensity: 0.0255, // 92 bar CO2 Rayleigh scattering: very short visual range (~35-80 m)
    skyHorizonHex: 0xb88b43,
    skyZenithHex: 0xc99b50,
    skyGlowHex: 0xd3a85c,
    hemiSky: 0xfff0df, // soft warm diffuse skylight
    hemiGround: 0xfff0df, // warm diffuse ground bounce
    hemiIntensity: 2.00,
    sunColor: 0xfff0df,
    sunIntensity: 0.16,
    castShadow: false,
    groundTile: 14,
    groundTint: 0xf7fbef, // warm ochre fine soil
    trackDarken: 0.94,
    rockTint: 0xd9d8cc, // lighter platy rock above darker fine soil
  },
} as const;

type AtmoLook = typeof ATMO.titan | typeof ATMO.venus;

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

function hash1(n: number) {
  const s = Math.sin(n * 127.1 + 311.7) * 43758.5453;
  return s - Math.floor(s);
}

/**
 * Hypothetical wheeled Titan rover (labeled hypothetical in docs/WORLDS_TITAN_VENUS.md — no real wheeled Titan rover
 * exists; NASA's Dragonfly is a rotorcraft). Detailed cryo-insulated multi-panel warm electronics box (94 K), articulated
 * rocker-bogie suspension arms, wheel drive motors, large low-pressure tundra wheels with beveled sidewalls & chevron
 * tread, rear finned MMRTG on truss with heat-exchanger tubes, aft gimbaled high-gain dish with tripod feed struts,
 * stereo camera mast, and meteorology boom (all aft hardware kept clear of the rover eye camera at 1.05 m ahead, 1.45 m up).
 */
export function makeTitanRover(paint: number): Built {
  const group = new THREE.Group();
  const wheels: THREE.Object3D[] = [];
  const steered: THREE.Object3D[] = [];
  const brakeMats: THREE.MeshStandardMaterial[] = [];

  const mliGold = new THREE.MeshStandardMaterial({ color: 0xc89b44, metalness: 0.28, roughness: 0.38 });
  const mliSilver = new THREE.MeshStandardMaterial({ color: 0xb8b5ac, metalness: 0.26, roughness: 0.42 });
  const frameDark = new THREE.MeshStandardMaterial({ color: 0x3b3f46, metalness: 0.25, roughness: 0.55 });
  const alloy = new THREE.MeshStandardMaterial({ color: 0x9aa0a8, metalness: 0.30, roughness: 0.40 });
  const accent = new THREE.MeshStandardMaterial({ color: paint, metalness: 0.16, roughness: 0.48 });
  const rubber = new THREE.MeshStandardMaterial({ color: 0x2a2928, metalness: 0.05, roughness: 0.88 });
  const treadMat = new THREE.MeshStandardMaterial({ color: 0x3d3b38, metalness: 0.08, roughness: 0.82 });
  const hubDark = new THREE.MeshStandardMaterial({ color: 0x626872, metalness: 0.26, roughness: 0.46 });
  const rtgMat = new THREE.MeshStandardMaterial({ color: 0x4b4845, metalness: 0.26, roughness: 0.56 });
  const dishMat = new THREE.MeshStandardMaterial({ color: 0xdcd8ce, metalness: 0.12, roughness: 0.44, side: THREE.DoubleSide });
  const brakeMat = new THREE.MeshStandardMaterial({ color: 0x551414, emissive: 0x300808, emissiveIntensity: 0.3, roughness: 0.4 });
  brakeMats.push(brakeMat);

  const wheelR = 0.52;
  const halfTrack = 1.0; // track = 2.0 m
  const halfWB = 1.3; // wheelbase = 2.6 m

  // 1. Chamfered cryo-insulated Warm Electronics Box (WEB) chassis (y = 0.60 .. 1.18)
  const webCore = new THREE.Mesh(new THREE.BoxGeometry(1.16, 0.52, 2.05), mliGold);
  webCore.position.set(0, 0.90, 0.05);
  webCore.castShadow = true;
  webCore.receiveShadow = true;
  group.add(webCore);

  // Beveled upper & lower alloy structural chassis frames
  for (const sy of [0.64, 1.16]) {
    const rim = new THREE.Mesh(new THREE.BoxGeometry(1.24, 0.06, 2.14), frameDark);
    rim.position.set(0, sy, 0.05);
    group.add(rim);
  }
  // Vertical corner stanchions & side panel seams + thermal radiator louvres
  for (const sx of [-0.60, 0.60]) {
    for (const sz of [-0.96, -0.32, 0.32, 0.96]) {
      const post = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.54, 0.05), frameDark);
      post.position.set(sx, 0.90, sz + 0.05);
      group.add(post);
    }
    // Recessed MLI side bay panels
    const panel = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.38, 1.75), mliSilver);
    panel.position.set(sx * 0.99, 0.89, 0.05);
    group.add(panel);
    // Thermal louvre slats on mid-bay
    for (let k = 0; k < 5; k++) {
      const slat = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.03, 0.42), frameDark);
      slat.position.set(sx * 1.02, 0.78 + k * 0.06, 0.35);
      group.add(slat);
    }
    // Driver paint identification band
    const band = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.08, 1.88), accent);
    band.position.set(sx * 1.01, 1.09, 0.05);
    group.add(band);
  }

  // Sloped front avionics nose & brushed-alloy belly skid plate
  const nose = new THREE.Mesh(new THREE.BoxGeometry(1.06, 0.32, 0.56), mliGold);
  nose.position.set(0, 0.80, -1.16);
  nose.rotation.x = 0.28;
  nose.castShadow = true;
  group.add(nose);
  const skid = new THREE.Mesh(new THREE.BoxGeometry(0.96, 0.05, 0.65), alloy);
  skid.position.set(0, 0.56, -1.12);
  skid.rotation.x = -0.35;
  group.add(skid);

  // Top equipment deck with avionics boxes & cable conduit
  const deck = new THREE.Mesh(new THREE.BoxGeometry(1.12, 0.06, 1.98), mliSilver);
  deck.position.set(0, 1.21, 0.06);
  deck.castShadow = true;
  group.add(deck);
  const navBox = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.10, 0.34), frameDark);
  navBox.position.set(0, 1.27, -0.58);
  group.add(navBox);

  // 2. Articulated rocker-bogie suspension arms, differential bar & wheel drive housings
  const diffBar = new THREE.Mesh(new THREE.BoxGeometry(1.38, 0.05, 0.06), alloy);
  diffBar.position.set(0, 1.26, 0.05);
  group.add(diffBar);
  for (const sx of [-1, 1]) {
    const px = sx * 0.66;
    // Main pivot boss
    const pivot = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.08, 0.12, 12), frameDark);
    pivot.rotation.z = Math.PI / 2;
    pivot.position.set(px, 0.78, 0.0);
    group.add(pivot);
    // Forward diagonal rocker strut -> front steering knuckle
    const fStrut = new THREE.Mesh(new THREE.CylinderGeometry(0.038, 0.042, 1.38, 10), alloy);
    fStrut.position.set(sx * 0.76, 0.68, -0.64);
    fStrut.rotation.x = Math.PI / 2 + 0.16;
    fStrut.rotation.z = -sx * 0.14;
    group.add(fStrut);
    // Rear diagonal bogie strut -> rear wheel hub
    const rStrut = new THREE.Mesh(new THREE.CylinderGeometry(0.038, 0.042, 1.38, 10), alloy);
    rStrut.position.set(sx * 0.76, 0.68, 0.64);
    rStrut.rotation.x = Math.PI / 2 - 0.16;
    rStrut.rotation.z = -sx * 0.14;
    group.add(rStrut);
    // Vertical wheel-knuckle stanchions
    for (const sz of [-halfWB, halfWB]) {
      const stanchion = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.05, 0.34, 10), frameDark);
      stanchion.position.set(sx * 0.84, wheelR + 0.14, sz);
      group.add(stanchion);
      const motor = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.09, 0.24, 12), frameDark);
      motor.rotation.z = Math.PI / 2;
      motor.position.set(sx * 0.82, wheelR, sz);
      group.add(motor);
    }
  }

  // 3. Rear finned MMRTG on mounting truss with twin thermal recovery pipes
  const rtgGroup = new THREE.Group();
  rtgGroup.position.set(0, 1.00, 1.36);
  rtgGroup.rotation.x = -0.34;
  const rtgCore = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.18, 0.88, 16), rtgMat);
  rtgCore.rotation.x = Math.PI / 2;
  rtgCore.castShadow = true;
  rtgGroup.add(rtgCore);
  const rtgCap = new THREE.Mesh(new THREE.CylinderGeometry(0.17, 0.17, 0.08, 16), alloy);
  rtgCap.rotation.x = Math.PI / 2;
  rtgCap.position.set(0, 0, 0.45);
  rtgGroup.add(rtgCap);
  for (let k = 0; k < 8; k++) {
    const ang = (k / 8) * Math.PI * 2;
    const fin = new THREE.Mesh(new THREE.BoxGeometry(0.022, 0.15, 0.78), frameDark);
    fin.position.set(Math.cos(ang) * 0.21, Math.sin(ang) * 0.21, 0);
    fin.rotation.z = ang;
    rtgGroup.add(fin);
  }
  group.add(rtgGroup);
  // RTG support truss & heat pipes
  for (const sx of [-0.26, 0.26]) {
    const brace = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.022, 0.52, 8), alloy);
    brace.position.set(sx, 0.82, 1.18);
    brace.rotation.x = 0.72;
    group.add(brace);
  }

  // 4. Aft High-Gain Parabolic Dish with tripod feed-horn struts (behind z = +0.40, eye cam 100% clear)
  const dishGimbal = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.06, 0.48, 10), alloy);
  dishGimbal.position.set(-0.30, 1.46, 0.56);
  group.add(dishGimbal);
  const dish = new THREE.Mesh(new THREE.SphereGeometry(0.44, 22, 12, 0, Math.PI * 2, 0, 0.92), dishMat);
  dish.position.set(-0.30, 1.78, 0.56);
  dish.rotation.x = Math.PI + 0.52;
  dish.rotation.z = 0.20;
  dish.castShadow = true;
  const feedTip = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.05, 0.10, 10), frameDark);
  feedTip.position.set(0, 0.34, 0);
  dish.add(feedTip);
  const feedShaft = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.022, 0.34, 8), frameDark);
  feedShaft.position.set(0, 0.17, 0);
  dish.add(feedShaft);
  group.add(dish);

  // 5. Aft Stereo Camera Mast & Meteorology Sensor Boom (z = +0.48)
  const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.038, 0.88, 10), alloy);
  mast.position.set(0.36, 1.65, 0.48);
  group.add(mast);
  const camHead = new THREE.Mesh(new THREE.BoxGeometry(0.34, 0.12, 0.14), mliSilver);
  camHead.position.set(0.36, 2.10, 0.46);
  camHead.castShadow = true;
  group.add(camHead);
  for (const dx of [-0.10, 0.10]) {
    const lens = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.032, 0.05, 10), frameDark);
    lens.rotation.x = Math.PI / 2;
    lens.position.set(0.36 + dx, 2.10, 0.38);
    group.add(lens);
  }
  // Slender meteorology boom
  const metBoom = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.018, 0.72, 8), frameDark);
  metBoom.position.set(0.52, 1.56, 0.86);
  metBoom.rotation.z = -0.18;
  group.add(metBoom);

  // Front hazard camera bar, LED worklights & rear brake lamps
  const hazBar = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.09, 0.10), frameDark);
  hazBar.position.set(0, 1.08, -1.24);
  group.add(hazBar);
  const lampMat = new THREE.MeshStandardMaterial({ color: 0xffe6b8, emissive: 0xffc668, emissiveIntensity: 1.3, roughness: 0.2 });
  for (const sx of [-0.36, 0.36]) {
    const lamp = new THREE.Mesh(new THREE.CylinderGeometry(0.048, 0.048, 0.05, 10), lampMat);
    lamp.rotation.x = Math.PI / 2;
    lamp.position.set(sx, 0.88, -1.44);
    group.add(lamp);
  }
  for (const sx of [-0.42, 0.42]) {
    const tail = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.07, 0.05), brakeMat);
    tail.position.set(sx, 0.96, 1.09);
    group.add(tail);
  }

  // 6. Four large low-pressure tundra/balloon wheels (R = 0.52 m, W = 0.40 m) with beveled sidewalls, chevron tread & dark hubs
  const tyreCoreGeo = new THREE.CylinderGeometry(wheelR * 0.97, wheelR * 0.97, 0.36, 24);
  tyreCoreGeo.rotateZ(Math.PI / 2);
  const bevelGeo = new THREE.CylinderGeometry(wheelR * 0.86, wheelR * 0.97, 0.06, 24);
  bevelGeo.rotateZ(Math.PI / 2);
  const hubGeo = new THREE.CylinderGeometry(wheelR * 0.44, wheelR * 0.44, 0.38, 16);
  hubGeo.rotateZ(Math.PI / 2);
  const capGeo = new THREE.CylinderGeometry(wheelR * 0.20, wheelR * 0.24, 0.43, 12);
  capGeo.rotateZ(Math.PI / 2);
  const lugGeo = new THREE.BoxGeometry(0.20, 0.05, 0.065);

  for (const [sx, sz, isFront] of [
    [-halfTrack, -halfWB, true],
    [halfTrack, -halfWB, true],
    [-halfTrack, halfWB, false],
    [halfTrack, halfWB, false],
  ] as const) {
    const pivot = new THREE.Group();
    pivot.position.set(sx, wheelR, sz);
    const spinGroup = new THREE.Group();
    const tyre = new THREE.Mesh(tyreCoreGeo, rubber);
    tyre.castShadow = true;
    tyre.receiveShadow = true;
    spinGroup.add(tyre);
    // Beveled outer & inner sidewalls
    const bOut = new THREE.Mesh(bevelGeo, rubber);
    bOut.position.set(0.20, 0, 0);
    spinGroup.add(bOut);
    const bIn = new THREE.Mesh(bevelGeo, rubber);
    bIn.position.set(-0.20, 0, 0);
    bIn.rotation.z = Math.PI;
    spinGroup.add(bIn);
    // Recessed dark metallic hub + alloy bolt cap
    const hub = new THREE.Mesh(hubGeo, hubDark);
    spinGroup.add(hub);
    const cap = new THREE.Mesh(capGeo, alloy);
    spinGroup.add(cap);
    // 14 staggered chevron rubber tread lugs
    for (let k = 0; k < 14; k++) {
      const a = (k / 14) * Math.PI * 2;
      const side = k % 2 === 0 ? 1 : -1;
      const lug = new THREE.Mesh(lugGeo, treadMat);
      lug.position.set(side * 0.085, Math.sin(a) * (wheelR - 0.006), Math.cos(a) * (wheelR - 0.006));
      lug.rotation.x = -a;
      lug.rotation.y = side * 0.28;
      spinGroup.add(lug);
    }
    pivot.add(spinGroup);
    group.add(pivot);
    wheels.push(spinGroup);
    if (isFront) steered.push(pivot);
  }

  return { group, wheels, steered, lampMat: brakeMat, brakeMats, spinPerMetre: -1 / wheelR };
}

/**
 * NASA JPL AREE-inspired Venus concept rover (Automaton Rover for Extreme Environments; labeled concept/hypothetical in
 * docs/WORLDS_TITAN_VENUS.md). Low-slung angular brushed-titanium armored chassis for 462 C and 92 bar CO2, sloped
 * glacis nose, external thermal radiator fin banks, integrated pressure hatches, articulated metallic rocker suspension,
 * open-rimmed all-metal slatted/grouser wheels, front mechanical obstacle-feeler linkage, aft radar retroreflector, and
 * a refined vertical-axis Savonius wind turbine with gearbox housing.
 */
export function makeVenusRover(paint: number): Built {
  const group = new THREE.Group();
  const wheels: THREE.Object3D[] = [];
  const steered: THREE.Object3D[] = [];
  const brakeMats: THREE.MeshStandardMaterial[] = [];

  const titanium = new THREE.MeshStandardMaterial({ color: 0xa49e94, metalness: 0.34, roughness: 0.42 });
  const armorMid = new THREE.MeshStandardMaterial({ color: 0x76726b, metalness: 0.32, roughness: 0.48 });
  const darkSteel = new THREE.MeshStandardMaterial({ color: 0x45423e, metalness: 0.30, roughness: 0.52 });
  const bronze = new THREE.MeshStandardMaterial({ color: 0xb6824e, metalness: 0.34, roughness: 0.38 });
  const accent = new THREE.MeshStandardMaterial({ color: paint, metalness: 0.18, roughness: 0.48 });
  const brakeMat = new THREE.MeshStandardMaterial({ color: 0x601810, emissive: 0x380c08, emissiveIntensity: 0.3, roughness: 0.4 });
  brakeMats.push(brakeMat);

  const wheelR = 0.44;
  const halfTrack = 0.90; // track = 1.8 m
  const halfWB = 1.20; // wheelbase = 2.4 m

  // 1. Low-slung angular brushed-titanium armored chassis (not a barrel on a box)
  const lowerHull = new THREE.Mesh(new THREE.BoxGeometry(1.18, 0.28, 2.20), darkSteel);
  lowerHull.position.set(0, 0.58, 0.02);
  lowerHull.castShadow = true;
  lowerHull.receiveShadow = true;
  group.add(lowerHull);

  // Tapered upper armored superstructure with beveled side skirts
  const upperDeck = new THREE.Mesh(new THREE.BoxGeometry(0.98, 0.30, 1.92), titanium);
  upperDeck.position.set(0, 0.85, 0.04);
  upperDeck.castShadow = true;
  group.add(upperDeck);

  for (const sx of [-1, 1]) {
    // Angled armored side glacis plates
    const skirt = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.32, 1.96), armorMid);
    skirt.position.set(sx * 0.55, 0.82, 0.04);
    skirt.rotation.z = sx * 0.42;
    group.add(skirt);
    // External thermal radiator fin banks along flanks
    for (let k = 0; k < 7; k++) {
      const fin = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.16, 0.03), bronze);
      fin.position.set(sx * 0.63, 0.66, -0.55 + k * 0.18);
      group.add(fin);
    }
    // Subtle driver paint ID strip
    const idBar = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.06, 1.48), accent);
    idBar.position.set(sx * 0.59, 0.86, 0.04);
    group.add(idBar);
  }

  // Sloped front titanium glacis & mechanical drive bay cover
  const glacis = new THREE.Mesh(new THREE.BoxGeometry(0.96, 0.24, 0.52), titanium);
  glacis.position.set(0, 0.72, -1.06);
  glacis.rotation.x = 0.48;
  group.add(glacis);

  // Recessed twin cylindrical pressure-vessel inspection hatches integrated into the top deck
  for (const sz of [-0.42, 0.06]) {
    const collar = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.26, 0.09, 16), bronze);
    collar.position.set(0, 1.03, sz);
    group.add(collar);
    const dome = new THREE.Mesh(new THREE.SphereGeometry(0.22, 16, 8, 0, Math.PI * 2, 0, Math.PI * 0.45), titanium);
    dome.position.set(0, 1.05, sz);
    group.add(dome);
  }

  // 2. Articulated heavy-duty metallic suspension arms & axles
  for (const sx of [-1, 1]) {
    const pivot = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.07, 0.12, 12), bronze);
    pivot.rotation.z = Math.PI / 2;
    pivot.position.set(sx * 0.62, 0.62, 0);
    group.add(pivot);
    for (const sz of [-1, 1]) {
      const arm = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.07, 1.25), armorMid);
      arm.position.set(sx * 0.70, 0.54, sz * 0.60);
      arm.rotation.x = -sz * 0.14;
      arm.rotation.y = sx * sz * 0.10;
      group.add(arm);
    }
  }
  for (const sz of [-halfWB, halfWB]) {
    const axle = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.045, halfTrack * 1.78, 10), darkSteel);
    axle.rotation.z = Math.PI / 2;
    axle.position.set(0, wheelR, sz);
    group.add(axle);
  }

  // 3. Front mechanical obstacle-feeler bumper linkage (classic AREE mechanical autonomy)
  const feelerBar = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.032, 1.48, 12), titanium);
  feelerBar.rotation.z = Math.PI / 2;
  feelerBar.position.set(0, 0.48, -1.52);
  group.add(feelerBar);
  for (const sx of [-0.46, 0.46]) {
    const link = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.06, 0.56), darkSteel);
    link.position.set(sx, 0.53, -1.26);
    link.rotation.x = 0.16;
    group.add(link);
    const spring = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.045, 0.16, 10), bronze);
    spring.rotation.x = Math.PI / 2;
    spring.position.set(sx, 0.56, -1.10);
    group.add(spring);
  }

  // 4. Refined aft vertical-axis Savonius wind turbine in tapered titanium truss shroud (z = +0.62, clear of eye cam)
  const gearbox = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.34, 0.20, 14), darkSteel);
  gearbox.position.set(0, 1.08, 0.62);
  group.add(gearbox);
  const ringBot = new THREE.Mesh(new THREE.TorusGeometry(0.42, 0.026, 8, 20), titanium);
  ringBot.rotation.x = Math.PI / 2;
  ringBot.position.set(0, 1.20, 0.62);
  group.add(ringBot);
  const ringTop = new THREE.Mesh(new THREE.TorusGeometry(0.36, 0.024, 8, 20), titanium);
  ringTop.rotation.x = Math.PI / 2;
  ringTop.position.set(0, 1.98, 0.62);
  group.add(ringTop);
  const topHub = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.08, 0.07, 12), bronze);
  topHub.position.set(0, 1.98, 0.62);
  group.add(topHub);
  for (let k = 0; k < 4; k++) {
    const a = (k / 4) * Math.PI * 2 + Math.PI / 4;
    const strut = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.022, 0.80, 8), armorMid);
    strut.position.set(Math.cos(a) * 0.39, 1.59, 0.62 + Math.sin(a) * 0.39);
    strut.rotation.z = Math.cos(a) * 0.075;
    strut.rotation.x = -Math.sin(a) * 0.075;
    group.add(strut);
    const spokeTop = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.022, 0.026), armorMid);
    spokeTop.position.set(Math.cos(a) * 0.18, 1.98, 0.62 + Math.sin(a) * 0.18);
    spokeTop.rotation.y = -a;
    group.add(spokeTop);
  }

  const turbine = new THREE.Group();
  turbine.position.set(0, 1.59, 0.62);
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.032, 0.78, 12), titanium);
  turbine.add(shaft);
  for (const dy of [-0.34, 0, 0.34]) {
    const plate = new THREE.Mesh(new THREE.CylinderGeometry(0.30, 0.30, 0.02, 16), armorMid);
    plate.position.set(0, dy, 0);
    turbine.add(plate);
  }
  const vaneGeo = new THREE.CylinderGeometry(0.18, 0.18, 0.66, 16, 1, true, 0, Math.PI);
  const vaneMat = new THREE.MeshStandardMaterial({ color: 0xc2bab0, metalness: 0.36, roughness: 0.34, side: THREE.DoubleSide });
  const v1 = new THREE.Mesh(vaneGeo, vaneMat);
  v1.position.set(0.12, 0, 0);
  turbine.add(v1);
  const v2 = new THREE.Mesh(vaneGeo, vaneMat);
  v2.position.set(-0.12, 0, 0);
  v2.rotation.y = Math.PI;
  turbine.add(v2);
  group.add(turbine);

  // Aft trihedral radar retroreflector mast (orbital SAR communication)
  const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.026, 0.62, 8), titanium);
  mast.position.set(-0.44, 1.30, 0.98);
  group.add(mast);
  const reflector = new THREE.Mesh(new THREE.OctahedronGeometry(0.13, 0), bronze);
  reflector.position.set(-0.44, 1.66, 0.98);
  group.add(reflector);

  // Rear status lights
  for (const sx of [-0.38, 0.38]) {
    const tail = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.06, 0.05), brakeMat);
    tail.position.set(sx, 0.68, 1.13);
    group.add(tail);
  }

  // 5. Four rugged open-rimmed all-metal slatted/grouser wheels (R = 0.44 m, W = 0.32 m)
  const outerRingGeo = new THREE.CylinderGeometry(wheelR, wheelR, 0.30, 22, 1, true);
  outerRingGeo.rotateZ(Math.PI / 2);
  const flangeGeo = new THREE.TorusGeometry(wheelR * 0.98, 0.022, 8, 22);
  flangeGeo.rotateY(Math.PI / 2);
  const innerHubGeo = new THREE.CylinderGeometry(wheelR * 0.30, wheelR * 0.32, 0.34, 14);
  innerHubGeo.rotateZ(Math.PI / 2);
  const spokeGeo = new THREE.BoxGeometry(0.06, wheelR * 1.90, 0.04);
  const cleatGeo = new THREE.BoxGeometry(0.32, 0.042, 0.05);
  const rimMat = new THREE.MeshStandardMaterial({ color: 0x76716a, metalness: 0.34, roughness: 0.44, side: THREE.DoubleSide });

  for (const [sx, sz, isFront] of [
    [-halfTrack, -halfWB, true],
    [halfTrack, -halfWB, true],
    [-halfTrack, halfWB, false],
    [halfTrack, halfWB, false],
  ] as const) {
    const pivot = new THREE.Group();
    pivot.position.set(sx, wheelR, sz);
    const spinGroup = new THREE.Group();
    const drum = new THREE.Mesh(outerRingGeo, rimMat);
    drum.castShadow = true;
    spinGroup.add(drum);
    for (const dx of [-0.14, 0.14]) {
      const fl = new THREE.Mesh(flangeGeo, titanium);
      fl.position.set(dx, 0, 0);
      spinGroup.add(fl);
    }
    const hub = new THREE.Mesh(innerHubGeo, bronze);
    spinGroup.add(hub);
    for (let k = 0; k < 6; k++) {
      const sp = new THREE.Mesh(spokeGeo, darkSteel);
      sp.rotation.x = (k / 6) * Math.PI;
      spinGroup.add(sp);
    }
    for (let k = 0; k < 14; k++) {
      const a = (k / 14) * Math.PI * 2;
      const cl = new THREE.Mesh(cleatGeo, darkSteel);
      cl.position.set(0, Math.sin(a) * wheelR, Math.cos(a) * wheelR);
      cl.rotation.x = -a;
      cl.rotation.y = (k % 2 === 0 ? 1 : -1) * 0.16;
      spinGroup.add(cl);
    }
    pivot.add(spinGroup);
    group.add(pivot);
    wheels.push(spinGroup);
    if (isFront) steered.push(pivot);
  }

  return { group, wheels, steered, lampMat: brakeMat, brakeMats, spinPerMetre: -1 / wheelR, turbine };
}

/** Titan hazard stones (visual only in shape): irregular v4 cobble geometry, variant offset so hazards differ from the scatter. */
function makeTitanCobbleGeo(variant: number): THREE.BufferGeometry {
  return makeRoundedTitanCobble(variant + 2, 0);
}

/**
 * Multi-layered, thick, angular platy basalt slab geometry (Venus, Venera 13/14 shape).
 * Builds a fractured polygonal flagstone with stepped bedding ledges, flat cracked top, raised fractured edges,
 * and real vertical thickness so rocks read as solid 3D basalt slabs partially buried in soil — never flat decals.
 */
function makeVenusSlabGeo(variant: number): THREE.BufferGeometry {
  const sides = 6 + (variant % 3);
  const geo = new THREE.CylinderGeometry(0.50, 0.58, 0.44, sides, 3);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const seed = variant * 23.7 + 5.1;
  const tiltX = (hash1(variant * 3.1) - 0.5) * 0.18;
  const tiltZ = (hash1(variant * 5.7) - 0.5) * 0.18;
  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i);
    let y = pos.getY(i);
    let z = pos.getZ(i);
    const ang = Math.atan2(z, x);
    // Sharp angular cleavage faces per polygon edge
    const facet = 0.80 + 0.38 * hash1(Math.floor(((ang + Math.PI) / (2 * Math.PI)) * sides) + seed);
    // Stepped stratification ledge between upper and lower basalt sheets
    const step = y > 0.04 ? 0.90 : y < -0.06 ? 1.08 : 1.02;
    x *= facet * step * (1.05 + 0.25 * hash1(variant + 11));
    z *= facet * step * (0.76 + 0.36 * hash1(variant + 17));
    // Slightly raised fractured rim & gentle planar tilt on the top plate
    if (y > 0.12) {
      const edgeR = Math.hypot(x, z);
      y += tiltX * x + tiltZ * z + Math.max(0, edgeR - 0.32) * 0.14;
    }
    pos.setXYZ(i, x, y, z);
  }
  geo.computeVertexNormals();
  return geo;
}

export class AtmoScene {
  private readonly v: any;
  readonly world: World;
  readonly look: AtmoLook;
  private readonly titan: boolean;
  private readonly sunDir: THREE.Vector3;
  private gone = false;
  private groundDone = false;
  private rocksDone = false;
  private groundMat: THREE.MeshStandardMaterial | null = null;
  private rockMat: THREE.MeshStandardMaterial | null = null;
  private turbines: THREE.Object3D[] = [];
  private cobbles: TitanCobbleField | null = null;

  constructor(view: any, world: World) {
    this.v = view;
    this.world = world;
    this.titan = world.id === "titan";
    this.look = this.titan ? ATMO.titan : ATMO.venus;
    this.sunDir = new THREE.Vector3(world.sun[0], world.sun[1], world.sun[2]).normalize();
  }

  dispose() {
    this.gone = true;
    this.cobbles?.dispose();
    this.cobbles = null;
    const sh = this.v.sun.shadow;
    sh.camera.left = -55;
    sh.camera.right = 55;
    sh.camera.top = 55;
    sh.camera.bottom = -55;
    sh.camera.updateProjectionMatrix();
  }

  private stale() {
    return this.gone || this.v.world !== this.world;
  }

  ready() {
    return this.groundDone && this.rocksDone;
  }

  /** Synchronous part of view.setWorld for Titan or Venus. */
  build() {
    const v = this.v;
    const L = this.look;
    v.scene.background = new THREE.Color(L.fogColor);
    v.scene.fog = new THREE.FogExp2(L.fogColor, L.fogDensity);
    v.scene.environment = null;
    v.scene.environmentIntensity = 0;
    v.renderer.toneMappingExposure = L.exposure;

    v.sun.color.setHex(L.sunColor);
    v.sun.intensity = L.sunIntensity;
    v.sunDir.copy(this.sunDir);

    v.hemi.color.setHex(L.hemiSky);
    v.hemi.groundColor.setHex(L.hemiGround);
    v.hemi.intensity = L.hemiIntensity;

    // Faint soft shadows on Titan; virtually shadowless overcast on Venus
    v.eyeShadows = L.castShadow;
    if (v.eyeRenderer) v.eyeRenderer.shadowMap.enabled = L.castShadow;
    const sh = v.sun.shadow;
    sh.radius = 7;
    sh.camera.left = -36;
    sh.camera.right = 36;
    sh.camera.top = 36;
    sh.camera.bottom = -36;
    sh.camera.updateProjectionMatrix();
    sh.bias = -0.0004;
    sh.normalBias = 0.06;

    for (const cam of [v.camera, v.eyeCam]) {
      cam.far = 1400;
      cam.updateProjectionMatrix();
    }

    this.buildSky();
    this.buildGround();
  }

  private buildSky() {
    const v = this.v;
    const L = this.look;
    const dome = new THREE.Group();
    dome.name = "atmo-sky";
    const mat = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      depthTest: false,
      fog: false,
      uniforms: {
        uHorizon: { value: new THREE.Color(L.skyHorizonHex) },
        uZenith: { value: new THREE.Color(L.skyZenithHex) },
        uGlow: { value: new THREE.Color(L.skyGlowHex) },
        uSun: { value: this.sunDir.clone() },
        uGlowPow: { value: this.titan ? 2.2 : 1.4 },
        uGlowAmt: { value: this.titan ? 0.16 : 0.10 },
      },
      vertexShader: `
        varying vec3 vDir;
        void main() {
          vDir = normalize(position);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: `
        uniform vec3 uHorizon;
        uniform vec3 uZenith;
        uniform vec3 uGlow;
        uniform vec3 uSun;
        uniform float uGlowPow;
        uniform float uGlowAmt;
        varying vec3 vDir;
        void main() {
          vec3 d = normalize(vDir);
          float h = clamp(d.y, 0.0, 1.0);
          float t = pow(h, 0.58);
          vec3 col = mix(uHorizon, uZenith, t);
          // Broad diffuse zenith/forward scattering (zero visible solar disc)
          float s = max(dot(d, normalize(uSun)), 0.0);
          col = mix(col, uGlow, pow(s, uGlowPow) * uGlowAmt * smoothstep(0.03, 0.35, h));
          gl_FragColor = vec4(col, 1.0);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }
      `,
    });
    const sphere = new THREE.Mesh(new THREE.SphereGeometry(560, 32, 20), mat);
    sphere.renderOrder = -1;
    sphere.frustumCulled = false;
    dome.add(sphere);
    v.dome = dome;
    v.scene.add(dome);
  }

  /**
   * Far-field height modulation outside the driven corridor so each world's horizon matches real planetary geology:
   *   Titan: parallel linear equatorial organic sand dunes (ENE-WSW) fading into the ochre haze.
   *   Venus: ultra-flat volcanic basaltic plain with only subtle low-relief wrinkle ridges mostly lost in haze.
   * Within 38 m of the driven centreline, returns exact heightAt(w, x, z) so physics and rendered ground stay bit-identical.
   */
  private visualHeight(x: number, z: number, dLane: number): number {
    const w = this.world;
    const hPhys = heightAt(w, x, z);
    if (dLane <= 34) return hPhys;
    const t = THREE.MathUtils.smoothstep(dLane, 34, 145);
    if (this.titan) {
      // Linear parallel dune ridges (~90 m wavelength, 9-14 m tall, ENE-WSW) outside the interdune corridor
      const u = x * 0.31 - z * 0.95;
      const v = x * 0.95 + z * 0.31;
      const crest = Math.pow(0.5 + 0.5 * Math.sin(u * 0.068 + Math.sin(v * 0.008) * 1.4), 1.65);
      const duneH = crest * 11.5 - 1.5;
      return THREE.MathUtils.lerp(hPhys, duneH, t);
    } else {
      // Venus Lavinia Planitia: dead-flat basaltic plains with faint low wrinkle ridges (~1.2 m)
      const wr = Math.sin((x * 0.85 + z * 0.52) * 0.035) * 0.75 + Math.cos((x * 0.42 - z * 0.91) * 0.022) * 0.55;
      return THREE.MathUtils.lerp(hPhys, wr, t);
    }
  }

  private buildGround() {
    const w = this.world;
    const L = this.look;
    const mat = new THREE.MeshStandardMaterial({
      color: L.groundTint,
      roughness: this.titan ? 0.94 : 0.90,
      metalness: 0.03,
      vertexColors: true,
    });
    this.groundMat = mat;

    // 1. High-res road corridor ribbon (vertex-exact heightAt)
    const S = w.samples;
    const ns = S.length;
    const laneW = w.halfWidth + w.shoulder + 12;
    const across = 22;
    const pos = new Float32Array((ns + 1) * (across + 1) * 3);
    const col = new Float32Array((ns + 1) * (across + 1) * 3);
    const uv = new Float32Array((ns + 1) * (across + 1) * 2);
    const idx: number[] = [];
    for (let i = 0; i <= ns; i++) {
      const s = S[i % ns]!;
      for (let j = 0; j <= across; j++) {
        const u = (j / across) * 2 - 1;
        const lat = u * laneW;
        const x = s.x + s.lx * lat;
        const z = s.z + s.lz * lat;
        const y = heightAt(w, x, z);
        const k = i * (across + 1) + j;
        pos[k * 3] = x;
        pos[k * 3 + 1] = y;
        pos[k * 3 + 2] = z;
        uv[k * 2] = x / L.groundTile;
        uv[k * 2 + 1] = z / L.groundTile;
        // Subtle natural compacted wheel-corridor darkening (no painted lines or model hints)
        const inTrack = 1.0 - THREE.MathUtils.smoothstep(Math.abs(lat), w.halfWidth * 0.72, w.halfWidth + 1.5);
        const shade = THREE.MathUtils.lerp(1.0, L.trackDarken, inTrack);
        col[k * 3] = shade;
        col[k * 3 + 1] = shade;
        col[k * 3 + 2] = shade;
      }
    }
    for (let i = 0; i < ns; i++) {
      for (let j = 0; j < across; j++) {
        const a = i * (across + 1) + j;
        const b = (i + 1) * (across + 1) + j;
        idx.push(a, b, a + 1, a + 1, b, b + 1);
      }
    }
    const rGeo = new THREE.BufferGeometry();
    rGeo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    rGeo.setAttribute("color", new THREE.BufferAttribute(col, 3));
    rGeo.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
    rGeo.setIndex(idx);
    rGeo.computeVertexNormals();
    const ribbonMesh = new THREE.Mesh(rGeo, mat);
    ribbonMesh.receiveShadow = true;
    ribbonMesh.name = "atmo-ribbon";
    this.v.stage.add(ribbonMesh);

    // 2. Wide surrounding terrain grid out to +-520 m so the horizon is planetary-accurate (dunes on Titan, flat plains on Venus)
    let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
    for (const s of S) {
      minX = Math.min(minX, s.x);
      maxX = Math.max(maxX, s.x);
      minZ = Math.min(minZ, s.z);
      maxZ = Math.max(maxZ, s.z);
    }
    const cx = (minX + maxX) * 0.5;
    const cz = (minZ + maxZ) * 0.5;
    const pad = 420;
    minX -= pad; maxX += pad; minZ -= pad; maxZ += pad;
    const gx = 160;
    const gz = 160;
    const gpos = new Float32Array((gx + 1) * (gz + 1) * 3);
    const gcol = new Float32Array((gx + 1) * (gz + 1) * 3);
    const guv = new Float32Array((gx + 1) * (gz + 1) * 2);
    const gidx: number[] = [];
    for (let iz = 0; iz <= gz; iz++) {
      const z = minZ + (iz / gz) * (maxZ - minZ);
      for (let ix = 0; ix <= gx; ix++) {
        const x = minX + (ix / gx) * (maxX - minX);
        const k = iz * (gx + 1) + ix;
        const dLane = projectGeom(w, x, z).dist;
        const drop = dLane < laneW - 2.0 ? 0.08 : 0.0;
        const distFromC = Math.hypot(x - cx, z - cz);
        const curv = (distFromC * distFromC) / (2 * L.radius);
        const y = this.visualHeight(x, z, dLane) - drop - curv;
        gpos[k * 3] = x;
        gpos[k * 3 + 1] = y;
        gpos[k * 3 + 2] = z;
        guv[k * 2] = x / L.groundTile;
        guv[k * 2 + 1] = z / L.groundTile;
        const elevShade = this.titan
          ? THREE.MathUtils.clamp(0.96 - y * 0.012, 0.78, 1.06) // organic sand dunes are slightly darker on crests
          : THREE.MathUtils.clamp(0.95 + y * 0.015, 0.85, 1.05);
        gcol[k * 3] = elevShade;
        gcol[k * 3 + 1] = elevShade;
        gcol[k * 3 + 2] = elevShade;
      }
    }
    for (let iz = 0; iz < gz; iz++) {
      for (let ix = 0; ix < gx; ix++) {
        const a = iz * (gx + 1) + ix;
        const b = a + (gx + 1);
        gidx.push(a, b, a + 1, a + 1, b, b + 1);
      }
    }
    const gGeo = new THREE.BufferGeometry();
    gGeo.setAttribute("position", new THREE.BufferAttribute(gpos, 3));
    gGeo.setAttribute("color", new THREE.BufferAttribute(gcol, 3));
    gGeo.setAttribute("uv", new THREE.BufferAttribute(guv, 2));
    gGeo.setIndex(gidx);
    gGeo.computeVertexNormals();
    const gridMesh = new THREE.Mesh(gGeo, mat);
    gridMesh.receiveShadow = true;
    gridMesh.name = "atmo-grid";
    this.v.stage.add(gridMesh);

    this.v.roadMesh = ribbonMesh;
    this.v.terrainMesh = gridMesh;
  }

  async dress(_gen: number) {
    const loader = new THREE.TextureLoader();
    const loadTex = (url: string, srgb: boolean) =>
      new Promise<THREE.Texture>((resolve, reject) => {
        loader.load(
          url,
          (t: THREE.Texture) => {
            t.wrapS = THREE.RepeatWrapping;
            t.wrapT = THREE.RepeatWrapping;
            t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
            t.anisotropy = 4;
            resolve(t);
          },
          undefined,
          reject,
        );
      });

    const dir = this.titan ? "titan" : "venus";
    const gDiff = this.titan ? "ground_diff.jpg" : "basalt_diff.jpg";
    const gNor = this.titan ? "ground_nor.jpg" : "basalt_nor.jpg";
    const rDiff = this.titan ? "cobble_diff.jpg" : "slab_diff.jpg";
    const rNor = this.titan ? "cobble_nor.jpg" : "slab_nor.jpg";

    const [gd, gn, rd, rn] = await Promise.all([
      loadTex(`${A}/${dir}/${gDiff}`, true),
      loadTex(`${A}/${dir}/${gNor}`, false),
      loadTex(`${A}/${dir}/${rDiff}`, true),
      loadTex(`${A}/${dir}/${rNor}`, false),
    ]);
    if (this.stale()) return;

    if (this.groundMat) {
      this.groundMat.map = gd;
      this.groundMat.normalMap = gn;
      this.groundMat.normalScale.set(0.55, 0.55);
      this.groundMat.needsUpdate = true;
    }
    if (this.rockMat) {
      this.rockMat.map = rd;
      this.rockMat.normalMap = rn;
      this.rockMat.normalScale.set(this.titan ? 0.7 : 0.55, this.titan ? 0.7 : 0.55);
      this.rockMat.needsUpdate = true;
    } else {
      this.rockMat = new THREE.MeshStandardMaterial({
        color: this.look.rockTint,
        vertexColors: this.titan,
        map: rd,
        normalMap: rn,
        normalScale: new THREE.Vector2(this.titan ? 0.7 : 0.55, this.titan ? 0.7 : 0.55),
        roughness: this.titan ? 0.97 : 0.90,
        metalness: this.titan ? 0.0 : 0.04,
      });
    }
    this.groundDone = true;
    if (!this.rocksDone) this.addRocks();
  }

  addRocks() {
    if (this.rocksDone) return;
    const v = this.v;
    const w = this.world;
    const L = this.look;
    if (!this.rockMat) {
      this.rockMat = new THREE.MeshStandardMaterial({
        color: L.rockTint,
        vertexColors: this.titan,
        roughness: this.titan ? 0.97 : 0.90,
        metalness: this.titan ? 0.0 : 0.04,
      });
    }
    const mat = this.rockMat;
    const N_VAR = 4;
    const geos = Array.from({ length: N_VAR }, (_, k) =>
      this.titan ? makeTitanCobbleGeo(k) : makeVenusSlabGeo(k),
    );
    const dummy = new THREE.Object3D();
    const tint = new THREE.Color();

    // 1. Physics stone hazards (exact x, z, radius from world.hazards)
    const stones = w.hazards.filter((h) => h.kind === "stone");
    const buckets: { x: number; z: number; sx: number; sy: number; sz: number; rx: number; ry: number; rz: number; yOff: number; c: number }[][] =
      Array.from({ length: N_VAR }, () => []);

    stones.forEach((h, i) => {
      const k = i % N_VAR;
      if (this.titan) {
        // Pale rounded fluvial water-ice boulder, partially buried
        const s = h.radius * 1.85;
        buckets[k]!.push({
          x: h.x,
          z: h.z,
          sx: s * (0.95 + hash1(i * 1.3) * 0.25),
          sy: s * (0.64 + hash1(i * 2.1) * 0.22),
          sz: s * (0.90 + hash1(i * 3.7) * 0.25),
          rx: (hash1(i * 4.1) - 0.5) * 0.22,
          ry: hash1(i * 5.3) * Math.PI * 2,
          rz: (hash1(i * 6.7) - 0.5) * 0.22,
          yOff: s * 0.03,
          c: 0.88 + hash1(i * 7.9) * 0.14,
        });
      } else {
        // Thick 3D stepped platy basalt outcrop, partially buried with raised angled edge
        const s = h.radius * 2.0;
        buckets[k]!.push({
          x: h.x,
          z: h.z,
          sx: s * (1.05 + hash1(i * 1.7) * 0.35),
          sy: s * (0.78 + hash1(i * 2.9) * 0.42),
          sz: s * (0.92 + hash1(i * 3.1) * 0.32),
          rx: (hash1(i * 4.3) - 0.5) * 0.32,
          ry: hash1(i * 5.9) * Math.PI * 2,
          rz: (hash1(i * 6.1) - 0.5) * 0.32,
          yOff: s * 0.06,
          c: 0.84 + hash1(i * 8.3) * 0.26,
        });
      }
    });

    // 2. Visual-only surface scatter along corridor & plains (size-distributed cobbles on Titan, layered 3D slabs on Venus)
    const rng = mulberry32(this.titan ? 313 : 419);
    const scatterCount = this.titan ? 0 : 1900;
    for (let i = 0; i < scatterCount; i++) {
      const smp = w.samples[Math.floor(rng() * w.samples.length)]!;
      const lat = (rng() * 2 - 1) * 30;
      const x = smp.x + smp.lx * lat + smp.tx * (rng() - 0.5) * 4;
      const z = smp.z + smp.lz * lat + smp.tz * (rng() - 0.5) * 4;
      const dLane = projectGeom(w, x, z).dist;
      const r = this.titan ? 0.07 + rng() ** 2.1 * 0.40 : 0.14 + rng() ** 1.8 * 0.62;
      // Harmless small pebbles/cobbles (< 14 cm) can sit near lane edges; keep larger rocks outside halfWidth + 0.4
      if (r > 0.13 && dLane < w.halfWidth + 0.4) continue;
      if (dLane < w.halfWidth - 1.2 && r > 0.09) continue;
      const k = i % N_VAR;
      if (this.titan) {
        // Partially buried rounded pale water-ice cobbles (Huygens DISR size/burial distribution)
        buckets[k]!.push({
          x,
          z,
          sx: r * (1.85 + rng() * 0.65),
          sy: r * (1.15 + rng() * 0.45),
          sz: r * (1.60 + rng() * 0.60),
          rx: (rng() - 0.5) * 0.28,
          ry: rng() * Math.PI * 2,
          rz: (rng() - 0.5) * 0.28,
          yOff: r * 0.04,
          c: 0.86 + rng() * 0.26,
        });
      } else {
        // Thick 3D fractured basalt slabs with partial burial & raised tilted edges (Venera 13/14 character)
        buckets[k]!.push({
          x,
          z,
          sx: r * (2.1 + rng() * 0.9),
          sy: r * (0.95 + rng() * 0.55),
          sz: r * (1.75 + rng() * 0.85),
          rx: (rng() - 0.5) * 0.30,
          ry: rng() * Math.PI * 2,
          rz: (rng() - 0.5) * 0.30,
          yOff: r * 0.05,
          c: 0.78 + rng() * 0.32,
        });
      }
    }

    if (this.titan) {
      // Existing physical hazards keep their positions and dimensions.
      for (const g of geos) {
        const p = g.attributes.position as THREE.BufferAttribute;
        const colors = new Float32Array(p.count * 3);
        g.computeBoundingBox();
        const box = g.boundingBox!;
        for (let i = 0; i < p.count; i++) {
          const t = (p.getY(i) - box.min.y) / Math.max(1e-6, box.max.y - box.min.y);
          const ao = 0.48 + 0.52 * THREE.MathUtils.smoothstep(t, 0.15, 0.72);
          colors[i * 3] = colors[i * 3 + 1] = colors[i * 3 + 2] = ao;
        }
        g.setAttribute("color", new THREE.BufferAttribute(colors, 3));
      }
      this.cobbles = new TitanCobbleField(v, w, mat, (x, z, d) => this.visualHeight(x, z, d));
    }

    for (let k = 0; k < N_VAR; k++) {
      const list = buckets[k]!;
      if (!list.length) continue;
      const mesh = new THREE.InstancedMesh(geos[k]!, mat, list.length);
      list.forEach((p, idx) => {
        const dLane = projectGeom(w, p.x, p.z).dist;
        dummy.position.set(p.x, this.visualHeight(p.x, p.z, dLane) + p.yOff, p.z);
        dummy.rotation.set(p.rx, p.ry, p.rz);
        dummy.scale.set(p.sx, p.sy, p.sz);
        dummy.updateMatrix();
        mesh.setMatrixAt(idx, dummy.matrix);
        if (this.titan) tint.setRGB(p.c, p.c * 0.985, p.c * 0.95);
        else {
          const c = 0.93 + (p.c - 0.78) * 0.35;
          tint.setRGB(c, c, c);
        }
        mesh.setColorAt(idx, tint);
      });
      mesh.castShadow = L.castShadow;
      mesh.receiveShadow = true;
      mesh.name = this.titan ? "titan-cobble" : "venus-slab";
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
      mesh.computeBoundingSphere();
      v.stage.add(mesh);
    }
    this.rocksDone = true;
  }

  mountCars() {
    const v = this.v;
    this.turbines = [];
    for (const d of DRIVERS) {
      const prev = v.cars.get(d.id);
      if (prev) v.stage.remove(prev.group);
      const built: Built = this.titan ? makeTitanRover(d.paint) : makeVenusRover(d.paint);
      v.stage.add(built.group);
      built.group.visible = false;
      v.cars.set(d.id, built);
      if (!v.spin.has(d.id)) v.spin.set(d.id, 0);
      if (built.turbine) this.turbines.push(built.turbine);
    }
  }

  tick(_cars: { id: DriverId }[], time = 0) {
    // Rotate Venus AREE Savonius wind turbines slowly in the dense CO2 surface breeze
    if (!this.titan && this.turbines.length > 0) {
      const ang = time * 1.8;
      for (const t of this.turbines) t.rotation.y = ang;
    }
  }
}
