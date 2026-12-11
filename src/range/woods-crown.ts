// @ts-nocheck
/**
 * 3D conifer crowns for the Underwood "woods_v2" look (replaces the flat 4-view impostor cards). A crown is a unit-height
 * fir (base y = 0, top y = 1, widest radius ~0.36 near the bottom): whorls of drooping branch sprays, each spray two
 * crossed alpha-tested cards along the branch (a near-horizontal spray plus a tilted one, so the crown has volume from
 * every side and from above), a leader at the top and a thin bark stem through the middle. Cards use the procedural
 * fir spray atlas (public/assets/woods/trees/fir_branch_*.jpg, scripts/woods/fir_branch.py, coloured from the Poly
 * Haven fir_sapling_medium scan). Normals are bent outward (crown-shaped lighting, not flat-card lighting) and a vertex
 * colour carries the self-shadowing (dark at the stem and in the lower whorls, light at the spray tips).
 * Two crown variants; ~1,000 triangles each, drawn as instanced meshes.
 */
import * as THREE from "three";
import { mulberry32 } from "./woods-layout";

export type CrownSpec = { whorls: number; branches: [number, number]; radius: number; seed: number };
export const CROWNS: CrownSpec[] = [
  { whorls: 18, branches: [6, 8], radius: 0.34, seed: 7 },
  { whorls: 16, branches: [6, 7], radius: 0.31, seed: 19 },
];

/** Build crown variant `i`: geometry with two groups (0 = foliage cards, 1 = stem). */
export function crownGeometry(i: number): THREE.BufferGeometry {
  const spec = CROWNS[i]!;
  const rng = mulberry32(spec.seed);
  const pos: number[] = [];
  const nrm: number[] = [];
  const uv: number[] = [];
  const col: number[] = [];
  const idx: number[] = [];
  const v3 = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z);
  const pushVert = (p: THREE.Vector3, n: THREE.Vector3, u: number, v: number, c: number) => {
    pos.push(p.x, p.y, p.z);
    nrm.push(n.x, n.y, n.z);
    uv.push(u, v);
    col.push(c, c, c);
    return pos.length / 3 - 1;
  };
  const env = (h: number) => spec.radius * Math.pow(Math.max(0, 1 - h), 0.92) * Math.min(1, 0.55 + h * 6);
  /** a card strip along a branch: stations t = 0, 0.5, 1; `side` = half-width direction at the base */
  const card = (base: THREE.Vector3, dir: THREE.Vector3, len: number, drop: number, side: THREE.Vector3, halfW: number, half: 0 | 1, shade: number) => {
    const rows: number[][] = [];
    for (const t of [0, 0.5, 1]) {
      const c = base.clone().addScaledVector(dir, len * t);
      c.y -= drop * t * t;
      const w = halfW * (0.45 + 0.55 * Math.min(1, t * 1.6));
      const out = v3(c.x, 0, c.z);
      if (out.lengthSq() < 1e-8) out.copy(dir).setY(0);
      out.normalize();
      const n = out.multiplyScalar(0.85).add(v3(0, 0.55, 0)).normalize();
      const ao = shade * (0.4 + 0.75 * Math.pow(t, 0.75));
      const u = 0.006 + 0.988 * t;
      const v0 = half === 0 ? 0.5 : 0.0;
      rows.push([
        pushVert(c.clone().addScaledVector(side, -w), n, u, v0 + 0.004, ao),
        pushVert(c.clone().addScaledVector(side, w), n, u, v0 + 0.496, ao),
      ]);
    }
    for (let r = 0; r < 2; r++) {
      const [a, b] = rows[r]!;
      const [c, d] = rows[r + 1]!;
      idx.push(a!, c!, b!, b!, c!, d!);
    }
  };
  for (let k = 0; k < spec.whorls; k++) {
    const h = 0.03 + (0.86 * (k + (rng() - 0.5) * 0.5)) / (spec.whorls - 1);
    const R = env(h);
    const nb = spec.branches[0] + Math.floor(rng() * (spec.branches[1] - spec.branches[0] + 1));
    const az0 = rng() * Math.PI * 2;
    const shade = 0.62 + 0.38 * h; // lower whorls sit in the shade of the upper ones
    for (let b = 0; b < nb; b++) {
      const az = az0 + (b / nb) * Math.PI * 2 + (rng() - 0.5) * 0.5;
      const len = R * (0.85 + rng() * 0.3);
      const pitch = (h < 0.5 ? -0.32 + h * 0.4 : -0.12 + (h - 0.5) * 0.6) + (rng() - 0.5) * 0.12;
      const dir = v3(Math.cos(az) * Math.cos(pitch), Math.sin(pitch), Math.sin(az) * Math.cos(pitch));
      const base = v3(Math.cos(az) * 0.006, h, Math.sin(az) * 0.006);
      const drop = len * (0.12 + 0.18 * (1 - h));
      const flat = v3(-Math.sin(az), 0, Math.cos(az)); // horizontal, across the branch
      const roll = (rng() - 0.5) * 0.5;
      const sideA = flat.clone().applyAxisAngle(dir, roll);
      card(base, dir, len, drop, sideA, len * 0.24, b % 2 ? 0 : 1, shade);
      const sideB = flat.clone().applyAxisAngle(dir, roll + 1.25);
      card(base.clone().addScaledVector(dir, len * 0.08), dir, len * 0.88, drop * 0.9, sideB, len * 0.17, b % 2 ? 1 : 0, shade * 0.92);
    }
  }
  // leader: two crossed vertical sprays at the top
  for (const a of [0, Math.PI / 2]) {
    const side = v3(Math.cos(a), 0, Math.sin(a));
    card(v3(0, 0.84, 0), v3(0, 1, 0), 0.17, 0, side, 0.035, 0, 1.0);
  }
  const foliageCount = idx.length;
  // stem: 6-sided cone, radius 0.011 -> 0 (scales with the crown: 0.11 m on a 10 m fir)
  const ring = 6;
  const stemBase = pos.length / 3;
  for (const [y, r] of [[0, 0.011], [1, 0.0015]] as const)
    for (let s = 0; s <= ring; s++) {
      const a = (s / ring) * Math.PI * 2;
      pushVert(v3(Math.cos(a) * r, y, Math.sin(a) * r), v3(Math.cos(a), 0.1, Math.sin(a)).normalize(), s / ring, y * 4, 0.8);
    }
  for (let s = 0; s < ring; s++) {
    const a = stemBase + s;
    const b = stemBase + ring + 1 + s;
    idx.push(a, b, a + 1, a + 1, b, b + 1);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("normal", new THREE.Float32BufferAttribute(nrm, 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  g.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
  g.setIndex(idx);
  g.addGroup(0, foliageCount, 0);
  g.addGroup(foliageCount, idx.length - foliageCount, 1);
  g.computeBoundingSphere();
  return g;
}

/** Foliage material: alpha-tested, two-sided, with the bent normals kept on the back faces too (no flip). */
export function crownMaterial(v3 = false): THREE.MeshStandardMaterial {
  const m = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.82, metalness: 0, alphaTest: 0.42, side: THREE.DoubleSide, vertexColors: true });
  m.onBeforeCompile = (shader: any) => {
    shader.fragmentShader = shader.fragmentShader.replace("#include <normal_fragment_begin>", "#include <normal_fragment_begin>\n#ifdef DOUBLE_SIDED\n  normal *= faceDirection;\n#endif");
    // woods_v3: needles are thin and let light through. Two cheap stand-ins for that: a faint glow of their own colour in
    // shade, and a softened sun shadow (a card only loses ~half its sun in shadow-map shade, so the hard 2048-map edges
    // do not break the crown into light and dark blotches)
    if (v3) {
      // pass 3: foliage was grey-blue under the haze: more saturation, a touch greener and warmer-dark
      shader.fragmentShader = shader.fragmentShader.replace("#include <color_fragment>", "#include <color_fragment>\ndiffuseColor.rgb = mix(vec3(dot(diffuseColor.rgb, vec3(0.299, 0.587, 0.114))), diffuseColor.rgb, 1.9) * vec3(0.9, 1.06, 0.82);");
      shader.fragmentShader = shader.fragmentShader.replace("#include <emissivemap_fragment>", "#include <emissivemap_fragment>\ntotalEmissiveRadiance += diffuseColor.rgb * 0.07;");
      const chunk = THREE.ShaderChunk.lights_fragment_begin;
      const soft = chunk.replace("directionalLightShadow.shadowIntensity,", "directionalLightShadow.shadowIntensity * 0.5,");
      if (soft !== chunk) shader.fragmentShader = shader.fragmentShader.replace("#include <lights_fragment_begin>", soft);
    }
  };
  m.customProgramCacheKey = () => (v3 ? "woods-crown-v3" : "woods-crown");
  return m;
}
