import { basis } from "./plant";
import type { World } from "./worlds";
import { heightAt, projectGeom } from "./worlds";

export const CAM_W = 32;
export const CAM_H = 18;
export const LANG = 12;

type Eye = { x: number; z: number; yaw: number; h: number; pitch: number };

export function embedInstruction(text: string): Float64Array {
  const v = new Float64Array(LANG);
  const parts = text.toLowerCase().split(/[^a-z0-9]+/).filter(Boolean);
  if (!parts.length) {
    v[0] = 1;
    return v;
  }
  for (const token of parts) {
    let h = 2166136261;
    for (let i = 0; i < token.length; i++) h = Math.imul(h ^ token.charCodeAt(i), 16777619);
    v[Math.abs(h) % LANG] += 1;
  }
  let n = 0;
  for (let i = 0; i < LANG; i++) n += v[i]! * v[i]!;
  n = Math.sqrt(n) || 1;
  for (let i = 0; i < LANG; i++) v[i] = v[i]! / n;
  return v;
}

export function senseFrame(car: Eye, world: World, out: Float32Array) {
  const b = basis(car.yaw);
  const eyeX = car.x + b.fx * 1.2;
  const eyeY = car.h + 1.2;
  const eyeZ = car.z + b.fz * 1.2;
  const pitch = -0.11 + car.pitch * 0.35;
  const mars = world.id === "hellas";
  const forest = world.id === "underwood";

  for (let j = 0; j < CAM_H; j++) {
    const v = 0.5 - (j + 0.5) / CAM_H;
    const vAng = v * 0.5 + pitch;
    const dy = Math.sin(vAng);
    const c = Math.cos(vAng);
    for (let i = 0; i < CAM_W; i++) {
      const u = (i + 0.5) / CAM_W - 0.5;
      const hAng = u * 1.05;
      const cy = Math.cos(hAng);
      const sy = Math.sin(hAng);
      const dx = (b.fx * cy + b.lx * sy) * c;
      const dz = (b.fz * cy + b.lz * sy) * c;
      const o = (j * CAM_W + i) * 3;
      if (dy > 0.04) {
        sky(out, o, mars, forest, v);
        continue;
      }
      let hit = false;
      let hx = eyeX;
      let hy = eyeY;
      let hz = eyeZ;
      for (let s = 1.4; s < 34; s += 1.55) {
        const x = eyeX + dx * s;
        const y = eyeY + dy * s;
        const z = eyeZ + dz * s;
        const g = heightAt(world, x, z);
        if (y <= g + 0.02) {
          hit = true;
          hx = x;
          hy = g;
          hz = z;
          break;
        }
      }
      if (!hit) {
        sky(out, o, mars, forest, v);
        continue;
      }
      const q = projectGeom(world, hx, hz);
      const drop = q.roadH - hy;
      const on = q.dist < world.halfWidth && drop < 0.18;
      let r: number;
      let g: number;
      let bl: number;
      if (drop > 0.18) {
        const k = Math.min(1, (drop - 0.18) / 0.9);
        r = 0.22 - k * 0.14;
        g = 0.1 - k * 0.06;
        bl = 0.06 - k * 0.03;
      } else if (on) {
        r = mars ? 0.62 : forest ? 0.28 : 0.22;
        g = mars ? 0.34 : forest ? 0.26 : 0.23;
        bl = mars ? 0.2 : forest ? 0.2 : 0.22;
      } else if (forest && q.dist > world.halfWidth + 1.4) {
        r = 0.1;
        g = 0.16;
        bl = 0.09;
      } else if (mars) {
        r = 0.78;
        g = 0.46;
        bl = 0.26;
      } else {
        r = 0.34;
        g = 0.32;
        bl = 0.26;
      }
      out[o] = r;
      out[o + 1] = g;
      out[o + 2] = bl;
    }
  }
}

function sky(out: Float32Array, o: number, mars: boolean, forest: boolean, v: number) {
  const t = Math.max(0, v + 0.2);
  if (mars) {
    out[o] = 0.94 - t * 0.18;
    out[o + 1] = 0.64 - t * 0.16;
    out[o + 2] = 0.42 - t * 0.1;
    return;
  }
  if (forest) {
    out[o] = 0.72 - t * 0.2;
    out[o + 1] = 0.78 - t * 0.16;
    out[o + 2] = 0.8 - t * 0.12;
    return;
  }
  out[o] = 0.9 - t * 0.25;
  out[o + 1] = 0.72 - t * 0.2;
  out[o + 2] = 0.58 - t * 0.12;
}
