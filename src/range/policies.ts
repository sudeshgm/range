import { driverById } from "./drivers";
import { basis, clamp, type Car } from "./plant";
import type { Command } from "./types";
import { vlaCommand } from "./vla";
import { projectGeom, crosserAt, type World } from "./worlds";

type Ahead = {
  dist: number;
  x: number;
  z: number;
  lx: number;
  lz: number;
  curvature: number;
  pit: number;
  pitSide: number;
  roughness: number;
  half: number;
};

function routeAhead(car: Car, world: World, meters: number): Ahead[] {
  const q = projectGeom(world, car.x, car.z);
  const pts: Ahead[] = [];
  const n = world.samples.length;
  let dist = 0;
  let i = q.index;
  for (let guard = 0; guard < n && dist < meters; guard++) {
    const a = world.samples[i]!;
    const b = world.samples[(i + 1) % n]!;
    const ds = Math.hypot(b.x - a.x, b.z - a.z) || 2;
    dist += ds;
    pts.push({
      dist,
      x: b.x,
      z: b.z,
      lx: b.lx,
      lz: b.lz,
      curvature: b.curvature,
      pit: b.pit,
      pitSide: b.pitSide,
      roughness: b.roughness,
      half: world.halfWidth,
    });
    i = (i + 1) % n;
  }
  return pts;
}

function pointAt(route: Ahead[], dist: number) {
  let best = route[0];
  if (!best) return null;
  for (const p of route) {
    best = p;
    if (p.dist >= dist) break;
  }
  return best;
}

export function scriptedAct(car: Car, world: World, dt: number, time = 0): Command {
  void dt;
  const meta = driverById(car.id);
  const q = projectGeom(world, car.x, car.z);
  const horizon =
    (meta.lookBase + Math.abs(car.v) * meta.lookGain) * clamp(world.halfWidth / 6, 0.6, 1);
  const route = routeAhead(car, world, Math.max(24, horizon + 8));
  const look = pointAt(route, clamp(horizon, 8, 80));
  if (!look) return { steer: 0, throttle: 0.4, brake: 0 };

  let kMax = 0.0015;
  let pit = 0;
  let pitSide = 0;
  let pitDist = Infinity;
  let rough = 0;
  for (const p of route) {
    if (p.dist > horizon) break;
    kMax = Math.max(kMax, Math.abs(p.curvature));
    if (!meta.knowsGround) continue;
    rough = Math.max(rough, p.roughness);
    if (p.pit > pit) {
      pit = p.pit;
      pitSide = p.pitSide;
      pitDist = p.dist;
    }
  }

  const g = meta.earthBelief ? 9.81 : world.g;
  const mu = meta.earthBelief ? 0.9 : q.dist < world.halfWidth ? world.muRoad : world.muOff;
  const aLat = Math.max(0.8, mu * g * meta.margin);
  let vCap = Math.min(meta.vMax, Math.sqrt(aLat / kMax));

  let desiredLat = clamp(look.curvature * 22, -1, 1) * meta.apex * world.halfWidth;
  if (meta.knowsGround) {
    const block = nearestBlock(car, world, horizon, time);
    if (block) {
      const away = Math.abs(block.lat) < 0.45 ? Math.sign(q.lateral || 1) : -Math.sign(block.lat);
      desiredLat = away * Math.min(world.halfWidth * 0.7, Math.abs(block.lat) + block.clear);
      vCap = Math.min(vCap, block.dist < 12 ? 8 : 15);
    }
  }
  if (meta.knowsGround && pit > 0.18 && pitDist < (meta.id === "safety" ? 24 : 14)) {
    vCap = Math.min(vCap, meta.id === "safety" ? 7 : 12);
    if (Math.abs(pitSide) > 0.5 && meta.id === "jepa") {
      desiredLat = -pitSide * Math.min(1.5, world.halfWidth * 0.28);
    }
  }
  if (meta.knowsGround && rough > 0.7) vCap = Math.min(vCap, 13);
  if (q.dist > world.halfWidth * 0.78) desiredLat = 0;
  if (meta.usesSurprise && car.surprise > 0.35) {
    const cut = meta.id === "safety" ? 1.5 : 0.85;
    vCap /= 1 + (car.surprise - 0.35) * cut;
  }
  if ((meta.id === "vla" || meta.id === "apex") && car.slip > 0.18) {
    vCap *= meta.id === "apex" ? 0.78 : 0.55;
  }
  if (Math.abs(car.pitch) > 0.08 && !meta.knowsGround) vCap = Math.min(vCap, 10);
  if (q.dist > world.halfWidth) {
    desiredLat = 0;
    vCap = Math.min(vCap, 8);
  }

  const dx = look.x + look.lx * desiredLat - car.x;
  const dz = look.z + look.lz * desiredLat - car.z;
  const b = basis(car.yaw);
  const fwd = dx * b.fx + dz * b.fz;
  const lft = dx * b.lx + dz * b.lz;
  const err = Math.atan2(lft, Math.max(0.2, fwd));
  const steer = clamp(err / 0.85, -1, 1);

  const speedErr = vCap - car.v;
  let throttle = 0;
  let brake = 0;
  if (speedErr > 0.4) throttle = clamp(speedErr / 5, 0.15, 1);
  else if (speedErr < -0.4) brake = clamp(-speedErr / 7, 0, 1);
  else throttle = 0.18;

  return { steer, throttle, brake };
}

function nearestBlock(car: Car, world: World, horizon: number, time: number) {
  const q = projectGeom(world, car.x, car.z);
  let best: { dist: number; lat: number; clear: number } | null = null;
  const consider = (x: number, z: number, clear: number) => {
    const hq = projectGeom(world, x, z);
    let along = hq.s - q.s;
    if (along < -world.length * 0.5) along += world.length;
    if (along < 2.5 || along > horizon) return;
    if (Math.abs(hq.lateral) > world.halfWidth + 0.4) return;
    if (!best || along < best.dist) best = { dist: along, lat: hq.lateral, clear };
  };
  for (const hz of world.hazards) {
    if (hz.kind === "pit") continue;
    consider(hz.x, hz.z, hz.radius + (hz.span ?? 0) * 0.35 + 1.5);
  }
  for (const c of world.crossers) {
    const pose = crosserAt(world, c, time);
    if (pose.onRoad) consider(pose.x, pose.z, 2.2);
  }
  return best;
}

export function act(car: Car, world: World, dt: number, time = 0): Command {
  if (car.id === "vla") return vlaCommand(car, world, time);
  return scriptedAct(car, world, dt, time);
}

