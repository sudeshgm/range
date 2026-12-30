import { driverById, isTraceRover } from "./drivers";
import { act } from "./policies";
import { forecast, resolveSolids, scoreForecast, separateCars, spawnCars, spawnRover, stepCar, updateProgress, type Car } from "./plant";
import type { Command, DriverId, LapMeta, TraceFile, WorldId } from "./types";
import { buildWorld, heightAt, projectGeom, type World } from "./worlds";

export type Race = {
  world: World;
  cars: Car[];
  time: number;
  trace: TraceFile | null;
  traceNote: string | null;
  log: Record<DriverId, [number, number, number][]>;
};

const SCRIPTED: DriverId[] = ["jepa", "vla", "safety", "apex"];

function blankLog(): Record<DriverId, [number, number, number][]> {
  return { jepa: [], vla: [], safety: [], apex: [], djepa: [], ipad: [], sgdrive: [] };
}

export function createRace(id: WorldId): Race {
  const world = buildWorld(id);
  return {
    world,
    cars: spawnCars(world),
    time: 0,
    trace: null,
    traceNote: null,
    log: blankLog(),
  };
}

export function parseTrace(data: unknown, world: WorldId): { trace: TraceFile | null; note: string } {
  if (!data || typeof data !== "object") return { trace: null, note: "That file is not a trace." };
  const rec = data as Partial<TraceFile>;
  if (
    rec.world !== "hellas" &&
    rec.world !== "underwood" &&
    rec.world !== "circuit" &&
    rec.world !== "moon" &&
    rec.world !== "europa" &&
    rec.world !== "titan" &&
    rec.world !== "venus" &&
    rec.world !== "hillclimb"
  ) {
    return { trace: null, note: "Trace needs a world: hellas, underwood, circuit, moon, europa, titan, venus, or hillclimb." };
  }
  if (typeof rec.dt !== "number" || rec.dt <= 0) return { trace: null, note: "Trace needs a positive dt." };
  if (!rec.cars || typeof rec.cars !== "object") return { trace: null, note: "Trace needs a cars map." };
  const cars: TraceFile["cars"] = {};
  const laps: Record<DriverId, LapMeta> = {};
  const rawLaps = (rec as { laps?: unknown }).laps;
  const keys = Object.keys(rec.cars);
  const v3 = rec.setup === "v3";
  const turns = keys.filter((id) => id.endsWith("_turn"));
  // Hellas shows the turn laps only. Every model has one. A file with no turn key still loads as-is.
  // A SETUP=v3 file holds the plain v3 laps (keys ending _openscene_v3 / _nusc3s_v3), so it loads as-is.
  const ids = rec.world !== "hellas" ? SCRIPTED : !v3 && turns.length > 0 ? turns : keys;
  const starts: NonNullable<TraceFile["starts"]> = {};
  for (const id of ids) {
    const rows = (rec.cars as Record<string, unknown>)[id];
    if (!rows) continue;
    if (!Array.isArray(rows) || rows.some((r) => !Array.isArray(r) || r.length < 3)) {
      return { trace: null, note: `Actions for ${id} should be [steer, throttle, brake] rows.` };
    }
    if (v3) {
      if (rows.some((r) => (r as unknown[]).length < 4 || !(Number((r as number[])[3]) > 0))) {
        return { trace: null, note: `SETUP=v3 actions for ${id} should be [steer, throttle, brake, ticks] rows.` };
      }
      const st = rec.starts?.[id];
      if (!st || ![st.x, st.z, st.yaw, st.v].every((n) => typeof n === "number" && Number.isFinite(n))) {
        return { trace: null, note: `SETUP=v3 lap ${id} needs a start pose {x, z, yaw, v}.` };
      }
      starts[id] = { ...st };
      cars[id] = (rows as number[][]).map((r) => [Number(r[0]), Number(r[1]), Number(r[2]), Math.round(Number(r[3]))]);
    } else {
      cars[id] = (rows as number[][]).map((r) => [Number(r[0]), Number(r[1]), Number(r[2])]);
    }
    const meta = rawLaps && typeof rawLaps === "object" ? (rawLaps as Record<string, unknown>)[id] : null;
    if (meta && typeof meta === "object") laps[id] = meta as LapMeta;
  }
  if (Object.keys(cars).length === 0) return { trace: null, note: "No driver actions in that file." };
  const trace: TraceFile = { world: rec.world, dt: rec.dt, cars };
  if (v3) {
    trace.setup = "v3";
    trace.starts = starts;
  }
  if (Object.keys(laps).length) trace.laps = laps;
  if (rec.world !== world) {
    return { trace, note: `This trace is for ${rec.world}. Switch the course to use it.` };
  }
  return {
    trace,
    note: v3
      ? "Trace in the plant. These are recorded SETUP=v3 actions, not poses."
      : "Trace in the plant. These are recorded actions, not poses.",
  };
}

/** Put a trace in the race. On Hellas every rover key in it gets a car at the same start; keys the grid has no slot for are added.
 * SETUP=v3 laps start from their recorded start pose and speed, and the world uses the v3 interpolated road height. */
export function attachTrace(race: Race, trace: TraceFile | null, note: string | null) {
  race.trace = trace;
  race.traceNote = note;
  if (!trace || race.world.id !== "hellas" || trace.world !== "hellas") return;
  race.cars = race.cars.filter((c) => trace.cars[c.id]);
  for (const id of Object.keys(trace.cars)) {
    if (race.cars.some((c) => c.id === id)) continue;
    race.cars.push(spawnRover(race.world, id));
    race.log[id] ??= [];
  }
  const v3 = trace.setup === "v3";
  race.world.roadHInterp = v3;
  if (!v3) return;
  for (const car of race.cars) {
    const st = trace.starts?.[car.id];
    if (!st) continue;
    car.x = st.x;
    car.z = st.z;
    car.yaw = st.yaw;
    car.v = st.v;
    car.h = heightAt(race.world, car.x, car.z);
    car.prevH = car.h;
    const q = projectGeom(race.world, car.x, car.z);
    car.prevS = q.s;
    car.nearest = q.index;
    car.onRoad = q.dist < race.world.halfWidth;
    car.traveled = 0;
    // infer.py SETUP=v3: need = back + route length, with back = 16 m + warmup (start is warmup_s x start_v before s = 32).
    const need = trace.laps?.[car.id]?.need_m;
    if (typeof need === "number" && need > 0) car.need = need;
  }
}

function traceCommand(race: Race, id: DriverId): Command | null {
  const trace = race.trace;
  if (!trace || trace.world !== race.world.id) return null;
  const rows = trace.cars[id];
  if (!rows || rows.length === 0) return null;
  if (trace.setup === "v3") {
    // Each row is held for its tick count (usually 6 ticks = 0.1 s) on the 1/60 s clock.
    const tickIndex = Math.round(race.time * 60);
    let end = 0;
    for (const r of rows as [number, number, number, number][]) {
      end += r[3];
      if (tickIndex < end) return { steer: r[0], throttle: r[1], brake: r[2] };
    }
    return null;
  }
  const i = Math.floor(race.time / trace.dt);
  if (i < 0 || i >= rows.length) return null;
  const row = rows[i]!;
  return { steer: row[0], throttle: row[1], brake: row[2] };
}

export function tick(race: Race, dt: number, manual: { id: DriverId; cmd: Command; human?: boolean } | null) {
  for (const car of race.cars) {
    if (car.finished != null) {
      car.brake = 1;
      car.throttle = 0;
      stepCar(car, race.world, { steer: 0, throttle: 0, brake: 1 }, dt, false);
      continue;
    }
    const fromTrace = traceCommand(race, car.id);
    const overridden = Boolean(manual && manual.id === car.id);
    const human = overridden && manual!.human !== false;
    const waiting = race.world.id === "hellas" && isTraceRover(car.id) && !fromTrace && !human;
    const cmd = overridden
      ? manual!.cmd
      : waiting
        ? { steer: 0, throttle: 0, brake: 1 }
        : (fromTrace ?? act(car, race.world, dt, race.time));
    const meta = driverById(car.id);
    const know = human ? true : meta.knowsGround && !fromTrace;
    const g = know ? race.world.g : 9.81;
    const mu = know ? (car.onRoad ? race.world.muRoad : race.world.muOff) : 0.9;
    if (race.time >= car.due) {
      scoreForecast(car, race.time);
      forecast(car, race.world, cmd, know, g, mu);
      car.due = race.time + 0.4;
    }
    stepCar(car, race.world, cmd, dt, human);
    updateProgress(car, race.world, race.time);
    (race.log[car.id] ??= []).push([
      Number(cmd.steer.toFixed(3)),
      Number(cmd.throttle.toFixed(3)),
      Number(cmd.brake.toFixed(3)),
    ]);
  }
  for (const car of race.cars) resolveSolids(car, race.world, []);
  if (!race.trace) separateCars(race.cars);
  race.time += dt;
}

export function resetRace(race: Race) {
  const trace = race.trace;
  const note = race.traceNote;
  const next = createRace(race.world.id);
  attachTrace(next, trace, note);
  race.world = next.world;
  race.cars = next.cars;
  race.time = 0;
  race.log = next.log;
}

export type Standing = {
  car: Car;
  place: number;
  remaining: number;
};

export function standings(race: Race): Standing[] {
  const rows = race.cars.map((car) => ({
    car,
    place: 0,
    remaining: car.finished != null ? -1e9 + car.finished : car.need - car.traveled,
  }));
  rows.sort((a, b) => a.remaining - b.remaining);
  rows.forEach((row, i) => {
    row.place = i + 1;
  });
  return rows;
}

export function runTrial(id: WorldId, seconds: number) {
  const race = createRace(id);
  const dt = 1 / 60;
  const steps = Math.floor(seconds / dt);
  let nan = false;
  for (let i = 0; i < steps; i++) {
    tick(race, dt, null);
    for (const c of race.cars) {
      if (!Number.isFinite(c.x) || !Number.isFinite(c.v)) nan = true;
    }
  }
  return {
    id,
    length: race.world.length,
    nan,
    cars: standings(race).map((s) => ({
      id: s.car.id,
      place: s.place,
      traveled: Number(s.car.traveled.toFixed(1)),
      need: Number(s.car.need.toFixed(1)),
      finished: s.car.finished == null ? null : Number(s.car.finished.toFixed(2)),
      v: Number((s.car.v * 3.6).toFixed(1)),
      surprise: Number(s.car.surprise.toFixed(2)),
      onRoad: s.car.onRoad,
    })),
  };
}
