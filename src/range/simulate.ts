import { DRIVERS } from "./drivers";
import { act } from "./policies";
import { forecast, resolveSolids, scoreForecast, separateCars, spawnCars, stepCar, updateProgress, type Car } from "./plant";
import type { Command, DriverId, TraceFile, WorldId } from "./types";
import { buildWorld, type World } from "./worlds";

export type Race = {
  world: World;
  cars: Car[];
  time: number;
  trace: TraceFile | null;
  traceNote: string | null;
  log: Record<DriverId, [number, number, number][]>;
};

const IDS: DriverId[] = ["jepa", "vla", "safety", "apex", "djepa", "ipad", "sgdrive"];
const MARS_MODELS: DriverId[] = ["djepa", "ipad", "sgdrive"];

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
  if (rec.world !== "hellas" && rec.world !== "underwood" && rec.world !== "circuit") {
    return { trace: null, note: "Trace needs a world: hellas, underwood, or circuit." };
  }
  if (typeof rec.dt !== "number" || rec.dt <= 0) return { trace: null, note: "Trace needs a positive dt." };
  if (!rec.cars || typeof rec.cars !== "object") return { trace: null, note: "Trace needs a cars map." };
  const cars: TraceFile["cars"] = {};
  for (const id of IDS) {
    const rows = rec.cars[id];
    if (!rows) continue;
    if (!Array.isArray(rows) || rows.some((r) => !Array.isArray(r) || r.length < 3)) {
      return { trace: null, note: `Actions for ${id} should be [steer, throttle, brake] rows.` };
    }
    cars[id] = rows.map((r) => [Number(r[0]), Number(r[1]), Number(r[2])]);
  }
  if (Object.keys(cars).length === 0) return { trace: null, note: "No driver actions in that file." };
  const trace: TraceFile = { world: rec.world, dt: rec.dt, cars };
  if (rec.world !== world) {
    return { trace, note: `This trace is for ${rec.world}. Switch the course to use it.` };
  }
  return { trace, note: "Trace in the plant. These are recorded actions, not poses." };
}

function traceCommand(race: Race, id: DriverId): Command | null {
  const trace = race.trace;
  if (!trace || trace.world !== race.world.id) return null;
  const rows = trace.cars[id];
  if (!rows || rows.length === 0) return null;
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
    const waiting = race.world.id === "hellas" && MARS_MODELS.includes(car.id) && !fromTrace && !human;
    const cmd = overridden
      ? manual!.cmd
      : waiting
        ? { steer: 0, throttle: 0, brake: 1 }
        : (fromTrace ?? act(car, race.world, dt, race.time));
    const meta = DRIVERS.find((d) => d.id === car.id)!;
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
    race.log[car.id].push([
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
  next.trace = trace;
  next.traceNote = note;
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
