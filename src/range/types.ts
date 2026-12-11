export type WorldId = "hellas" | "underwood" | "circuit" | "moon" | "europa";

/** Airless worlds (docs/WORLDS_MOON_EUROPA.md): own gravity, vehicle limits and sky; built by worlds.ts buildSpace. */
export const SPACE_WORLDS: readonly WorldId[] = ["moon", "europa"];

/** The seven built-in drivers, plus any rover key a trace brings (e.g. "hydra_mdp_turn"). */
export type DriverId = string;

export type CameraMode = "chase" | "onboard" | "high" | "field";

export type Command = {
  steer: number;
  throttle: number;
  brake: number;
};

/** Per-lap facts copied from gpu_jobs/mars-three/out/manifest.json by scripts/mars-world/build-laps.mjs. */
export type LapMeta = {
  progress_m?: number;
  need_m?: number;
  finished?: boolean;
  stop_reason?: string | null;
  lap_time_s?: number | null;
  route_cmd_mode?: string | null;
};

export type TraceFile = {
  world: WorldId;
  dt: number;
  note?: string;
  cars: Record<DriverId, [number, number, number][]>;
  /** Optional, keyed like cars. Absent for a raw out/trace.json: the legend then shows live progress only. */
  laps?: Record<DriverId, LapMeta>;
};

export type HudDriver = {
  id: DriverId;
  name: string;
  note: string;
  speed: number;
  predSpeed: number;
  gap: string;
  surprise: number;
  pitch: number;
  roll: number;
  slip: number;
  place: number;
  finished: number | null;
  onRoad: boolean;
  /** Trace rovers: "Hydra-MDP · turn". Built-in drivers: the same as name. */
  label: string;
  /** "route-rule" | "straight" | "turn" for trace rovers, "" otherwise. */
  mode: string;
  color: string;
  visible: boolean;
  /** Live progress along the route (m) and the distance the lap needs. */
  progress: number;
  need: number;
  /** Recorded final result from the trace's lap meta, if it has any. */
  recorded: string | null;
  isTrace: boolean;
};

export type HudState = {
  worldId: WorldId;
  worldName: string;
  place: string;
  g: number;
  muRoad: number;
  muOff: number;
  time: number;
  speed: number;
  recording: boolean;
  recordLeft: number;
  drive: boolean;
  selected: DriverId;
  camera: CameraMode;
  trace: string | null;
  instruction: string;
  gpu: string;
  labels: boolean;
  cars: HudDriver[];
};
