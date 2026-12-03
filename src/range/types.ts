export type WorldId = "hellas" | "underwood" | "circuit";

export type DriverId = "jepa" | "vla" | "safety" | "apex" | "djepa" | "ipad" | "sgdrive";

export type CameraMode = "chase" | "onboard" | "high";

export type Command = {
  steer: number;
  throttle: number;
  brake: number;
};

export type TraceFile = {
  world: WorldId;
  dt: number;
  note?: string;
  cars: Partial<Record<DriverId, [number, number, number][]>>;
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
};

export type HudState = {
  worldId: WorldId;
  worldName: string;
  place: string;
  g: number;
  muRoad: number;
  muOff: number;
  time: number;
  recording: boolean;
  recordLeft: number;
  drive: boolean;
  selected: DriverId;
  camera: CameraMode;
  trace: string | null;
  instruction: string;
  gpu: string;
  cars: HudDriver[];
};
