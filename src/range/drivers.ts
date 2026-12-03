import type { DriverId } from "./types";

export type DriverMeta = {
  id: DriverId;
  name: string;
  note: string;
  paint: number;
  /** Plans with Earth's g and a dry-asphalt μ, even on Mars. */
  earthBelief: boolean;
  /** Scripted planners may sample the heightfield. Forecast uses this too. */
  knowsGround: boolean;
  /** Forecast error is allowed to cut the speed plan. */
  usesSurprise: boolean;
  margin: number;
  vMax: number;
  /** Meters of look-ahead = base + gain * speed. */
  lookBase: number;
  lookGain: number;
  /** Positive: hug the inside of a bend. */
  apex: number;
};

export const DRIVERS: DriverMeta[] = [
  {
    id: "jepa",
    name: "JEPA lookahead",
    note: "True gravity. Reads the ground ahead. A bad forecast makes it ease off.",
    paint: 0x8a6f52,
    earthBelief: false,
    knowsGround: true,
    usesSurprise: true,
    margin: 0.64,
    vMax: 34,
    lookBase: 14,
    lookGain: 2.3,
    apex: 0,
  },
  {
    id: "vla",
    name: "Tiny VLA",
    note: "32×18 onboard camera and the instruction line. A small conv net trained on this course, not a published model.",
    paint: 0x2c4250,
    earthBelief: false,
    knowsGround: true,
    usesSurprise: false,
    margin: 0.72,
    vMax: 32,
    lookBase: 8,
    lookGain: 0.75,
    apex: 0.04,
  },
  {
    id: "safety",
    name: "Safety gate",
    note: "Same look-ahead as JEPA, but surprise and any hole are allowed to veto speed.",
    paint: 0xe2ddd4,
    earthBelief: false,
    knowsGround: true,
    usesSurprise: true,
    margin: 0.4,
    vMax: 15,
    lookBase: 12,
    lookGain: 2,
    apex: 0,
  },
  {
    id: "apex",
    name: "Late apex",
    note: "Inside line, late brake. It does not look for holes. It finds them.",
    paint: 0x1b1d20,
    earthBelief: true,
    knowsGround: false,
    usesSurprise: false,
    margin: 0.92,
    vMax: 42,
    lookBase: 7,
    lookGain: 1.05,
    apex: 0.34,
  },
];

export function driverById(id: DriverId): DriverMeta {
  const found = DRIVERS.find((d) => d.id === id);
  if (!found) throw new Error(`unknown driver ${id}`);
  return found;
}
