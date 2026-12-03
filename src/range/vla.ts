import type { Car } from "./plant";
import { embedInstruction, senseFrame, CAM_H, CAM_W } from "./sense";
import type { Command } from "./types";
import { forward } from "./vla-net";
import { WEIGHTS } from "./vla-weights";
import type { World } from "./worlds";

export const VLA_LINES = [
  { id: "avoid", label: "Avoid holes", text: "stay on the road avoid holes" },
  { id: "fast", label: "Send it", text: "drive fast take the inside" },
] as const;

let instruction: string = VLA_LINES[0].text;
let lang = embedInstruction(instruction);
let lastTime = -1;
let lastCmd: Command = { steer: 0, throttle: 0.35, brake: 0 };
const frame = new Float32Array(CAM_W * CAM_H * 3);

export function vlaInstruction() {
  return instruction;
}

export function setVlaInstruction(text: string) {
  instruction = text.trim() || instruction;
  lang = embedInstruction(instruction);
  lastTime = -1;
}

export function vlaFrame() {
  return frame;
}

export function vlaCommand(car: Car, world: World, time: number): Command {
  if (time + 1e-4 < lastTime) lastTime = -1;
  if (lastTime >= 0 && time - lastTime < 0.12) return lastCmd;
  senseFrame(car, world, frame);
  const out = forward(WEIGHTS, frame, lang);
  lastCmd = { steer: out.steer, throttle: out.throttle, brake: out.brake };
  lastTime = time;
  return lastCmd;
}

export const VLA_CAM_W = CAM_W;
export const VLA_CAM_H = CAM_H;
