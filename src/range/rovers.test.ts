import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { layoutLabels } from "./labels.ts";
import { lapColor, outcomeText, parseRoverKey, roverLabel, ROVER_NAMES } from "./rovers.ts";

test("trace keys become model name and mode", () => {
  assert.equal(roverLabel("hydra_mdp_turn").label, "Hydra-MDP (camera only) · turn");
  assert.equal(roverLabel("sgdrive").label, "SGDrive · route-rule");
  assert.equal(roverLabel("djepa_straight").label, "Drive-JEPA · straight");
  assert.equal(roverLabel("recogdrive_turn").label, "ReCogDrive · turn");
  assert.equal(roverLabel("ltf").label, "LTF · route-rule");
  assert.equal(roverLabel("ego_mlp_turn").label, "Ego MLP (blind) · turn");
  assert.equal(roverLabel("gtrs_dense_turn").label, "GTRS-Dense (camera only) · turn");
  assert.equal(roverLabel("prix_turn").label, "PRIX · turn");
  assert.equal(roverLabel("drivor_turn").label, "DrivoR · turn");
});

test("an unknown model falls back to its raw key", () => {
  assert.equal(roverLabel("newmodel_turn").label, "newmodel · turn");
  assert.equal(roverLabel("newmodel").label, "newmodel · route-rule");
  assert.deepEqual(parseRoverKey("turn"), { model: "turn", mode: "route-rule" });
});

test("every rover in registry.py has a display name", () => {
  const src = readFileSync(new URL("../../gpu_jobs/mars-three/registry.py", import.meta.url), "utf8");
  const names = [...src.matchAll(/^\s+name="([a-z0-9_]+)",$/gm)].map((m) => m[1]);
  assert.ok(names.length >= 6);
  for (const n of names) assert.ok(n in ROVER_NAMES, `${n} needs a line in ROVER_NAMES`);
});

test("outcome text only uses the numbers it is given", () => {
  assert.equal(outcomeText({ progress_m: 398, need_m: 946.364, finished: false, stop_reason: "off_road" }), "398 of 946 m · off road");
  assert.equal(outcomeText({ progress_m: 946.4, need_m: 946.364, finished: true, lap_time_s: 61.5 }), "finished in 61.5 s");
  assert.equal(outcomeText(undefined), null);
});

test("colours repeat only after the palette runs out", () => {
  assert.notEqual(lapColor(0), lapColor(1));
  assert.equal(lapColor(0), lapColor(14));
});

test("labels still do not overlap when there is no room above", () => {
  const items = Array.from({ length: 14 }, (_, i) => ({ id: `r${i}`, ax: 300, ay: 60 + i, w: 150, h: 22 }));
  const out = layoutLabels(items, 600, 400);
  assert.equal(out.length, 14);
  for (let i = 0; i < out.length; i++) {
    for (let j = i + 1; j < out.length; j++) {
      const a = out[i]!;
      const b = out[j]!;
      assert.ok(a.x + a.w <= b.x || b.x + b.w <= a.x || a.y + a.h <= b.y || b.y + b.h <= a.y, `${a.id} overlaps ${b.id}`);
    }
  }
});

test("labels that share an anchor are stacked, not overlapped", () => {
  const items = Array.from({ length: 14 }, (_, i) => ({ id: `r${i}`, ax: 400, ay: 500, w: 150, h: 22 }));
  const out = layoutLabels(items, 800, 600);
  assert.equal(out.length, 14);
  for (let i = 0; i < out.length; i++) {
    for (let j = i + 1; j < out.length; j++) {
      const a = out[i]!;
      const b = out[j]!;
      const apart = a.x + a.w <= b.x || b.x + b.w <= a.x || a.y + a.h <= b.y || b.y + b.h <= a.y;
      assert.ok(apart, `${a.id} overlaps ${b.id}`);
    }
  }
  for (const l of out) assert.ok(l.y + l.h <= l.ay, "label stays above its car");
});
