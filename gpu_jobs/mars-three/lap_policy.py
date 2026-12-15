"""STEPS=finish lap policy: when a closed-loop Hellas lap ends, and what is only recorded. One place for every
threshold (env names in brackets override a value for a diagnostic run; GPU laps use the defaults).

A lap ends only at one of these:
  finished      traveled >= need (the viewer's finish line, plant.ts updateProgress)
  stalled       the rover is at rest (v < STALL_SPEED_MPS) AND the held plan asked for no forward acceleration
                (the plan-implied mean acceleration a_need <= STALL_ACCEL_MPS2; plant_action's `a_need`, before the
                plant's own rolling / slope / drag terms are added back) on every row for STALL_S seconds [STALL_S]:
                the model planned to stop and stayed
  immobile      the rover moved less than IMMOBILE_M metres in IMMOBILE_S seconds although it was commanded to
                accelerate [IMMOBILE_S, IMMOBILE_M]: physically blocked, not a planning choice
  out_of_bounds the rover is more than BOUNDARY_M metres from the road centreline [BOUNDARY_M]
  max_steps     MAX_STEPS safety cap (infer.default_max_steps)
  crawl         SETUP=v3 only [CRAWL_M, CRAWL_S]: the rover's net displacement over the last CRAWL_S = 120 s is under
                CRAWL_M = 30 m (0.25 m/s on average). Stops a rover that creeps or limit-cycles around 0.1-0.2 m/s,
                which neither "stalled" (needs v < 0.05 and no plan acceleration) nor "immobile" (< 1 m in 90 s) catches
                and which burned 11.6 T4-hours on one sgdrive v2 lap. Off (crawl_m = 0) for v1 and v2.

Two opt-in diagnostic stops (SETUP-independent, MODE=mars; both off by default, outputs unchanged when unset; they add
output-tag suffixes via round1.suffix so a cut-short lap never overwrites a full one):
  stop_at_s     [STOP_AT_S=400]   the first row whose route arc length s (world.project, the coordinate of hellas.json; the
                                  rover spawns at s = 20 and drives forward) is >= STOP_AT_S: stop reason "stop_at_s"
  gate          [STOP_GATE=100:3] at the first row with s >= 100 m, |lateral offset| > 3 m: stop reason "gate_lat"
Both use the sim's road geometry only to END a lap (a harness check, like out_of_bounds); nothing reaches the model.

Being off the road, hitting a stone and driving back are NOT stops. They are logged as `events` and summarised in
`lap_events` of mars_<rover>.json. The off-road drag in plant.ts / mars_scene.py is recoverable (net +0.25 m/s^2 at
v = 0, ~3.5 m/s top speed off-road), so an off-road rover can drive back whenever the model plans that.
Nothing here touches steer, throttle or brake."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

STALL_S = 30.0
STALL_SPEED_MPS = 0.05
STALL_ACCEL_MPS2 = 0.1
IMMOBILE_S = 90.0
IMMOBILE_M = 1.0
BOUNDARY_M = 25.0
CRAWL_M = 30.0   # SETUP=v3
CRAWL_S = 120.0


def stop_at_s_from_env() -> float:
    raw = os.environ.get("STOP_AT_S", "").strip()
    if not raw:
        return 0.0
    try:
        v = float(raw)
    except ValueError:
        raise SystemExit(f"STOP_AT_S={raw!r}: metres of route arc length") from None
    if v <= 0:
        raise SystemExit(f"STOP_AT_S={raw}: must be > 0 (unset = off)")
    return v


def gate_from_env() -> tuple[float, float]:
    """STOP_GATE=<s>:<lat> -> (s_m, |lateral|_m); (0, 0) when unset."""
    raw = os.environ.get("STOP_GATE", "").strip()
    if not raw:
        return 0.0, 0.0
    try:
        a, b = raw.split(":")
        s, lat = float(a), float(b)
    except ValueError:
        raise SystemExit(f"STOP_GATE={raw!r}: use <s metres>:<max |lateral| metres>, e.g. 100:3") from None
    if s <= 0 or lat <= 0:
        raise SystemExit(f"STOP_GATE={raw}: both numbers must be > 0")
    return s, lat


def stop_suffix() -> str:
    """Output-tag suffix of the opt-in stops: "" (none), "_s400", "_gate100x3", "_s400_gate100x3"."""
    out = ""
    v = stop_at_s_from_env()
    if v > 0:
        out += ("_s" + f"{v:g}").replace(".", "p")
    s, lat = gate_from_env()
    if s > 0:
        out += (f"_gate{s:g}x{lat:g}").replace(".", "p")
    return out


@dataclass(frozen=True)
class LapPolicy:
    stall_s: float = STALL_S
    stall_speed: float = STALL_SPEED_MPS
    stall_accel: float = STALL_ACCEL_MPS2
    immobile_s: float = IMMOBILE_S
    immobile_m: float = IMMOBILE_M
    boundary_m: float = BOUNDARY_M
    crawl_m: float = 0.0   # 0 = no crawl rule (v1 / v2); SETUP=v3 sets CRAWL_M
    crawl_s: float = 0.0
    stop_at_s: float = 0.0   # 0 = off (STOP_AT_S)
    gate_s: float = 0.0      # 0 = off (STOP_GATE=<s>:<lat>)
    gate_lat_m: float = 0.0

    @classmethod
    def from_env(cls, crawl: bool = False) -> "LapPolicy":
        def f(name: str, default: float) -> float:
            raw = os.environ.get(name, "").strip()
            return float(raw) if raw else default
        extra = {"crawl_m": f("CRAWL_M", CRAWL_M), "crawl_s": f("CRAWL_S", CRAWL_S)} if crawl else {}
        gate_s, gate_lat = gate_from_env()
        return cls(stall_s=f("STALL_S", STALL_S), immobile_s=f("IMMOBILE_S", IMMOBILE_S),
                   immobile_m=f("IMMOBILE_M", IMMOBILE_M), boundary_m=f("BOUNDARY_M", BOUNDARY_M), **extra,
                   stop_at_s=stop_at_s_from_env(), gate_s=gate_s, gate_lat_m=gate_lat)

    def as_dict(self) -> dict:
        d = {"stall_s": self.stall_s, "stall_speed_mps": self.stall_speed, "stall_accel_mps2": self.stall_accel,
             "immobile_s": self.immobile_s, "immobile_m": self.immobile_m, "boundary_m": self.boundary_m}
        if self.crawl_m > 0:
            d.update({"crawl_m": self.crawl_m, "crawl_s": self.crawl_s})
        if self.stop_at_s > 0:
            d["stop_at_s"] = self.stop_at_s
        if self.gate_s > 0:
            d.update({"gate_s": self.gate_s, "gate_lat_m": self.gate_lat_m})
        return d


class LapMonitor:
    """Fed once per 0.5 s row after the row has been driven. `update` returns a stop reason or None."""

    def __init__(self, policy: LapPolicy, dt: float) -> None:
        self.policy, self.dt = policy, dt
        self.events: list[dict] = []
        self.rest_rows = 0            # consecutive rows at rest with no throttle commanded
        self.positions: list[tuple[float, float]] = []
        self.off_road_rows = 0
        self.max_dist_m = 0.0
        self._off_open = False
        self._contact_open = False
        self._n_contact_rows = 0
        self._gate_done = False

    def _event(self, kind: str, step: int, car, dist: float, lateral: float, s: float) -> None:
        self.events.append({"kind": kind, "step": step, "t": round(step * self.dt, 3), "s": round(s, 1),
                            "traveled": round(car.traveled, 2), "lateral_m": round(lateral, 2),
                            "v": round(car.v, 3)})

    def update(self, step: int, car, q: dict, a_need: float, contact: bool) -> str | None:
        p = self.policy
        dist, lateral, s = q["dist"], q["lateral"], q["s"]
        self.max_dist_m = max(self.max_dist_m, dist)
        off = not car.onRoad
        self.off_road_rows += off
        if off and not self._off_open:
            self._event("off_road_start", step, car, dist, lateral, s)
        elif not off and self._off_open:
            self._event("off_road_end", step, car, dist, lateral, s)
        self._off_open = off
        self._n_contact_rows += contact
        if contact and not self._contact_open:
            self._event("solid_contact", step, car, dist, lateral, s)
        self._contact_open = contact

        if car.finished is not None:
            return "finished"
        if dist > p.boundary_m:
            return "out_of_bounds"
        if p.gate_s > 0 and not self._gate_done and s >= p.gate_s:
            self._gate_done = True
            self._event("gate", step, car, dist, lateral, s)
            if abs(lateral) > p.gate_lat_m:
                return "gate_lat"
        if p.stop_at_s > 0 and s >= p.stop_at_s:
            return "stop_at_s"
        at_rest = car.v < p.stall_speed and a_need <= p.stall_accel
        self.rest_rows = self.rest_rows + 1 if at_rest else 0
        if self.rest_rows * self.dt >= p.stall_s:
            return "stalled"
        self.positions.append((car.x, car.z))
        window = int(round(p.immobile_s / self.dt))
        if len(self.positions) > window:
            x0, z0 = self.positions[-(window + 1)]
            # the rover never left a disc of IMMOBILE_M around where the window began (a rover orbiting in a loop
            # that happens to close would pass an end-to-end test, so the whole window is checked)
            if all(math.hypot(x - x0, z - z0) < p.immobile_m for x, z in self.positions[-window:]):
                return "immobile"
        if p.crawl_m > 0:
            cwin = int(round(p.crawl_s / self.dt))
            if len(self.positions) > cwin:
                x0, z0 = self.positions[-(cwin + 1)]
                if math.hypot(car.x - x0, car.z - z0) < p.crawl_m:
                    return "crawl"
        return None

    def summary(self) -> dict:
        return {"policy": self.policy.as_dict(), "off_road_rows": self.off_road_rows,
                "off_road_s": round(self.off_road_rows * self.dt, 2), "max_dist_from_centreline_m": round(self.max_dist_m, 2),
                "solid_contact_rows": self._n_contact_rows, "events": self.events}
