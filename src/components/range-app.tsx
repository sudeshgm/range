import { useEffect, useRef, useState } from "react";
import type { GameHandle } from "@/range/game";
import type { CameraMode, DriverId, HudDriver, HudState, WorldId } from "@/range/types";
import { VLA_LINES } from "@/range/vla";

const WORLDS: { id: WorldId; label: string }[] = [
  { id: "hellas", label: "Hellas" },
  { id: "underwood", label: "Underwood" },
  { id: "circuit", label: "Circuit" },
  { id: "moon", label: "Moon" },
  { id: "europa", label: "Europa" },
  { id: "titan", label: "Titan" },
  { id: "venus", label: "Venus" },
  { id: "hillclimb", label: "Hillclimb" },
];

const CAMERAS: { id: CameraMode; label: string }[] = [
  { id: "chase", label: "Chase" },
  { id: "onboard", label: "Onboard" },
  { id: "high", label: "High" },
  { id: "field", label: "Field" },
];

export function RangeApp() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const eyeRef = useRef<HTMLCanvasElement>(null);
  const gameRef = useRef<GameHandle | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const [hud, setHud] = useState<HudState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [mounted, setMounted] = useState(false);
  const [filter, setFilter] = useState("all");

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    setMounted(true);
    let dead = false;
    let handle: GameHandle | null = null;
    void import("@/range/game").then(({ startGame }) => {
      if (dead || !canvasRef.current) return;
      handle = startGame(canvasRef.current, {
        onHud: (next) => {
          if (!dead) setHud(next);
        },
        onError: (message) => {
          if (!dead) setError(message);
        },
      });
      gameRef.current = handle;
      if (eyeRef.current) handle.attachEye(eyeRef.current);
    });
    return () => {
      dead = true;
      handle?.dispose();
      gameRef.current = null;
    };
  }, []);

  const worldId = hud?.worldId;
  useEffect(() => setFilter("all"), [worldId]);
  const selected = hud?.cars.find((car) => car.id === hud.selected) ?? hud?.cars[0];
  const MODE_ORDER = ["route-rule", "straight", "turn"];
  const modes = [...new Set((hud?.cars ?? []).filter((c) => c.isTrace && c.mode).map((c) => c.mode))].sort(
    (a, b) => (MODE_ORDER.indexOf(a) + 1 || 99) - (MODE_ORDER.indexOf(b) + 1 || 99),
  );

  return (
    <main className="grid h-dvh grid-rows-[auto_minmax(0,1fr)_auto] bg-bg text-fg md:grid-cols-[minmax(0,1fr)_22rem] md:grid-rows-[auto_minmax(0,1fr)]">
      <header className="flex flex-wrap items-end justify-between gap-4 border-b border-line px-4 py-3 md:col-span-2">
        <div className="max-w-xl">
          <p className="font-serif text-2xl leading-none">Range</p>
          <p className="mt-2 text-sm text-muted">
            The driver sends a wheel angle and a brake pressure. Gravity, grip, stones, and pits decide the next state.
            That state is the feedback.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          {WORLDS.map((world) => (
            <button
              key={world.id}
              type="button"
              aria-pressed={hud?.worldId === world.id}
              className={`min-h-11 rounded-full border px-4 text-sm ${hud?.worldId === world.id ? "border-brass bg-surface text-fg" : "border-line text-muted"}`}
              onClick={() => gameRef.current?.setWorld(world.id)}
            >
              {world.label}
            </button>
          ))}
        </div>
      </header>

      <section className="relative min-h-56 bg-bg">
        <canvas ref={canvasRef} className="h-full w-full touch-none" aria-label="Closed course" />
        {error ? (
          <p className="absolute inset-x-4 bottom-4 rounded bg-surface px-3 py-2 text-sm text-fg">{error}</p>
        ) : null}
      </section>

      <aside className="flex max-h-[46dvh] flex-col gap-4 overflow-auto border-t border-line bg-surface p-4 md:max-h-none md:border-t-0 md:border-l">
        <div className="flex flex-wrap gap-2">
          {CAMERAS.map((cam) => (
            <button
              key={cam.id}
              type="button"
              aria-pressed={hud?.camera === cam.id}
              className={`min-h-11 rounded-full border px-3 text-sm ${hud?.camera === cam.id ? "border-brass text-fg" : "border-line text-muted"}`}
              onClick={() => gameRef.current?.setCamera(cam.id)}
            >
              {cam.label}
            </button>
          ))}
          <button
            type="button"
            className="min-h-11 rounded-full border border-line px-3 text-sm"
            onClick={() => gameRef.current?.lookBehind()}
          >
            Behind
          </button>
        </div>
        <p className="text-xs text-muted">
          Drag the course to swing around the selected car. Q and E do the same. Behind looks back down the field.
        </p>

        <div>
          <p className="text-xs text-muted">Instruction to the camera net</p>
          <div className="mt-2 flex flex-wrap gap-2">
            {VLA_LINES.map((line) => (
              <button
                key={line.id}
                type="button"
                aria-pressed={hud?.instruction === line.text}
                className={`min-h-11 rounded-full border px-3 text-sm ${hud?.instruction === line.text ? "border-brass text-fg" : "border-line text-muted"}`}
                onClick={() => gameRef.current?.setInstruction(line.text)}
              >
                {line.label}
              </button>
            ))}
          </div>
          <canvas
            ref={eyeRef}
            className="mt-2 aspect-video w-full border border-line bg-bg"
            aria-label="Onboard camera of the selected car"
          />
          <p className="mt-1 text-xs text-muted">Onboard camera of the selected car, the view in front of it.</p>
        </div>

        <div>
          <p className="text-xs text-muted">GPU driver</p>
          <form
            className="mt-2 flex gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              const data = new FormData(e.currentTarget);
              gameRef.current?.setGpu(String(data.get("gpu") ?? ""));
            }}
          >
            <input
              name="gpu"
              defaultValue=""
              placeholder="T4 address, or leave empty"
              className="min-h-11 min-w-0 flex-1 rounded-full border border-line bg-bg px-3 text-sm"
              aria-label="Address of the T4 driving server"
            />
            <button type="submit" className="min-h-11 rounded-full border border-line px-3 text-sm">
              Use
            </button>
          </form>
          <p className="mt-1 text-xs text-muted">{hud?.gpu ?? "Off. The selected car keeps its own policy."}</p>
        </div>

        <dl className="grid grid-cols-3 gap-2 text-sm">
          <div>
            <dt className="text-muted">g</dt>
            <dd className="tabular-nums">{hud ? hud.g.toFixed(2) : "—"}</dd>
          </div>
          <div>
            <dt className="text-muted">μ road</dt>
            <dd className="tabular-nums">{hud ? hud.muRoad.toFixed(2) : "—"}</dd>
          </div>
          <div>
            <dt className="text-muted">μ off</dt>
            <dd className="tabular-nums">{hud ? hud.muOff.toFixed(2) : "—"}</dd>
          </div>
        </dl>

        {hud?.cars.some((car) => car.isTrace) ? (
          <div className="flex flex-wrap items-center gap-2" aria-label="Which laps to show">
            {modes.length > 1
              ? [
                  { id: "all", label: "All laps", match: () => true },
                  ...modes.map((m) => ({ id: m, label: m, match: (c: HudDriver) => c.mode === m })),
                ].map((f) => (
                  <button
                    key={f.id}
                    type="button"
                    data-lap-filter={f.id}
                    aria-pressed={filter === f.id}
                    className={`min-h-9 rounded-full border px-3 text-xs ${filter === f.id ? "border-brass text-fg" : "border-line text-muted"}`}
                    onClick={() => {
                      setFilter(f.id);
                      gameRef.current?.setShown(f.id === "all" ? null : (hud?.cars ?? []).filter(f.match).map((c) => c.id));
                    }}
                  >
                    {f.label}
                  </button>
                ))
              : null}
            {[1, 4, 16].map((x) => (
              <button
                key={x}
                type="button"
                data-speed={x}
                aria-pressed={hud.speed === x}
                className={`min-h-9 rounded-full border px-3 text-xs ${hud.speed === x ? "border-brass text-fg" : "border-line text-muted"}`}
                onClick={() => gameRef.current?.setSpeed(x)}
              >
                {x}×
              </button>
            ))}
            <button
              type="button"
              aria-pressed={hud.labels}
              className={`min-h-9 rounded-full border px-3 text-xs ${hud.labels ? "border-brass text-fg" : "border-line text-muted"}`}
              onClick={() => gameRef.current?.setLabels(!hud.labels)}
            >
              Labels
            </button>
          </div>
        ) : null}

        <ol className="flex flex-col" aria-label="Rover legend" data-legend>
          {(hud?.cars ?? []).map((car) => (
            <li key={car.id} className={car.visible ? "" : "opacity-40"}>
              <button
                type="button"
                data-driver={car.id}
                aria-pressed={hud?.selected === car.id}
                className={`grid w-full grid-cols-[auto_1fr_auto] items-center gap-3 border-t border-line py-2 text-left ${hud?.selected === car.id ? "text-fg" : "text-muted"}`}
                onClick={() => gameRef.current?.select(car.id as DriverId)}
              >
                <span
                  className="h-3 w-3 rounded-full"
                  style={{ background: car.color, boxShadow: hud?.selected === car.id ? `0 0 0 2px ${car.color}55` : "none" }}
                />
                <span>
                  <span className="block text-sm text-fg">
                    {car.isTrace ? car.label : `${car.place}. ${car.name}`}
                  </span>
                  <span className="block text-xs text-muted">
                    {car.isTrace
                      ? (car.recorded ?? "no recorded result in this file")
                      : car.note}
                  </span>
                </span>
                <span className="text-right text-sm tabular-nums text-fg">
                  <span className="block">{car.isTrace ? `${Math.round(car.progress)} m` : Math.round(car.speed)}</span>
                  <span className="block text-xs text-muted">{car.isTrace ? `${Math.round(car.speed)} km/h` : car.gap}</span>
                </span>
              </button>
            </li>
          ))}
        </ol>

        {selected ? (
          <p className="text-sm text-muted">
            {selected.onRoad ? "On the graded line" : "Off the graded line"}. Pitch {selected.pitch.toFixed(1)}°. Roll{" "}
            {selected.roll.toFixed(1)}°. Slip {selected.slip.toFixed(2)}. Forecast {Math.round(selected.predSpeed)} km/h,
            actual {Math.round(selected.speed)}. Surprise {selected.surprise.toFixed(2)}.
          </p>
        ) : (
          <p className="text-sm text-muted">Laying out the course.</p>
        )}

        {hud?.trace ? <p className="text-sm text-brass">{hud.trace}</p> : null}

        <div className="mt-auto flex flex-wrap gap-2">
          <button
            type="button"
            className="min-h-11 rounded-full bg-brass px-4 text-sm text-bg"
            onClick={() => gameRef.current?.toggleRecord()}
          >
            {hud?.recording ? `Stop · ${Math.ceil(hud.recordLeft)}s` : "Record clip"}
          </button>
          <button
            type="button"
            aria-pressed={hud?.drive ?? false}
            className="min-h-11 rounded-full border border-line px-4 text-sm"
            onClick={() => gameRef.current?.setDrive(!hud?.drive)}
          >
            {hud?.drive ? "Release wheel" : "Take the wheel"}
          </button>
          <button
            type="button"
            className="min-h-11 rounded-full border border-line px-4 text-sm"
            onClick={() => gameRef.current?.reset()}
          >
            Restart
          </button>
          <button
            type="button"
            className="min-h-11 rounded-full border border-line px-4 text-sm"
            onClick={() => fileRef.current?.click()}
          >
            Load actions
          </button>
          <button
            type="button"
            className="min-h-11 rounded-full border border-line px-4 text-sm"
            onClick={() => gameRef.current?.exportActions()}
          >
            Export actions
          </button>
          {mounted ? (
            <input
              ref={fileRef}
              type="file"
              accept="application/json"
              className="hidden"
              onChange={(event) => {
                const file = event.target.files?.[0];
                if (!file) return;
                void file.text().then((text) => {
                  try {
                    gameRef.current?.loadTrace(JSON.parse(text) as unknown);
                  } catch {
                    setError("Could not read that action file.");
                  }
                });
                event.target.value = "";
              }}
            />
          ) : null}
        </div>
        <p className="text-xs text-muted">
          A and D steer, W is throttle, S brakes. Positive steer is left. A GPU trace should be actions, not poses, so
          this plant can still reject a bad plan.
        </p>
        <p className="text-xs text-muted">
          Ground and plants are Poly Haven scans, CC0. The Mars car is NASA's Curiosity rover model. The truck and the race car are Kenney models, CC0.
        </p>
      </aside>
    </main>
  );
}
