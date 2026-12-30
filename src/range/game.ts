import { DRIVERS, driverById, isTraceRover } from "./drivers";
import { layoutLabels, type LabelOut } from "./labels";
import { lapColor, outcomeText, roverLabel } from "./rovers";
import { attachTrace, createRace, parseTrace, standings, tick } from "./simulate";
import type { CameraMode, Command, DriverId, HudState, TraceFile, WorldId } from "./types";
import { setVlaInstruction, vlaFrame, vlaInstruction } from "./vla";
import { CourseView } from "./view";

export type GameHandle = {
  setWorld: (id: WorldId) => void;
  setCamera: (mode: CameraMode) => void;
  lookBehind: () => void;
  select: (id: DriverId) => void;
  setDrive: (on: boolean) => void;
  toggleRecord: () => void;
  reset: () => void;
  loadTrace: (data: unknown) => void;
  setLabels: (on: boolean) => void;
  /** Playback speed: 1, 4 or 16 times real time. */
  setSpeed: (x: number) => void;
  /** Ids to draw and label; every other car is hidden. null shows all. */
  setShown: (ids: DriverId[] | null) => void;
  exportActions: () => void;
  setInstruction: (text: string) => void;
  setGpu: (url: string) => void;
  attachEye: (canvas: HTMLCanvasElement) => void;
  vlaFrame: () => Float32Array;
  dispose: () => void;
};

type Hooks = {
  onHud: (hud: HudState) => void;
  onError: (message: string) => void;
};

const STEP = 1 / 60;

function fmt(t: number) {
  const m = Math.floor(t / 60);
  const s = (t - m * 60).toFixed(1).padStart(4, "0");
  return `${m}:${s}`;
}

function manualCommand(keys: Set<string>, steerInject: number | null): Command {
  let steer = 0;
  if (keys.has("KeyA") || keys.has("ArrowLeft")) steer += 1;
  if (keys.has("KeyD") || keys.has("ArrowRight")) steer -= 1;
  if (steerInject != null) steer = steerInject;
  const throttle = keys.has("KeyW") || keys.has("ArrowUp") ? 1 : 0;
  const brake = keys.has("KeyS") || keys.has("ArrowDown") ? 1 : 0;
  return { steer, throttle, brake };
}

function download(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

const VALID_WORLDS: readonly WorldId[] = ["hellas", "underwood", "circuit", "moon", "europa", "titan", "venus", "hillclimb"];

function initialWorld(): WorldId {
  if (typeof window === "undefined") return "hellas";
  const q = new URLSearchParams(window.location.search).get("world") as WorldId | null;
  return q && VALID_WORLDS.includes(q) ? q : "hellas";
}

export function startGame(canvas: HTMLCanvasElement, hooks: Hooks): GameHandle {
  const view = new CourseView(canvas);
  let race = createRace(initialWorld());
  let camera: CameraMode = "chase";
  let selected: DriverId = "djepa";
  let drive = false;
  let qa: Set<string> | null = null;
  let steerInject: number | null = null;
  const held = new Set<string>();
  let recording = false;
  let recordLeft = 0;
  let disposed = false;
  let raf = 0;
  let last = performance.now();
  let acc = 0;
  let hudAcc = 0;
  let recAcc = 0;
  let recFrames = 0;
  let gpuUrl = "";
  let gpuNote = "Off. The selected car keeps its own policy.";
  let gpuCmd: Command | null = null;
  let gpuCar: DriverId | null = null;
  let gpuFresh = 0;
  let gpuBusy = false;
  let gpuWait = 0;

  let labelsOn = true;
  let speed = 1;
  let shown: Set<DriverId> | null = null;
  let labelRects: { rect: LabelOut; text: string; color: string; sel: boolean }[] = [];
  const LABEL_FONT = "600 13px 'Source Sans 3', 'Helvetica Neue', Arial, sans-serif";
  const LABEL_H = 22;
  const layer = document.createElement("div");
  layer.setAttribute("data-rover-labels", "");
  layer.style.cssText = "position:absolute;inset:0;overflow:hidden;pointer-events:none;";
  const host = canvas.parentElement;
  if (host) host.appendChild(layer);
  const labelEls = new Map<string, { pill: HTMLDivElement; line: HTMLDivElement; dot: HTMLDivElement }>();
  const measure = document.createElement("canvas").getContext("2d");

  const comp = document.createElement("canvas");
  comp.width = 1280;
  comp.height = 720;
  const ctx = comp.getContext("2d");
  let encoder: VideoEncoder | null = null;
  let muxer: { addVideoChunk: (c: EncodedVideoChunk, m?: EncodedVideoChunkMetadata) => void; finalize: () => void } | null = null;
  let target: { buffer: ArrayBuffer } | null = null;
  let media: MediaRecorder | null = null;
  let chunks: Blob[] = [];

  const paint = (hud: HudState) => {
    if (!ctx) return;
    ctx.drawImage(view.renderer.domElement, 0, 0, comp.width, comp.height);
    const h = comp.height;
    const kx = comp.width / Math.max(1, canvas.clientWidth);
    const ky = comp.height / Math.max(1, canvas.clientHeight);
    for (const { rect, text, color, sel } of labelRects) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo((rect.x + rect.w / 2) * kx, (rect.y + rect.h) * ky);
      ctx.lineTo(rect.ax * kx, rect.ay * ky);
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(rect.ax * kx, rect.ay * ky, 4 * kx, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "rgba(16, 14, 12, 0.88)";
      ctx.fillRect(rect.x * kx, rect.y * ky, rect.w * kx, rect.h * ky);
      ctx.strokeStyle = color;
      ctx.lineWidth = sel ? 2.5 : 1.5;
      ctx.strokeRect(rect.x * kx, rect.y * ky, rect.w * kx, rect.h * ky);
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc((rect.x + 11) * kx, (rect.y + rect.h / 2) * ky, 4.5 * kx, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#efeae2";
      ctx.font = `600 ${13 * kx}px 'Source Sans 3', sans-serif`;
      ctx.textBaseline = "middle";
      ctx.fillText(text, (rect.x + 22) * kx, (rect.y + rect.h / 2 + 0.5) * ky);
      ctx.textBaseline = "alphabetic";
    }
    const compact = hud.cars.length > 4;
    const cols = compact ? 3 : 4;
    const rows = Math.ceil(hud.cars.length / cols);
    const panel = compact ? 64 + rows * 24 : 148;
    ctx.fillStyle = "rgba(16, 14, 12, 0.78)";
    ctx.fillRect(0, h - panel, comp.width, panel);
    ctx.fillStyle = "#efeae2";
    ctx.font = "560 28px Georgia, serif";
    ctx.fillText("RANGE", 28, h - panel + 40);
    ctx.font = "16px 'Source Sans 3', sans-serif";
    ctx.fillStyle = "#a39b90";
    ctx.fillText(
      `${hud.worldName}  ·  ${hud.place}  ·  g ${hud.g.toFixed(2)}  ·  μ ${hud.muRoad.toFixed(2)} / ${hud.muOff.toFixed(2)}`,
      150,
      h - panel + 48,
    );
    ctx.font = "15px 'Source Sans 3', sans-serif";
    if (compact) {
      const colW = (comp.width - 56) / cols;
      hud.cars.forEach((car, i) => {
        const x = 28 + (i % cols) * colW;
        const y = h - panel + 76 + Math.floor(i / cols) * 24;
        ctx.fillStyle = car.color;
        ctx.beginPath();
        ctx.arc(x + 6, y - 5, 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = "#efeae2";
        ctx.font = "15px 'Source Sans 3', sans-serif";
        ctx.fillText(car.label, x + 18, y);
        ctx.fillStyle = "#a39b90";
        ctx.font = "13px 'Source Sans 3', sans-serif";
        ctx.fillText(car.recorded ?? `${Math.round(car.progress)} m`, x + 18 + 190, y);
      });
      return;
    }
    hud.cars.forEach((car, i) => {
      const x = 28 + (i % 4) * 310;
      const y = h - 58;
      ctx.fillStyle = "#efeae2";
      ctx.fillText(`${car.place}  ${car.name}`, x, y);
      ctx.fillStyle = "#a39b90";
      ctx.fillText(`${Math.round(car.speed)} km/h   ${car.gap}   err ${car.surprise.toFixed(2)}`, x, y + 22);
    });
  };

  const stopRecorder = async () => {
    recording = false;
    recordLeft = 0;
    try {
      if (encoder && muxer && target) {
        await encoder.flush();
        muxer.finalize();
        encoder.close();
        download(new Blob([target.buffer], { type: "video/mp4" }), `range-${race.world.id}.mp4`);
      } else if (media) {
        await new Promise<void>((resolve) => {
          media!.onstop = () => resolve();
          if (media!.state !== "inactive") media!.stop();
          else resolve();
        });
        const type = media.mimeType || "video/webm";
        download(new Blob(chunks, { type }), `range-${race.world.id}.webm`);
      }
    } catch (err) {
      hooks.onError(err instanceof Error ? err.message : "Could not finish the clip.");
    }
    encoder = null;
    muxer = null;
    target = null;
    media = null;
    chunks = [];
    emit();
  };

  const startRecorder = async () => {
    if (!ctx) return;
    recFrames = 0;
    recAcc = 0;
    recordLeft = 18;
    try {
      const { Muxer, ArrayBufferTarget } = await import("mp4-muxer");
      const buf = new ArrayBufferTarget();
      const mx = new Muxer({
        target: buf,
        video: { codec: "avc", width: comp.width, height: comp.height, frameRate: 30 },
        fastStart: "in-memory",
        firstTimestampBehavior: "offset",
      });
      const enc = new VideoEncoder({
        output: (chunk, meta) => mx.addVideoChunk(chunk, meta),
        error: (e) => hooks.onError(e.message),
      });
      const config: VideoEncoderConfig & { avc?: { format: string } } = {
        codec: "avc1.42001f",
        width: comp.width,
        height: comp.height,
        bitrate: 6_000_000,
        framerate: 30,
        avc: { format: "avc" },
        hardwareAcceleration: "prefer-hardware",
      };
      enc.configure(config);
      encoder = enc;
      muxer = mx;
      target = buf;
      recording = true;
    } catch {
      try {
        const stream = comp.captureStream(30);
        const mime = MediaRecorder.isTypeSupported("video/webm;codecs=vp8")
          ? "video/webm;codecs=vp8"
          : "video/webm";
        media = new MediaRecorder(stream, { mimeType: mime });
        chunks = [];
        media.ondataavailable = (e) => {
          if (e.data.size) chunks.push(e.data);
        };
        media.start(200);
        recording = true;
      } catch (err) {
        hooks.onError(err instanceof Error ? err.message : "Recording is not available in this browser.");
        recording = false;
      }
    }
    emit();
  };

  const buildHud = (): HudState => {
    const rows = standings(race);
    // A trace of many laps keeps one stable order (the file's) so the legend does not jump while it plays.
    if (race.trace && race.world.id === "hellas" && race.cars.length > 4) {
      rows.sort((a, b) => race.cars.indexOf(a.car) - race.cars.indexOf(b.car));
    }
    const best = Math.max(...race.cars.map((c) => c.traveled));
    const cars = rows.map((row) => {
      const meta = driverById(row.car.id);
      const behind = best - row.car.traveled;
      const gap =
        row.car.finished != null
          ? fmt(row.car.finished)
          : behind < 0.8
            ? "lead"
            : `+${(behind / Math.max(4, row.car.v)).toFixed(1)} s`;
      const key = row.car.id;
      const info = isTraceRover(key) ? roverLabel(key) : { name: meta.name, mode: "", label: meta.name };
      return {
        id: row.car.id,
        label: info.label,
        mode: info.mode,
        color: colorOf(key),
        visible: !shown || shown.has(key),
        progress: row.car.traveled,
        need: row.car.need,
        recorded: race.trace ? outcomeText(race.trace.laps?.[key]) : null,
        isTrace: isTraceRover(key),
        name: meta.name,
        note: meta.note,
        speed: row.car.v * 3.6,
        predSpeed: row.car.forecastV * 3.6,
        gap,
        surprise: row.car.surprise,
        pitch: (row.car.pitch * 180) / Math.PI,
        roll: (row.car.roll * 180) / Math.PI,
        slip: row.car.slip,
        place: row.place,
        finished: row.car.finished,
        onRoad: row.car.onRoad,
      };
    });
    return {
      worldId: race.world.id,
      worldName: race.world.name,
      place: race.world.place,
      g: race.world.g,
      muRoad: race.world.muRoad,
      muOff: race.world.muOff,
      time: race.time,
      speed,
      recording,
      recordLeft,
      drive,
      selected,
      camera,
      trace: race.traceNote,
      instruction: vlaInstruction(),
      gpu: gpuNote,
      labels: labelsOn,
      cars,
    };
  };

  const emit = () => hooks.onHud(buildHud());

  const driverIsBuiltin = (id: DriverId) => DRIVERS.some((d) => d.id === id);
  const lapNote = "Same start. Drive-JEPA 45.5 s, iPad 61.5 s, SGDrive 102 s.";
  const noteFor = (trace: TraceFile) =>
    trace.setup === "v3"
      ? `${Object.keys(trace.cars).length} plain SETUP=v3 Mars laps from the same start at 6 m/s. Click a rover to follow it.`
      : trace.laps
        ? `${Object.keys(trace.cars).length} turn laps from the same start. Click a rover to follow it.`
        : lapNote;
  let marsTrace: TraceFile | null = null;

  const colorOf = (id: DriverId) => lapColor(Math.max(0, race.cars.findIndex((c) => c.id === id)));
  // Mount a car for every trace key and put the paint in the trace order.
  const mountTraceCars = () => {
    view.ensureCars(
      race.cars.filter((c) => !driverIsBuiltin(c.id)).map((c) => ({ id: c.id, paint: parseInt(colorOf(c.id).slice(1), 16) })),
    );
    applyShown();
  };
  const applyShown = () => {
    view.setHidden(shown ? race.cars.filter((c) => !shown!.has(c.id)).map((c) => c.id) : []);
  };

  const useMarsLap = () => {
    if (race.world.id !== "hellas" || !marsTrace) return;
    attachTrace(race, marsTrace, noteFor(marsTrace));
    if (!race.cars.some((c) => c.id === selected)) selected = race.cars[0]?.id ?? "djepa_turn";
    mountTraceCars();
  };

  const applyWorld = (id: WorldId) => {
    race = createRace(id);
    shown = null;
    if (!race.cars.some((c) => c.id === selected)) selected = race.cars[0]?.id ?? "djepa";
    useMarsLap();
    view.setWorld(race.world);
    emit();
  };

  const focusId = (): DriverId => (qa ? "djepa" : selected);

  // hellas-laps.json is built from out/trace_v3.json + manifest.json (scripts/mars-world/build-laps-v3.mjs): the plain SETUP=v3 laps.
  // The older turn laps came from out/trace.json (scripts/mars-world/build-laps.mjs).
  // hellas.json is the older three-rover trace and stays as the fallback.
  void fetch("/traces/hellas-laps.json")
    .then((res) => (res.ok ? res : fetch("/traces/hellas.json")))
    .then((res) => (res.ok ? res.json() : null))
    .then((data: unknown) => {
      if (disposed || data == null) return;
      const parsed = parseTrace(data, "hellas");
      if (!parsed.trace) return;
      marsTrace = parsed.trace;
      useMarsLap();
      emit();
    })
    .catch(() => undefined);

  const onKeyDown = (e: KeyboardEvent) => {
    held.add(e.code);
    if (["KeyW", "KeyA", "KeyS", "KeyD", "KeyQ", "KeyE", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(e.code)) {
      e.preventDefault();
    }
  };
  const onKeyUp = (e: KeyboardEvent) => held.delete(e.code);
  const onBlur = () => held.clear();
  window.addEventListener("keydown", onKeyDown);
  window.addEventListener("keyup", onKeyUp);
  window.addEventListener("blur", onBlur);

  let dragging = false;
  let lastX = 0;
  let lastY = 0;
  const onPointerDown = (e: PointerEvent) => {
    if (e.button !== 0) return;
    dragging = true;
    lastX = e.clientX;
    lastY = e.clientY;
    try {
      canvas.setPointerCapture(e.pointerId);
    } catch {
      /* synthetic events have no pointer to capture */
    }
  };
  const onPointerMove = (e: PointerEvent) => {
    if (!dragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    view.orbitBy(-dx * 0.008, -dy * 0.02);
  };
  const onPointerUp = (e: PointerEvent) => {
    dragging = false;
    if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
  };
  canvas.addEventListener("pointerdown", onPointerDown);
  canvas.addEventListener("pointermove", onPointerMove);
  canvas.addEventListener("pointerup", onPointerUp);
  canvas.addEventListener("pointercancel", onPointerUp);

  const resize = () => {
    const rect = canvas.getBoundingClientRect();
    view.setSize(rect.width, rect.height);
  };
  const observer = new ResizeObserver(resize);
  observer.observe(canvas);
  resize();

  try {
    view.setWorld(race.world);
  } catch (err) {
    hooks.onError(err instanceof Error ? err.message : "Could not start the course.");
  }

  const updateLabels = () => {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    const items: { id: string; ax: number; ay: number; w: number; h: number; text: string }[] = [];
    if (labelsOn && measure) {
      measure.font = LABEL_FONT;
      for (const car of race.cars) {
        if (shown && !shown.has(car.id)) continue;
        const meta = driverById(car.id);
        const text = isTraceRover(car.id) ? roverLabel(car.id).label : meta.name;
        const p = view.project(car.x, car.h + 2.3, car.z);
        if (!p.ok) continue;
        items.push({ id: car.id, ax: p.x, ay: p.y, w: Math.ceil(measure.measureText(text).width) + 34, h: LABEL_H, text });
      }
    }
    const placed = layoutLabels(items, w, h);
    const text = new Map(items.map((i) => [i.id, i.text]));
    labelRects = placed.map((rect) => ({ rect, text: text.get(rect.id) ?? rect.id, color: colorOf(rect.id), sel: rect.id === selected }));
    const live = new Set<string>();
    for (const { rect, text: t, color, sel } of labelRects) {
      live.add(rect.id);
      let els = labelEls.get(rect.id);
      if (!els) {
        const pill = document.createElement("div");
        const line = document.createElement("div");
        const dot = document.createElement("div");
        pill.setAttribute("data-rover-label", rect.id);
        for (const el of [line, dot, pill]) layer.appendChild(el);
        els = { pill, line, dot };
        labelEls.set(rect.id, els);
      }
      els.pill.textContent = t;
      els.pill.style.cssText = `position:absolute;left:0;top:0;transform:translate(${rect.x.toFixed(1)}px,${rect.y.toFixed(1)}px);width:${rect.w}px;height:${rect.h}px;box-sizing:border-box;padding:0 8px 0 22px;display:flex;align-items:center;white-space:nowrap;font:${LABEL_FONT};color:#efeae2;background:rgba(16,14,12,0.88);border:${sel ? 2 : 1}px solid ${color};border-radius:11px;background-image:radial-gradient(circle at 11px 50%, ${color} 0 4.5px, transparent 5px);`;
      const sx = rect.x + rect.w / 2;
      const sy = rect.y + rect.h;
      const len = Math.hypot(rect.ax - sx, rect.ay - sy);
      const ang = Math.atan2(rect.ay - sy, rect.ax - sx);
      els.line.style.cssText = `position:absolute;left:0;top:0;width:${len.toFixed(1)}px;height:1.5px;background:${color};transform-origin:0 0;transform:translate(${sx.toFixed(1)}px,${sy.toFixed(1)}px) rotate(${ang}rad);`;
      els.dot.style.cssText = `position:absolute;left:0;top:0;width:8px;height:8px;border-radius:50%;background:${color};transform:translate(${(rect.ax - 4).toFixed(1)}px,${(rect.ay - 4).toFixed(1)}px);`;
    }
    for (const [id, els] of labelEls) {
      if (live.has(id)) continue;
      els.pill.remove();
      els.line.remove();
      els.dot.remove();
      labelEls.delete(id);
    }
  };

  const frame = (now: number) => {
    if (disposed) return;
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    acc += dt * speed;
    let steps = 0;
    const driving = Boolean(qa) || drive;
    const keys = qa ?? held;
    const cmd = driving ? manualCommand(keys, steerInject) : null;
    const who: DriverId = qa ? "jepa" : selected;
    const remoteFresh = gpuCmd && gpuCar === selected && now - gpuFresh < 1200;
    const override = cmd
      ? { id: who, cmd, human: true }
      : remoteFresh
        ? { id: selected, cmd: gpuCmd!, human: false }
        : null;
    while (acc >= STEP && steps < 8 * speed) {
      tick(race, STEP, override);
      acc -= STEP;
      steps++;
    }
    if (held.has("KeyQ")) view.orbitBy(1.6 * dt, 0);
    if (held.has("KeyE")) view.orbitBy(-1.6 * dt, 0);
    view.sync(race.cars, focusId(), camera, dt, race.time);
    view.render();
    updateLabels();
    if (gpuUrl && !gpuBusy && now >= gpuWait) {
      const image = view.captureEye();
      const car = race.cars.find((c) => c.id === selected);
      if (image && car) {
        gpuBusy = true;
        gpuWait = now + 280;
        const asked = selected;
        void fetch(gpuUrl, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({
            image,
            speed: car.v,
            wheel: car.wheel,
            pitch: car.pitch,
            roll: car.roll,
            instruction: vlaInstruction(),
            world: race.world.id,
          }),
        })
          .then(async (res) => {
            const body = (await res.json()) as { steer?: number; throttle?: number; brake?: number; model?: string; error?: string };
            if (!res.ok || body.steer == null) {
              gpuNote = body.error ? `GPU: ${body.error}` : `GPU refused the frame (${res.status}). Local policy.`;
              gpuCmd = null;
              return;
            }
            gpuCmd = {
              steer: body.steer,
              throttle: body.throttle ?? 0,
              brake: body.brake ?? 0,
            };
            gpuCar = asked;
            gpuFresh = performance.now();
            gpuNote = `${body.model ?? "T4"} on ${asked}`;
          })
          .catch(() => {
            gpuNote = "GPU not reachable. Local policy.";
            gpuCmd = null;
          })
          .finally(() => {
            gpuBusy = false;
          });
      }
    }
    if (recording) {
      recAcc += dt;
      recordLeft = Math.max(0, recordLeft - dt);
      if (recAcc >= 1 / 30 && ctx) {
        recAcc = 0;
        const hud = buildHud();
        paint(hud);
        if (encoder) {
          const videoFrame = new VideoFrame(comp, { timestamp: Math.round((recFrames * 1e6) / 30) });
          encoder.encode(videoFrame, { keyFrame: recFrames % 30 === 0 });
          videoFrame.close();
          recFrames++;
        }
      }
      if (recordLeft <= 0) void stopRecorder();
    }
    hudAcc += dt;
    if (hudAcc > 0.2) {
      hudAcc = 0;
      emit();
    }
    raf = requestAnimationFrame(frame);
  };

  raf = requestAnimationFrame(frame);
  emit();

  window.__controlsTest = {
    seek: (t: number) => {
      // Headless checks: run the plant forward without drawing.
      while (race.time < t) tick(race, STEP, null);
      emit();
    },
    settle: () => {
      // Let the camera catch up after a seek, for frame-by-frame capture.
      for (let i = 0; i < 40; i++) view.sync(race.cars, focusId(), camera, 0.05, race.time);
    },
    getYaw: () => race.cars[0]?.yaw ?? 0,
    getSpeed: () => race.cars[0]?.v ?? 0,
    getOrbit: () => view.getOrbit(),
    setKeys: (codes: string[]) => {
      qa = codes.length ? new Set(codes) : null;
    },
    setSteer: (v: number) => {
      steerInject = v;
    },
  };

  return {
    setWorld: (id) => applyWorld(id),
    setCamera: (mode) => {
      camera = mode;
      if (mode === "chase") view.setOrbit(0, 0);
      emit();
    },
    lookBehind: () => {
      view.setOrbit(Math.PI, 8);
      emit();
    },
    select: (id) => {
      selected = id;
      emit();
    },
    setDrive: (on) => {
      drive = on;
      emit();
    },
    toggleRecord: () => {
      if (recording) void stopRecorder();
      else void startRecorder();
    },
    reset: () => {
      const id = race.world.id;
      const trace = race.trace;
      const note = race.traceNote;
      race = createRace(id);
      attachTrace(race, trace, note);
      if (!race.cars.some((c) => c.id === selected)) selected = race.cars[0]?.id ?? "djepa_turn";
      mountTraceCars();
      emit();
    },
    loadTrace: (data) => {
      const parsed = parseTrace(data, race.world.id);
      if (parsed.trace && parsed.trace.world === race.world.id) {
        const id = race.world.id;
        race = createRace(id);
      }
      attachTrace(race, parsed.trace, parsed.trace?.laps ? `${parsed.note} ${Object.keys(parsed.trace.cars).length} laps.` : parsed.note);
      if (!race.cars.some((c) => c.id === selected)) selected = race.cars[0]?.id ?? "djepa_turn";
      mountTraceCars();
      emit();
    },
    setLabels: (on) => {
      labelsOn = on;
      emit();
    },
    setSpeed: (x) => {
      speed = x;
      acc = 0;
      emit();
    },
    setShown: (ids) => {
      shown = ids ? new Set(ids) : null;
      applyShown();
      emit();
    },
    exportActions: () => {
      const stride = 6;
      const cars: Record<string, [number, number, number][]> = {};
      (Object.keys(race.log) as DriverId[]).forEach((id) => {
        cars[id] = race.log[id].filter((_, i) => i % stride === 0);
      });
      const payload = {
        world: race.world.id,
        dt: STEP * stride,
        note: "steer is -1..1, positive left. throttle and brake are 0..1. Replay these through the plant. Do not send poses.",
        cars,
      };
      download(new Blob([JSON.stringify(payload)], { type: "application/json" }), `range-${race.world.id}-actions.json`);
    },
    setInstruction: (text) => {
      setVlaInstruction(text);
      emit();
    },
    setGpu: (url) => {
      gpuUrl = url.trim();
      gpuCmd = null;
      gpuCar = null;
      gpuNote = gpuUrl ? "Asking the T4…" : "Off. The selected car keeps its own policy.";
      emit();
    },
    attachEye: (canvas) => view.attachEye(canvas),
    vlaFrame: () => vlaFrame(),
    dispose: () => {
      disposed = true;
      cancelAnimationFrame(raf);
      observer.disconnect();
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
      canvas.removeEventListener("pointerdown", onPointerDown);
      canvas.removeEventListener("pointermove", onPointerMove);
      canvas.removeEventListener("pointerup", onPointerUp);
      canvas.removeEventListener("pointercancel", onPointerUp);
      if (window.__controlsTest) delete window.__controlsTest;
      layer.remove();
      view.dispose();
    },
  };
}

declare global {
  interface Window {
    __controlsTest?: {
      getYaw: () => number;
      getSpeed: () => number;
      getOrbit?: () => number;
      seek?: (t: number) => void;
      settle?: () => void;
      setKeys?: (codes: string[]) => void;
      setSteer?: (v: number) => void;
    };
  }
}
