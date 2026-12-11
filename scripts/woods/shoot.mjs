#!/usr/bin/env node
// node scripts/woods/shoot.mjs OUTDIR [default|woods_v2] [extra query, e.g. suvlook=suv_v2]   (CAR_ONLY=1: car close-ups only, FORD_ONLY=1: fords only)
// Headless Chrome (SwiftShader WebGL) over Vite. Writes OUTDIR/eye_step{0,64,128}.png (rover eye camera, 512x288)
// and OUTDIR/{chase,high,field}_step*.png (viewer, 960x540).
import { mkdirSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { createServer } from "vite";
import { chromium } from "playwright";

const out = resolve(process.argv[2]);
const look = process.argv[3] ?? "default";
const extra = process.argv[4] ? `&${process.argv[4]}` : "";
mkdirSync(out, { recursive: true });
const root = resolve(import.meta.dirname, "../..");
const server = await createServer({ root, configFile: false, logLevel: "error", server: { port: 5201, host: "127.0.0.1" } });
await server.listen();
const browser = await chromium.launch({
  executablePath: process.env.CHROME ?? "/usr/bin/google-chrome",
  args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"],
});
const save = (name, url) => writeFileSync(`${out}/${name}.png`, Buffer.from(url.split(",")[1], "base64"));
try {
  const page = await browser.newPage({ viewport: { width: 1000, height: 900 }, deviceScaleFactor: 1 });
  page.on("console", (m) => (m.type() === "error" || m.type() === "warning") && console.log("[page]", m.text()));
  page.on("response", (r) => r.status() >= 400 && console.log("[http]", r.status(), r.url()));
  await page.goto(`http://127.0.0.1:5201/scripts/woods/index.html?woodslook=${look}${extra}`);
  await page.waitForFunction(() => window.woods, null, { timeout: 180000 });
  console.log("ready", await page.evaluate(() => window.woods.ready()), "look", await page.evaluate(() => window.woods.look));
  if (process.env.HIDE) // debugging: HIDE=name-prefix,... hides those meshes
    await page.evaluate((names) => window.woods.view.stage.traverse((o) => { if (names.some((n) => o.name.startsWith(n))) o.visible = false; }), process.env.HIDE.split(","));
  if (process.env.PARITY) { // PARITY=step,...: eye frames + poses.json only (gpu_jobs/mars-three/woods_parity.py)
    const poses = {};
    for (const step of process.env.PARITY.split(",")) {
      save(`eye_step${step}`, (await page.evaluate((s) => window.woods.shoot(s, "chase"), step)).eye);
      poses[step] = await page.evaluate((s) => window.woods.pose(s)[0], step);
    }
    writeFileSync(`${out}/poses.json`, JSON.stringify(poses, null, 1));
    process.exit(0);
  }
  const FORD = Boolean(process.env.FORD_ONLY); // FORD_ONLY=1: the two stream crossings only
  for (const step of process.env.CAR_ONLY ? [] : FORD ? ["ford", "ford2"] : ["0", "64", "128", "ford", "ford2"]) {
    const a = await page.evaluate((s) => window.woods.shoot(s, "chase"), step);
    save(`eye_step${step}`, a.eye);
    save(`chase_step${step}`, a.main);
    const b = await page.evaluate((s) => window.woods.shoot(s, "high", 0.9), step);
    save(`high_step${step}`, b.main);
    console.log("step", step);
  }
  if (FORD) {
    save("overview_ford", await page.evaluate(() => window.woods.top("ford", 22, 30)));
    save("overview_ford2", await page.evaluate(() => window.woods.top("ford2", 22, 30)));
    for (const [k, side] of [[0, -1], [0, 1], [1, -1], [1, 1]])
      save(`river_ford${k ? 2 : ""}_${side < 0 ? "a" : "b"}`, await page.evaluate(([kk, sd]) => window.woods.river(kk, sd, 22, 1.7), [k, side]));
    // ripples advect with the race clock: the same view 0.5 s and 1 s later
    for (const tt of [0.5, 1.0])
      save(`river_ford_a_t${tt * 10}`, await page.evaluate(([x]) => window.woods.river(0, -1, 22, 1.7, x), [tt]));
  } else if (!process.env.CAR_ONLY) {
    const f = await page.evaluate(() => window.woods.shoot("64", "field", 0.5));
    save("field_step64", f.main);
    save("top_ford", await page.evaluate(() => window.woods.top("ford", 70, 0)));
    save("overview_ford", await page.evaluate(() => window.woods.top("ford", 22, 30)));
    save("overview_64", await page.evaluate(() => window.woods.top("64", 22, 30)));
  }
  if (!FORD) for (const [name, az, dist, h] of [["car_front34", 35, 6.5, 1.6], ["car_rear34", 145, 6.5, 1.8], ["car_side", 90, 6, 1.2]])
    save(name, await page.evaluate(([a, d, hh]) => window.woods.car("0", a, d, hh), [az, dist, h]));
  // wheel roll + steering: 0.2 m per frame (31.5 deg of roll on the 0.38 m suv_v2 wheel), steer 0, +0.2, +0.4, -0.4 rad
  if (!FORD) for (const [name, az, dist, h] of [["roll_side", 75, 4.2, 0.9], ["roll_front", 25, 5, 1.3]]) {
    const frames = await page.evaluate(([a, d, hh]) => window.woods.roll(a, d, hh, 0.2, [0, 0.2, 0.4, -0.4]), [az, dist, h]);
    frames.forEach((f, k) => save(`${name}_${k}`, f));
  }
} finally {
  await browser.close();
  await server.close();
}
