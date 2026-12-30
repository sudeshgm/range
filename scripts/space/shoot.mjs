#!/usr/bin/env node
// node scripts/space/shoot.mjs OUTDIR moon|europa      Headless Chrome (SwiftShader) over Vite: eye / chase / high frames
// at five lap poses, a high overview, vehicle close-ups, wheel roll / steer frames, sky shots. ONLY=a,b limits the set.
import { mkdirSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { createServer } from "vite";
import { chromium } from "playwright";

const out = resolve(process.argv[2]);
const world = process.argv[3] ?? "moon";
const only = process.env.ONLY ? process.env.ONLY.split(",") : null;
const want = (k) => !only || only.includes(k);
mkdirSync(out, { recursive: true });
const root = resolve(import.meta.dirname, "../..");
const port = 5300 + Math.floor(Math.random() * 400);
const server = await createServer({ root, configFile: false, logLevel: "error", server: { port, host: "127.0.0.1" } });
await server.listen();
const browser = await chromium.launch({
  executablePath: process.env.CHROME ?? "/usr/bin/google-chrome",
  args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"],
});
const save = (name, url) => writeFileSync(`${out}/${world}_${name}.png`, Buffer.from(url.split(",")[1], "base64"));
try {
  const page = await browser.newPage({ viewport: { width: 1000, height: 900 }, deviceScaleFactor: 1 });
  page.on("console", (m) => (m.type() === "error" || m.type() === "warning") && console.log("[page]", m.text()));
  page.on("pageerror", (e) => console.log("[pageerror]", e.message));
  page.on("response", (r) => r.status() >= 400 && console.log("[http]", r.status(), r.url()));
  await page.goto(`http://127.0.0.1:${port}/scripts/space/index.html?world=${world}`);
  await page.waitForFunction(() => window.space, null, { timeout: 180000 });
  console.log("ready", await page.evaluate(() => window.space.ready()), JSON.stringify(await page.evaluate(() => window.space.info())));
  const poses = (process.env.POSES ?? "40,180,330,500,690").split(",").map(Number);
  const poseLog = {};
  if (want("eye")) for (const s of poses) {
    const a = await page.evaluate((x) => window.space.shoot(x, -1.2, "chase"), s);
    save(`eye_s${s}`, a.eye);
    save(`chase_s${s}`, a.main);
    poseLog[s] = a.pose;
    console.log("pose", s);
  }
  writeFileSync(`${out}/${world}_poses.json`, JSON.stringify(poseLog, null, 1));
  if (want("high")) {
    const b = await page.evaluate(() => window.space.shoot(180, -1.2, "high", 0.6, 6));
    save("high_s180", b.main);
    // whole loop from 420 m up, south of the centre
    save("overview", await page.evaluate(() => window.space.free(180, -1.2, [0, 330, 300], [0, 0, -10], 50)));
  }
  if (want("car")) {
    for (const [name, az, d, h, wheel] of [["car_front34", 35, 5.5, 1.5, 0], ["car_rear34", 145, 5.5, 1.7, 0], ["car_side", 90, 5, 1.0, 0], ["car_steer", 30, 4.6, 1.3, 0.35]])
      save(name, await page.evaluate(([a, dd, hh, w]) => window.space.car(40, -1.2, a, dd, hh, w), [az, d, h, wheel]));
    save("car_dust", await page.evaluate(() => window.space.car(40, -1.2, 120, 7, 1.6, 0, 3.6)));
    save("car_nodust", await page.evaluate(() => window.space.car(40, -1.2, 120, 7, 1.6, 0, 0)));
  }
  if (want("roll")) {
    const frames = await page.evaluate(() => window.space.roll(40, -1.2, 80, 4.2, 0.9, 0.16, [0, 0.2, 0.4, -0.4]));
    frames.forEach((f, k) => save(`roll_${k}`, f));
  }
  if (want("sky")) {
    // sky body from eye height: wide (the body in the scene) and a 6 deg (Earth) / 20 deg (Jupiter) telephoto
    const info = await page.evaluate(() => window.space.info());
    if (info.sky) {
    const p = await page.evaluate(() => window.space.poseAt(40, -1.2, 0));
    const d = info.sky.dir;
    const eye = [p.x - Math.sin(p.yaw) * 4, p.h + 1.6, p.z - Math.cos(p.yaw) * 4]; // 4 m ahead of the rover
    const at = [p.x + d[0] * 100, p.h + 1.6 + d[1] * 100, p.z + d[2] * 100];
    save("sky_wide", await page.evaluate(([e, a]) => window.space.free(40, -1.2, e, [a[0], a[1] - 25, a[2]], 62), [eye, at]));
    save("sky_tele", await page.evaluate(([e, a, f]) => window.space.free(40, -1.2, e, a, f), [eye, at, world === "moon" ? 5 : 20]));
    }
  }
} finally {
  await browser.close();
  await server.close();
}
