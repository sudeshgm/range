#!/usr/bin/env node
// node scripts/space/cmp.mjs OUTDIR moon|europa CASES.json [TAG]   reference-matching renders (main.ts matched()):
// CASES.json = { "<name>": { sm, lat, camH, yawOff, pitch, fov, sunEl, sunAz, car } }; writes OUTDIR/<world>_<TAG>_<name>.png (960x540)
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { createServer } from "vite";
import { chromium } from "playwright";

const out = resolve(process.argv[2]);
const world = process.argv[3] ?? "moon";
const cases = JSON.parse(readFileSync(process.argv[4], "utf8"));
if (process.env.DBG) for (const k of Object.keys(cases)) cases[k] = { ...cases[k], dbg: process.env.DBG };
const tag = process.argv[5] ?? "r";
const only = process.env.ONLY ? process.env.ONLY.split(",") : null;
mkdirSync(out, { recursive: true });
const root = resolve(import.meta.dirname, "../..");
const port = 5300 + Math.floor(Math.random() * 400);
const server = await createServer({ root, configFile: false, logLevel: "error", server: { port, host: "127.0.0.1" } });
await server.listen();
const browser = await chromium.launch({
  executablePath: process.env.CHROME ?? "/usr/bin/google-chrome",
  args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"],
});
try {
  const page = await browser.newPage({ viewport: { width: 1000, height: 900 }, deviceScaleFactor: 1 });
  page.on("pageerror", (e) => console.log("[pageerror]", e.message));
  await page.goto(`http://127.0.0.1:${port}/scripts/space/index.html?world=${world}`);
  await page.waitForFunction(() => window.space, null, { timeout: 180000 });
  console.log("ready", await page.evaluate(() => window.space.ready()));
  for (const [name, c] of Object.entries(cases)) {
    if (only && !only.includes(name)) continue;
    const url = await page.evaluate((cc) => window.space.matched(cc), c);
    await page.evaluate(() => window.space.ready());
    const url2 = await page.evaluate((cc) => window.space.matched(cc), { ...c, noRebuild: true }); // second render once the textures are bound
    writeFileSync(`${out}/${world}_${tag}_${name}.png`, Buffer.from(url2.split(",")[1], "base64"));
    console.log("case", name, process.env.DBG === "count" ? JSON.stringify(await page.evaluate(() => window.space.countPeb())) : "");
  }
} finally {
  await browser.close();
  await server.close();
}
