#!/usr/bin/env node
// node scripts/woods/shoot.mjs OUTDIR [default|woods_v2]
// Headless Chrome (SwiftShader WebGL) over Vite. Writes OUTDIR/eye_step{0,64,128}.png (rover eye camera, 512x288)
// and OUTDIR/{chase,high,field}_step*.png (viewer, 960x540).
import { mkdirSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { createServer } from "vite";
import { chromium } from "playwright";

const out = resolve(process.argv[2]);
const look = process.argv[3] ?? "default";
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
  await page.goto(`http://127.0.0.1:5201/scripts/woods/index.html?woodslook=${look}`);
  await page.waitForFunction(() => window.woods, null, { timeout: 180000 });
  console.log("ready", await page.evaluate(() => window.woods.ready()), "look", await page.evaluate(() => window.woods.look));
  for (const step of ["0", "64", "128", "ford"]) {
    const a = await page.evaluate((s) => window.woods.shoot(s, "chase"), step);
    save(`eye_step${step}`, a.eye);
    save(`chase_step${step}`, a.main);
    const b = await page.evaluate((s) => window.woods.shoot(s, "high", 0.9), step);
    save(`high_step${step}`, b.main);
    console.log("step", step);
  }
  const f = await page.evaluate(() => window.woods.shoot("64", "field", 0.5));
  save("field_step64", f.main);
  save("top_ford", await page.evaluate(() => window.woods.top("ford", 70, 0)));
  save("overview_ford", await page.evaluate(() => window.woods.top("ford", 22, 30)));
  save("overview_64", await page.evaluate(() => window.woods.top("64", 22, 30)));
} finally {
  await browser.close();
  await server.close();
}
