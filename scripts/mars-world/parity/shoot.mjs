#!/usr/bin/env node
// Serve the repo with Vite (public/ assets included), open parity/index.html in headless Chrome (SwiftShader WebGL),
// render every case in OUT/cases.json and write OUT/view_<case>.png.   node shoot.mjs OUT [nasa|classic]
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { createServer } from "vite";
import { chromium } from "playwright";

const out = resolve(process.argv[2]);
const look = process.argv[3] ?? "nasa";
const root = resolve(import.meta.dirname, "../../..");
const { cases } = JSON.parse(readFileSync(`${out}/cases.json`, "utf8"));
const server = await createServer({ root, configFile: false, logLevel: "error", server: { port: 5199, host: "127.0.0.1" } });
await server.listen();
const exe = process.env.CHROME ?? "/usr/bin/google-chrome";
const browser = await chromium.launch({
  executablePath: exe,
  args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"],
});
try {
  const page = await browser.newPage({ viewport: { width: 1000, height: 600 }, deviceScaleFactor: 1 });
  page.on("console", (m) => (m.type() === "error" || m.type() === "warning") && console.log("[page]", m.text()));
  await page.goto(`http://127.0.0.1:5199/scripts/mars-world/parity/index.html?marslook=${look}`);
  await page.waitForFunction(() => window.parity, null, { timeout: 120000 });
  const ok = await page.evaluate(() => window.parity.ready());
  console.log("dressed", ok, "look", await page.evaluate(() => window.parity.look));
  writeFileSync(`${out}/hills.json`, JSON.stringify(await page.evaluate(() => window.parity.hills())));
  for (const c of cases) {
    const url = await page.evaluate((cc) => window.parity.shoot(cc), c);
    writeFileSync(`${out}/view_${c.name}.png`, Buffer.from(url.split(",")[1], "base64"));
    console.log("view", c.name);
  }
} finally {
  await browser.close();
  await server.close();
}
