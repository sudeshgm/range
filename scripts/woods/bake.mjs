#!/usr/bin/env node
// node scripts/woods/bake.mjs /abs/path/fir_sapling_medium_1k.gltf OUTDIR node1 [node2 ...]
// Writes OUTDIR/<node>_{albedo,normal,depth}_<k>.png and OUTDIR/frames.json; tools/woods_assets.py packs the atlas.
import { mkdirSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { createServer } from "vite";
import { chromium } from "playwright";

const [gltf, outArg, ...nodes] = process.argv.slice(2);
const out = resolve(outArg);
mkdirSync(out, { recursive: true });
const root = resolve(import.meta.dirname, "../..");
const server = await createServer({ root, configFile: false, logLevel: "error", server: { port: 5202, host: "127.0.0.1", fs: { strict: false } } });
await server.listen();
const browser = await chromium.launch({
  executablePath: process.env.CHROME ?? "/usr/bin/google-chrome",
  args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"],
});
try {
  const page = await browser.newPage({ viewport: { width: 600, height: 1100 } });
  page.on("console", (m) => console.log("[page]", m.text()));
  await page.goto("http://127.0.0.1:5202/scripts/woods/bake.html");
  await page.waitForFunction(() => window.bake, null, { timeout: 60000 });
  const frames = {};
  for (const node of nodes) {
    const res = await page.evaluate(([u, n]) => window.bake(u, n), [`/@fs${resolve(gltf)}`, node]);
    frames[node] = res.frame;
    for (const [pass, urls] of Object.entries(res.out))
      urls.forEach((u, k) => writeFileSync(`${out}/${node}_${pass}_${k}.png`, Buffer.from(u.split(",")[1], "base64")));
    console.log("baked", node, JSON.stringify(res.frame));
  }
  writeFileSync(`${out}/frames.json`, JSON.stringify(frames, null, 1));
} finally {
  await browser.close();
  await server.close();
}
