#!/usr/bin/env python3
"""Rebuild the standalone top-down viewer (embedded data) from gpu_jobs/mars-three/out/mars_<key>_v3.json.
The map (centreline, road width, hazards) and the page's controls are kept from the existing viewer.
  python3 scripts/mars-world/build-topdown-v3.py [outDir] [outFile]
"""
import glob, json, os, re, sys

d = sys.argv[1] if len(sys.argv) > 1 else "gpu_jobs/mars-three/out"
template = "gpu_jobs/mars-three/mars_laps_viewer.html"
dest = sys.argv[2] if len(sys.argv) > 2 else template
plain = re.compile(r"^.+_(?:openscene|nusc3s)_v3$")

def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

with open(template, encoding="utf-8") as f:
    html = f.read()
marker = "<script>const D="
start = html.index(marker) + len(marker)
D, end = json.JSONDecoder().raw_decode(html, start)

manifest = os.path.join(d, "manifest.json")
rovers = (load(manifest).get("rovers") or {}) if os.path.exists(manifest) else {}
runs, meta = {}, {}
for path in sorted(glob.glob(os.path.join(glob.escape(d), "mars_*_v3.json"))):
    key = os.path.basename(path)[5:-5]
    if not plain.match(key):
        continue
    lap = load(path)
    if lap.get("setup") != "v3" or lap.get("dt") != 0.5 or lap.get("world", "hellas") != "hellas":
        raise SystemExit(f"{path} is not a 0.5 s SETUP=v3 Hellas lap")
    if not lap.get("steps"):
        raise SystemExit(f"{path} has no steps")
    pts = []
    for s in lap["steps"]:
        a = s["after"]
        pts.append([round(a["x"], 2), round(a["z"], 2), round(a["yaw"], 3), round(a["v"], 2), int(bool(a["on_road"]))])
    runs[key] = pts
    src = {**lap, **rovers.get(key, {})}
    meta[key] = {k: (round(src[k], 3) if isinstance(src.get(k), float) else src.get(k))
                 for k in ("progress_m", "finished", "stop_reason", "lap_time_s")}
if not runs:
    raise SystemExit(f"no plain v3 laps in {d}")
trace = os.path.join(d, "trace_v3.json")
if os.path.exists(trace):
    missing = [k for k in load(trace)["cars"] if plain.match(k) and k not in runs]
    if missing:
        raise SystemExit("trace_v3.json laps without out/mars_<key>.json poses: " + ", ".join(missing))

D["runs"], D["meta"] = runs, meta
data = json.dumps(D, separators=(",", ":")).replace("<", "\u003c")
with open(dest, "w", encoding="utf-8") as f:
    f.write(html[:start] + data + html[end:])
print(f"{dest}: {len(runs)} plain v3 laps")
