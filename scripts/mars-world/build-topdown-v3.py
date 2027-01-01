#!/usr/bin/env python3
"""Rebuild the standalone top-down viewer (embedded data) from gpu_jobs/mars-three/out/mars_<key>_v3.json.
The map (centreline, road width, hazards) and the page's controls are kept from the existing viewer.
  python3 scripts/mars-world/build-topdown-v3.py [outDir] [outFile]
"""
import csv, glob, json, math, os, re, sys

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
# Partial laps that were stopped before a full result file was written.
# The CSV is recovered from the run log: positions, speed and lateral offset only.
partial = os.path.join(d, "partial", "bevad_m_b0f71fa", "lap_trace_from_log.csv")
if os.path.exists(partial) and "bevad_m_openscene_v3" not in runs:
    with open(partial, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    probe = os.path.join(os.path.dirname(partial), "probe", "mars_bevad_m_openscene_v3.json")
    prev = load(probe)["spawn"] if os.path.exists(probe) else None
    pts = []
    for i, r in enumerate(rows):
        if int(r["step"]) != i + 1:
            raise SystemExit(f"{partial}: non-consecutive step at row {i + 1}")
        x, z = float(r["x"]), float(r["z"])
        if prev is None:
            px, pz = (x, z)
        elif isinstance(prev, dict):
            px, pz = prev["x"], prev["z"]
        else:
            px, pz = prev
        yaw = math.atan2(-(x - px), -(z - pz)) if (x, z) != (px, pz) else (pts[-1][2] if pts else 0.0)
        lat = float(r["lat"])
        pts.append([round(x, 2), round(z, 2), round(yaw, 3), round(float(r["v_mps"]), 2), int(abs(lat) < D["half"])])
        prev = (x, z)
    if not pts:
        raise SystemExit(f"{partial} has no steps")
    key = "bevad_m (partial, from log)"
    runs[key] = pts
    meta[key] = {"progress_m": float(rows[-1]["progress_m"]), "finished": False,
                 "stop_reason": "partial, early-stopped", "lap_time_s": None}

trace = os.path.join(d, "trace_v3.json")
if os.path.exists(trace):
    missing = [k for k in load(trace)["cars"] if plain.match(k) and k not in runs]
    if missing:
        raise SystemExit("trace_v3.json laps without out/mars_<key>.json poses: " + ", ".join(missing))

# The default output is the viewer committed to the repository. Only these internal
# laps were already public; any other internal lap must stay in the local-only viewer.
PUBLIC_INTERNAL = {
    "heading_mem_d1_openscene_v3",
    "heading_mem_d1v31_openscene_v3",
    "mirror_tied_openscene_v3",
    "visual_b2_openscene_v3",
}
if os.path.abspath(dest) == os.path.abspath(template):
    private = [k for k in runs if k not in PUBLIC_INTERNAL and
               (k.startswith(("visual_", "heading_mem_", "mirror_tied")))]
    if private:
        raise SystemExit("private internal laps cannot be written to the committed viewer: " + ", ".join(private))

D["runs"], D["meta"] = runs, meta
data = json.dumps(D, separators=(",", ":")).replace("<", "\u003c")
with open(dest, "w", encoding="utf-8") as f:
    f.write(html[:start] + data + html[end:])
print(f"{dest}: {len(runs)} plain v3 laps")
