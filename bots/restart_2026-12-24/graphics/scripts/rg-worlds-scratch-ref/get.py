import sys, json, urllib.request, os
H = {"User-Agent": "Mozilla/5.0"}
def get(nid):
    base = f"https://images-assets.nasa.gov/image/{nid}/{nid}"
    for suf in ("~medium.jpg", "~small.jpg", "~orig.jpg"):
        try:
            r = urllib.request.urlopen(urllib.request.Request(base + suf, headers=H), timeout=60)
            data = r.read()
            if len(data) > 5e6: continue
            open(f"{nid.upper()}.jpg", "wb").write(data); return suf, len(data), base + suf
        except Exception as e:
            err = e
    return None, 0, str(err)
for n in sys.argv[1:]:
    print(n, *get(n))
