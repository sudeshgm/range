import json, urllib.request, collections, time
base = "https://mars.nasa.gov/rss/api/?feed=raw_images&category=mars2020&feedtype=json&num=100&page={p}&order=sol+desc&search={s}"
rows = []
for cam in ["NAVCAM_LEFT", "NAVCAM_RIGHT"]:
    for p in range(0, 40):
        d = json.load(urllib.request.urlopen(urllib.request.Request(base.format(p=p, s=cam), headers={"User-Agent": "Mozilla/5.0"}), timeout=60))
        ims = d["images"]
        if not ims:
            break
        rows += ims
        sols = [i["sol"] for i in ims]
        if min(sols) < 2015:
            break
json.dump(rows, open("query.json", "w"))
c = collections.Counter((i["sol"], i["site"], i["drive"], i["imageid"][35:44], i["extended"]["scaleFactor"]) for i in rows)
for k, v in sorted(c.items()):
    print(k, v)
