import sys, json, urllib.request, urllib.parse
def q(term, n=12, extra=""):
    u = "https://images-api.nasa.gov/search?media_type=image&q=" + urllib.parse.quote(term) + extra
    d = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})))
    for it in d["collection"]["items"][:n]:
        a = it["data"][0]
        print(a["nasa_id"], "|", a["title"][:70], "|", a.get("description", "")[:110].replace("\n", " "))
for t in sys.argv[1:]:
    print("##", t); q(t)
