"""Inspect a torch zip checkpoint over HTTP Range without downloading it: prints {key: shape} of state_dict (or top-level)."""
import io, json, pickle, struct, sys, urllib.request, zlib
def rng(url, a, b):
    r = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
    return urllib.request.urlopen(r).read()
def size_of(url):
    r = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    resp = urllib.request.urlopen(r); cr = resp.headers.get("Content-Range")
    return int(cr.split("/")[1]) if cr else int(resp.headers["Content-Length"])
class T:
    def __init__(s, size): s.shape = tuple(size)
def rebuild(storage, offset, size, stride, *a): return T(size)
class Storage: pass
class UU(pickle.Unpickler):
    def find_class(s, m, n):
        if n == "_rebuild_tensor_v2": return rebuild
        if m.startswith("collections") or m == "builtins": return getattr(__import__(m), n)
        if m == "torch" and n.endswith("Storage"): return Storage
        class U:
            def __init__(self, *a, **k): self.a = a
            def __setstate__(self, x): pass
        return U
    def persistent_load(s, pid): return None
def inspect(url):
    n = size_of(url)
    tail = rng(url, max(0, n - 200000), n - 1); base = max(0, n - 200000)
    i = tail.rfind(b"PK\x05\x06")
    cnt, csz, coff = struct.unpack("<HII", tail[i+10:i+20])
    if coff == 0xFFFFFFFF or cnt == 0xFFFF:  # zip64
        j = tail.rfind(b"PK\x06\x07"); eoff = struct.unpack("<Q", tail[j+8:j+16])[0]
        z = rng(url, eoff, eoff + 56 - 1) if eoff < base else tail[eoff-base:eoff-base+56]
        cnt, csz, coff = struct.unpack("<QQQ", z[32:56])
    cd = rng(url, coff, coff + csz - 1) if coff < base else tail[coff-base:coff-base+csz]
    p = 0; ent = []
    while cd[p:p+4] == b"PK\x01\x02":
        method, = struct.unpack("<H", cd[p+10:p+12]); cs, us = struct.unpack("<II", cd[p+20:p+28])
        nl, ml, kl = struct.unpack("<HHH", cd[p+28:p+34]); lho = struct.unpack("<I", cd[p+42:p+46])[0]
        name = cd[p+46:p+46+nl].decode(); extra = cd[p+46+nl:p+46+nl+ml]
        if us == 0xFFFFFFFF or cs == 0xFFFFFFFF or lho == 0xFFFFFFFF:
            q = 0
            while q < len(extra):
                tid, sz = struct.unpack("<HH", extra[q:q+4])
                if tid == 1:
                    vals = struct.unpack("<" + "Q"*(sz//8), extra[q+4:q+4+sz]); k = 0
                    if us == 0xFFFFFFFF: us = vals[k]; k += 1
                    if cs == 0xFFFFFFFF: cs = vals[k]; k += 1
                    if lho == 0xFFFFFFFF: lho = vals[k]
                q += 4 + sz
        ent.append((name, method, cs, us, lho)); p += 46 + nl + ml + kl
    pk = [e for e in ent if e[0].endswith("data.pkl")][0]
    name, method, cs, us, lho = pk
    hdr = rng(url, lho, lho + 29); nl, ml = struct.unpack("<HH", hdr[26:30])
    raw = rng(url, lho + 30 + nl + ml, lho + 30 + nl + ml + cs - 1)
    data = zlib.decompress(raw, -15) if method == 8 else raw
    obj = UU(io.BytesIO(data)).load()
    return n, obj
if __name__ == "__main__":
    n, obj = inspect(sys.argv[1])
    sd = obj.get("state_dict", obj) if isinstance(obj, dict) else obj
    print("bytes", n, "top-level keys", list(obj.keys())[:12] if isinstance(obj, dict) else type(obj))
    out = {k: list(v.shape) for k, v in sd.items() if hasattr(v, "shape")}
    print("tensors", len(out))
    if len(sys.argv) > 2: json.dump(out, open(sys.argv[2], "w"))
    for k in list(out)[:5]: print(k, out[k])
