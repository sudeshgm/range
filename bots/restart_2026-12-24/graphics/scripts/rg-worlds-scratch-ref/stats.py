import sys, numpy as np
from PIL import Image
def st(f, box):
    im = np.asarray(Image.open(f).convert("RGB")).astype(float)
    h, w = im.shape[:2]; x0, y0, x1, y1 = box
    c = im[int(y0*h):int(y1*h), int(x0*w):int(x1*w)]
    L = c @ [0.2126, 0.7152, 0.0722]
    p = np.percentile(L, [2, 10, 50, 90, 98])
    rg = c[..., 0].mean() / c[..., 2].mean()
    return p.round(0), round(rg, 3), round(L.std() / max(L.mean(), 1), 3)
if __name__ == "__main__":
    for f in sys.argv[1:]:
        print(f.split("/")[-1], "ground(lower 35%):", *st(f, (0.1, 0.65, 0.9, 1.0)))
