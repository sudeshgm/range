import sys
from PIL import Image, ImageDraw
out, cols, tw = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
fs = sys.argv[4:]
ims = []
for f in fs:
    im = Image.open(f).convert("RGB"); im.thumbnail((tw, tw)); ims.append((f, im))
rows = (len(ims) + cols - 1) // cols
S = Image.new("RGB", (cols * tw, rows * (tw + 16)), (20, 20, 20))
d = ImageDraw.Draw(S)
for i, (f, im) in enumerate(ims):
    x, y = (i % cols) * tw, (i // cols) * (tw + 16)
    S.paste(im, (x, y + 16)); d.text((x + 3, y + 2), f.split("/")[-1][:-4], fill=(255, 255, 0))
S.save(out, quality=88)
