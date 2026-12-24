import json,urllib.request,io
from PIL import Image,ImageDraw
from concurrent.futures import ThreadPoolExecutor
c=json.load(open('../cands.json'))
def g(i):
    try:
        b=urllib.request.urlopen(urllib.request.Request(i['image_files']['small'],headers={'User-Agent':'Mozilla/5.0'}),timeout=30).read()
        return Image.open(io.BytesIO(b)).convert('RGB')
    except Exception as e: return None
with ThreadPoolExecutor(8) as ex: ims=list(ex.map(g,c))
W=240;H=180;cols=10
keep=[(i,im) for i,im in zip(c,ims) if im]
rows=(len(keep)+cols-1)//cols
for part in range(0,len(keep),60):
    sub=keep[part:part+60]
    r=(len(sub)+cols-1)//cols
    S=Image.new('RGB',(cols*W,r*H),'black')
    d=ImageDraw.Draw(S)
    for n,(i,im) in enumerate(sub):
        im=im.resize((W,H)); x=(n%cols)*W;y=(n//cols)*H
        S.paste(im,(x,y)); d.text((x+3,y+3),f"{part+n} {i['camera']['instrument'][:8]} s{i['sol']}",fill='yellow')
    S.save(f'sheet{part//60}.jpg')
print(len(keep))
