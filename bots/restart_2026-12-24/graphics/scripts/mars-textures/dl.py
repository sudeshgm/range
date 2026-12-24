import json,urllib.request,os
c=json.load(open('cands.json'))
sel=[2,3,12,13,14,22,23,32,33,70,71,72,73,74,75,108,122,123]
meta=[]
for n in sel:
    i=c[n]
    cam=i['camera']['instrument']
    name=f"{i['sol']:04d}_{cam}_{i['imageid'][:3]}_{n}"
    url=i['image_files']['full_res']
    p=f"raw/{name}.png"
    if not os.path.exists(p):
        b=urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=90).read()
        open(p,'wb').write(b)
    meta.append(dict(file=p,sol=i['sol'],camera=cam,imageid=i['imageid'],url=url,page=i['link'],credit=i['credit'],date_taken_utc=i['date_taken_utc'],dimension=i['extended']['dimension'],title=i['title'],bytes=os.path.getsize(p)))
json.dump(meta,open('raw/metadata.json','w'),indent=1)
for m in meta: print(m['file'],m['dimension'],m['bytes'],m['credit'])
