import json,urllib.request,random
random.seed(1)
base="https://mars.nasa.gov/rss/api/?feed=raw_images&category=mars2020&feedtype=json&num=100&page=0&order=sol+desc&search={s}&condition_2={a}:sol:gte&condition_3={b}:sol:lte"
cands=[]
for cam in ["FRONT_HAZCAM_LEFT_A","NAVCAM_LEFT","MCZ_LEFT","REAR_HAZCAM_LEFT"]:
  for a in [60,250,450,700,950,1200,1500,1800,2040]:
    try: d=json.load(urllib.request.urlopen(base.format(s=cam,a=a,b=a+30),timeout=30))
    except Exception as e: print(cam,a,e); continue
    ims=[i for i in d['images'] if 'ECM' in i['imageid'] and i['sample_type']=='Full']
    random.shuffle(ims)
    for i in ims[:4]: cands.append(i)
    print(cam,a,len(d['images']),len(ims))
json.dump(cands,open('cands.json','w'))
print(len(cands))
