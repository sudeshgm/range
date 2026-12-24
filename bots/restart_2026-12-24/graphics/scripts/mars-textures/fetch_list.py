import json,urllib.request,urllib.parse,sys,time
base="https://mars.nasa.gov/rss/api/?feed=raw_images&category=mars2020&feedtype=json&num=100&page={p}&order=sol+desc&search={s}"
out=[]
for cam in ["FRONT_HAZCAM_LEFT_A","FRONT_HAZCAM_RIGHT_A","REAR_HAZCAM_LEFT","NAVCAM_LEFT","NAVCAM_RIGHT","MCZ_LEFT","MCZ_RIGHT","SHERLOC_WATSON","SUPERCAM_RMI"]:
    try:
        d=json.load(urllib.request.urlopen(base.format(p=0,s=cam),timeout=30))
    except Exception as e:
        print(cam,e);continue
    print(cam,d['total_results'],len(d['images']))
    ims=d['images']
    from collections import Counter
    print(Counter(i['imageid'][-14:-12] for i in ims).most_common(3), Counter(i['extended']['dimension'] for i in ims).most_common(2), ims[0]['imageid'])
