import sys; sys.path.insert(0,'src')
from tex import *
import time
m=DA2('models/da2s-onnx/onnx/model.onnx')
# colour reference: Mastcam-Z sol 90 sand/regolith patch (more natural white balance than Navcam/Hazcam)
ref=cv2.imread('raw/0090_MCZ_LEFT_ZL0_74.png')[...,::-1]
ref=ref[int(ref.shape[0]*0.80):int(ref.shape[0]*0.97), int(ref.shape[1]*0.05):int(ref.shape[1]*0.95)]
def lab_transfer(img01,ref_rgb8):
    """von Kries-style per-channel gain so mean colour matches the Mastcam-Z reference; keeps mean luminance."""
    r=ref_rgb8.astype(np.float32)/255
    g=r.reshape(-1,3).mean(0)/img01.reshape(-1,3).mean(0)
    g=g/(g*np.array([0.299,0.587,0.114])).sum()*1.0   # preserve luminance
    return np.clip(img01*g*(r.mean()/ (img01*g).mean()),0,1)
CFG={'sand_regolith':dict(hp=10,hp_c=70,wc=0.4,micro=0.5,strength=5.0,rough=0.92),
     'rocky_regolith':dict(hp=12,hp_c=80,wc=0.4,micro=0.35,strength=5.0,rough=0.9),
     'bedrock':dict(hp=25,hp_c=120,wc=0.5,micro=0.35,strength=4.0,rough=0.8)}
only=sys.argv[1:]
for name,c in CFG.items():
    if only and name not in only: continue
    t=time.time()
    alb=cv2.imread(f'work/{name}_albedo.png')[...,::-1].astype(np.float32)/255
    dfine=depth_torus(m,alb,518,256)               # native-scale windows on a torus: detail, periodic by construction
    dfine=dfine-ndi.gaussian_filter(dfine,c['hp'],mode='wrap'); dfine/=dfine.std()+1e-6
    dc=depth_torus(m,alb,1024,512,resize_to=518)  # coarse: whole-tile (downscaled) windows, shifted on torus
    dc=dc-ndi.gaussian_filter(dc,c['hp_c'],mode='wrap'); dc/=dc.std()+1e-6
    d=(1-c['wc'])*dfine+c['wc']*dc
    d=(d-d.mean())/(d.std()+1e-6)
    # micro-relief: dark = crevice/AO -> lower; small-scale luminance
    lum=alb.mean(2); lh=lum-ndi.gaussian_filter(lum,6,mode='wrap'); lh=lh/(lh.std()+1e-6)
    h=(1-c['micro'])*d+c['micro']*lh
    h=ndi.gaussian_filter(h,1.0,mode='wrap')
    lo,hi=np.percentile(h,[0.5,99.5]); h=np.clip((h-lo)/(hi-lo),0,1)
    n=normal_from_height(h*20,strength=c['strength']/20*3)   # height scaled; tuned visually
    # roughness guess: rough everywhere, slightly smoother on brighter/dust-covered flat areas
    gh=np.hypot(*np.gradient(ndi.gaussian_filter(h,2,mode='wrap')));gh=gh/gh.max()
    rough=np.clip(c['rough']-0.15*(1-gh**0.5)*0.5+0.1*gh,0.5,1)
    out=f'out/{name}';os.makedirs(out,exist_ok=True)
    cv2.imwrite(f'{out}/albedo.png',to8(alb)[...,::-1])
    cv2.imwrite(f'{out}/albedo_marscolor.png',to8(lab_transfer(alb,ref))[...,::-1])
    cv2.imwrite(f'{out}/height.png',to8(h))
    cv2.imwrite(f'{out}/normal.png',to8(n*0.5+0.5)[...,::-1])   # OpenGL +Y up convention? see README
    cv2.imwrite(f'{out}/roughness.png',to8(rough))
    json.dump(dict(set=name,size=1024,normal_convention='tangent space, +Z out, +X right, +Y = image-up (OpenGL/three.js)',note='green = +Y up (OpenGL, three.js default); flip G for DirectX'),open(f'{out}/info.json','w'))
    print(name,f'{time.time()-t:.1f}s',h.mean(),h.std())
