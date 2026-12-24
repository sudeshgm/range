import sys; sys.path.insert(0,'src')
from tex import *
from PIL import Image,ImageDraw
def load(p,rgb=True):
    im=cv2.imread(p,cv2.IMREAD_UNCHANGED); 
    return (im[...,::-1] if im.ndim==3 else im).astype(np.float32)/255
def lit(alb,nrm,el=22,az=140,tile=2):
    n=nrm*2-1; n/=np.linalg.norm(n,axis=2,keepdims=True)
    e,a=np.radians(el),np.radians(az)
    L=np.array([np.cos(e)*np.cos(a),np.cos(e)*np.sin(a),np.sin(e)])
    d=np.clip((n*L).sum(2),0,1)
    img=alb*(0.18+1.0*d)[...,None]
    img=np.tile(img,(tile,tile,1))
    return np.clip(img,0,1)
def oblique(img,out=(640,380),pitch=0.62):
    h,w=img.shape[:2]
    big=np.tile(img,(3,3,1)); H,W=big.shape[:2]
    src=np.float32([[0,0],[W,0],[W,H],[0,H]])
    top=out[0]*(0.5-pitch*0.5)
    dst=np.float32([[out[0]*0.5-out[0]*0.12,0],[out[0]*0.5+out[0]*0.12,0],[out[0]*1.4,out[1]],[-out[0]*0.4,out[1]]])
    M=cv2.getPerspectiveTransform(src,dst)
    o=cv2.warpPerspective(big,M,out,flags=cv2.INTER_AREA,borderValue=(0.45,0.3,0.2))
    return o
names=['sand_regolith','rocky_regolith','bedrock']
S=380
rows=[]
for nme in names:
    p=f'out/{nme}/'
    a=load(p+'albedo.png');am=load(p+'albedo_marscolor.png');h=load(p+'height.png');n=load(p+'normal.png');r=load(p+'roughness.png')
    r1=cv2.resize(lit(am,n,tile=2),(2*S//1,2*S//1))[:S*2,:S*2] if False else None
    L=cv2.resize(lit(am,n,tile=1),(S,S))
    L2=cv2.resize(lit(am,n,tile=2),(S,S),interpolation=cv2.INTER_AREA)
    ob=cv2.resize(oblique(lit(am,n,tile=1),(640,380)),(S*5//3,S))
    cells=[cv2.resize(a,(S,S)),cv2.resize(am,(S,S)),cv2.resize(h,(S,S))[...,None].repeat(3,2),cv2.resize(n,(S,S)),L,ob]
    row=np.hstack(cells); rows.append(row)
W=max(r.shape[1] for r in rows)
sheet=np.vstack([np.pad(r,((0,0),(0,W-r.shape[1]),(0,0))) for r in rows])
img=Image.fromarray(to8(sheet))
hd=Image.new('RGB',(img.width,28),(20,20,20));d=ImageDraw.Draw(hd)
for i,t in enumerate(['albedo (raw colour)','albedo (Mastcam-Z colour)','height (DA2-small+lum)','normal (GL)','lit, sun el 22° az 140°','oblique tiled 3x3 on plane']):
    d.text((i*S+6,8),t,fill=(255,255,0))
full=Image.new('RGB',(img.width,img.height+28));full.paste(hd,(0,0));full.paste(img,(0,28))
for i,nme in enumerate(names): ImageDraw.Draw(full).text((6,28+i*S+S-14),nme,fill=(255,255,255))
full.save('out/contact_sheet.png')
# big lit renders (tile 2x2, 2048) per set + tiling check
for nme in names:
    p=f'out/{nme}/'
    am=load(p+'albedo_marscolor.png');n=load(p+'normal.png')
    Image.fromarray(to8(lit(am,n,tile=2))).save(f'out/{nme}/preview_lit_2x2.png')
print(full.size)
