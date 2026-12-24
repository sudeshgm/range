import sys; sys.path.insert(0,'src')
from tex import *
SETS={
 # name: (file, quad in DISPLAY(819-wide) coords TL,TR,BR,BL, rect out, quilt?, block)
 'sand_regolith':('raw/2057_NAVCAM_LEFT_NLF_71.png',[(60,250),(760,250),(819,610),(0,610)],(1100,820),True,80),
 'rocky_regolith':('raw/2057_FRONT_HAZCAM_LEFT_A_FLF_33.png',[(0,300),(819,300),(819,617),(0,617)],(1296,640),True,96),
 'bedrock':('raw/0721_FRONT_HAZCAM_LEFT_A_FLF_14.png',[(150,330),(800,330),(819,617),(0,617)],(1100,720),True,128),
}
import time
os.makedirs('work',exist_ok=True)
only=sys.argv[1:]
for name,(f,q,wh,doq,blk) in SETS.items():
    if only and name not in only: continue
    t=time.time()
    im=cv2.imread(f)[...,::-1]
    sc=im.shape[1]/819
    quad=[(x*sc,y*sc) for x,y in q]
    r=rectify(im,quad,wh)
    cv2.imwrite(f'work/{name}_rect.png',r[...,::-1])
    fl=flatten_light(r,sigma=70)
    if name=='sand_regolith':
        fl,fr=suppress_bright_outliers(fl.astype(np.float32),z=2.3,grow=9); print('inpainted frac',fr)
    if doq:
        tile=quilt(fl.astype(np.float32),1024,block=blk,ov=blk//4,seed=3)
    else:
        tile=cv2.resize(fl,(1024,1024),interpolation=cv2.INTER_CUBIC)
    se0=seam_error(tile)
    per=np.clip(moisan_periodic(tile.astype(np.float32)),0,1).astype(np.float32)
    se1=seam_error(per)
    cv2.imwrite(f'work/{name}_albedo.png',to8(per)[...,::-1])
    print(name,'rect',r.shape,'seam/interior before',se0,'after',se1,f'{time.time()-t:.1f}s')
