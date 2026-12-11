"""Texture helpers for the woods_v2 assets, copied from the Mars ground-texture prototype (Range Cpu Bot,
/workspace/mars-textures/src/tex.py): Efros-Freeman quilting, Moisan periodic+smooth, Depth Anything V2 Small (ONNX,
Apache-2.0, CPU) torus-tiled relative depth, height -> normal. Unchanged except quilt(), which also accepts more than 3 channels (woods_v3: colour + normal + AO + roughness cut
together; only the first 3 are matched; 3-channel input behaves as before)."""
import numpy as np, cv2, json, os, sys
from scipy import ndimage as ndi

def rectify(img, quad, out_wh):
    """quad = 4 pts (TL,TR,BR,BL) in source px -> out_wh rectangle."""
    w,h=out_wh
    H=cv2.getPerspectiveTransform(np.float32(quad),np.float32([[0,0],[w,0],[w,h],[0,h]]))
    return cv2.warpPerspective(img,H,(w,h),flags=cv2.INTER_CUBIC)

def flatten_light(img, sigma=60):
    """remove slow illumination gradients/vignetting (multiplicative), keep mean colour."""
    f=img.astype(np.float32)/255.
    lum=f.mean(2)
    low=cv2.GaussianBlur(lum,(0,0),sigma,borderType=cv2.BORDER_REFLECT)
    g=f*(lum.mean()/np.maximum(low,1e-3))[...,None]
    return np.clip(g,0,1)

def quilt(src, out=1024, block=72, ov=18, tol=0.35, seed=0):
    """Efros-Freeman image quilting with min-error boundary cut. src float32 HxWx3."""
    rng=np.random.default_rng(seed)
    H,W,C=src.shape  # C > 3: extra channels (normal, AO, ...) ride along; only the first 3 (colour) are matched
    step=block-ov
    n=int(np.ceil((out-ov)/step))
    size=n*step+ov
    res=np.zeros((size,size,C),np.float32)
    used=np.zeros((H-block+1,W-block+1),np.float32)  # reuse penalty map
    def mincut_v(e):  # e: (h, w) error, vertical seam, returns mask True where take new
        h,w=e.shape
        E=e.copy()
        for i in range(1,h):
            m=np.minimum(np.minimum(np.roll(E[i-1],1),E[i-1]),np.roll(E[i-1],-1))
            m[0]=min(E[i-1][0],E[i-1][1]); m[-1]=min(E[i-1][-1],E[i-1][-2])
            E[i]+=m
        mask=np.zeros((h,w),bool)
        j=int(np.argmin(E[-1]))
        for i in range(h-1,-1,-1):
            mask[i,j:]=True
            if i>0:
                lo=max(j-1,0);hi=min(j+2,w)
                j=lo+int(np.argmin(E[i-1][lo:hi]))
        return mask  # True = new block side
    for bi in range(n):
        for bj in range(n):
            y=bi*step;x=bj*step
            if bi==0 and bj==0:
                sy=rng.integers(0,H-block);sx=rng.integers(0,W-block)
                res[y:y+block,x:x+block]=src[sy:sy+block,sx:sx+block];continue
            # build template + mask
            tpl=np.zeros((block,block,C),np.float32);msk=np.zeros((block,block),np.float32)
            if bj>0: tpl[:,:ov]=res[y:y+block,x:x+ov];msk[:,:ov]=1
            if bi>0: tpl[:ov,:]=res[y:y+ov,x:x+block];msk[:ov,:]=1
            mm=np.dstack([msk]*3)
            tc=tpl[...,:3]
            # masked SSD via matchTemplate
            sq=cv2.matchTemplate(src**2,mm,cv2.TM_CCORR).sum(-1) if False else None
            s2=sum(cv2.matchTemplate(src[...,c]**2,msk,cv2.TM_CCORR) for c in range(3))
            cr=sum(cv2.matchTemplate(src[...,c],tpl[...,c]*msk,cv2.TM_CCORR) for c in range(3))
            tt=(tc**2*mm).sum()
            ssd=s2-2*cr+tt
            ssd=np.maximum(ssd,0)
            ssd=ssd*(1+3.0*cv2.GaussianBlur(used,(0,0),block*0.6))
            thr=ssd.min()*(1+tol)+1e-6
            ys,xs=np.where(ssd<=thr)
            k=rng.integers(len(ys)); sy,sx=ys[k],xs[k]
            used[sy,sx]+=1.0
            new=src[sy:sy+block,sx:sx+block].copy()
            # min cut seams
            take=np.ones((block,block),bool)  # True = new
            if bj>0:
                e=((new[:,:ov]-tpl[:,:ov])**2).sum(-1)
                take[:,:ov]&=mincut_v(e)
            if bi>0:
                e=((new[:ov,:]-tpl[:ov,:])**2).sum(-1).T
                mk=mincut_v(e).T
                take[:ov,:]&=mk
            dst=res[y:y+block,x:x+block]
            res[y:y+block,x:x+block]=np.where(take[...,None],new,np.where(msk[...,None]>0,dst,new))
    return res[:out,:out]

def moisan_periodic(img):
    """Moisan 2011 periodic-plus-smooth decomposition: returns exactly periodic component."""
    out=np.empty_like(img)
    for c in range(img.shape[2]):
        u=img[...,c].astype(np.float64)
        M,N=u.shape
        v=np.zeros_like(u)
        d=u[-1,:]-u[0,:]; v[0,:]+=d; v[-1,:]-=d
        d=u[:,-1]-u[:,0]; v[:,0]+=d; v[:,-1]-=d
        V=np.fft.fft2(v)
        q=np.arange(M).reshape(-1,1);r=np.arange(N).reshape(1,-1)
        den=2*np.cos(2*np.pi*q/M)+2*np.cos(2*np.pi*r/N)-4
        den[0,0]=1
        S=V/den; S[0,0]=0
        s=np.real(np.fft.ifft2(S))
        out[...,c]=(u-s)
    return out

def seam_error(img):
    """mean abs diff across wrap seams vs mean abs diff of neighbouring px in interior."""
    a=np.abs(img[:,0]-img[:,-1]).mean(); b=np.abs(img[0]-img[-1]).mean()
    i=np.abs(np.diff(img,axis=1)).mean(); j=np.abs(np.diff(img,axis=0)).mean()
    return float((a+b)/2), float((i+j)/2)

# ---- ONNX depth ----
class DA2:
    def __init__(self,path):
        import onnxruntime as ort
        so=ort.SessionOptions(); so.intra_op_num_threads=8
        self.s=ort.InferenceSession(path,so,providers=['CPUExecutionProvider'])
        self.mean=np.array([0.485,0.456,0.406],np.float32);self.std=np.array([0.229,0.224,0.225],np.float32)
    def __call__(self,rgb01,side=518):
        h,w=rgb01.shape[:2]
        x=cv2.resize(rgb01,(side,side),interpolation=cv2.INTER_AREA if side<w else cv2.INTER_CUBIC)
        x=((x-self.mean)/self.std).transpose(2,0,1)[None].astype(np.float32)
        o=self.s.run(None,{self.s.get_inputs()[0].name:x})[0][0]
        return cv2.resize(o,(w,h),interpolation=cv2.INTER_CUBIC)

def depth_tiled(model,tile,side=518,pad=256):
    """wrap-pad, run DA2 on overlapping 518 windows at native scale, blend, crop -> periodic-consistent relative disparity."""
    N=tile.shape[0]
    big=np.pad(tile,((pad,pad),(pad,pad),(0,0)),mode='wrap')
    B=big.shape[0]
    out=np.zeros(big.shape[:2],np.float32);wt=np.zeros_like(out)
    stride=side//2
    ws=np.hanning(side+2)[1:-1];win=np.outer(ws,ws).astype(np.float32)
    ys=list(range(0,B-side,stride))+[B-side]
    for y in ys:
        for x in ys:
            p=big[y:y+side,x:x+side]
            d=model(p,side)
            d=(d-d.mean())/(d.std()+1e-6)   # per-window normalisation (relative depth)
            out[y:y+side,x:x+side]+=d*win;wt[y:y+side,x:x+side]+=win
    out/=np.maximum(wt,1e-6)
    return out[pad:pad+N,pad:pad+N]

def normal_from_height(h,strength=4.0):
    gx=(np.roll(h,-1,1)-np.roll(h,1,1))*0.5
    gy=(np.roll(h,-1,0)-np.roll(h,1,0))*0.5
    n=np.dstack([-gx*strength,gy*strength,np.ones_like(h)])  # OpenGL: +Y up in image
    n/=np.linalg.norm(n,axis=2,keepdims=True)
    return n

def to8(a): return np.clip(a*255+0.5,0,255).astype(np.uint8)

def suppress_bright_outliers(img01, z=2.6, grow=7, blur=2.0):
    """Inpaint isolated very bright blobs (big white rocks) so quilting does not repeat them."""
    lum=cv2.GaussianBlur(img01.mean(2),(0,0),blur)
    m=((lum>lum.mean()+z*lum.std())|(lum<lum.mean()-z*lum.std())).astype(np.uint8)
    m=cv2.dilate(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*grow+1,2*grow+1)))
    out=cv2.inpaint(to8(img01)[...,::-1].copy(),m,5,cv2.INPAINT_TELEA)[...,::-1].astype(np.float32)/255
    return out,float(m.mean())

def depth_torus(model, tile, win=518, stride=256, resize_to=None):
    """Periodic-by-construction relative depth: windows placed on a torus (indices wrap), Hann blended.
    win = window size in tile px; resize_to = model input side (downscale windows for coarse pass)."""
    N=tile.shape[0]
    out=np.zeros((N,N),np.float32);wt=np.zeros_like(out)
    w1=np.hanning(win+2)[1:-1];W2=np.outer(w1,w1).astype(np.float32)
    for y0 in range(0,N,stride):
        for x0 in range(0,N,stride):
            ys=(np.arange(win)+y0)%N;xs=(np.arange(win)+x0)%N
            p=tile[np.ix_(ys,xs)]
            d=model(p,resize_to or win)
            d=(d-d.mean())/(d.std()+1e-6)
            np.add.at(out,np.ix_(ys,xs),d*W2)
            np.add.at(wt,np.ix_(ys,xs),W2)
    return out/np.maximum(wt,1e-6)
