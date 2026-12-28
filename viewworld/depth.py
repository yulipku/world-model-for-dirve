"""CPU monocular inverse depth, sequential 2D-to-3D registration and alignment."""
from pathlib import Path
import hashlib
import numpy as np
import cv2
from .cameras import lift,project

SHA='fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d'
URL='https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_quantized.onnx'


def verify(path):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=SHA:
        raise ValueError("Expected the documented Depth Anything V2 Small quantized ONNX checksum")


def download(path):
    import urllib.request
    path=Path(path)
    if path.exists():
        verify(path)
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen(URL,timeout=120) as req:
        blob=req.read(40_000_000)
    if hashlib.sha256(blob).hexdigest()!=SHA:
        raise ValueError("Model checksum mismatch, no file written")
    with path.open('xb') as stream:
        stream.write(blob)


class Depth:
    def __init__(self,path,side=350):
        import onnxruntime as ort
        verify(path)
        if side<140 or side>740:
            raise ValueError("Set inference side between 140 and 740")
        self.side=side
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=4
        opt.inter_op_num_threads=1
        self.net=ort.InferenceSession(str(path),opt,providers=['CPUExecutionProvider'])

    def predict(self,rgb):
        h,w=rgb.shape[:2]
        scale=self.side/min(h,w)
        size=tuple(14*round(a*scale/14) for a in (w,h))
        if max(size)>1600:
            raise ValueError("Excessive aspect ratio for this inference size")
        x=cv2.resize(rgb,size,interpolation=cv2.INTER_CUBIC)/255.
        x=(x-[.485,.456,.406])/[.229,.224,.225]
        y=self.net.run(None,{'pixel_values':x.transpose(2,0,1)[None].astype('f')})[0][0]
        if not np.isfinite(y).all() or np.ptp(y)<1e-6:
            raise ValueError("Degenerate depth prediction")
        return cv2.resize(y,(w,h),interpolation=cv2.INTER_CUBIC)


def normalize(raw):
    lo,hi=np.percentile(raw,[1,99])
    if hi-lo<1e-5:
        raise ValueError("No depth range")
    # Relative inverse depth: scale gauge only, not metric.
    return np.clip(raw/max(.001,np.median(raw)),.10,6.).astype('f')


def align(src,tgt):
    """IRLS on corresponding inverse depths. Fall back to scale on degenerate fits."""
    scale=float(np.median(tgt/src))
    shift=0.
    if np.std(src)>.06:
        A=np.column_stack([src,np.ones_like(src)])
        for _ in range(5):
            e=np.abs(A@[scale,shift]-tgt)
            weight=np.minimum(1.,max(.015,1.5*np.median(e))/np.maximum(e,1e-6))**.5
            a,b=np.linalg.lstsq(A*weight[:,None],tgt*weight,rcond=None)[0]
            if not (.15<a<6 and abs(b)<.5*np.median(tgt)):
                break
            scale,shift=float(a),float(b)
    return scale,shift


def anchor_scale(z,poses,anchors):
    """Calibrate a single global scene scale from sparse z measurements, after inference."""
    a=np.asarray(anchors,dtype=float)
    if a.ndim!=2 or not len(a) or a.shape[1]!=4 or not np.isfinite(a).all():
        raise ValueError("anchors must contain [frame, x, y, depth_m] rows")
    i,x,y=a[:,:3].astype(int).T
    if (not np.array_equal(a[:,:3],a[:,:3].astype(int)) or (a<0).any() or
            np.any(i>=len(z)) or np.any(y>=z.shape[1]) or np.any(x>=z.shape[2]) or np.any(a[:,3]<=0)):
        raise ValueError("Invalid anchor index or depth")
    ref=z[i,y,x]
    if not np.isfinite(ref).all() or np.any(ref<=0):
        raise ValueError("Invalid estimated depth at anchor")
    s=float(np.median(a[:,3]/ref))
    scaled=poses.copy()
    scaled[:,:3,3]*=s
    return z*s,scaled,s


def estimate(images,K,net):
    cv2.setRNGSeed(21)
    inv=normalize(net.predict(images[0]))
    zs=[1./inv]
    poses=[np.eye(4)]
    log=[]
    last=cv2.cvtColor(images[0],cv2.COLOR_RGB2GRAY)
    for i,im in enumerate(images[1:],start=1):
        now=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
        uv=cv2.goodFeaturesToTrack(last,1800,.008,6,blockSize=5)
        if uv is None or len(uv)<18:
            raise ValueError(f"Not enough texture before frame {i}")
        nxt,ok,_=cv2.calcOpticalFlowPyrLK(last,now,uv,None,winSize=(23,23))
        back,ok2,_=cv2.calcOpticalFlowPyrLK(now,last,nxt,None,winSize=(23,23))
        uv,nxt,back=[a.reshape(-1,2) for a in (uv,nxt,back)]
        h,w=last.shape
        good=((ok&ok2).ravel()>0)&(np.linalg.norm(uv-back,axis=1)<1)
        good&=(nxt[:,0]>=0)&(nxt[:,1]>=0)&(nxt[:,0]<w-1)&(nxt[:,1]<h-1)
        if good.sum()<18:
            raise ValueError(f"Tracking failed at {i}. Reduce stride or supply calibrated RGB-D.")
        uv,nxt=uv[good],nxt[good]
        x,y=uv.round().astype(int).T
        pts=lift(uv,zs[-1][y,x],K,poses[-1])
        success,r,t,ids=cv2.solvePnPRansac(pts,nxt,K,None,iterationsCount=300,
                    reprojectionError=2.5,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
        if not success or len(ids)<max(15,.24*len(uv)):
            raise ValueError(f"Unreliable PnP pose at frame {i}. Try smaller motion or masks.")
        idx=ids.ravel()
        r,t=cv2.solvePnPRefineLM(pts[idx],nxt[idx],K,None,r,t)
        P=np.eye(4)
        P[:3,:3]=cv2.Rodrigues(r)[0].T
        P[:3,3]=-P[:3,:3]@t.ravel()
        pix,z=project(pts[idx],K,P)
        err=np.linalg.norm(pix-nxt[idx],axis=1)
        inv=normalize(net.predict(im))
        x,y=nxt[idx].round().astype(int).T
        valid=(z>.1)&(err<2.5)
        if valid.sum()<12:
            raise ValueError("Too few valid depth anchors")
        src=inv[y,x][valid]
        tgt=1./z[valid]
        ratio,shift=align(src,tgt)
        if not .15<ratio<6:
            raise ValueError("Unstable inverse depth scale")
        zs.append(1./np.clip(ratio*inv+shift,.06,20))
        poses.append(P)
        log.append(dict(frame=i,tracked=len(uv),inliers=len(idx),median_fit_px=float(np.median(err)),
                        inverse_scale=ratio,inverse_shift=shift))
        last=now
    return np.stack(zs),np.stack(poses),log
