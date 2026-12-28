"""Reproject each source time into a different camera without fusing moving objects across time."""
import argparse
from pathlib import Path
import numpy as np
import cv2
from .cameras import camera,read_path,write_path,dump,lift
from .media import frames,fresh,movie
from .cloud import splat


def reproject(im,z,K,P,target,w,h):
    y,x=np.where(np.isfinite(z)&(z>0))
    xyz=lift(np.column_stack([x,y]),z[y,x],K,P)
    return splat(xyz.astype('f'),im[y,x],target[0],target[1],w,h)


def retarget(scene,source,out,stride,fps,offset,target=None):
    K,P,w,h=read_path(scene/'source.json')
    z=np.load(scene/'depth.npy',mmap_mode='r',allow_pickle=False)
    images=frames(source,len(P),stride)
    if len(images)!=len(P) or z.shape!=(len(P),h,w):
        raise ValueError("Provide the original sequence and matching stride")
    if target:
        tk,tp,tw,th=read_path(target)
        if len(tp)!=len(P):
            raise ValueError("One target pose per selected frame required")
    else:
        tk,tp,tw,th=K,P@camera(x=offset),w,h
    out=fresh(out)
    write_path(out/'target.json',tk,tp,tw,th)
    fractions=[]
    with movie(out/'novel.mp4',tw,th,fps) as write,movie(out/'valid.mp4',tw,th,fps) as vis:
        for i,im in enumerate(images):
            ih,iw=im.shape[:2]
            if (ih,iw)!=(h,w):
                im=cv2.resize(im[:ih-ih%2,:iw-iw%2],(w,h),interpolation=cv2.INTER_AREA)
            raw,d=reproject(im,z[i],K,P[i],(tk,tp[i]),tw,th)
            hole=d==0
            fractions.append(float((~hole).mean()))
            vis(np.repeat(((~hole).astype('u1')*255)[:,:,None],3,axis=2))
            write(cv2.inpaint(raw,hole.astype('u1'),3,cv2.INPAINT_TELEA) if not hole.all() else raw)
    dump(out/'sequence.json',dict(source_frames=len(P),fps=fps,valid_fraction=fractions))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',type=Path,required=True)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--fps',type=float,default=15)
    p.add_argument('--stride',type=int,default=1)
    g=p.add_mutually_exclusive_group()
    g.add_argument('--offset',type=float,default=.03)
    g.add_argument('--target',type=Path)
    a=p.parse_args()
    retarget(a.scene,a.input,a.out,a.stride,a.fps,a.offset,a.target)
