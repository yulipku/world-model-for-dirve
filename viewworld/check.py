"""Bidirectional consistency of consecutive frames, before any inpainting."""
import argparse
from pathlib import Path
import numpy as np
from .cameras import lift,project,read_path,dump
from .media import frames


def pair(im0,im1,z0,z1,k,p,q):
    """Unproject i, sample j, return to i. Includes occlusion conflicts in depth residual."""
    h,w=z0.shape
    y,x=np.where(np.isfinite(z0)&(z0>0))
    uv=np.column_stack([x,y])
    xyz=lift(uv,z0[y,x],k,p)
    dst,z=project(xyz,k,q)
    inside=(z>0)&(dst[:,0]>=0)&(dst[:,0]<w-.5)&(dst[:,1]>=0)&(dst[:,1]<h-.5)
    ids=np.flatnonzero(inside)
    u,v=dst[ids].round().astype(int).T
    ok=(z1[v,u]>0)&np.isfinite(z1[v,u])
    ids,u,v=ids[ok],u[ok],v[ok]
    if not len(ids):
        raise ValueError('No overlap between adjacent poses')
    reference=z1[v,u]
    rel=np.abs(z[ids]-reference)/reference
    support=rel<.05
    rev=lift(dst[ids],reference,k,q)
    pix,back=project(rev,k,p)
    dist=np.linalg.norm(pix-uv[ids],axis=1)
    agree=support&(back>0)
    rgb_err=np.abs(im1[v,u].astype(float)-im0[y[ids],x[ids]]).mean(1)
    return dict(overlap=len(ids)/len(x),absrel_median=float(np.median(rel)),
        within_5pct=float(support.mean()),cycle_p95_px=float(np.percentile(dist,95)),
        rgb_mae_agree=float(rgb_err[agree].mean()) if agree.any() else None)


def check(root):
    k,poses,w,h=read_path(root/'target.json')
    depth=np.load(root/'native_depth.npy',mmap_mode='r',allow_pickle=False)
    rgb=frames(root/'rgb',len(poses))
    if len(poses)<2 or len(rgb)!=len(poses) or len(depth)!=len(poses):
        raise ValueError('Need at least two aligned frames')
    if depth.shape[1:]!=(h,w):
        import cv2
        dh,dw=depth.shape[1:]
        k[:2,2]+=.5
        k[:2]*=np.array([[dw/w],[dh/h]])
        k[:2,2]-=.5
        rgb=[cv2.resize(x,(dw,dh),interpolation=cv2.INTER_AREA) for x in rgb]
    results=[]
    for i in range(len(poses)-1):
        for a,b in [(i,i+1),(i+1,i)]:
            r=pair(rgb[a],rgb[b],depth[a],depth[b],k,poses[a],poses[b])
            results.append(dict(source=a,target=b,**r))
    dump(root/'consistency.json',results)
    print('Compared',len(results),'directed pairs. See consistency.json')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    check(p.parse_args().run)
