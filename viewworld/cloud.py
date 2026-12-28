"""Visibility-aware point fusion, z-tested splats, held-out evaluation."""
from pathlib import Path
import numpy as np
import cv2
from .cameras import lift, project, check_k, check_poses, dump, write_path
from .media import movie,save_rgb,write_ply,fresh


def sample_depth(xyz,K,P,zmap):
    uv,z=project(xyz,K,P)
    h,w=zmap.shape
    valid=(z>1e-4)&(uv[:,0]>=0)&(uv[:,1]>=0)&(uv[:,0]<w-.5)&(uv[:,1]<h-.5)
    ids=np.flatnonzero(valid)
    x,y=np.rint(uv[ids]).astype(np.int32).T
    ref=zmap[y,x]
    ok=np.isfinite(ref)&(ref>0)
    return ids[ok],z[ids[ok]],ref[ok]


def merge(images,depth,K,poses,tol=.08,voxel=0.,masks=None):
    K=check_k(K)
    poses=check_poses(poses)
    n,h,w=depth.shape
    if (n!=len(poses) or len(images)!=n or any(im.shape!=(h,w,3) for im in images)
            or not (0<tol<1) or voxel<0):
        raise ValueError("Check image/depth/pose dimensions, tolerance and voxel size")
    depth=np.where(np.isfinite(depth)&(depth>0),depth,0).astype('f')
    if masks is not None:
        if masks.shape!=depth.shape:
            raise ValueError("Expected boolean keep masks [N,H,W]")
        depth=np.where(masks,depth,0)
    points,colors,stats=[],[],[]
    for i,(im,d,P) in enumerate(zip(images,depth,poses)):
        y,x=np.where(d>0)
        xyz=lift(np.column_stack((x,y)),d[y,x],K,P)
        agree=np.zeros(len(x),np.uint8)
        violate=np.zeros_like(agree)
        seen=[]
        for j in range(max(0,i-2),min(i+3,n)):
            if j==i:
                continue
            idx,z,ref=sample_depth(xyz,K,poses[j],depth[j])
            residual=(z-ref)/ref
            # A point behind an occluder offers no evidence either way.
            agree[idx[np.abs(residual)<=tol]]+=1
            violate[idx[residual < -tol]]+=1
            seen.append(np.abs(residual))
        # Retain singly visible surfaces, reject violations of observed free space.
        keep=(agree>=violate)
        stats.append(dict(frame=i,valid=len(x),kept=int(keep.sum()),
                          supported=int(((agree>0)&keep).sum()),
                          overlap_median_absrel=float(np.median(np.concatenate(seen)))
                          if sum(map(len,seen)) else None))
        points.append(xyz[keep])
        colors.append(im[y[keep],x[keep]])
    xyz=np.concatenate(points).astype('f')
    rgb=np.concatenate(colors)
    if not len(xyz):
        raise ValueError("No valid points")
    if voxel:
        cell=np.floor(xyz/voxel).astype('i8')
        _,ids,count=np.unique(cell,axis=0,return_inverse=True,return_counts=True)
        ids=ids.ravel()
        def mean(a):
            return np.column_stack([np.bincount(ids,weights=c)/count for c in a.T])
        xyz=mean(xyz).astype('f')
        rgb=mean(rgb).round().astype('u1')
    return xyz,rgb,stats


def splat(xyz,rgb,K,P,w,h):
    # Compact bilinear point footprints and a depth gate, not optimized 3D Gaussian splatting.
    uv,z=project(xyz,K.astype('f'),P.astype('f'))
    valid=(z>1e-4)&(uv[:,0]>-1)&(uv[:,1]>-1)&(uv[:,0]<w)&(uv[:,1]<h)
    uv,z,c=uv[valid],z[valid],rgb[valid]
    ij=np.floor(uv).astype('i4')
    x,y=ij.T
    a,b=(uv-ij).T
    nearest=np.full(h*w,np.inf,dtype='f')
    taps=[]
    for u,v,weight in ((x,y,(1-a)*(1-b)),(x+1,y,a*(1-b)),(x,y+1,(1-a)*b),(x+1,y+1,a*b)):
        ii=np.flatnonzero((u>=0)&(v>=0)&(u<w)&(v<h)&(weight>.025))
        pixel=v[ii]*w+u[ii]
        np.minimum.at(nearest,pixel,z[ii])
        taps.append((ii,pixel,weight[ii]))
    num=np.zeros((3,h*w))
    den=np.zeros(h*w)
    for ii,pixel,weight in taps:
        keep=z[ii]<=nearest[pixel]*1.012
        q,weight,ids=pixel[keep],weight[keep],ii[keep]
        den+=np.bincount(q,weights=weight,minlength=h*w)
        for channel in range(3):
            num[channel]+=np.bincount(q,weights=weight*c[ids,channel],minlength=h*w)
    raw=(num/np.maximum(den,1e-7)).T.round().clip(0,255).astype('u1').reshape(h,w,3)
    zmap=np.where(den>0,nearest,0).reshape(h,w)
    return np.ascontiguousarray(raw),zmap


def compare(raw,z,gt,truth):
    if gt.shape!=raw.shape or z.shape!=truth.shape:
        raise ValueError("Reference dimensions do not match render")
    good=np.isfinite(truth)&(truth>0)
    mask=good&(z>0)
    if not mask.any():
        raise ValueError("No valid overlap with reference")
    error=np.abs(z[mask]-truth[mask])
    rel=error/truth[mask]
    mse=float(np.mean((raw[mask].astype('f')-gt[mask])**2))
    return dict(pixels=int(mask.sum()),coverage=float(mask.sum()/good.sum()),
                mae_z=float(error.mean()),absrel=float(rel.mean()),p95_rel=float(np.percentile(rel,95)),
                within_5pct=float((rel<.05).mean()),masked_psnr_db=float(10*np.log10(255**2/max(mse,1e-10))))


def store_scene(out,images,depth,K,poses,units,log,tol,voxel,masks=None):
    out=fresh(out)
    xyz,rgb,stats=merge(images,depth,K,poses,tol,voxel,masks)
    _,h,w=depth.shape
    write_path(out/'source.json',K,poses,w,h)
    write_ply(out/'scene.ply',xyz,rgb)
    np.savez_compressed(out/'cloud.npz',xyz=xyz,rgb=rgb)
    np.save(out/'depth.npy',depth)
    save_rgb(out/'first.png',images[0])
    d=depth[0]
    hi=max(1e-5,float(np.percentile(d[d>0],98))) if np.any(d>0) else 1.
    vis=cv2.applyColorMap((255*np.clip(1.-np.nan_to_num(d)/hi,0,1)).astype('u1'),cv2.COLORMAP_INFERNO)
    vis[~np.isfinite(d)|(d<=0)]=0
    save_rgb(out/'first_depth.png',vis[:,:,::-1])
    report=dict(depth_units=units,points=len(xyz),frames=len(images),tolerance=tol,
                voxel=voxel,alignment=log,consistency=stats)
    dump(out/'reconstruction.json',report)
    return report


def render(out,scene,path,fps=15,save_buffers=False,fill=True):
    from .cameras import read_path
    K,poses,w,h=read_path(path)
    with np.load(Path(scene)/'cloud.npz',allow_pickle=False) as f:
        xyz,rgb=f['xyz'],f['rgb']
    out=fresh(out)
    write_path(out/'target.json',K,poses,w,h)
    stats=[]
    with movie(out/'novel.mp4',w,h,fps) as write, movie(out/'valid.mp4',w,h,fps) as vis:
        for i,P in enumerate(poses):
            raw,z=splat(xyz,rgb,K,P,w,h)
            valid=z>0
            stats.append(float(valid.mean()))
            if save_buffers:
                save_rgb(out/f'rgb_{i:04}.png',raw)
                np.save(out/f'z_{i:04}.npy',z)
            shown=raw
            if fill and valid.any() and not valid.all():
                shown=cv2.inpaint(raw,(~valid).astype('u1'),3,cv2.INPAINT_TELEA)
            if i==0:
                save_rgb(out/'frame0.png',shown)
            write(shown)
            vis(np.repeat((valid.astype('u1')*255)[:,:,None],3,axis=2))
    report=dict(frames=len(stats),fps=fps,valid_fraction=stats,mean_coverage=float(np.mean(stats)),
                fill_display_only=fill)
    dump(out/'render.json',report)
    return report
