"""Run from repository root with python -m viewworld."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from .cameras import read_path,write_path,K_matrix,trajectory,dump
from .cloud import store_scene,render,compare,splat
from .media import frames,save_rgb
from .depth import Depth,estimate,download,anchor_scale


def reconstruct(a):
    images=frames(a.input,a.limit,a.stride)
    if not images or any(x.shape!=images[0].shape for x in images):
        raise ValueError("Need one or more same-size images")
    h,w=images[0].shape[:2]
    if bool(a.depth)!=bool(a.cameras):
        raise ValueError("Use --depth and --cameras together, or estimate both with --model")
    if a.depth:
        if a.anchors:
            raise ValueError("Use sparse anchors only in relative depth mode")
        K,poses,sw,sh=read_path(a.cameras)
        z=np.load(a.depth,allow_pickle=False)
        if z.shape!=(len(images),h,w) or len(poses)!=len(images) or (sw,sh)!=(w,h):
            raise ValueError("Supply one calibration and depth per SELECTED frame")
        units,log=a.units,[]
    else:
        # H.264/YUV420 needs even dimensions, crop only the bottom/right border.
        if w%2 or h%2:
            images=[x[:h-h%2,:w-w%2].copy() for x in images]
            h,w=images[0].shape[:2]
        if a.max_width and w>a.max_width:
            nw=a.max_width//2*2
            images=[cv2.resize(im,(nw,max(2,round(h*nw/w/2)*2)),interpolation=cv2.INTER_AREA)
                    for im in images]
            h,w=images[0].shape[:2]
        K=K_matrix(w,h,a.hfov)
        z,poses,log=estimate(images,K,Depth(a.model,a.side))
        units='relative'
        if a.anchors:
            anchors=json.loads(a.anchors.read_text(encoding="utf8"))
            z,poses,scale=anchor_scale(z,poses,anchors)
            log.append(dict(anchors=len(anchors),scale_to_m=scale))
            units='estimated_m'
    masks=np.load(a.mask,allow_pickle=False).astype(bool) if a.mask else None
    r=store_scene(a.out,images,z,K,poses,units,log,a.tol,a.voxel,masks)
    print('Fused',r['frames'],'views ->',r['points'],'points,',units)


def main():
    cv2.setNumThreads(3)
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest='cmd',required=True)
    fetch=subs.add_parser('weights')
    fetch.add_argument('--out',default='artifacts/dav2.onnx')
    build=subs.add_parser('build')
    build.add_argument('input',type=Path)
    build.add_argument('--out',required=True,type=Path)
    build.add_argument('--cameras')
    build.add_argument('--depth')
    build.add_argument('--anchors',type=Path)
    build.add_argument('--units',default='input')
    build.add_argument('--mask')
    build.add_argument('--limit',type=int,default=8)
    build.add_argument('--stride',type=int,default=1)
    build.add_argument('--max-width',type=int,default=640)
    build.add_argument('--hfov',type=float,default=62.)
    build.add_argument('--side',type=int,default=350)
    build.add_argument('--model',default='artifacts/dav2.onnx')
    build.add_argument('--tol',type=float,default=.08)
    build.add_argument('--voxel',type=float,default=0)
    path=subs.add_parser('path')
    path.add_argument('--source',type=Path,required=True)
    path.add_argument('--out',type=Path,required=True)
    path.add_argument('--count',type=int,default=45)
    path.add_argument('--span',type=float,default=.035)
    path.add_argument('--yaw',type=float,default=1.6)
    path.add_argument('--forward',type=float,default=.025)
    video=subs.add_parser('render')
    video.add_argument('--scene',type=Path,required=True)
    video.add_argument('--target',type=Path,required=True)
    video.add_argument('--fps',type=float,default=15)
    video.add_argument('--out',type=Path,required=True)
    video.add_argument('--raw',action='store_true')
    video.add_argument('--no-fill',action='store_true')
    test=subs.add_parser('score')
    test.add_argument('--scene',type=Path,required=True)
    test.add_argument('--reference',type=Path,required=True,help='NPZ with rgb, z, K, c2w')
    test.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.cmd=='weights':
        download(a.out)
        print('Verified',a.out)
    elif a.cmd=='build':
        reconstruct(a)
    elif a.cmd=='path':
        K,poses,w,h=read_path(a.source)
        a.out.parent.mkdir(exist_ok=True,parents=True)
        write_path(a.out,K,poses[0]@trajectory(a.count,a.span,a.yaw,a.forward),w,h)
    elif a.cmd=='render':
        r=render(a.out,a.scene,a.target,a.fps,a.raw,not a.no_fill)
        print('Frames',r['frames'],'mean coverage',r['mean_coverage'])
    else:
        from .cameras import check_k,check_poses
        with np.load(a.scene/'cloud.npz',allow_pickle=False) as f:
            xyz,rgb=f['xyz'],f['rgb']
        with np.load(a.reference,allow_pickle=False) as f:
            gt,z,K,P=f['rgb'],f['z'],check_k(f['K']),check_poses(f['c2w'])
        if len(gt)!=len(P) or len(z)!=len(P):
            raise ValueError("Mismatched reference set")
        rows=[compare(*splat(xyz,rgb,K,p,z.shape[2],z.shape[1]),im,d)
              for p,im,d in zip(P,gt,z)]
        summary={key:float(np.mean([r[key] for r in rows])) for key in rows[0] if key!='pixels'}
        a.out.parent.mkdir(exist_ok=True,parents=True)
        dump(a.out,dict(views=rows,mean=summary))
        print(summary)


if __name__=="__main__":
    main()
