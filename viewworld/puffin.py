"""Custom input image and C2W trajectory -> Puffin-World's native RGB-D generation.

The upstream code and checkpoints are external. Pin the version in docs/novel-view.md.
The input is NOT passed through text-to-image. Only the supplied RGB is the anchor.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace
import os
import sys
import math
import cv2
import numpy as np
from .cameras import read_path,write_path,dump
from .media import load_rgb,save_rgb,fresh,movie

UPSTREAM='c6d9ae5e63bc79d5d01554235b7c1d3772c327c8'


def prepare(img,K,poses,w,h,res=640):
    if img.shape!=(h,w,3):
        raise ValueError("The path resolution must match the first image")
    if len(poses)<8 or (len(poses)-1)%7:
        raise ValueError("Use 8, 15, 22, ... frames (one shared frame between chunks)")
    crop=min(w,h)
    x,y=(w-crop)//2,(h-crop)//2
    im=cv2.resize(img[y:y+crop,x:x+crop],(res,res),interpolation=cv2.INTER_CUBIC)
    k=K.copy()
    k[:2,2]-=[x,y]
    k[:2,2]+=.5
    k[:2]*=res/crop  # Upstream treats the optical center as res / 2.
    c2w=np.linalg.inv(poses[0])@poses
    return im,k,c2w


def decode_depth(d):
    if hasattr(d,'detach'):
        d=d.detach().float().cpu().numpy()
    d=np.asarray(d,dtype='f').squeeze()
    if d.ndim!=2 or not (np.isfinite(d)&(d>0)).any():
        raise ValueError('No valid predicted z values')
    return np.where(np.isfinite(d)&(d>0),d,0.)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image',required=True,type=Path)
    p.add_argument('--target',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--upstream',type=Path,help='Puffin-World subdirectory')
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--variant',choices=['Pro','Base'],default='Pro')
    p.add_argument('--roll',type=float,default=0.,help='radians')
    p.add_argument('--pitch',type=float,default=0.,help='radians')
    p.add_argument('--steps',type=int,default=50)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--fps',type=int,default=6)
    p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args()
    if not a.prepare_only and (not a.checkpoint or not a.upstream):
        p.error('Real inference requires --checkpoint and --upstream')
    im,K,P=prepare(load_rgb(a.image),*read_path(a.target))
    out=fresh(a.out.resolve())
    anchor=[a.roll,a.pitch,2*math.atan(320/K[1,1]),0.]
    # JSON uses integer pixel centers (OpenCV); upstream uses edge-origin convention.
    K_cv=K.copy()
    K_cv[:2,2]-=.5
    write_path(out/'target.json',K_cv,P,640,640)
    save_rgb(out/'anchor.png',im)
    ns=SimpleNamespace(num_views=8,chunk=(len(P)-1)//7,cfg_scale=2.,height=640,width=640,
                       num_steps=a.steps,seed=a.seed)
    dump(out/'request.json',dict(backend='Puffin-World',revision=UPSTREAM,variant=a.variant,
                                mode='prepare' if a.prepare_only else 'inference',
                                anchor=anchor,intrinsic_edge_origin=K.tolist(),**vars(ns)))
    if a.prepare_only:
        print('Prepared an image and pose request only. No model inference.')
        return
    checkpoint=a.checkpoint.resolve(strict=True)
    repo=a.upstream.resolve(strict=True)
    sys.path.insert(0,str(repo))
    os.chdir(repo)
    import torch
    from scripts.demo import freeview_world_exp as engine
    from scripts.demo.world_modeling import MODEL_REGISTRY
    from scripts.evaluation.modules import export_reconstruction_glb
    key={'Pro':'Puffin-World','Base':'Puffin-World-7B'}[a.variant]
    config=MODEL_REGISTRY[key]['config']
    model=engine.build_model(str(repo/config),str(checkpoint),'cuda',geometry='on')
    torch.manual_seed(a.seed)
    pixel=torch.from_numpy(im.copy()).permute(2,0,1).float()/127.5-1.
    poses=[np.array2string(q,precision=10) for q in P]
    intrinsics=[np.array2string(K,precision=10)]*len(P)
    result=engine.run_i2i(model,pixel,poses,intrinsics,' '.join(map(str,anchor)),ns)
    generated=[pixel]+[x.detach().float().cpu() for x in result['gen_images_tensor'][0]]
    depths=result['depth_samples'][0]
    if len(generated)!=len(P) or len(depths)!=len(P):
        raise RuntimeError("Unexpected RGB-D output count. Check upstream version and checkpoint.")
    rgb_dir=fresh(out/'rgb')
    z=np.stack([decode_depth(d) for d in depths])
    np.save(out/'native_depth.npy',z)
    with movie(out/'generated.mp4',640,640,a.fps) as add:
        for i,tensor in enumerate(generated):
            if tensor.shape!=(3,640,640) or not torch.isfinite(tensor).all():
                raise RuntimeError("Invalid output image")
            img=(tensor.permute(1,2,0).numpy()*127.5+127.5).round().clip(0,255).astype('u1')
            save_rgb(rgb_dir/f'{i:04}.png',img)
            add(img)
    # Native depths may have a different spatial resolution. Defer geometry conventions
    # and per-scene alignment to the official exporter rather than claim metric depth.
    export_reconstruction_glb(generated,depths,poses,intrinsics,str(out/'generated.glb'))
    if not (out/'generated.glb').is_file():
        raise RuntimeError("No reconstruction produced by upstream exporter")
    print('Generated',len(P),'frames and exported native depth and GLB.')


if __name__=='__main__':
    main()
