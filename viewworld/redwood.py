"""Benchmark Open3D's 5-frame RGB-D sample. Frames 1 and 3 are held out."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from .cameras import write_path,dump
from .media import fresh,load_rgb,movie,frames,save_rgb
from .cloud import store_scene,splat,compare


def benchmark(root,out):
    root=Path(root)
    out=fresh(out)
    K=np.array([[525.,0,319.5],[0,525.,239.5],[0,0,1.]])
    poses=np.array([np.loadtxt(root/"trajectory.log",skiprows=5*i+1,max_rows=4) for i in range(5)])
    poses=np.linalg.inv(poses[0])@poses
    images=[load_rgb(root/"color"/f"{i:05}.jpg") for i in range(5)]
    depths=np.stack([cv2.imread(str(root/"depth"/f"{i:05}.png"),cv2.IMREAD_UNCHANGED)
                     for i in range(5)]).astype('f')/1000.
    train=[0,2,4]
    anchors=[]
    for v in (70,185,295,410):
        for u in (96,246,396,546):
            if depths[0,v,u]>0:
                anchors.append([0,u,v,float(depths[0,v,u])])
    dump(out/'anchors.json',anchors)
    test=[1,3]
    with movie(out/'train.mp4',640,480,6) as add:
        for i in train:
            add(images[i])
    np.save(out/'train.npy',depths[train])
    write_path(out/'train.json',K,poses[train],640,480)
    write_path(out/'test.json',K,poses[test],640,480)
    np.savez_compressed(out/'test.npz',rgb=np.stack(images)[test],z=depths[test],K=K,c2w=poses[test])
    decoded=frames(out/'train.mp4')
    r=store_scene(out/'scene',decoded,depths[train],K,poses[train],"m",[],.05,0)
    with np.load(out/'scene/cloud.npz',allow_pickle=False) as f:
        xyz,rgb=f['xyz'],f['rgb']
    scores=[]
    for i in test:
        raw,d=splat(xyz,rgb,K,poses[i],640,480)
        scores.append(compare(raw,d,images[i],depths[i]))
        save_rgb(out/f'held_{i}.png',np.hstack([raw,images[i]]))
    avg={k:float(np.mean([s[k] for s in scores])) for k in scores[0] if k!='pixels'}
    report=dict(sample='Open3D v0.12.0 examples/test_data/RGBD',source=train,
                held_out=test,units='m',points=r['points'],scores=scores,mean=avg)
    dump(out/'metrics.json',report)
    print(report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("--out",required=True)
    a=p.parse_args()
    benchmark(a.root,a.out)
