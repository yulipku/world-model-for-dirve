"""A small original 3-D street for an offline, asset-free novel-view experiment.

Analytic plane depths for a hard-surface scene are rendered only to form input and
held-out samples. The output movie is rendered from captured points, never this mesh.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import cv2
from .cameras import camera,project,K_matrix,write_path,dump
from .media import movie,frames,fresh,save_rgb
from .cloud import store_scene,render,compare,splat


def city():
    faces=[]
    rng=np.random.default_rng(218)
    def face(a,b,c,d,col):
        faces.append((np.asarray([a,b,c,d],dtype=float),np.array(col,float)))
    def flat(x0,x1,z0,z1,y,col):
        face((x0,y,z0),(x1,y,z0),(x1,y,z1),(x0,y,z1),col)
    def front(x0,x1,base,ht,z,col):
        face((x0,-base,z),(x1,-base,z),(x1,-base-ht,z),(x0,-base-ht,z),col)
    def side(x,z0,z1,base,ht,col):
        face((x,-base,z0),(x,-base,z1),(x,-base-ht,z1),(x,-base-ht,z0),col)
    def box(x,z,w,d,base,h,col):
        c=np.array(col,float)
        l,r=x-w/2,x+w/2
        f,b=z-d/2,z+d/2
        front(l,r,base,h,f,c*.84)
        side(l,f,b,base,h,c*1.06)
        side(r,f,b,base,h,c*.71)
        flat(l,r,f,b,-base-h,np.minimum(c*1.14,255))
        flat(l,r,f,b,-base,c*.61)
    # Keep the near ground corners in front of the most oblique test camera.
    flat(-8,8,1.21,135,0,(69,81,97))
    for i in range(21):
        flat(-.065,.065,2+5*i,4.6+5*i,-.009,(250,202,76))
    for s in (-1,1):
        flat(s*4.79,s*4.91,1.25,105,-.012,(236,234,216))
        flat(s*2.33,s*2.39,1.25,105,-.008,(249,247,219))
        box(s*7.25,49,4,94,0,.18,(203,191,173))
        for j in range(14):
            box(s*5.32,3.2+j*4,.16,3.91,.16,.065,(245,225,199))
    for i in range(15):
        flat(-5.05+i*.7,-4.7+i*.7,16,18.8,-.012,(230,227,209))
    # Receding blocks, glazed openings, parapets and storefront sunshades.
    palette=[(225,147,104),(240,202,152),(114,171,173),(231,182,133),(226,218,182)]
    for s in (-1,1):
        for b in range(8):
            z=3.9+9.3*b
            x=7.35+rng.uniform(-.4,.4)
            height=int(rng.integers(3,7))
            if b==0:
                height=3
            box(s*(x+2.2),z+4.45,4.4,8.9,.18,height*2.65,palette[(b+2*s)%5])
            box(s*(x+2.2),z+4.45,4.65,9.1,height*2.65+.18,.27,(254,232,180))
            for j in range(height):
                for i in range(4):
                    u=z+.55+2.12*i
                    v=j*2.65+.94
                    side(s*(x-.05),u-.11,u+1.50,v-.13,1.80,(236,212,177))
                    side(s*(x-.08),u,u+1.39,v,1.58,(38,67+int(rng.integers(0,35)),88))
                    side(s*(x-.09),u,u+1.39,v+1.13,.12,(129,156,172))
                    side(s*(x-.10),u+.65,u+.74,v,1.58,(185,177,164))
                    if j and b<3:
                        box(s*(x-.22),u+.69,.48,1.61,v-.14,.13,(233,220,193))
            box(s*(x-.48),z+4.35,1.28,8.55,2.60,.31,
                (216,74,42) if b%2 else (26,118,119))
            for i in range(8):
                side(s*(x-1.14),z+.19+i*1.06,z+.68+i*1.06,2.62,.29,(255,229,176))
    # Distant skyline.
    for i in range(20):
        box(-53+i*5.6,rng.uniform(82,110),5,6,0,rng.uniform(12,37),(133,163,180))
    for s in (-1,1):
        for j in range(5):
            z=7.5+12*j+(2 if s==-1 else 0)
            x=s*5.72
            box(x,z,.13,.15,.18,5.3,(52,74,87))
            box(x-s*.70,z,1.5,.14,5.35,.12,(52,74,87))
            box(x-s*1.26,z,.64,.30,5.16,.22,(249,231,160))
            box(x,z,.33,.34,.18,.56,(58,80,84))
            box(s*6.18,z+3.5,.31,.36,.18,3.1,(105,71,61))
            for dx,dz,b,w,d,h in [(0,0,2.3,1.95,2.25,1.72),(.2,.3,3.55,1.6,1.65,1.48),
                                 (-.32,-.2,4.3,1.04,1.45,.97)]:
                box(s*6.18+dx,z+3.55+dz,w,d,b,h,(56+14*j,139+9*j,92))
    for i,(x,z,col) in enumerate([(1.16,10.6,(248,156,47)),(-3.63,13.,(81,154,173)),
                                  (3.59,23.,(201,77,49)),(-1.44,29.,(229,225,199))]):
        box(x,z,2.16,4.48,.001,.006,(39,48,60))
        for s in (-1,1):
            for v in (-1,1):
                box(x+s*.78,z+v*1.22,.36,.72,.05,.60,(36,45,53))
                box(x+s*.965,z+v*1.22,.025,.39,.16,.34,(135,146,146))
        box(x,z,1.89,3.96,.33,.66,col)
        box(x,z+.22,1.61,2.44,.99,.61,(42,80,102))
        box(x,z+.22,1.68,2.56,1.59,.10,col)
        for s in (-1,1):
            box(x+s*.6,z-1.99,.51,.056,.75,.16,(240,51,40))
            box(x+s*.78,z-.17,.07,.095,.99,.63,col)
        box(x,z-2.01,.52,.02,.51,.18,(241,236,211))
        box(x,z-2.015,1.83,.08,.35,.12,(46,59,76))
    return faces


def capture(faces,P,K,w,h):
    f=K[0,0]
    # Every visible point is a true ray / planar surface intersection.
    background=np.linspace((69,155,197),(244,229,194),h//2)
    sky=np.vstack([background,np.tile(background[-1],(h-h//2,1))])
    img=np.repeat(sky[:,None,:],w,axis=1)
    depth=np.full((h,w),160.,dtype='f')
    for verts,col in faces:
        uv,z=project(verts,K,P)
        if z.min()<.04:
            continue
        l,t=np.maximum(np.floor(uv.min(0)).astype(int),0)
        r,b=np.minimum(np.ceil(uv.max(0)).astype(int)+1,[w,h])
        if l>=r or t>=b:
            continue
        mask=np.zeros((b-t,r-l),np.uint8)
        cv2.fillConvexPoly(mask,((uv-[l,t])*256).round().astype('i4'),1,shift=8)
        i,j=np.where(mask)
        if len(i)==0:
            continue
        n=np.cross(verts[1]-verts[0],verts[3]-verts[0])
        delta=np.dot(n,verts[0]-P[:3,3])
        if abs(delta)<1e-6:
            continue
        v=(n@P[:3,:3])/delta
        x,y=j+l,i+t
        iz=v[0]*(x-K[0,2])/f+v[1]*(y-K[1,2])/f+v[2]
        dist=1./np.maximum(iz,.00001)
        good=(dist<depth[y,x])&(dist>=z.min()*.95)&(dist<=z.max()*1.07)
        x,y,dist=x[good],y[good],dist[good]
        depth[y,x]=dist
        # Restrained distance haze and projected breaks in direct sunlight.
        haze=(1-np.exp(-dist/100))[:,None]
        rx=(x-K[0,2])*dist/f
        wx=rx*P[0,0]+dist*P[0,2]+P[0,3]
        wz=rx*P[2,0]+dist*P[2,2]+P[2,3]
        shade=1.-.19*((wx<-.65)&(((wz+wx*.48)%13)<6)&(col[0]<210))
        img[y,x]=col[None]*shade[:,None]*(1-haze)+np.array([196,211,215])*haze
    return img.clip(0,255).round().astype('u1'),depth


def demo(out,n=49,w=640):
    out=fresh(out)
    h=2*round(w*9/32)
    K=K_matrix(w,h,76.)
    faces=city()
    # Training photos at three lateral positions. All target poses are novel.
    poses=np.array([camera(x,-1.62,0) for x in (-.75,0,.75)])
    ins=[capture(faces,p,K,w,h) for p in poses]
    with movie(out/'input.mp4',w,h,6) as add:
        for im,d in ins:
            add(im)
    save_rgb(out/'photo.png',ins[1][0])
    dep=np.stack([d for _,d in ins])
    np.save(out/'z.npy',dep)
    write_path(out/'source.json',K,poses,w,h)
    scene=out/'scene'
    store_scene(scene,frames(out/'input.mp4'),dep,K,poses,'m',[],.04,0)
    target=np.array([camera(.82*np.sin(t),-1.55-.11*np.cos(t),
                            .42-.34*np.cos(t),-3.2*np.sin(t),0)
                     for t in np.linspace(0,2*np.pi,n)])
    write_path(out/'path.json',K,target,w,h)
    stats=render(out/'video',scene,out/'path.json',16)
    rows=[]
    with np.load(scene/'cloud.npz') as cloud:
        xyz,rgb=cloud['xyz'],cloud['rgb']
    for i in [n//8,n//4,n//2,3*n//4]:
        gt,z=capture(faces,target[i],K,w,h)
        raw,d=splat(xyz,rgb,K,target[i],w,h)
        rows.append(compare(raw,d,gt,z))
        if i==n//4:
            save_rgb(out/'reference.png',gt)
            save_rgb(out/'prediction.png',raw)
    avg={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='pixels'}
    result=dict(points=len(xyz),width=w,height=h,frames=n,coverage=stats['mean_coverage'],
                held_out=rows,mean=avg)
    dump(out/'metrics.json',result)
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True)
    p.add_argument('--frames',type=int,default=49)
    p.add_argument('--width',type=int,default=640)
    args=p.parse_args()
    if args.frames<8 or args.width<160 or args.width%2:
        p.error("Choose at least 8 frames and an even width >= 160")
    demo(args.out,args.frames,args.width)
