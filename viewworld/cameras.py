"""OpenCV coordinates: x right, y down, z forward. Poses map camera to world."""
import json
from pathlib import Path
import math
import numpy as np


def K_matrix(w,h,fov=62):
    if not 1 < fov < 175:
        raise ValueError("Horizontal FOV must be between 1 and 175 degrees")
    f = .5*w/math.tan(math.radians(fov)/2)
    return np.array([[f,0,(w-1)*.5],[0,f,(h-1)*.5],[0,0,1.]],float)


def camera(x=0.,y=0.,z=0.,yaw=0.,pitch=0.):
    a,b=np.radians([yaw,pitch])
    ca,cb,sa,sb=math.cos(a),math.cos(b),math.sin(a),math.sin(b)
    return np.array([[ca,sa*sb,sa*cb,x],[0,cb,-sb,y],[-sa,ca*sb,ca*cb,z],[0,0,0,1]])


def check_poses(poses):
    p=np.asarray(poses,dtype=np.float64)
    if p.ndim!=3 or p.shape[1:]!=(4,4) or not len(p) or not np.isfinite(p).all():
        raise ValueError("Need a finite [N,4,4] array of camera-to-world poses")
    r=p[:,:3,:3]
    if not (np.allclose(p[:,3],[0,0,0,1],atol=1e-6)
            and np.allclose(np.linalg.det(r),1.,atol=1e-4)
            and np.allclose(r.transpose(0,2,1)@r,np.eye(3),atol=1e-4)):
        raise ValueError("Expected rigid right-handed c2w, without scale or reflection")
    return p


def check_k(K):
    k=np.asarray(K,dtype=float)
    if (k.shape!=(3,3) or not np.isfinite(k).all() or min(k[0,0],k[1,1])<=0
            or not np.allclose(k[2],[0,0,1]) or abs(k[0,1])+abs(k[1,0])>1e-6):
        raise ValueError("Need a pinhole K in pixels without skew")
    return k


def trajectory(n,span,yaw,forward=0.):
    if n<2:
        raise ValueError("Need at least 2 frames")
    # A closed path in camera-0 coordinates. Local +x moves the camera right.
    t=np.linspace(0,2*math.pi,n)
    return np.array([camera(span*math.sin(a),0,forward*(1-math.cos(a))*.5,
                            -yaw*math.sin(a)) for a in t])


def dump(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")


def write_path(path,K,poses,w,h):
    dump(path,dict(width=w,height=h,K=check_k(K).tolist(),c2w=check_poses(poses).tolist()))


def read_path(path):
    d=json.loads(Path(path).read_text(encoding="utf8"))
    w,h=int(d['width']),int(d['height'])
    if w<2 or h<2 or w*h>16000000:
        raise ValueError("Invalid image size")
    return check_k(d['K']),check_poses(d['c2w']),w,h


def lift(uv,z,K,P):
    p=(uv-K[:2,2])/np.array([K[0,0],K[1,1]])
    xyz=np.column_stack((p*z[:,None],z))
    return xyz@P[:3,:3].T+P[:3,3]


def project(xyz,K,P):
    cam=(xyz-P[:3,3])@P[:3,:3]
    z=cam[:,2]
    uv=cam[:,:2]/np.maximum(z[:,None],1e-7)
    return uv*np.array([K[0,0],K[1,1]])+K[:2,2],z
