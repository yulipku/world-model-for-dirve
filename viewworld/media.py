from contextlib import contextmanager
from pathlib import Path
import cv2
import numpy as np


def fresh(out):
    out=Path(out)
    out.mkdir(exist_ok=True,parents=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {out}")
    return out


def load_rgb(path):
    bgr=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Unreadable RGB file: {path}")
    return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)


def save_rgb(path,rgb):
    ok,data=cv2.imencode('.png',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
    if not ok:
        raise IOError("PNG encode failed")
    data.tofile(path)


def frames(path,limit=12,stride=1):
    if limit<1 or stride<1:
        raise ValueError("Need positive frame count and stride")
    p=Path(path)
    if p.is_dir():
        files=sorted(f for f in p.iterdir() if f.suffix.lower() in ('.png','.jpg','.jpeg'))
        return [load_rgb(f) for f in files[::stride][:limit]]
    if p.suffix.lower() in ('.jpg','.png','.jpeg','.bmp','.webp'):
        return [load_rgb(p)]
    cap=cv2.VideoCapture(str(p))
    images=[]
    try:
        for i in range((limit-1)*stride+1):
            ok,bgr=cap.read()
            if not ok:
                break
            if i%stride==0:
                images.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not images:
        raise ValueError(f"No decodable frames from {path}")
    return images


@contextmanager
def movie(path,w,h,fps):
    import imageio_ffmpeg
    if w%2 or h%2 or not 0<fps<=120:
        raise ValueError("H.264 requires even dimensions and positive fps <= 120")
    writer=imageio_ffmpeg.write_frames(str(path),(w,h),fps=float(fps),codec="libx264",
            pix_fmt_in="rgb24",pix_fmt_out="yuv420p",macro_block_size=1,
            output_params=['-crf','16','-movflags','+faststart'],quality=None,ffmpeg_log_level="error")
    writer.send(None)
    try:
        yield lambda img: writer.send(np.ascontiguousarray(img).tobytes())
    finally:
        writer.close()


def write_ply(path,xyz,rgb):
    a=np.empty(len(xyz),dtype=[('point','<f4',(3,)),('rgb','u1',(3,))])
    a['point']=xyz
    a['rgb']=rgb
    header=('ply\nformat binary_little_endian 1.0\nelement vertex '+str(len(xyz))+
            '\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\n'
            'property uchar green\nproperty uchar blue\nend_header\n')
    with Path(path).open('wb') as f:
        f.write(header.encode('ascii'))
        a.tofile(f)
