"""Produce one novel-view video directly from an RGB image or video."""
import argparse
import subprocess
import sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--weights',type=Path,default=Path('artifacts/dav2.onnx'))
    p.add_argument('--hfov',default=62.,type=float)
    p.add_argument('--frames',type=int,default=50)
    p.add_argument('--limit',type=int,default=8)
    p.add_argument('--stride',type=int,default=1)
    p.add_argument('--fps',type=float,default=16.)
    p.add_argument('--target',type=Path)
    p.add_argument('--timed',action='store_true',help='Preserve one output per selected input time')
    p.add_argument('--span',type=float,default=.035)
    p.add_argument('--yaw',type=float,default=1.6)
    p.add_argument('--forward',type=float,default=.025)
    a=p.parse_args()
    if not a.weights.is_file():
        p.error('Missing ONNX. Run python -m viewworld weights or set --weights.')
    if a.out.exists() and any(a.out.iterdir()):
        p.error('Use a fresh output folder')
    def run(module,*args):
        subprocess.run([sys.executable,'-m',module,*map(str,args)],check=True)
    scene=a.out/'scene'
    run('viewworld','build',a.input,'--model',a.weights,'--out',scene,'--hfov',a.hfov,
        '--limit',a.limit,'--stride',a.stride)
    if a.timed:
        path_args=['--target',a.target] if a.target else ['--offset',a.span]
        run('viewworld.sequence','--scene',scene,'--input',a.input,'--stride',a.stride,
            '--fps',a.fps,'--out',a.out/'video',*path_args)
    else:
        path=a.target or a.out/'path.json'
        if not a.target:
            run('viewworld','path','--source',scene/'source.json','--count',a.frames,'--out',path,
                '--span',a.span,'--yaw',a.yaw,'--forward',a.forward)
        run('viewworld','render','--scene',scene,'--target',path,'--fps',a.fps,'--out',a.out/'video')
    print('Video:',a.out/'video/novel.mp4')


if __name__=='__main__':
    main()
