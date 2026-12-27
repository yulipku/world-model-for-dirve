"""Single-view FlashDreams OmniDreams binding. See docs/server.md for upstream revision."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from loopwm.world import reset, advance, V, SCENES
from loopwm.model import Response, DEFAULT
from loopwm.policy import decide
from loopwm.render import project
from loopwm.experiment import write_json, frame

SIZE = (1280,704)
FPS = 30
PROMPT = "Daytime driving on a flat straight two-lane road, front camera, clear weather."


def pack(images):
    arr = np.stack([np.asarray(im.convert("RGB"),dtype=np.uint8) for im in images])
    if arr.shape[1:] != (SIZE[1], SIZE[0],3):
        raise ValueError(f"All images must be {SIZE[0]} x {SIZE[1]}")
    return np.ascontiguousarray((arr.transpose(0,3,1,2)[None,None].astype(np.float32)/127.5)-1.)


def unpack(arr):
    if (arr.ndim != 6 or arr.shape[:2] != (1,1) or arr.shape[3:] != (3,SIZE[1],SIZE[0])
            or not np.isfinite(arr).all()):
        raise ValueError("Invalid pipeline output")
    rgb = np.rint((np.clip(arr[0,0],-1,1)+1)*127.5).astype(np.uint8)
    return [Image.fromarray(x.transpose(1,2,0)) for x in rgb]


class Omni:
    def __init__(self, first, prompt):
        import torch
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Use a CUDA GPU with BF16. For CPU use --dry-run.")
        from omnidreams.config import OMNIDREAMS_PIPELINE_CONFIG
        self.torch = torch
        self.pipe = OMNIDREAMS_PIPELINE_CONFIG.setup().to("cuda").eval()
        self.dtype = self.pipe.diffusion_model.transformer.config.dtype
        with torch.inference_mode():
            self.cache = self.pipe.initialize_cache(text=[[prompt]],image=self.tensor([first]))

    def tensor(self, images):
        return self.torch.from_numpy(pack(images)).to(device="cuda",dtype=self.dtype)

    def length(self, k):
        return self.pipe.get_num_output_frames(k)

    def render(self, k, controls):
        with self.torch.inference_mode():
            result = self.pipe.generate(k,self.cache,input=self.tensor(controls))
            self.pipe.finalize(k,self.cache)
            return unpack(result.float().cpu().numpy())


class DryRun:
    """Protocol test only. Echoes control buffers, never synthesizes RGB."""
    def length(self,k):
        return 5 if k==0 else 8

    def render(self,k,controls):
        return unpack(pack(controls))


def stream(out, renderer, scene, seed, chunks, model, vision=None, feedback=False):
    if chunks < 1 or (feedback and vision is None):
        raise ValueError("Need positive chunks and a vision model for feedback")
    out = Path(out)
    out.mkdir(exist_ok=True,parents=True)
    if any(out.iterdir()):
        raise FileExistsError("Choose an empty output directory")
    w = reset(scene,seed)
    history, events = [], []
    alert, terminal = False, False
    first = True
    for k in range(chunks):
        n = renderer.length(k)
        # Actions depend only on the previous completed chunk and current state.
        action = decide(w.observation(),w.desired[0],alert=alert)
        controls = []
        for _ in range(n):
            if not first and not terminal:
                w = advance(w,action,model,dt=1/FPS)
            snapshot = frame(w,None if first or terminal else action)
            first = False
            if not terminal:
                history.append(snapshot)
                terminal = bool(snapshot["collision"] or snapshot["offroad"])
            controls.append(project(w.data[0],w.roles,w.half))
        frames = renderer.render(k,controls)
        if len(frames)!=n:
            raise ValueError("Model returned the wrong frame count")
        offset = sum(e["frames"] for e in events)
        valid = len(history)-offset
        for j,im in enumerate(frames[:valid]):
            im.save(out/f"{offset+j:06}.png")
        controls[valid-1].save(out/f"control_{k:04}.png")
        label = vision(frames[valid-1],w.data[0,0,V]) if vision else "DISABLED"
        events.append(dict(chunk=k,frames=valid,padding=n-valid,applied_alert=alert,
                           next_label=label,command=action.tolist()))
        alert = bool(feedback and label=="CAUTION")
        if terminal:
            break
    result = dict(renderer=type(renderer).__name__,scene=scene,seed=seed,fps=FPS,feedback=feedback,
                  chunks=events,frames=history)
    write_json(out/"stream.json",result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene",choices=SCENES,default="brake")
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--chunks",type=int,default=8)
    p.add_argument("--out",required=True)
    p.add_argument("--weights",type=Path,default=DEFAULT)
    p.add_argument("--first",type=Path,help="Aligned RGB image, 1280x704")
    p.add_argument("--prompt",default=PROMPT)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--vlm",type=Path,help="Local Qwen3-VL-2B-Instruct directory")
    p.add_argument("--feedback",action="store_true")
    a = p.parse_args()
    if a.feedback and not a.vlm:
        p.error("--feedback requires --vlm")
    if a.dry_run:
        renderer = DryRun()
    else:
        if a.first is None:
            p.error("Supply --first or select --dry-run explicitly")
        im = Image.open(a.first).convert("RGB")
        if im.size!=SIZE:
            p.error("First frame must match 1280 x 704")
        renderer = Omni(im,a.prompt)
    vision = None
    if a.vlm:
        from .vision import Vision
        vision = Vision(a.vlm)
    r = stream(a.out,renderer,a.scene,a.seed,a.chunks,Response(a.weights),vision,a.feedback)
    print(r["renderer"],len(r["frames"]),"frames",len(r["chunks"]),"chunks")


if __name__ == "__main__":
    main()
