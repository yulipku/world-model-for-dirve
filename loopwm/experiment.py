"""Repeatable rollouts and explicit interventions."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .world import reset, advance, contacts, forward_gap, X, V, Y, AX, DT
from .policy import decide


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2), encoding="utf-8")


def finite(x):
    return round(float(x),5) if np.isfinite(x) else None


def frame(w, action=None):
    hit, off = contacts(w)
    gap, ttc = forward_gap(w)
    return dict(t=round(w.t,6), state=w.data[0].round(6).tolist(),
                action=None if action is None else np.round(action,6).tolist(),
                collision=[int(i+1) for i in np.flatnonzero(hit[0])],
                offroad=bool(off[0]), gap=finite(gap[0]), ttc=finite(ttc[0]))


def rollout(name, seed, model, policy="mpc", steps=100, controller=None):
    w = reset(name,seed)
    if steps < 1:
        raise ValueError("steps must be positive")
    target = w.desired[0]
    frames = [frame(w)]
    for _ in range(steps):
        obs = w.observation()
        action = controller(obs,target) if controller else decide(obs,target,policy)
        w = advance(w,action,model)
        f = frame(w,action)
        frames.append(f)
        if f["collision"] or f["offroad"]:
            break
    a = np.array([f["state"][0][AX] for f in frames])
    ttc = [f["ttc"] for f in frames if f["ttc"] is not None]
    summary = dict(scene=name,seed=seed,policy=policy,seconds=frames[-1]["t"],
                   collision=bool(f["collision"]),offroad=f["offroad"],
                   progress=finite(w.data[0,0,X]),min_ttc=min(ttc,default=None),
                   jerk_rms=finite(np.sqrt(np.mean((np.diff(a)/DT)**2))),
                   final_speed=finite(w.data[0,0,V]))
    return dict(summary=summary,roles=w.roles,half=w.half.tolist(),frames=frames)


def intervention(model, seed=0):
    w = reset("clear",seed).branch(2)
    idx = w.roles.index("rear")
    actions = np.array([[0.,0.],[-4.,0.]])
    records = []
    for _ in range(30):
        w = advance(w,actions,model)
        records.append(dict(t=round(w.t,2),x=w.data[:,0,X].tolist(),
                            rear_speed=w.data[:,idx,V].tolist()))
    return dict(branches=["coast","brake"],ego_delta_x=float(w.data[0,0,X]-w.data[1,0,X]),
                rear_delta_v=float(w.data[0,idx,V]-w.data[1,idx,V]),trace=records)
