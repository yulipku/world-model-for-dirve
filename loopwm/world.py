"""Parallel what-if branches of a traffic scene. SI units, x forward, y left."""
from __future__ import annotations
from dataclasses import dataclass, replace
import json
from pathlib import Path
import numpy as np

SCENES = json.loads((Path(__file__).resolve().parents[1]/"configs/scenarios.json").read_text("utf-8"))
X, Y, V, VY, AX, YAW = range(6)
LOWER, UPPER = -1.8, 5.4
DT = .1


@dataclass(frozen=True)
class World:
    # data[branch, actor (ego first), (x,y,ego speed or NPC vx,vy,ax,heading)]
    data: np.ndarray
    roles: tuple
    desired: np.ndarray
    lanes: np.ndarray
    half: np.ndarray
    event: float
    t: float = 0.

    def branch(self, n):
        if len(self.data) != 1:
            raise ValueError("branch expects a single world")
        return replace(self, data=np.repeat(self.data, n, axis=0))

    def observation(self):
        # No future event time, route goal, hidden target speed or actor intention.
        return self.data[0].copy(), self.half.copy()


def reset(name, seed=0):
    cfg = SCENES[name]
    rng = np.random.default_rng(seed)
    v0 = cfg["v"] + rng.uniform(-.7,.7)
    rows = [[0., cfg["y"], v0, 0., 0., 0.]]
    roles, desired, lanes, half = ["ego"], [v0], [0.], [[2.25,.91]]
    for role,x,y,v,goal in cfg["actors"]:
        walking = role == "walker"
        rows.append([x + rng.uniform(-2,2), y, float(v), 1.6 if walking else 0., 0., 0.])
        roles.append(role)
        desired.append(goal)
        lanes.append(y)
        half.append([.35,.35] if walking else [2.25,.91])
    return World(np.array([rows]),tuple(roles),np.array(desired),np.array(lanes),
                 np.array(half),float(rng.uniform(.55,1.15)))


def contacts(world):
    """Ego vs all other oriented rectangles using the separating axis theorem."""
    d = world.data
    a, b = d[:,0:1,YAW], d[:,1:,YAW]
    dx = d[:,1:,X]-d[:,0:1,X]
    dy = d[:,1:,Y]-d[:,0:1,Y]
    hit = np.ones_like(dx, dtype=bool)
    ha, hb = world.half[0], world.half[1:]
    for theta in (a,a+np.pi/2,b,b+np.pi/2):
        distance = np.abs(dx*np.cos(theta)+dy*np.sin(theta))
        ra = ha[0]*np.abs(np.cos(a-theta))+ha[1]*np.abs(np.sin(a-theta))
        rb = hb[:,0]*np.abs(np.cos(b-theta))+hb[:,1]*np.abs(np.sin(b-theta))
        hit &= distance <= ra+rb
    edge = ha[0]*np.abs(np.sin(a[:,0]))+ha[1]*np.abs(np.cos(a[:,0]))
    return hit, (d[:,0,Y]-edge < LOWER) | (d[:,0,Y]+edge > UPPER)


def forward_gap(w):
    d = w.data
    dx = d[:,1:,X]-d[:,:1,X]
    gap = dx-w.half[0,0]-w.half[1:,0]
    aligned = np.abs(d[:,1:,Y]-d[:,:1,Y]) <= w.half[0,1]+w.half[1:,1]
    front = (dx>=0) & aligned
    dv = d[:,:1,V]*np.cos(d[:,:1,YAW])-d[:,1:,V]
    ttc = np.where(front & (dv>1e-4), np.maximum(0,gap)/np.maximum(dv,1e-4), np.inf)
    return np.min(np.where(front,gap,np.inf),axis=1), np.min(ttc,axis=1)


def advance(w, action, model, dt=DT):
    """Simultaneous transitions: the ego and NPCs observe the same pre-step state."""
    if not 0 < dt <= .25:
        raise ValueError("Invalid time interval")
    old = w.data
    cmd = np.broadcast_to(np.asarray(action, float), (len(old),2))
    if not np.isfinite(cmd).all():
        raise ValueError("Nonfinite action")
    d = old.copy()
    ego = old[:,0]
    ax = cmd[:,0].clip(-8, 3)
    steer = cmd[:,1].clip(-.35, .35)
    speed = (ego[:,V]+ax*dt).clip(0,36)
    vm = .5*(speed+ego[:,V])
    rate = vm*np.tan(steer)/2.75
    heading = ego[:,YAW]+dt*rate*.5
    d[:,0,X] += vm*np.cos(heading)*dt
    d[:,0,Y] += vm*np.sin(heading)*dt
    d[:,0,V] = speed
    d[:,0,VY] = vm*np.sin(heading)
    d[:,0,AX] = (speed-ego[:,V])/dt
    d[:,0,YAW] += dt*rate

    # For every NPC, find the nearest overlapping lane corridor, including ego.
    npc = old[:,1:]
    dx = old[:,None,:,X]-npc[:,:,None,X]
    dy = old[:,None,:,Y]-npc[:,:,None,Y]
    same = np.abs(dy) < (w.half[1:,None,1]+w.half[None,:,1]+.25)
    gaps = dx-w.half[1:,None,0]-w.half[None,:,0]
    masked = np.where((dx>0) & same,gaps,125.)
    leader = masked.argmin(-1)
    gap = masked.min(-1)
    dv = npc[:,:,V]-np.take_along_axis(old[:,:,V],leader,axis=1)
    lanes = np.where((np.array(w.roles[1:])=="merge") & (w.t+1e-9>=w.event),0.,w.lanes[1:])
    s = np.stack([npc[:,:,V],np.broadcast_to(w.desired[1:],gap.shape),gap,
                  np.where(gap<125,dv,0),lanes-npc[:,:,Y],npc[:,:,VY],npc[:,:,AX]],-1)
    resp = model(s)
    ax, ay = resp[...,0].copy(), resp[...,1].copy()
    for i,role in enumerate(w.roles[1:]):
        if role in ("parked","walker"):
            ax[:,i] = ay[:,i] = 0.
        elif role=="brake" and w.t+1e-9>=w.event:
            ax[:,i] = -5.6 if w.t < w.event+2.4 else 0.
    v = (npc[:,:,V]+ax*dt).clip(0,36)
    vy = (npc[:,:,VY]+ay*dt).clip(-2.4,2.4)
    d[:,1:,X] += (v+npc[:,:,V])*.5*dt
    d[:,1:,Y] += (vy+npc[:,:,VY])*.5*dt
    d[:,1:,V] = v
    d[:,1:,VY] = vy
    d[:,1:,AX] = (v-npc[:,:,V])/dt
    d[:,1:,YAW] = np.where(v>1,np.arctan2(vy,v),0)
    if not np.isfinite(d).all():
        raise ValueError("Nonfinite world")
    return replace(w,data=d,t=w.t+dt)
