"""Receding-horizon simulation policy using only measured geometry and speeds."""
import numpy as np
from .world import X,Y,V,VY,AX,YAW


def decide(observation, target, policy="mpc", alert=False):
    d, half = observation
    e, near = d[0], d[1:]
    steer = np.clip(-.032*e[Y]-.26*e[YAW],-.18,.18)
    cruise = np.clip(1.2*(target-e[V]),-4.,2.)
    if not len(near) or policy == "cruise":
        return np.array([cruise,steer])
    if policy != "mpc":
        raise ValueError("unknown policy")
    # Vectorize 9 candidate accelerations across 16 look-ahead instants.
    acc = np.array([-8.,-6.,-4.5,-3.,-2.,-1.,0.,1.5,cruise])[:,None,None]
    t = np.arange(1,17)[None,:,None]*.2
    duration = np.where(acc<0,np.minimum(t,e[V]/np.maximum(-acc,1e-6)),t)
    pos = e[X]+e[V]*duration+.5*acc*duration**2
    vel = np.maximum(0,e[V]+acc*t)
    # Only measured NPC acceleration, extrapolated for at most 1 second.
    a = near[:,AX].clip(-7,2)
    tau = np.minimum(np.minimum(t,1.),near[:,V]/np.maximum(-a,1e-6))
    other = near[:,X]+near[:,V]*t+a*tau*(t-.5*tau)
    gap = other-pos-half[0,0]-half[1:,0]
    y = near[:,Y]+near[:,VY]*np.minimum(t, np.where(half[1:,0]<1,3.2,1.45))
    intersects = (np.abs(y-e[Y]*np.exp(-t)) < half[0,1]+half[1:,1]+.22)
    front = near[:,X]>=e[X]
    desired = 2.+1.05*vel
    risk = np.where(intersects & front,np.maximum(0,desired-gap)**2,0.)
    cost = ((vel-target)**2).mean((1,2))+.15*acc[:,0,0]**2
    cost += .30*(acc[:,0,0]-e[AX])**2 + 5.*risk.max((1,2))
    cost += 2000.*((gap<.3) & intersects & front).any((1,2))
    best = float(acc[np.argmin(cost),0,0])
    if alert:
        best = min(best,-2.0)
    return np.array([best,steer])
