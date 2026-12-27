"""Paired policy trials and open-loop error with identical ego inputs."""
import hashlib
import platform
import sys
from pathlib import Path
import numpy as np
from .experiment import rollout, intervention, write_json
from .model import Response, teacher
from .world import reset, advance, SCENES, V, X


def frozen(state):
    return np.zeros((*state.shape[:-1],2))


def errors(name, seed, model):
    base = reset(name,seed)
    worlds = [base,base,base]
    selected = [i for i,r in enumerate(base.roles) if r in ("vehicle","rear","merge")]
    dist = []
    for i in range(30):
        act = (-3.0 if i>=8 else 0.,0.)
        worlds = [advance(w,act,f) for w,f in zip(worlds,(teacher,model,frozen))]
        xy = np.stack([w.data[0,selected,:2] for w in worlds])
        dist.append(np.linalg.norm(xy[1:]-xy[:1],axis=-1).mean(-1))
    return np.array(dist)


def aggregate(rows):
    n = len(rows)
    return dict(n=n,collisions=sum(r["collision"] for r in rows),
                offroad=sum(r["offroad"] for r in rows),
                mean_progress_m=float(np.mean([r["progress"] for r in rows])),
                mean_jerk_rms=float(np.mean([r["jerk_rms"] for r in rows])),
                low_ttc_episodes=sum(r["min_ttc"] is not None and r["min_ttc"]<1.5 for r in rows))


def evaluate(out, weights, seeds):
    if seeds < 1:
        raise ValueError("Need at least one seed")
    model = Response(weights)
    out = Path(out)
    raw, all_errors, demos = [], [], {}
    for scene in SCENES:
        demos[scene] = {}
        for seed in range(seeds):
            for policy in ("mpc","cruise"):
                episode = rollout(scene,seed,model,policy)
                raw.append(episode["summary"])
                if seed == 0:
                    demos[scene][policy] = episode
            all_errors.append(errors(scene,seed,model))
    table = {}
    for key in [*SCENES,"all"]:
        table[key] = {p:aggregate([r for r in raw if r["policy"]==p and
                                   (key=="all" or key==r["scene"])]) for p in ("mpc","cruise")}
    e = np.mean(all_errors,axis=0)
    fidelity = {k:{"ade":float(e[:,i].mean()), "fde":float(e[-1,i])}
                for i,k in enumerate(("learned","zero_response"))}
    run = dict(python=platform.python_version(),numpy=np.__version__,os=sys.platform,
               weights_sha256=hashlib.sha256(Path(weights).read_bytes()).hexdigest(),
               seeds=seeds,dt=.1,max_steps=100,policies=table,fidelity_3s=fidelity)
    write_json(out/"results.json",run)
    write_json(out/"trials.json",raw)
    write_json(out/"intervention.json",intervention(model))
    write_json(out/"examples.json",demos)
    from .replay import export
    export(demos,out/"replay.html")
    return run
