"""Probe the stopped-vehicle scenario under injected observation-to-action delay."""
from collections import deque
from dataclasses import replace
import argparse
import csv
from pathlib import Path
from .world import advance, reset, contacts, DT, X
from .model import Response, DEFAULT
from .policy import decide


def probe(model, gap, delay, seed=0):
    if gap <= 0 or delay < 0:
        raise ValueError("Need positive gap and nonnegative delay")
    w = reset("stopped",seed)
    d = w.data.copy()
    d[0,1,X] = gap + sum(w.half[:2,0])
    w = replace(w,data=d)
    commands = deque([(0.,0.)]*delay)
    outcome = "horizon"
    for _ in range(100):
        commands.append(decide(w.observation(),w.desired[0]))
        w = advance(w,commands.popleft(),model)
        hit,off = contacts(w)
        if hit[0].any():
            outcome = "front" if hit[0,0] else "other"
            break
        if off[0]:
            outcome = "offroad"
            break
    return dict(gap_m=gap,delay_s=round(delay*DT,2),seed=seed,outcome=outcome,time_s=round(w.t,2))


def sweep(out,weights=DEFAULT):
    model=Response(weights)
    rows=[probe(model,gap,delay) for delay in (0,2,5,8,10) for gap in (10,15,20,25,30,35,40,45)]
    out = Path(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="runs/stress.csv")
    p.add_argument("--weights",default=DEFAULT)
    a=p.parse_args()
    rows=sweep(a.out,a.weights)
    print(sum(r["outcome"]!="horizon" for r in rows),"terminal failures /",len(rows))
