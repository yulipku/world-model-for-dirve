"""Drive Loop CLI. Execute from repository root with python -m loopwm."""
import argparse
import json
from pathlib import Path
from .model import fit, Response, DEFAULT
from .world import SCENES
from .experiment import rollout, write_json, intervention
from .eval import evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True,dest="cmd")
    train = sub.add_parser("train")
    train.add_argument("--out",type=Path,default=Path("runs/response.npz"))
    train.add_argument("--epochs",type=int,default=22)
    train.add_argument("--seed",type=int,default=17)
    train.add_argument("--train",type=Path)
    train.add_argument("--valid",type=Path)
    run = sub.add_parser("run")
    run.add_argument("--scene",choices=SCENES,default="brake")
    run.add_argument("--seed",type=int,default=0)
    run.add_argument("--steps",type=int,default=100)
    run.add_argument("--policy",choices=["mpc","cruise"],default="mpc")
    bench = sub.add_parser("bench")
    bench.add_argument("--seeds",type=int,default=10)
    check = sub.add_parser("intervene")
    for sp,f in ((run,"episode.json"),(bench,"evaluation"),(check,"branches.json")):
        sp.add_argument("--weights",type=Path,default=DEFAULT)
        sp.add_argument("--out",type=Path,default=Path("runs")/f)
    a = p.parse_args()
    if a.cmd=="train":
        result = fit(a.out,a.epochs,a.seed,a.train,a.valid)
    elif a.cmd=="bench":
        r = evaluate(a.out,a.weights,a.seeds)
        result = dict(aggregate=r["policies"]["all"],fidelity=r["fidelity_3s"])
    elif a.cmd=="intervene":
        result = intervention(Response(a.weights))
        write_json(a.out,result)
        result.pop("trace")
    else:
        log = rollout(a.scene,a.seed,Response(a.weights),a.policy,a.steps)
        write_json(a.out,log)
        result = log["summary"]
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
