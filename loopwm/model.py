"""Longitudinal and lateral response model, fitted without a GPU."""
from __future__ import annotations

from pathlib import Path
import json
import numpy as np

DEFAULT = Path(__file__).resolve().parents[1] / "weights" / "response.npz"
FIELDS = ("speed", "desired_speed", "gap", "closing_speed", "target_dy", "vy", "prev_ax")


def features(s):
    v, desired, gap, closing, dy, vy, prev = np.moveaxis(np.asarray(s), -1, 0)
    # Positive closing speed means approaching the leader.
    return np.stack([v/20, desired/20, (desired-v)/12, np.log1p(np.maximum(gap, 0))/4,
                     v/np.maximum(gap, 2), closing/12, closing/np.maximum(gap, 2),
                     dy/3.6, vy/2, prev/6], -1).clip(-3, 3)


def teacher(s):
    v, desired, gap, closing, dy, vy, prev = np.moveaxis(s, -1, 0)
    wanted = 2.2 + np.maximum(0, v*1.25 + v*closing/5.0)
    acc = 2.1 * (1 - (v/np.maximum(desired, 1))**4 - (wanted/np.maximum(gap, .5))**2)
    ax = .72*acc.clip(-7, 2.1) + .28*prev
    ay = (2.6*dy - 2.5*vy).clip(-2.8, 2.8)
    return np.stack([ax, ay], -1)


def samples(n, seed):
    rng = np.random.default_rng(seed)
    rand = lambda a, b: rng.uniform(a, b, n)
    v = rand(0, 28)
    s = np.stack([v, rand(6, 30), np.exp(rand(np.log(.8), np.log(125))),
                  np.minimum(v, rand(-12, 15)), rand(-4, 4)*(rng.random(n)>.35),
                  rand(-2.2, 2.2)*(rng.random(n)>.35), rand(-7, 2.1)], -1)
    return s, teacher(s)


def data(path):
    """Optional measured pairs, units in docs/data.md. No pickle deserialization."""
    with np.load(path, allow_pickle=False) as f:
        s, y = f["state"].astype(float), f["target"].astype(float)
    if s.ndim != 2 or s.shape[1] != 7 or y.shape != (len(s), 2) or not len(s):
        raise ValueError("Expected state[N,7] and target[N,2]")
    if not (np.isfinite(s).all() and np.isfinite(y).all()):
        raise ValueError("Nonfinite sample")
    return s, y


class Response:
    def __init__(self, path=DEFAULT):
        with np.load(path, allow_pickle=False) as f:
            self.params = [f[f"p{i}"] for i in range(6)]
        if [p.shape for p in self.params] != [(10,48),(48,),(48,32),(32,),(32,2),(2,)]:
            raise ValueError("Unexpected model shapes")
        if not all(np.isfinite(p).all() for p in self.params):
            raise ValueError("Corrupt weights")

    def __call__(self, s):
        w, b, u, d, q, c = self.params
        h = np.tanh(features(s) @ w + b)
        y = np.tanh(h @ u + d) @ q + c
        return np.clip(y, [-7., -2.8], [2.1, 2.8])


def fit(dest, epochs=22, seed=17, train=None, valid=None):
    if bool(train) != bool(valid) or (train and Path(train).resolve() == Path(valid).resolve()):
        raise ValueError("Provide separate training and validation files")
    if epochs < 1:
        raise ValueError("Positive epochs required")
    rng = np.random.default_rng(seed)
    s, y = data(train) if train else samples(24000, seed+1)
    sv, yv = data(valid) if valid else samples(4096, seed+2)
    x = features(s)
    params = []
    for a, b in ((10,48), (48,32), (32,2)):
        params.extend([rng.normal(0, (2/(a+b))**.5, (a,b)), np.zeros(b)])
    m, v = [[np.zeros_like(p) for p in params] for _ in range(2)]
    w, b, u, d, q, c = params
    step = 0
    history = []
    for epoch in range(epochs):
        order = rng.permutation(len(x))
        loss = 0.
        for j in range(0, len(x), 256):
            idx = order[j:j+256]
            h = np.tanh(x[idx] @ w + b)
            z = np.tanh(h @ u + d)
            err = z @ q + c - y[idx]
            loss += float((err**2).sum())
            dy = err/len(idx)
            dz = (dy @ q.T)*(1-z*z)
            dh = (dz @ u.T)*(1-h*h)
            gradients = [x[idx].T @ dh, dh.sum(0), h.T @ dz, dz.sum(0), z.T @ dy, dy.sum(0)]
            step += 1
            lr = .005*(1-.85*epoch/epochs)
            for p, a, r, g in zip(params, m, v, gradients):
                a *= .9
                a += .1*g
                r *= .999
                r += .001*g*g
                p -= lr*(a/(1-.9**step))/(np.sqrt(r/(1-.999**step))+1e-8)
        history.append(round(loss/(len(s)*2), 6))
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.suffix != ".npz":
        raise ValueError("Weight file must end in .npz")
    np.savez_compressed(dest, **{f"p{i}": p for i,p in enumerate(params)})
    pred = Response(dest)(sv)
    report = dict(source="external" if train else "synthetic", train=len(s), valid=len(sv),
                  seed=seed, epochs=epochs, parameters=sum(p.size for p in params),
                  train_mse=history, validation_mae=np.abs(pred-yv).mean(0).tolist(),
                  zero_mae=np.abs(yv).mean(0).tolist())
    dest.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
