"""Benchmark retrieval on the development day. Production uses the fixed mix policy."""

import json

import numpy as np

from data import CACHE, REPORT, SHARDS
from shortlist import load_selectors, policies, raw_scores
from train import interval


def compare():
    models = load_selectors()
    records = {}
    buyers = []
    for shard in range(SHARDS):
        with np.load(CACHE / "day2" / f"{shard}.npz") as z:
            X, y, n = z["X"], z["y"], z["n"]
            buyers.append(z["uid"])
        raw = raw_scores(X, models)
        for key, idx in policies(X, raw).items():
            hits = np.take_along_axis(y, idx, axis=1).sum(1)
            records.setdefault(key, []).append(hits / n)
        del X
        print(shard, flush=True)
    values = {k: np.concatenate(v) for k, v in records.items()}
    avg = {k: float(v.mean()) for k, v in values.items()}
    best = max(avg, key=avg.get)
    diff = values[best] - values["v5"]
    result = {
        "day": 2,
        "recall100": avg,
        "policy": best,
        "queries": len(diff),
        "gain": float(diff.mean()),
        "ci95": interval(diff, np.concatenate(buyers)),
    }
    print(result, flush=True)
    (REPORT / "retrieval.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    compare()
