"""One development date for model selection, then one later date with the choice fixed."""

import json

import numpy as np

from data import CACHE, REPORT, SHARDS
from features import batches, folder
from ranking import METHODS, WIDTHS, evaluate_batch
from shortlist import stage_cache
from timeline import timeline
from train import interval, load_models, metrics


def top_hits(y, seen, s, k):
    order = np.argsort(-s, axis=1, kind="stable")[:, :k]
    values = y * np.isfinite(s)
    selected = np.take_along_axis(values, order, axis=1)
    personal = np.take_along_axis(values * seen, order, axis=1)
    return {f"hit{k}": selected.sum(1), f"hit{k}_seen": personal.sum(1)}


def collect(day, models):
    times = timeline()
    records = {}
    for shard in range(SHARDS):
        with np.load(folder(day) / f"{shard}.npz") as z:
            X, y, n, users = z["X"], z["y"], z["n"], z["uid"]
        selector = np.load(stage_cache(day, shard))
        for span, features in batches(X, users, day, times):
            valid = np.isfinite(selector[span])
            scores = evaluate_batch(models, features, selector[span])
            scores["first_stage"] = selector[span]
            scores["gate"] = np.where(valid, -np.arange(valid.shape[1], dtype=float), -np.inf)
            scores["popularity"] = np.where(valid, X[span, :, 16], -np.inf)
            scores["oracle"] = np.where(valid, y[span].astype(float), -np.inf)
            rows = {"uid": users[span], "n": n[span], "y": y[span], "seen": X[span, :, 33] > 0}
            for key, values in scores.items():
                rows[key] = metrics(y[span], n[span], values)
                if key == "first_stage" or key.rsplit("_", 1)[0] in METHODS:
                    rows["scores_" + key] = values
            for key, values in rows.items():
                records.setdefault(key, []).append(values)
        del X
        print("Evaluate", day, shard, flush=True)
    return {k: np.concatenate(v) for k, v in records.items()}


def effect(x, users):
    return {"mean": float(x.mean()), "ci95": interval(x, users)}


def summarize(day, values, choice=None):
    users, n = values.pop("uid"), values.pop("n")
    y, seen = values.pop("y"), values.pop("seen")
    if choice is None:
        if day != 2:
            raise ValueError("Only the development day may select a model")
        keys = [f"{m}_{w}" for w in WIDTHS for m in METHODS]
        best = max(keys, key=lambda k: values[k][:, 0].mean())
        method, width = best.split("_")
        choice = {"validation_day": day, "method": method, "width": int(width)}
        (REPORT / "selection.json").write_text(json.dumps(choice, indent=2))
    key = f"{choice['method']}_{choice['width']}"
    final = values[key][:, 0]
    hits = top_hits(y, seen, values["scores_first_stage"], 100)
    hits.update(top_hits(y, seen, values["scores_" + key], 10))
    recall = hits["hit100"] / n
    np.savez(CACHE / f"eval{day}.npz", uid=users, n=n, ndcg=final, **hits)
    report = {
        "queries": len(users),
        "buyers": len(np.unique(users)),
        "winner": key,
        "ndcg10": effect(final, users),
        "recall100_before_ranking": effect(recall, users),
        "recall280": float(np.mean(y.sum(1) / n)),
        "no_hits_100": int((hits["hit100"] == 0).sum()),
        "no_hits_280": int((y.sum(1) == 0).sum()),
        "gain_over_gate": effect(final - values["gate"][:, 0], users),
        "gain_over_100": effect(final - values[choice["method"] + "_100"][:, 0], users),
        "retrieval_gain": effect(recall - values["gate"][:, 2], users),
        "methods": {
            name: dict(zip(["ndcg10", "recall10", "recall100"], map(float, data.mean(0))))
            for name, data in values.items()
            if not name.startswith("scores_")
        },
        "slices": {},
    }
    for name, mask in {
        "single_target": n == 1,
        "multiple_targets": n > 1,
        "no_seen": ~seen.any(1),
        "has_seen": seen.any(1),
    }.items():
        if mask.any():
            report["slices"][name] = {
                "queries": int(mask.sum()),
                "ndcg10": float(final[mask].mean()),
                "recall100": float(recall[mask].mean()),
            }
    (REPORT / f"day{day}.json").write_text(json.dumps(report, indent=2))
    print(day, report, flush=True)
    return choice


def evaluate():
    models = load_models(True)
    choice = summarize(2, collect(2, models))
    summarize(1, collect(1, models), choice)


if __name__ == "__main__":
    evaluate()
