"""Rebuild the four frozen retrieval models from the public logs.

Run `python fit_selector.py` from the project directory. Training uses days 8..3.
Days 2 and 1 are reserved for model selection and evaluation respectively.
"""

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np

from data import CACHE, DAY, SHARDS, connect, prepare, read_groups
from gate import fit_gate

ROOT = CACHE / "bootstrap"
DAYS = range(8, 2, -1)
MODELS = Path("models")
# The recall selector avoids rank fields specific to the initial heuristic retrieval.
COLS = [i for i in range(242) if i not in (50, 51, 53, 82, 83, 219)]
IDCG = np.r_[0, (1 / np.log2(2 + np.arange(10))).cumsum()]


def sample_rows(x, y, n, uid, day, shard):
    """Retain hits, sample negatives and keep some groups with no hits."""
    rng = np.random.default_rng([417, day, shard, int(uid[0]) % 2**32])
    take = (x[:, :, 53] > 0) & ((y > 0) | (rng.random(y.shape) < 0.055))
    take &= ((y.sum(1) > 0) | (rng.random(len(n)) < 0.15))[:, None]
    sizes = take.sum(1)
    keep = sizes > 0
    return x[take], y[take], n[keep], uid[keep], sizes[keep]


def build_shard(histories, blacklist, days, shard):
    """Use the heuristic pool of 160 direct candidates and up to 40 graph additions."""
    from retrieval import historical_queries
    from samples import group_data, labels, retrieve

    records = {day: [] for day in days}
    for h in histories.values():
        group = None
        for day in days:
            cut = -day * DAY
            q, _ = historical_queries(h["u"], h["i"], h["t"], h["e"], cut)
            if not q:
                continue
            if group is None:
                group = group_data(h)
            queries = np.asarray(q, dtype=np.int64)
            # No retrieval model is loaded here. Labels are computed only after the search.
            x, idx = retrieve(group, queries, cut, blacklist, variant=3, limit=200, table=None)
            y, n = labels(queries, cut, *blacklist, group[-1], group[1], h["t"], h["e"], h["u"], idx)
            keep = n > 0
            if keep.any():
                rows = sample_rows(x[keep, :, :242], y[keep], n[keep], queries[keep, 0], day, shard)
                records[day].append(rows)
            del x, idx
    fields = ("X", "y", "n", "uid", "lengths")
    return {
        day: dict(zip(fields, map(np.concatenate, zip(*parts)), strict=True))
        for day, parts in records.items()
    }


def bootstrap(resume=False):
    from samples import messages

    with connect() as db:
        blacklist = messages(db)
        for shard in range(SHARDS):
            files = {d: ROOT / f"day{d}" / f"{shard}.npz" for d in DAYS}
            if resume:
                files = {d: path for d, path in files.items() if not path.exists()}
            if not files:
                continue
            data = build_shard(read_groups(db, shard, "events"), blacklist, files, shard)
            for day, path in files.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as stream:
                    np.savez(stream, **data[day])
                tmp.replace(path)
            print("Selector samples", shard + 1, "/", SHARDS, flush=True)


def training(shards=SHARDS):
    # Read in a fixed day-major order. Preallocate the large feature matrix only once.
    blocks = []
    for day in DAYS:
        for shard in range(shards):
            path = ROOT / f"day{day}" / f"{shard}.npz"
            with np.load(path) as a:
                blocks.append((path, a["y"], a["n"], a["lengths"]))
    y, n, sizes = map(np.concatenate, list(zip(*blocks))[1:])
    x = np.empty((len(y), 242), np.float32)
    pos = 0
    for path, labels, *_ in blocks:
        with np.load(path) as a:
            x[pos : pos + len(labels)] = a["X"]
        pos += len(labels)
    assert len(x) == sizes.sum() == len(y) and len(n) == len(sizes)
    return x, y, n, sizes


def fit_selector(kind, x, y, n, sizes):
    params = {
        "objective": "lambdarank",
        "metric": "None",
        "num_leaves": 31,
        "learning_rate": 0.07,
        "lambda_l2": 3.0,
        "num_threads": 4,
        "min_data_in_leaf": 80,
        "feature_fraction": 0.86,
        "max_bin": 95,
        "force_col_wise": True,
        "deterministic": True,
        "verbosity": -1,
        "seed": 417,
        "lambdarank_truncation_level": 13,
    }
    if kind == "contact":
        params.update(objective="binary", num_leaves=27, learning_rate=0.060, feature_fraction=0.78, seed=8)
        weight = np.repeat(1 / IDCG[n.clip(1, 10)], sizes).astype("f")
        data = lgb.Dataset(x, label=y, weight=weight)
        rounds = 285
    elif kind == "order":
        data = lgb.Dataset(x, label=y, group=sizes)
        rounds = 220
    elif kind == "recall":
        # A hit contributes 1 / |R_q|. The denominator counts even targets missed by retrieval.
        params = {
            "objective": "binary",
            "num_threads": 3,
            "num_leaves": 23,
            "min_data_in_leaf": 100,
            "learning_rate": 0.07,
            "max_bin": 63,
            "lambda_l2": 2,
            "feature_fraction": 0.77,
            "seed": 631,
            "deterministic": True,
            "force_col_wise": True,
            "verbosity": -1,
        }
        weight = np.repeat(1 / n, sizes).astype("f")
        data = lgb.Dataset(np.ascontiguousarray(x[:, COLS]), label=y, weight=weight)
        rounds = 180
    else:
        raise ValueError(f"Unknown selector {kind}")
    return lgb.train(params, data, num_boost_round=rounds)


def fit():
    MODELS.mkdir(exist_ok=True)
    # The small first-stage gate uses half of the markets, selected by shard hash.
    x, y, n, sizes = training(shards=16)
    fit_gate(x, y, sizes)
    del x, y, n, sizes
    data = training()
    for kind in ("contact", "order", "recall"):
        model = fit_selector(kind, *data)
        model.save_model(str(MODELS / f"{kind}.model"))
        print("Fitted", kind, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Reuse complete shards from the same data")
    args = parser.parse_args()
    prepare()
    bootstrap(args.resume)
    fit()
