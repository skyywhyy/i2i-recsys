"""Fitting and ranking from the bounded candidate lists."""

import gc
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

import encoder
from data import CACHE, REPORT, SHARDS
from encoder import IDCG
from features import MASK, NAMES, folder

THREADS = 4
HISTORICAL = CACHE / "validation"
FINAL = Path("models")
DISCOUNT = 1 / np.log2(2 + np.arange(10))


def training(days, shards=range(SHARDS)):
    parts = []
    for day in days:
        for shard in shards:
            path = folder(day) / f"train{shard}.npz"
            with np.load(path) as z:
                parts.append((path, z["y"], z["n"], z["sizes"]))
    y, n, sizes = (np.concatenate(z) for z in list(zip(*parts))[1:])
    x = np.empty((len(y), len(NAMES)), np.float32)
    pos = 0
    for path, labels, *_ in parts:
        with np.load(path) as z:
            x[pos : pos + len(labels)] = z["X"]
        pos += len(labels)
    assert len(x) == sizes.sum() == len(y) and len(n) == len(sizes)
    assert (np.add.reduceat(y, np.r_[0, sizes.cumsum()[:-1]]) > 0).all()
    return x, y, n, sizes


def trees(kind, x, y, n, sizes):
    params = {
        "objective": "lambdarank",
        "lambdarank_truncation_level": 11,
        "metric": "None",
        "learning_rate": 0.065,
        "num_leaves": 25,
        "lambda_l2": 3.0,
        "num_threads": THREADS,
        "min_data_in_leaf": 85,
        "feature_fraction": 0.8,
        "max_bin": 79,
        "force_col_wise": True,
        "deterministic": True,
        "verbosity": -1,
        "seed": 521,
    }
    if kind == "binary":
        params.update(objective="binary", learning_rate=0.055, num_leaves=24, seed=100)
        weight = np.repeat(1 / IDCG[n.clip(1, 10)], sizes).astype("f")
        data = lgb.Dataset(x, label=y, weight=weight, feature_name=NAMES)
    else:
        data = lgb.Dataset(x, label=y, group=sizes, feature_name=NAMES)
    return lgb.train(params, data, num_boost_round=265 if kind == "binary" else 195)


def fit(validation):
    target = HISTORICAL if validation else FINAL
    target.mkdir(exist_ok=True, parents=True)
    days = list(range(6, 2 if validation else 0, -1))
    x, y, n, sizes = training(days)
    info = {
        "days": days,
        "pairs": len(y),
        "positives": int(y.sum()),
        "groups": len(n),
        "features": len(NAMES),
    }
    print("Training", info, flush=True)
    encoder.fit(target / "encoder.npz", x, y, n, sizes)
    gc.collect()
    for kind in ("binary", "lambda"):
        model = trees(kind, x, y, n, sizes)
        model.save_model(str(target / f"{kind}.model"))
        gain = model.feature_importance("gain")
        info[kind] = {NAMES[i]: round(float(gain[i] / gain.sum()), 6) for i in np.argsort(-gain)[:20]}
        print("Fitted", kind, flush=True)
    (REPORT / f"fit_{target.name}.json").write_text(json.dumps(info, indent=2))


def combine(raw):
    valid = np.isfinite(raw[0])
    count = valid.sum(1, keepdims=True).clip(min=1)
    score = np.zeros_like(raw[0], dtype=np.float64)
    for s in raw:
        mean = np.where(valid, s, 0).sum(1, keepdims=True) / count
        center = np.where(valid, s - mean, 0)
        sigma = np.sqrt((center**2).sum(1, keepdims=True) / count)
        score += center / np.maximum(sigma, 1e-8)
    return np.where(valid, score / len(raw), -np.inf)


def load_models(validation):
    target = HISTORICAL if validation else FINAL
    return (
        encoder.Encoder(target / "encoder.npz"),
        *[lgb.Booster(model_file=str(target / f"{k}.model")) for k in ("binary", "lambda")],
    )


def scores(models, X):
    valid = X[:, :, MASK] > 0
    linear, net = models[0].predict(X)
    out = {"linear": np.where(valid, linear, -np.inf), "network": np.where(valid, net, -np.inf)}
    flat = X[valid]
    for k, m in zip(["binary", "lambda"], models[1:]):
        s = np.full(valid.shape, -np.inf)
        if len(flat):
            s[valid] = m.predict(flat, raw_score=True, num_threads=THREADS)
        out[k] = s
    return out


def metrics(y, n, s):
    assert np.all(n > 0) and np.all(y.sum(1) <= n)
    order = np.argsort(-s, axis=1, kind="stable")
    hits = np.take_along_axis(y * np.isfinite(s), order, axis=1)
    dcg = (hits[:, :10] * DISCOUNT).sum(1)
    return np.column_stack(
        (dcg / IDCG[np.minimum(n, 10)], hits[:, :10].sum(1) / n, hits[:, :100].sum(1) / n)
    )


def interval(x, u):
    _, g = np.unique(u, return_inverse=True)
    num, den = np.bincount(g, weights=x), np.bincount(g)
    rng = np.random.default_rng(515)
    means = []
    for _ in range(1500):
        i = rng.integers(len(den), size=len(den))
        means.append(num[i].sum() / den[i].sum())
    return np.quantile(means, [0.025, 0.975]).tolist()
