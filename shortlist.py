"""Shortlist selection. No labels or post-cutoff statistics are allowed here."""

from pathlib import Path

import lightgbm as lgb
import numpy as np

from fit_selector import COLS
from train import combine

POLICIES = ("v5", "fresh", "revisit", "binary", "rank", "recall", "mix", "protected", "discovery")
K = 100


def load_selectors():
    return [
        lgb.Booster(model_file=str(Path("models") / (name + ".model")))
        for name in ("contact", "order", "recall")
    ]


def raw_scores(X, models):
    valid = X[:, :, 53] > 0
    result = np.full((3, *valid.shape), -np.inf)
    if valid.any():
        flat = X[:, :, :242][valid]
        for i, model in enumerate(models):
            result[i, valid] = model.predict(
                flat if i < 2 else flat[:, COLS], raw_score=True, num_threads=4
            )
    return result


def top(scores):
    # Keep a canonical order for tie-breaking by the downstream ranker.
    return np.sort(np.argsort(-scores, axis=1, kind="stable")[:, :K], axis=1)


def policies(X, raw):
    valid = X[:, :, 53] > 0
    pos = np.arange(X.shape[1])[None, :]
    original = np.where(valid, -pos.astype(float), -np.inf)
    seen = X[:, :, 33] > 0
    contact, rank, recall = raw
    mixed = combine([contact, rank, recall])
    # Add up to 10 fresh offers not in the protected first 90. Use first-event age.
    fresh = (X[:, :, 1] > 0) & (X[:, :, 1] <= 86400) & (X[:, :, 21] == 1) & ~seen
    fresh_score = np.where(pos < 90, 1e5 - pos, np.where(fresh, 1000 + mixed, original))
    # Preserve the first 20, then select the remaining 80 on graph and contact signals.
    protect = np.where(pos < 20, 1e5 - pos, mixed)
    # Retain up to 30 additional strong previously viewed offers.
    revisits = np.where(pos < 70, 1e5 - pos, np.where(seen, 1000 + mixed, original))
    # Preserve 50, then focus on discovery among unseen offers.
    discover = np.where(pos < 50, 1e5 - pos, mixed + 1000 * (~seen))
    values = (original, fresh_score, revisits, contact, rank, recall, mixed, protect, discover)
    return {
        name: top(np.where(valid, score, -np.inf)) for name, score in zip(POLICIES, values, strict=True)
    }


def stage_scores(X, models):
    # Standardize within each request so the three methods have equal weight.
    return combine(list(raw_scores(X, models)))


def stage_cache(day, shard):
    from data import CACHE

    return CACHE / f"day{day}" / f"stage{shard}.npy"


def prepare_stage(days, resume=False):
    """Reusable retrieval scores for the width experiment and prediction."""
    from data import CACHE, SHARDS

    models = load_selectors()
    for day in days:
        for shard in range(SHARDS):
            path = stage_cache(day, shard)
            if resume and path.exists():
                continue
            with np.load(CACHE / f"day{day}" / f"{shard}.npz") as z:
                X = z["X"]
            scores = np.concatenate([stage_scores(X[a : a + 96], models) for a in range(0, len(X), 96)])
            del X
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                np.save(stream, scores)
            tmp.replace(path)
            print("Selector", day, shard, flush=True)
