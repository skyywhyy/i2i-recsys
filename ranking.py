"""One scoring path for development, evaluation and production requests."""

import json

import numpy as np

from data import REPORT
from features import batches
from train import combine, scores

WIDTHS = (100, 160, 280)
METHODS = ("hybrid", "stacked")


def config():
    return json.loads((REPORT / "selection.json").read_text(encoding="utf-8"))


def retained(selector, k):
    """Keep the original order when scores tie. Padding is always masked."""
    top = np.argsort(-selector, axis=1, kind="stable")[:, :k]
    mask = np.zeros_like(selector, dtype=bool)
    np.put_along_axis(mask, top, True, axis=1)
    return mask & np.isfinite(selector)


def ranked_scores(predictions, selector, width):
    """Clip the ranking stage to the same set of candidates for all model families."""
    keep = retained(selector, width)
    out = {k: np.where(keep, predictions[k], -np.inf) for k in ("linear", "binary", "lambda", "network")}
    out["boost"] = combine([out["binary"], out["binary"], out["lambda"]])
    out["hybrid"] = combine([out["boost"]] * 3 + [out["network"]])
    out["stacked"] = combine([out["hybrid"]] * 4 + [np.where(keep, selector, -np.inf)])
    return out


def evaluate_batch(models, X, selector):
    raw = scores(models, X)
    results = {}
    for width in WIDTHS:
        all_scores = ranked_scores(raw, selector, width)
        for key in METHODS:
            results[f"{key}_{width}"] = all_scores[key]
        if width == 280:
            results.update({k: v for k, v in all_scores.items() if k not in METHODS})
    return results


def predict_scores(models, raw, users, times, selector, choice):
    """Compute contextual features on the full pool, then score only retained items."""
    width = choice["width"]
    method = choice["method"]
    out = np.full(selector.shape, -np.inf)
    for span, X in batches(raw, users, 0, times):
        first = selector[span]
        idx = np.sort(np.argsort(-first, axis=1, kind="stable")[:, :width], axis=1)
        subset = np.take_along_axis(X, idx[:, :, None], axis=1)
        stage = np.take_along_axis(first, idx, axis=1)
        result = ranked_scores(scores(models, subset), stage, width)[method]
        np.put_along_axis(out[span], idx, result, axis=1)
    return out
