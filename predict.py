"""Rank every admissible position, retain 10 and audit the result against the raw data."""

import hashlib
from pathlib import Path

import numpy as np

from check import audit
from data import DATA, REPORT, SHARDS, connect
from features import folder, scoring_users
from ranking import config, predict_scores
from shortlist import stage_cache
from timeline import timeline
from train import load_models


def top10(requests, items, score):
    order = np.argsort(-score, axis=1, kind="stable")[:, :10]
    for req, row, idx, values in zip(requests, items, order, score):
        chosen = row[idx[np.isfinite(values[idx])]]
        yield req, " ".join(str(int(i)) for i in chosen)


def infer(verify=False):
    models = load_models(False)
    choice = config()
    times = timeline()
    lookup = scoring_users()
    predictions = {}
    for shard in range(SHARDS):
        with np.load(folder(0) / f"{shard}.npz") as z:
            X, items, requests = z["X"], z["items"], z["requests"]
        users = np.array([lookup[k] for k in requests], np.int64)
        stage = np.load(stage_cache(0, shard))
        np.testing.assert_array_equal(np.isfinite(stage), X[:, :, 53] > 0)
        res = predict_scores(models, X, users, times, stage, choice)
        predictions.update(top10(requests, items, res))
        del X
        if shard % 4 == 3:
            print("Scored", len(predictions), flush=True)
    with connect() as db:
        order = db.execute(
            "select request_id from read_parquet(?,file_row_number=true) order by file_row_number",
            [str(DATA / "requests.parquet")],
        ).fetchnumpy()["request_id"]
    assert predictions.keys() == set(order)
    temp = Path("answer.tmp")
    with temp.open("w", encoding="utf-8", newline="") as out:
        out.write("request_id,item_ids\n")
        for r in order:
            out.write(f"{r},{predictions[r]}\n")
    digest = hashlib.sha256(temp.read_bytes()).hexdigest()
    reference = REPORT / "answer.sha256"
    if verify and digest != reference.read_text().split()[0]:
        raise RuntimeError(f"Different prediction file: {digest}. Saved as {temp}.")
    temp.replace("answer.csv")
    audit()
    if not verify:
        reference.write_text(f"{digest}  answer.csv\n", encoding="ascii")
    print("answer.csv SHA-256", digest)


if __name__ == "__main__":
    infer()
