"""Retrospective attribution only. Neither training nor inference reads these counts."""

import argparse
import json

import numpy as np

from data import CACHE, DAY, INDEX, REPORT, SHARDS, connect

DAYS = (2, 1)
KINDS = ("prior_user_event", "only_other_buyers", "no_past_event")
IDCG = np.r_[0.0, np.cumsum(1 / np.log2(2 + np.arange(10)))]


def classify(db, shard):
    """Reconstruct both sets of labels independently, using only t < cut to define exposure."""
    events = (INDEX / "events" / f"shard={shard}" / "*.parquet").as_posix()
    # Match historical_queries: for simultaneous last views, the largest item ID wins.
    # Match labels: the first message is per buyer and item across all markets.
    return db.execute(f"""
        WITH cuts(d, cut) AS (VALUES (2, {-2 * DAY}), (1, {-DAY})),
        anchors AS (
            SELECT d, cut, mc, reg, u, first(i ORDER BY t DESC, i DESC) AS anchor
            FROM '{events}' JOIN cuts ON t >= cut - 21600 AND t < cut
            WHERE e = 0 GROUP BY d, cut, mc, reg, u
        ),
        targets AS MATERIALIZED (
            SELECT DISTINCT d, cut, mc, reg, u, i
            FROM '{events}' JOIN anchors USING (mc, reg, u)
            SEMI JOIN '{INDEX.as_posix()}/messages.parquet' USING (u, i, t)
            WHERE e = 2 AND t >= cut AND t < cut + {DAY} AND i <> anchor
        ),
        exposure AS (
            SELECT q.d, q.mc, q.reg, q.u, q.i,
                   count(p.u) > 0 AS known, count(p.u) FILTER (p.u = q.u) > 0 AS seen
            FROM targets q LEFT JOIN '{events}' p
              ON p.mc = q.mc AND p.reg = q.reg AND p.i = q.i AND p.t < q.cut
            GROUP BY q.d, q.mc, q.reg, q.u, q.i
        )
        SELECT d, u, count(*) FILTER (seen) AS personal,
               count(*) FILTER (known AND NOT seen) AS others,
               count(*) FILTER (NOT known) AS cold
        FROM exposure GROUP BY d, mc, reg, u ORDER BY d, mc, reg, u
    """).fetchnumpy()


def build():
    parts = {day: [] for day in DAYS}
    with connect() as db:
        db.execute("SET threads=1")
        for shard in range(SHARDS):
            rows = classify(db, shard)
            counts = np.column_stack([rows[k] for k in ("personal", "others", "cold")])
            for day in DAYS:
                mask = rows["d"] == day
                uid, split = rows["u"][mask], counts[mask]
                with np.load(CACHE / f"day{day}" / f"{shard}.npz") as z:
                    np.testing.assert_array_equal(uid, z["uid"])
                    np.testing.assert_array_equal(split.sum(1), z["n"])
                    # The local candidate pool cannot include items without past events.
                    if np.any(z["y"].sum(1) > split[:, :2].sum(1)):
                        raise ValueError(f"Unexpected cold item in day {day}, shard {shard}")
                parts[day].append(np.column_stack([uid, split]))
            print(f"Targets {shard + 1}/{SHARDS}", flush=True)
    for day in DAYS:
        rows = np.concatenate(parts[day])
        counts = rows[:, 1:]
        np.savez(CACHE / f"targets{day}.npz", uid=rows[:, 0], n=counts.sum(1), counts=counts)
        print(f"Day {day}: {len(rows)} queries, {counts.sum(0).tolist()} targets by history")


def summarize(counts, scores):
    """Keep all labeled queries in the main estimate, including those with no hits."""
    n = counts.sum(1)
    known = counts[:, :2].sum(1)
    ndcg = scores["ndcg"]
    breakdown = {"targets": counts}
    for k in (100, 10):
        hits = scores[f"hit{k}"].astype(np.int64)
        seen = scores[f"hit{k}_seen"].astype(np.int64)
        by_kind = np.column_stack([seen, hits - seen, np.zeros_like(hits)])
        if np.any(by_kind < 0) or np.any(by_kind > counts):
            raise ValueError(f"Inconsistent hit counts at {k}")
        breakdown[f"in_{k}"] = by_kind

    def metrics(denominator, values):
        keep = denominator > 0
        result = {"queries": int(keep.sum()), "targets": int(denominator.sum())}
        if keep.any():
            result["ndcg10"] = float(values[keep].mean())
            for k in (100, 10):
                result[f"recall{k}"] = float((scores[f"hit{k}"][keep] / denominator[keep]).mean())
        return result

    # Exposure is a proxy for availability. Under this alternative assumption no hit changes,
    # because the historical pool contained only observed items. Recompute just IDCG and recall.
    dcg = ndcg * IDCG[n.clip(1, 10)]
    return {
        "all_targets": metrics(n, ndcg),
        "known_only_sensitivity": metrics(known, dcg / IDCG[known.clip(1, 10)]),
        "queries_without_known_targets": int((known == 0).sum()),
        "by_history": {
            kind: {key: int(values[:, col].sum()) for key, values in breakdown.items()}
            for col, kind in enumerate(KINDS)
        },
    }


def report():
    REPORT.mkdir(exist_ok=True)
    for day in DAYS:
        with np.load(CACHE / f"targets{day}.npz") as z, np.load(CACHE / f"eval{day}.npz") as scores:
            for key in ("uid", "n"):
                np.testing.assert_array_equal(z[key], scores[key])
            result = summarize(z["counts"], scores)
        output = REPORT / f"targets{day}.json"
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "report"))
    args = parser.parse_args()
    if args.mode == "build":
        build()
    else:
        report()
