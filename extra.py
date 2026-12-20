"""Stream predictions for requests_extra with the same V6 weights as the Stepik submission."""

import argparse
import csv
import os
from pathlib import Path
from time import monotonic

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

from data import CACHE, DATA, SHARDS, connect, prepare, read_groups
from predict import top10
from ranking import config, predict_scores
from samples import group_data, messages, retrieve
from shortlist import load_selectors, stage_scores
from timeline import prepare_timeline, timeline
from train import load_models

OUT = Path("answer_extra.csv")
PARTS = CACHE / "extra"
POOL_SIZE = 280
CHUNK = 512
SCORE_BATCH = 96


def prepare_requests(db):
    """The main query index is intentionally separate from this larger request set."""
    src = DATA / "requests_extra.parquet"
    if not src.is_file():
        raise FileNotFoundError(src)
    db.read_parquet(str(src)).create_view("full_requests")
    db.execute(f"""
        create temp table extra_queries as
        select r.request_id, r.user_id as u, r.anchor_item_id as i,
               (r.anchor_view_offset_us // 1000000)::int as t,
               c.microcat_id as mc, c.region_id as reg,
               hash(c.microcat_id,c.region_id)%{SHARDS} as shard
        from full_requests r join catalog c on r.anchor_item_id=c.item_id
    """)
    total, distinct = db.execute(
        "select count(*), count(distinct request_id) from full_requests"
    ).fetchone()
    if total != distinct or total != db.execute("select count(*) from extra_queries").fetchone()[0]:
        raise ValueError("Duplicate request ID or missing anchor")
    return total


def query_blocks(db, shard):
    q = db.execute(
        """
        select * exclude(shard) from extra_queries where shard=? order by mc,reg,u,i,request_id
    """,
        [shard],
    ).fetchnumpy()
    mc, reg = q.pop("mc"), q.pop("reg")
    breaks = np.flatnonzero((mc[1:] != mc[:-1]) | (reg[1:] != reg[:-1])) + 1
    for lo, hi in zip(np.r_[0, breaks], np.r_[breaks, len(mc)]):
        if hi > lo:
            queries = np.column_stack([q[k][lo:hi] for k in ("u", "i", "t")]).astype(np.int64)
            yield (mc[lo], reg[lo]), q["request_id"][lo:hi], queries


def predict_part(db, shard, blacklist, times, table, selectors, models, choice):
    histories = read_groups(db, shard, "events")
    active = read_groups(db, shard, "active")
    empty = {k: np.empty(0, np.int32 if k != "e" else np.int8) for k in ("i", "t", "u", "e", "loc")}
    for key, req, queries in query_blocks(db, shard):
        group = group_data(histories.get(key, empty), active[key])
        # Large markets have thousands of requests. Keep only the current block in RAM.
        for start in range(0, len(req), CHUNK):
            span = slice(start, start + CHUNK)
            q = queries[span]
            x, idx = retrieve(group, q, 0, blacklist, limit=POOL_SIZE, table=table)
            stage = np.concatenate(
                [stage_scores(x[j : j + SCORE_BATCH], selectors) for j in range(0, len(q), SCORE_BATCH)]
            )
            score = predict_scores(models, x, q[:, 0], times, stage, choice)
            yield from top10(req[span], group[-1][idx], score)
            del x, idx
        del group


def part_path(shard):
    return PARTS / f"{shard:02d}.csv"


def predict_parts(shards, resume):
    PARTS.mkdir(parents=True, exist_ok=True)
    table, times = np.load("gate.npy"), timeline()
    selectors, models, choice = load_selectors(), load_models(False), config()
    started = monotonic()
    with connect() as db:
        db.execute("set threads=2; set enable_progress_bar=false")
        total = prepare_requests(db)
        blacklist = messages(db)
        print(f"Processing {total:,} requests, shards {list(shards)}", flush=True)
        for shard in shards:
            path = part_path(shard)
            if resume and path.exists():
                continue
            tmp = path.with_suffix(".tmp")
            count = 0
            t0 = monotonic()
            with tmp.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                for req, items in predict_part(
                    db, shard, blacklist, times, table, selectors, models, choice
                ):
                    writer.writerow([req, items])
                    count += 1
                    if count % 1000 == 0:
                        stream.flush()
                        print(
                            f"Shard {shard:02d} {count:,} requests in {monotonic() - t0:.1f}s", flush=True
                        )
            expected = db.execute("select count(*) from extra_queries where shard=?", [shard]).fetchone()[0]
            if count != expected:
                raise ValueError(f"Shard {shard}: expected {expected}, got {count}")
            tmp.replace(path)
            print(f"Saved {shard:02d}: {count:,}, elapsed {monotonic() - started:.1f}s", flush=True)


def merge():
    """Write all requests exactly once in their original Parquet order."""
    values = {}
    for shard in range(SHARDS):
        with part_path(shard).open(encoding="utf-8", newline="") as stream:
            for request, items in csv.reader(stream):
                if request in values:
                    raise ValueError(f"Duplicate request {request}")
                values[request] = items
    with connect() as db:
        ids = db.execute(
            "select request_id from read_parquet(?,file_row_number=true) order by file_row_number",
            [str(DATA / "requests_extra.parquet")],
        ).fetchnumpy()["request_id"]
    if len(ids) != len(values) or set(ids) != values.keys():
        raise ValueError("Incomplete coverage")
    tmp = PARTS / "requests_extra.tmp"
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["request_id", "item_ids"])
        writer.writerows((r, values[r]) for r in ids)
    tmp.replace(OUT)
    print(f"Saved {OUT}: {len(ids):,} requests", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resume", action="store_true", help="Reuse complete parts for identical data and models"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--shards", type=int, nargs="+", choices=range(SHARDS), help="Score only these parts")
    mode.add_argument("--merge", action="store_true", help="Assemble all completed parts")
    args = parser.parse_args()
    if not args.merge:
        prepare(resume=args.resume)
        prepare_timeline(resume=args.resume)
        predict_parts(args.shards or range(SHARDS), args.resume)
    if not args.shards:
        merge()


if __name__ == "__main__":
    main()
