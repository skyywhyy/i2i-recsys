"""Build one feature matrix at a time, keeping labels outside the retrieval API."""

import time

import numpy as np
from numba import njit

from data import CACHE, DAY, INDEX, SHARDS, connect, read_groups
from retrieval import K, generate, historical_queries, index_at
from sequence import augment


@njit(cache=True)
def labels(queries, cut, msg_u, msg_i, msg_t, ids, item, t, e, u, result):
    hits = np.zeros_like(result, dtype=np.uint8)
    counts = np.zeros(len(queries), np.int32)
    for r in range(len(queries)):
        uid, anchor, _ = queries[r]
        # Include every relevant item, even if it is absent from the candidate pool.
        for j in range(np.searchsorted(u, uid), np.searchsorted(u, uid, side="right")):
            if e[j] != 2 or not cut <= t[j] < cut + DAY or ids[item[j]] == anchor:
                continue
            lo = np.searchsorted(msg_u, uid)
            hi = np.searchsorted(msg_u, uid, side="right")
            first = lo + np.searchsorted(msg_i[lo:hi], ids[item[j]])
            if first >= hi or msg_t[first] != t[j]:
                continue
            if j > 0 and u[j - 1] == uid and item[j - 1] == item[j] and e[j - 1] == 2 and t[j - 1] == t[j]:
                continue
            counts[r] += 1
            for k in range(result.shape[1]):
                if result[r, k] == item[j]:
                    hits[r, k] = 1
                    break
    return hits, counts


def messages(db):
    m = db.execute(f"select * from '{INDEX.as_posix()}/messages.parquet' order by u,i").fetchnumpy()
    return m["u"], m["i"], m["t"]


def group_data(events, active=None):
    """IDs are only array addresses, never model features. Cold items have zero counters."""
    if active is None:
        active = {"i": np.empty(0, np.int32), "loc": np.empty(0, np.int32)}
    ids = np.unique(np.concatenate([events["i"], active["i"]]))
    item = np.searchsorted(ids, events["i"]).astype(np.int32)
    catalog = np.searchsorted(ids, active["i"]).astype(np.int32)
    return (events["u"], item, events["t"], events["e"], events["loc"], catalog, active["loc"], ids)


def retrieve(group, queries, cut, blacklist, variant=3, limit=K, table=None):
    if table is None:
        table = np.empty((0, 0, 4), np.float64)
    u, item, t, e, loc, catalog, catloc, ids = group
    stats, locations, active, offsets, postings = index_at(
        u, item, t, e, loc, catalog, catloc, len(ids), cut
    )
    _, city = np.unique(locations, return_inverse=True)
    valid = np.flatnonzero(active)
    popular = valid[np.argsort(-stats[valid, 16], kind="stable")]
    byloc = popular[np.argsort(city[popular], kind="stable")]
    ptr = np.r_[0, np.bincount(city[valid], minlength=int(city.max()) + 1).cumsum()]
    local_growth = np.empty((0, 0), np.int32)
    trend = np.empty(0, np.int64)
    if variant >= 2:
        # A rising listing with recent messages can precede a historically popular one.
        score = (
            stats[valid, 19]
            + stats[valid, 15]
            + stats[valid, 13] * 2
            + stats[valid, 14] * 12
            + stats[valid, 11] * 4
            + stats[valid, 12] * 0.3
        ) / (1 + stats[valid, 9]) ** 0.38
        trend = valid[np.argsort(-score, kind="stable")[:80]]
    if limit > 240:
        # Fast-growing local offers with demand since first observation.
        z = stats[valid]
        growth = 1 + z[:, 15] + 2 * z[:, 13] + 6 * z[:, 14] + 0.3 * z[:, 9] + 3 * z[:, 11] + 0.2 * z[:, 20]
        growth /= (1 + z[:, 1] / 86400) ** 0.55 * (1 + z[:, 0] / 7200) ** 0.75 * (1 + z[:, 5]) ** 0.25
        fresh = valid[np.argsort(-growth, kind="stable")]
        local_growth = fresh[np.argsort(city[fresh], kind="stable")].astype("i4").reshape(-1, 1)
    X, cand = generate(
        u,
        item,
        t,
        e,
        ids,
        queries,
        cut,
        stats,
        city,
        active,
        offsets,
        postings,
        popular,
        byloc,
        ptr,
        *blacklist,
        variant,
        local_growth,
        trend,
        limit,
        table,
    )

    extra = augment(X, cand, queries, group, cut, stats, offsets, postings)
    return np.concatenate([X, extra], axis=2), cand


def build(days=(2, 1, 0), shards=range(SHARDS), resume=False):
    started = time.monotonic()
    table = np.load("gate.npy")
    with connect() as db:
        blacklist = messages(db)
        wanted = set(db.execute("select request_id from requests").fetchnumpy()["request_id"])
        empty = {k: np.empty(0, np.int32 if k != "e" else np.int8) for k in ("i", "t", "u", "e", "loc")}
        for shard in shards:
            files = {d: CACHE / f"day{d}" / f"{shard}.npz" for d in days}
            if resume:
                files = {d: p for d, p in files.items() if not p.exists()}
            if not files:
                continue
            records = {d: [] for d in files}
            histories = read_groups(db, shard, "events")
            if 0 in files:
                active = read_groups(db, shard, "active")
                actual = read_groups(db, shard, "queries")
            else:
                actual = {}
            for key in dict.fromkeys([*histories, *actual]):
                h = histories.get(key, empty)
                group = None
                for d in files:
                    cut = -d * DAY
                    if d:
                        q, _ = historical_queries(h["u"], h["i"], h["t"], h["e"], cut)
                        if not q:
                            continue
                        queries = np.array(q, dtype=np.int64)
                        if group is None:
                            group = group_data(h)
                        g = group
                    else:
                        if key not in actual:
                            continue
                        a = actual[key]
                        mask = np.array([r in wanted for r in a["request_id"]])
                        if not mask.any():
                            continue
                        queries = np.column_stack((a["u"], a["i"], a["t"]))[mask].astype(np.int64)
                        req = a["request_id"][mask].astype(str)
                        g = group_data(h, active[key])
                    X, idx = retrieve(g, queries, cut, blacklist, limit=280, table=table)
                    if d:
                        y, n = labels(queries, cut, *blacklist, g[-1], g[1], h["t"], h["e"], h["u"], idx)
                        keep = n > 0
                        if keep.any():
                            records[d].append((X[keep], y[keep], n[keep], queries[keep, 0]))
                    else:
                        records[d].append((X, g[-1][idx], req))
                    del X, idx
            for d, parts in records.items():
                target = files[d]
                target.parent.mkdir(parents=True, exist_ok=True)
                fields = ["X", "y", "n", "uid"] if d else ["X", "items", "requests"]
                tmp = target.with_suffix(".tmp")
                with tmp.open("wb") as stream:
                    np.savez(stream, **{k: np.concatenate(v) for k, v in zip(fields, zip(*parts))})
                tmp.replace(target)
                parts.clear()
            del histories
            if 0 in files:
                del active, actual
            print(f"Shard {shard:2d} complete, elapsed {time.monotonic() - started:.1f}s", flush=True)


if __name__ == "__main__":
    build(resume=True)
