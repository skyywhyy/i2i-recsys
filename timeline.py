"""Global buyer timeline. Keep views outside the current market to measure dwell time."""

import numpy as np
from numba import njit

from data import CACHE, DAY, connect

TIMELINE = [
    "buyer_actions",
    "buyer_favs",
    "buyer_messages",
    "buyer_day",
    "buyer_contacts_day",
    "buyer_last_activity",
    "buyer_last_contact",
    "market_share",
    "contact_fraction",
    "typical_pause",
    "buyer_pause_med",
    "anchor_pause",
    "anchor_steps",
    "after_anchor_msg",
    "since_last_action",
    "global_pause",
    "global_pause_ratio",
    "steps_since_view",
    "contacts_since_view",
    "favorites_since_view",
    "pause_to_median",
    "pause_to_anchor",
    "global_fav_pause",
    "view_cut_short",
    "favorite_cut_short",
    "screen_share",
    "view_after_contact",
    "view_before_contact",
    "secs_to_next_view",
    "gap_before_view",
]
WIDTH = len(TIMELINE)
ROOT = CACHE / "buyer_timeline"


def prepare_timeline(resume=False):
    ROOT.mkdir(exist_ok=True, parents=True)
    if resume and (ROOT / "complete").exists():
        return
    (ROOT / "complete").unlink(missing_ok=True)
    with connect() as db:
        db.execute("set threads=2; set memory_limit='320MB'")
        # Contiguous user ranges permit binary search in the final memory-mapped arrays.
        db.execute("""
            copy (select user_id u, (event_time_offset_us//1000000)::int t, item_id i,
                case event_type when 'view' then 0 when 'favorite' then 1 else 2 end::tinyint e,
                (user_id::bigint+2147483648)//134217728 part from history)
            to '.cache/buyer_timeline/events' (format parquet, partition_by(part), overwrite)
        """)
        count = db.execute("select count(*) from history").fetchone()[0]
        dest = [
            np.lib.format.open_memmap(ROOT / f"{k}.npy", mode="w+", dtype=dt, shape=(count,))
            for k, dt in zip("utei", ["i4", "i4", "i1", "i4"])
        ]
        pos = 0
        for part in range(32):
            rows = db.execute(f"""
                select u,t,e,i from '.cache/buyer_timeline/events/part={part}/*.parquet'
                order by u,t,e,i
            """).fetchnumpy()
            end = pos + len(rows["u"])
            for k, arr in zip("utei", dest):
                arr[pos:end] = rows[k]
            pos = end
            if part % 8 == 7:
                print("Timeline", part + 1, pos, flush=True)
        assert pos == count
        for arr in dest:
            arr.flush()
    (ROOT / "complete").touch()


def timeline():
    return tuple(np.load(ROOT / f"{k}.npy", mmap_mode="r") for k in "utei")


@njit(cache=True)
def pause(t, j, hi):
    return min(t[j + 1] - t[j], 600) if j + 1 < hi else 0


@njit(cache=True)
def enrich(X, users, cut, u, t, e):
    out = np.zeros((len(X), X.shape[1], WIDTH), np.float32)
    for r in range(len(X)):
        lo = np.searchsorted(u, users[r])
        end = np.searchsorted(u, users[r], side="right")
        hi = lo + np.searchsorted(t[lo:end], cut)
        if hi <= lo:
            continue
        row = X[r, 0]
        anchor = lo + np.searchsorted(t[lo:hi], cut - int(row[28]))
        ctx = np.zeros(15, np.float32)
        ctx[0] = hi - lo
        ctx[5] = cut - t[hi - 1]
        ctx[7] = row[24] / ctx[0]
        gaps = []
        for j in range(lo, hi):
            ctx[1] += e[j] == 1
            if e[j] == 2:
                ctx[2] += 1
                ctx[4] += t[j] >= cut - DAY
                ctx[6] = cut - t[j]
                ctx[13] += t[j] > cut - row[28]
            ctx[3] += t[j] >= cut - DAY
            if e[j] == 0 and 0 < pause(t, j, hi) < 600:
                gaps.append(pause(t, j, hi))
        ctx[8] = (ctx[2] + 0.5) / (ctx[0] + 10)
        if gaps:
            ctx[9] = np.mean(np.asarray(gaps))
            ctx[10] = np.median(np.asarray(gaps))
        if anchor < hi:
            ctx[11] = pause(t, anchor, hi)
            ctx[12] = hi - 1 - anchor
        ctx[14] = row[28] - ctx[5]
        for k in range(X.shape[1]):
            f = X[r, k]
            if f[53] == 0:
                break
            a = out[r, k]
            a[:15] = ctx
            if f[54] > 0:
                j = lo + np.searchsorted(t[lo:hi], cut - int(f[54]), side="right") - 1
                if lo <= j < hi:
                    a[22] = pause(t, j, hi)
                    a[24] = j + 1 == hi
            if not f[55]:
                continue
            j = lo + np.searchsorted(t[lo:hi], cut - int(f[55]), side="right") - 1
            if j < lo or j >= hi:
                continue
            a[15] = pause(t, j, hi)
            a[16] = a[15] / (ctx[9] + 1)
            a[17] = hi - 1 - j
            for z in range(j + 1, hi):
                a[18] += e[z] == 2
                a[19] += e[z] == 1
                if e[z] == 0 and not a[28]:
                    a[28] = t[z] - t[j]
            a[20] = a[15] / (ctx[10] + 1)
            a[21] = a[15] / (ctx[11] + 1)
            a[23] = j + 1 == hi
            a[25] = (1 + f[67]) / (1 + a[17])
            a[26] = int(j > lo and e[j - 1] == 2)
            a[27] = int(j + 1 < hi and e[j + 1] == 2)
            a[29] = t[j] - t[j - 1] if j > lo else 0
    return out


if __name__ == "__main__":
    prepare_timeline()
