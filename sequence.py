"""Sparse buyer vectors and directed interactions on the shortlisted items."""

import numpy as np
from numba import njit

from data import DAY

VECTOR = [
    "audience_dot",
    "audience_normalized",
    "audience_max",
    "audience_msg",
    "audience_fav",
    "audience_last5",
    "audience_anchor",
    "audience_strong",
    "audience_return",
    "exact_pair_mass",
    "fast_pair",
    "next_item",
    "prev_item",
    "after_msg",
    "pair_near",
    "pair_after",
    "pair_day",
    "pair_first",
    "pair_reversed",
    "pair_msg",
    "pair_ordered",
    "pair_last",
    "pair_max",
    "pair_engaged",
    "pair_bidirectional",
    "day_contact_lift",
    "fresh_priority",
    "contact_velocity",
    "seen_at_start",
    "post_session",
    "since_personal",
    "seen_is_last",
    "sole_buyer",
    "others_today",
    "others_fav",
    "others_recent",
    "old_viewers",
    "other_view_rate",
    "relative_age",
    "view_gap_personal",
    "prior_age",
    "contact_delay",
    "recent_to_prior",
]


WIDTH = len(VECTOR)


@njit(cache=True)
def augment(X, candidates, queries, group, cut, stats, offsets, postings):
    u, item, t, e, _, _, _, ids = group
    # Inverted index. Each listing has a sparse vector indexed by buyer.
    # For every query, form a weighted sum of its seeds, excluding the query buyer.
    dim = WIDTH
    out = np.zeros((len(X), X.shape[1], dim), np.float32)
    user = np.empty(len(u), np.int32)
    count = 0
    for j in range(len(u)):
        if j == 0 or u[j] != u[j - 1]:
            count += 1
        user[j] = count - 1
    acc = np.zeros((count, 8), np.float32)
    mark = np.zeros(len(ids), np.int32)
    for row in range(len(X)):
        uid, anchor, ta = queries[row]
        lo = np.searchsorted(u, uid)
        hi = np.searchsorted(u, uid, side="right")
        while hi > lo and t[hi - 1] >= cut:
            hi -= 1
        touched = []
        seeds = []
        s0 = ta
        for j in range(hi - 1, lo - 1, -1):
            if s0 - t[j] > 1800:
                break
            s0 = t[j]
        for j in range(hi - 1, lo - 1, -1):
            seed = item[j]
            if mark[seed]:
                continue
            r = len(seeds)
            mark[seed] = r + 1
            seeds.append(seed)
            left, right = offsets[seed], offsets[seed + 1]
            w0 = (1 + e[j] + (ids[seed] == anchor) * 0.4) / np.sqrt(
                (4 + stats[seed, 5]) * (1 + r * 0.25) * (1 + (cut - t[j]) / DAY)
            )
            last = -1
            for k in range(left, right):
                z = postings[k]
                if u[z] == uid or cut - t[z] > 10 * DAY:
                    continue
                v = user[z]
                b = acc[v]
                w = w0 * (1 + e[z]) / np.sqrt(1 + (cut - t[z]) / DAY)
                if v != last:
                    if b[0] == 0:
                        touched.append(v)
                    last = v
                    b[1] += 1
                    b[2] += int(r < 5)
                    b[3] += int(ids[seed] == anchor)
                    b[4] += int(e[j] > 0)
                    b[5] = 0
                b[0] += max(0.0, w - b[5])
                b[5] = max(w, b[5])
                if w > b[6]:
                    b[6], b[7] = w, z
            if len(seeds) >= 40:
                break
        for k in range(X.shape[1]):
            i = candidates[row, k]
            if i < 0:
                break
            a = out[row, k]
            f = X[row, k]
            last = -1
            prior = 0
            for p in range(offsets[i], offsets[i + 1]):
                j = postings[p]
                if u[j] == uid:
                    if e[j] == 0 and t[j] < s0:
                        prior += 1
                    continue
                v = user[j]
                b = acc[v]
                if b[0] == 0 or cut - t[j] > DAY * 10:
                    continue
                # A seen candidate should not vote for itself.
                if mark[i] > 0 and b[1] == 1:
                    continue
                z = int(b[7])
                gap = abs(t[j] - t[z])
                w = b[0] / np.sqrt(1 + (cut - t[j]) / DAY)
                if last != v:
                    a[0] += w
                    a[2] = max(a[2], w)
                    a[5] += w * b[2]
                    a[6] += w * b[3]
                    a[7] += w * b[4]
                else:
                    a[8] += w
                last = v
                a[3] += w * (e[j] == 2)
                a[4] += w * (e[j] == 1)
                if item[z] == i:
                    continue
                d = j - z
                val = w / np.sqrt((1 + gap / 300) * abs(d))
                a[9] += val
                a[10] += w * (gap <= 60)
                a[11] += w * (d == 1)
                a[12] += w * (d == -1)
                a[13] += val * (d > 0 and e[z] == 2)
                a[14] += val * (abs(d) <= 4)
                a[15] += val * (d > 0)
                a[16] += val * (cut - t[j] <= DAY)
                a[17] += val * (ids[item[z]] == anchor)
                a[18] += val * (d < 0)
                a[19] += val * (e[j] == 2)
                a[20] += w * (0 < d <= 5 and e[j] == 2)
                a[21] += val * (cut - t[j] <= 7200)
                a[22] = max(a[22], val)
                a[23] += val * (e[j] > 0 or e[z] > 0)
            a[1] = a[0] / np.sqrt(2 + f[5])
            a[24] = np.sqrt(a[15] * a[18])
            a[25] = (f[11] + 0.3) / (f[9] + 5) / ((f[4] - f[11] + 0.5) / (f[2] - f[9] + 10))
            a[26] = DAY / max(DAY, f[1]) + 0.3 * np.log1p(f[9]) + 0.1 * np.log1p(f[2])
            a[27] = (f[14] + 0.2) / (f[11] + 1)
            a[28] = prior
            a[29] = int(f[1] < cut - s0)
            a[30] = f[34] - f[0] if f[33] else 0
            a[31] = int(f[33] > 0 and f[0] == f[34])
            a[32] = int(f[5] == 1 and f[33] > 0)
            a[33] = f[9] - f[120]
            a[34] = f[3] - f[35]
            a[35] = f[12] - f[121]
            a[36] = f[5] - f[140]
            a[37] = (f[4] + 0.15) / (3 + f[2] - f[33] + f[35])
            a[38] = (f[1] + 1) / (cut - s0 + 1)
            a[39] = f[55] - f[54] if f[54] and f[55] else 0
            a[40] = (f[1] - f[34]) if f[33] else 0
            a[41] = f[72] - f[0] if f[72] else 0
            a[42] = (f[12] + 1) / (f[9] - f[12] + 2)
        for i in seeds:
            mark[i] = 0
        for v in touched:
            acc[v, :] = 0
    return out
