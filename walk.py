"""Two bounded walks on the pre-cutoff buyer–listing graph."""

import numpy as np
from numba import njit

from data import DAY

EXTRA = [
    "direct_buyers",
    "direct_mass",
    "direct_max",
    "direct_fav",
    "direct_msg",
    "direct_24h",
    "direct_2h",
    "direct_concentration",
    "direct_overlap",
    "direct_support",
    "direct_high_intent",
    "direct_both",
    "direct_contacted_seed",
    "direct_anchor",
    "direct_lag",
    "direct_session",
    "direct_after",
    "direct_recent",
    "direct_focused",
    "direct_activity",
    "direct_active_days",
    "direct_same_query",
    "direct_contact_weight",
    "direct_revisit",
    "direct_sim_max",
    "direct_unique_seed",
    "second_buyers",
    "second_mass",
    "second_max",
    "second_fav",
    "second_msg",
    "second_24h",
    "second_2h",
    "second_concentration",
    "second_overlap",
    "second_support",
    "second_high_intent",
    "second_both",
    "second_contacted_seed",
    "second_anchor",
    "second_lag",
    "second_session",
    "second_after",
    "second_recent",
    "second_focused",
    "second_activity",
    "second_active_days",
    "second_same_query",
    "second_contact_weight",
    "second_revisit",
    "second_sim_max",
    "second_unique_seed",
    "direct_strength",
    "direct_relative",
    "direct_rank",
    "second_strength",
    "second_relative",
    "second_rank",
    "direct_per_user",
    "direct_per_recent",
    "direct_msg_share",
    "direct_share_of_contacts",
    "direct_focus_ratio",
    "second_per_user",
    "second_per_recent",
    "second_msg_share",
    "second_to_direct",
    "graph_delta",
    "graph_position",
    "seed_ratio",
    "direct_sim_per_user",
    "item_end_rate",
    "item_burst",
    "item_return_ratio",
    "item_engaged",
    "item_fast_message",
    "item_after_favorite",
    "item_quick_rate",
    "item_delayed_rate",
    "item_repeat_msg",
    "item_user_depth",
    "item_viewer_depth",
    "item_messaging_depth",
    "item_inactive_time",
    "market_adjusted",
    "recency_ratio",
    "contact_lift",
    "fav_lift",
    "recency_lift",
    "volume_lift",
    "last_to_mean_gap",
]


@njit(cache=True)
def item_quality(item, t, e, cut, starts, ends, stats):
    # Each buyer is scanned only up to the common cutoff. Measure other buyers' intent.
    a = np.zeros((len(stats), 12), np.float32)
    last = np.full(len(stats), -1, np.int32)
    prev_fav = np.full(len(stats), -1, np.int32)
    for k in range(len(starts)):
        l, r = starts[k], ends[k]
        if l == r:
            continue
        weight = 1 / np.sqrt(2 + r - l)
        for j in range(l, r):
            i = item[j]
            b = a[i]
            p = last[i]
            seen = p >= l
            elapsed = t[j] - t[p] if seen else 0
            if e[j] == 0:
                gap = t[j + 1] - t[j] if j + 1 < r else 10000000
                b[0] += int(gap > 1800)
                b[1] += int(0 <= gap < 5)
                b[2] += int(seen and elapsed > 1800)
                b[3] += int(30 <= gap <= 1800)
                b[10] += weight
            elif e[j] == 1:
                prev_fav[i] = j
            else:
                b[4] += int(seen and elapsed <= 60)
                b[5] += int(prev_fav[i] >= l)
                b[6] += int(seen and elapsed < 10)
                b[7] += int(seen and elapsed > 1800)
                b[8] += int(seen and p > l)
                b[11] += weight
            if not seen:
                b[9] += weight
            last[i] = j
    for i in range(len(stats)):
        s = stats[i]
        for j in range(12):
            denom = s[2] if j < 4 or j == 10 else (s[5] if j == 9 else s[4])
            a[i, j] /= denom + 2
    return a


@njit(cache=True)
def walk(
    item,
    t,
    e,
    cut,
    seeds,
    offsets,
    postings,
    owner,
    starts,
    ends,
    me,
    acc,
    buf,
    touched,
    stats,
    pass_id,
    anchor_time,
):
    # Score each neighboring buyer once, with extra credit for rare common interests.
    found = []
    cap = 26 if pass_id == 0 else 20
    for rank in range(min(len(seeds), cap)):
        seed = seeds[rank]
        a, z = offsets[seed], offsets[seed + 1]
        b = buf[seed]
        heavy = (b[0] < 0 or b[3] > 0) if pass_id == 0 else (b[74] > 0)
        ref = cut - b[2] if pass_id == 0 and b[2] > 0 else anchor_time
        mass = (1.0 + 1.25 * heavy + 0.45 * (b[1] > 1)) / (
            (stats[seed, 5] + 5) ** 0.46 * (1 + rank * 0.28) ** 0.75
        )
        cap_events = (760 if rank < 3 else 230) if pass_id == 0 else 128
        step = max(1, (z - a + cap_events - 1) // cap_events)
        mass *= step**0.55
        prev = -1
        best = 0.0
        for pos in range(a, z, step):
            j = postings[pos]
            who = owner[j]
            age = cut - t[j]
            if who == me or age > 9 * DAY:
                continue
            s = acc[who]
            # Both temporal distance to the query and event strength matter.
            w = mass * (1 + 0.8 * e[j]) / np.sqrt((1 + age / 172800) * (1 + abs(ref - t[j]) / 21600))
            if s[0] == 0:
                found.append(who)
            if prev != who:
                prev = who
                best = 0.0
                s[0] += 1
                s[2] += int(heavy)
                s[3] += int(rank == 0)
            if w > best:
                s[1] += w - best
                best = w
            if w > s[4]:
                s[4] = w
                s[5] = t[j]
            if e[j] == 2:
                s[6] = 1
            if abs(t[j] - ref) < 3600:
                s[7] += 1
    base = 70 + 26 * pass_id
    key = 122 + pass_id * 3
    strength = np.empty(len(found), np.float32)
    for k in range(len(found)):
        who = found[k]
        s = acc[who]
        strength[k] = s[1] * np.sqrt(s[0]) / (6 + ends[who] - starts[who]) ** 0.63
    size = min(280 if pass_id == 0 else 160, len(found))
    if size > 0:
        rows = np.argpartition(-strength, size - 1)[:size]
        for k in rows:
            who = found[k]
            s = acc[who]
            l, r = starts[who], ends[who]
            length = r - l
            span = (t[r - 1] - t[l]) / 86400
            weight = strength[k]
            for j in range(r - 1, max(l - 1, r - 161), -1):
                age = cut - t[j]
                if age > 6 * DAY:
                    break
                i = item[j]
                b = buf[i]
                if b[0] < 0:
                    continue
                if b[0] == 0:
                    touched.append(i)
                    b[0] = 1
                dt = abs(s[5] - t[j])
                value = weight / np.sqrt((1 + age / 43200) * (1 + dt / 21600))
                if e[j] == 1:
                    b[base + 3] += value
                elif e[j] == 2:
                    b[base + 4] += value
                    b[base + 11] += int(s[6] > 0)
                    b[base + 22] += s[0]
                if b[128 + pass_id] == who + 1:
                    b[base + 23] += value
                    continue
                b[128 + pass_id] = who + 1
                b[base] += 1
                b[base + 1] += value
                b[base + 2] = max(b[base + 2], value)
                b[base + 5] += int(age < DAY)
                b[base + 6] += int(age < 7200)
                b[base + 7] += value * value
                b[base + 8] = max(b[base + 8], s[0])
                b[base + 9] += s[0]
                b[base + 10] += int(s[2] > 0)
                b[base + 12] += s[6]
                b[base + 13] += s[3]
                b[base + 14] += value / (1 + dt / 90)
                b[base + 15] += int(dt < 900)
                b[base + 16] += int(t[j] > s[5])
                b[base + 17] += int(s[7] > 0)
                b[base + 18] += int(length < 15)
                b[base + 19] += 1 / np.sqrt(1 + length)
                b[base + 20] += span
                b[base + 21] += int(abs(anchor_time - t[j]) < 3600)
                b[base + 24] = max(b[base + 24], weight)
                b[base + 25] += int(s[0] > 1)
    for who in found:
        acc[who, :] = 0
    picks = []
    scores = []
    for i in touched:
        b = buf[i]
        if b[base] <= 0 or b[0] < 0:
            continue
        z = stats[i]
        v = (b[base + 1] + 0.9 * b[base + 3] + 4 * b[base + 4] + 0.35 * b[base + 14]) / (4 + z[5]) ** 0.25
        v *= ((1 + z[11] * 1.8 + z[10] * 0.35) / (9 + z[9])) ** 0.32 / (1 + z[0] / DAY) ** 0.5
        b[key] = v
        picks.append(i)
        scores.append(-v)
    order = np.argsort(np.asarray(scores), kind="mergesort")
    out = []
    for rank in range(len(order)):
        i = picks[order[rank]]
        b = buf[i]
        b[key + 1] = b[key] / (1e-10 - scores[order[0]])
        b[key + 2] = rank + 1
        if b[1] == 0 and len(out) < 20:
            out.append(i)
    return out


@njit(cache=True)
def graph_fields(f, b, s, q, recency, contact_rate, cut, anchor_time):
    f[151:209] = b[70:128]
    f[209] = b[70] / (s[5] + 1)
    f[210] = b[75] / (s[20] + 1)
    f[211] = b[74] / (b[71] + 1e-5)
    f[212] = b[92] / (1 + s[4])
    f[213] = b[88] / (1 + b[70])
    f[214] = b[96] / (s[5] + 1)
    f[215] = b[101] / (s[20] + 1)
    f[216] = b[100] / (b[97] + 1e-5)
    f[217] = b[97] / (b[71] + 0.0001)
    f[218] = b[126] - b[123]
    f[219] = b[130]
    f[220] = b[78] / (recency + 1)
    f[221] = b[79] / (1 + b[70])
    f[222:234] = q
    f[234] = s[0] / (s[1] + 1)
    f[235] = (s[11] + 0.2) / (5 + s[9]) / (contact_rate + 0.005)
    f[236] = (s[0] + 1) / (cut - anchor_time + 1)
    f[237] = (s[11] + 0.2) / (4 + s[9]) / ((s[4] + 0.5) / (s[2] + 10))
    f[238] = (s[10] + 0.2) / (4 + s[9]) / ((s[3] + 0.5) / (s[2] + 10))
    f[239] = (s[22] + 0.3) / (2 + s[20])
    f[240] = (s[9] + 0.5) / (2 + s[5])
    f[241] = s[0] * (s[5] + 1) / (s[1] + 60)
