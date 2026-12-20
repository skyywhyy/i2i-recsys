"""Bounded item-to-item search on sorted event arrays. One group = one (microcategory, region).
Times are negative seconds relative to the data collection point. History is t < cut.
"""

import numpy as np
from numba import njit

from data import DAY
from gate import choose_gate
from similar import buyer_index, session_features, votes
from walk import EXTRA, graph_fields, item_quality, walk

K = 100
FEATURES = [
    "last_age",
    "first_age",
    "views",
    "favorites",
    "messages",
    "users",
    "v7",
    "f7",
    "m7",
    "v24",
    "f24",
    "m24",
    "v6",
    "f6",
    "m6",
    "v1",
    "popularity",
    "contact_rate",
    "favorite_rate",
    "recent_share",
    "repeat_ratio",
    "same_location",
    "local_history",
    "local_contacts",
    "user_events",
    "user_favorites",
    "user_contacts",
    "user_recent",
    "anchor_age",
    "anchor_views",
    "anchor_messages",
    "anchor_pop",
    "anchor_contacted",
    "seen_events",
    "seen_age",
    "seen_fav",
    "seen_span",
    "recency_rank",
    "gap_to_anchor",
    "prev_dwell",
    "anchor_co",
    "context_co",
    "co_contacts",
    "co_favorites",
    "co_forward",
    "min_distance",
    "co_count",
    "co_strength",
    "co_cosine",
    "co_per_view",
    "pop_rank",
    "loc_rank",
    "prior",
    "prior_rank",
]
FEATURES += [
    "last_fav_age",
    "last_view_age",
    "views_after_fav",
    "return_after_hour",
    "last_action_fav",
    "view_gap",
    "dwell_sum",
    "fav_order",
    "view_order",
    "user_items",
    "fav_items",
    "last_msg_age",
    "contact_before_view",
    "actions_after",
    "activity_after_seen",
    "fav_rate_recent",
    "messages_recent_rate",
    "v1_share",
    "message_age",
    "fav_age",
    "v15",
    "user_last_event",
    "user_view_share",
    "seed_overlap",
    "neighbor_postings",
    "neighbor_score",
    "neighbor_contacts",
    "neighbor_max",
    "reserved_als_order",
    "trend_order",
]
FEATURES += [
    "knn_users",
    "knn_sum",
    "knn_max",
    "knn_overlap",
    "knn_shared",
    "knn_recent_shared",
    "knn_multiple",
    "knn_fresh",
    "knn_squared",
    "knn_fav",
    "knn_msg",
    "knn_msg_users",
    "knn_msg_overlap",
    "knn_both_msg",
    "knn_all",
    "knn_share",
    "knn_view_fraction",
    "knn_affinity",
    "knn_fav_fraction",
    "session_size",
    "msg_after_fav",
    "msg_after_repeat",
    "msg_after_return",
    "msg_day",
    "msg_6h",
    "fav_day",
    "actions_day",
    "sessions",
    "prior_fav_share",
    "prior_seen_share",
    "item_sessions",
    "last_session_gap",
    "views_before_fav",
    "last_view_dwell",
    "max_dwell",
    "session_ends",
    "personal_views_day",
    "personal_views_6h",
    "fav_delay",
    "seen_before_session",
    "last_activity_after_anchor",
    "freshness_to_user",
    "faves_per_hour",
    "viewers_per_hour",
    "views_per_hour",
    "fresh_interest",
    "fresh_contacts",
    "personal_view_ratio",
    "historical_user_rank",
    "market_size",
    "hours_active",
    "prior_view_rate",
    "recent_fav_rate",
    "user_velocity",
    "regional_contact_rate",
    "region_activity",
    "buyers_1d",
    "buyers_6h",
    "buyers_1h",
    "view_velocity",
    "unique_fraction",
    "contact_distinct_rate",
    "mean_span_per_buyer",
    "last_interval",
    "first_before_anchor",
    "affinity_source",
    "knn_overlap_fraction",
]
FEATURES += EXTRA
NF = len(FEATURES)
assert NF == 242


@njit(cache=True)
def historical_queries(u, item, t, e, cut):
    """Last view in 6h. Retain groups with future contacts only for training/evaluation."""
    queries = []
    pos = 0
    total = 0
    while pos < len(u):
        end = pos + 1
        while end < len(u) and u[pos] == u[end]:
            end += 1
        anchor = -1
        future = False
        for j in range(pos, end):
            if cut - 21600 <= t[j] < cut and e[j] == 0:
                anchor = j
            if cut <= t[j] < cut + DAY and e[j] == 2:
                future = True
        if anchor >= 0:
            total += 1
            if future:
                queries.append((u[pos], item[anchor], t[anchor]))
        pos = end
    return queries, total


@njit(cache=True)
def index_at(u, item, t, e, loc, catalog_idx, catalog_loc, size, cut):
    """Per-item counters, location as of cutoff, and CSR index of historical events."""
    stats = np.zeros((size, 27), np.float32)
    stats[:, 0] = 100 * DAY
    last_user = np.full(size, -1, np.int64)
    locations = np.zeros(size, np.int32)
    counts = np.zeros(size + 1, np.int32)
    for j in range(len(u)):
        if t[j] >= cut:
            continue
        i = item[j]
        age = cut - t[j]
        k = e[j]
        if age <= stats[i, 0]:
            if stats[i, 0] < 100 * DAY:
                stats[i, 24] = stats[i, 0]
            stats[i, 0] = age
            locations[i] = loc[j]
        elif stats[i, 24] == 0 or stats[i, 24] > age:
            stats[i, 24] = age
        stats[i, 1] = max(stats[i, 1], age)
        stats[i, 2 + k] += 1
        if k == 1 or k == 2:
            c = 17 if k == 2 else 18
            if not stats[i, c] or age < stats[i, c]:
                stats[i, c] = age
        if age <= 900 and k == 0:
            stats[i, 19] += 1
        # The input is sorted by user, so a change increments the distinct count.
        if last_user[i] != np.int64(u[j]) + 2147483648:
            stats[i, 5] += 1
            last_user[i] = np.int64(u[j]) + 2147483648
            stats[i, 23] = 0
        old = stats[i, 23]
        if age <= DAY and (old == 0 or old > DAY):
            stats[i, 20] += 1
        if age <= 21600 and (old == 0 or old > 21600):
            stats[i, 21] += 1
        if age <= 3600 and (old == 0 or old > 3600):
            stats[i, 22] += 1
        stats[i, 23] = age
        if age <= 7200:
            stats[i, 25] += int(k == 1)
            stats[i, 26] += int(k == 2)
        if age <= 7 * DAY:
            stats[i, 6 + k] += 1
        if age <= DAY:
            stats[i, 9 + k] += 1
        if age <= 21600:
            stats[i, 12 + k] += 1
        if age <= 3600 and k == 0:
            stats[i, 15] += 1
        counts[i + 1] += 1
    if cut == 0:
        active = np.zeros(size, np.bool_)
        active[catalog_idx] = True
        locations[catalog_idx] = catalog_loc
    else:
        active = stats[:, 5] > 0
    offsets = np.cumsum(counts)
    cursor = offsets[:-1].copy()
    postings = np.empty(offsets[-1], np.int32)
    for j in range(len(u)):
        if t[j] < cut:
            i = item[j]
            postings[cursor[i]] = j
            cursor[i] += 1
    for i in range(size):
        s = stats[i]
        # Smooth message counts with interactions over several time scales.
        s[16] = (
            s[2] * 0.015
            + s[3] * 0.10
            + s[4] * 0.50
            + s[6] * 0.08
            + s[7] * 0.45
            + s[8] * 2
            + s[9] * 0.35
            + s[10] * 2
            + s[11] * 7
            + s[12] * 0.48
            + s[13] * 2
            + s[14] * 6
            + s[15] * 0.5
        )
    return stats, locations, active, offsets, postings


@njit(cache=True)
def neighbors(u, item, t, e, uid, seeds, offsets, postings, cut, buf, touched):
    """Walk seed -> other buyer -> adjacent items. Bounds avoid quadratic sessions."""
    for r in range(len(seeds)):
        seed = seeds[r]
        lo, hi = offsets[seed], offsets[seed + 1]
        # Deterministic subsample on very popular items (ordered by anonymized buyer).
        stride = max(1, (hi - lo + 159) // 160)
        weight = (1.0 if r == 0 else 0.7 / np.sqrt(r)) / np.sqrt(1 + (hi - lo) / 40)
        for k in range(lo, hi, stride):
            j = postings[k]
            if u[j] == uid or cut - t[j] > 14 * DAY:
                continue
            for sign in (-1, 1):
                for dist in range(1, 17):
                    b = j + sign * dist
                    if b < 0 or b >= len(u) or u[b] != u[j] or t[b] >= cut:
                        break
                    dt = abs(t[b] - t[j])
                    if dt > DAY:
                        break
                    i = item[b]
                    if i == seed:
                        continue
                    if buf[i, 0] == 0:
                        touched.append(i)
                        buf[i, 0] = 1
                    w = weight / np.sqrt(dist * (1 + dt / 180) * (1 + (cut - t[b]) / DAY / 4))
                    buf[i, 8 if r == 0 else 9] += w
                    if e[b] == 2:
                        buf[i, 10] += w
                    if e[b] == 1:
                        buf[i, 11] += w
                    if sign == 1:
                        buf[i, 12] += w
                    if buf[i, 13] == 0 or buf[i, 13] > dist:
                        buf[i, 13] = dist
                    buf[i, 14] += 1
                    buf[i, 15] += w * (1 + (e[b] == 1) + 4 * (e[b] == 2))


@njit(cache=True)
def expanded(u, item, t, e, uid, seeds, offsets, postings, cut, buf, touched):
    """Broader item-to-item search. Discount repeated actions and count distinct seed support."""
    for r in range(len(seeds)):
        seed = seeds[r]
        lo, hi = offsets[seed], offsets[seed + 1]
        stride = max(1, (hi - lo + 95) // 96)
        weight = (1 + 0.9 * (buf[seed, 3] > 0) + 1.2 * (buf[seed, 0] < 0)) / (
            (1 + r) ** 0.30 * (3 + hi - lo) ** 0.43
        )
        for k in range(lo, hi, stride):
            j = postings[k]
            if u[j] == uid or cut - t[j] > 10 * DAY:
                continue
            for sign in (-1, 1):
                for dist in range(1, 25):
                    h = j + sign * dist
                    if h < 0 or h >= len(u) or u[j] != u[h] or t[h] >= cut:
                        break
                    dt = abs(t[h] - t[j])
                    if dt > DAY:
                        break
                    i = item[h]
                    b = buf[i]
                    if i == seed or b[0] < 0:
                        continue
                    if b[0] == 0:
                        touched.append(i)
                        b[0] = 1
                    if b[32] != r + 1:
                        b[32] = r + 1
                        b[33] += 1
                        b[34] = 0
                    # Position j is a stable key within the seed's postings.
                    if b[34] != j + 1:
                        b[34] = j + 1
                        b[35] += 1
                    w = weight / ((1 + dt / 90) ** 0.33 * (dist**0.32) * (1 + (cut - t[h]) / DAY))
                    b[36] += w
                    if e[h] == 2:
                        b[37] += w
                    b[38] = max(b[38], w)


@njit(cache=True)
def generate(
    u,
    item,
    t,
    e,
    ids,
    queries,
    cut,
    stats,
    loc,
    active,
    offsets,
    postings,
    popular,
    byloc,
    loc_ptr,
    msg_u,
    msg_i,
    msg_t,
    variant,
    recommendations,
    trending,
    limit,
    table,
):
    """Build and score candidates using only past events. Return dense IDs, -1 for padding."""
    n = len(queries)
    result = np.full((n, limit), -1, np.int32)
    X = np.zeros((n, limit, NF), np.float32)
    # Scratch space is shared across requests, cleared only for touched items.
    # Column 0 marks membership (0 unseen, 1 candidate, -1 excluded).
    # Columns 1:8 are personal signals, 8:16 are graph signals in FEATURES[33:48] order.
    # Columns 16:19 are regional rank, location rank and the first-stage score.
    buf = np.zeros((len(ids), 132), np.float32)
    owner, starts, ends = buyer_index(u, t, cut)
    acc = np.zeros((len(starts), 8), np.float32)
    quality = item_quality(item, t, e, cut, starts, ends, stats)
    market_size = (stats[:, 5] > 0).sum()
    contact_rate = stats[:, 11].sum() / (1 + stats[:, 9].sum())
    volume = stats[:, 9].sum()
    geo = np.zeros((len(loc_ptr), 2), np.int32)
    for row in range(n):
        uid, anchor_id, anchor_time = queries[row]
        a = np.searchsorted(ids, anchor_id)
        start = np.searchsorted(u, uid)
        stop = np.searchsorted(u, uid, side="right")
        while stop > start and t[stop - 1] >= cut:
            stop -= 1
        touched = [a]
        buf[a, 0] = -1
        seeds = [a]
        recency = 0
        nfav, nview, last_message = 0, 0, 0
        fav, msg, recent, anchor_msg = 0, 0, 0, 0
        for j in range(stop - 1, start - 1, -1):
            i = item[j]
            geo[loc[i], 0] += 1
            geo[loc[i], 1] += int(e[j] == 2)
            fav += int(e[j] == 1)
            msg += int(e[j] == 2)
            recent += int(cut - t[j] <= 21600)
            anchor_msg += int(i == a and e[j] == 2)
            if buf[i, 0] == 0:
                touched.append(i)
                buf[i, 0] = 1
                recency += 1
                if len(seeds) < 64:
                    seeds.append(i)
                buf[i, 2] = cut - t[j]
                buf[i, 5] = recency
                buf[i, 6] = anchor_time - t[j]
                if j + 1 < stop:
                    buf[i, 7] = t[j + 1] - t[j]
            b = buf[i]
            if e[j] == 2 and last_message == 0:
                last_message = cut - t[j]
            if b[1] == 0:
                b[23] = int(e[j] == 1)
                b[28] = stop - 1 - j
            if e[j] == 1 and b[19] == 0:
                b[19] = cut - t[j]
                b[21] = b[29]
                nfav += 1
                b[26] = nfav
            if e[j] == 0:
                b[29] += 1
                if b[20] == 0:
                    b[20] = cut - t[j]
                    nview += 1
                    b[27] = nview
                if b[30] > 0:
                    b[24] = max(b[24], cut - t[j] - b[30])
                    b[22] += int(cut - t[j] - b[30] > 3600)
                b[30] = cut - t[j]
                if j + 1 < stop:
                    b[25] += min(t[j + 1] - t[j], 300)
            buf[i, 1] += 1
            buf[i, 3] += int(e[j] == 1)
            buf[i, 4] = cut - t[j] - buf[i, 2]

        # Ban prior messages by raw (user, item), even if metadata changed.
        for j in range(np.searchsorted(msg_u, uid), np.searchsorted(msg_u, uid, side="right")):
            if msg_t[j] >= cut:
                continue
            i = np.searchsorted(ids, msg_i[j])
            if i < len(ids) and ids[i] == msg_i[j]:
                if buf[i, 0] == 0:
                    touched.append(i)
                buf[i, 0] = -1

        neighbors(u, item, t, e, uid, seeds[:6], offsets, postings, cut, buf, touched)
        if variant == 1:
            for rank in range(recommendations.shape[1]):
                i = recommendations[row, rank]
                if i < 0:
                    break
                if buf[i, 0] == 0:
                    touched.append(i)
                    buf[i, 0] = 1
                buf[i, 39] = rank + 1
        profile = session_features(u, item, t, e, cut, start, stop, buf)
        if variant >= 2:
            expanded(u, item, t, e, uid, seeds[:18], offsets, postings, cut, buf, touched)
            if variant == 3:
                votes(
                    u,
                    item,
                    t,
                    e,
                    uid,
                    cut,
                    seeds,
                    offsets,
                    postings,
                    owner,
                    starts,
                    ends,
                    acc,
                    buf,
                    touched,
                )
            for rank in range(len(trending)):
                i = trending[rank]
                if buf[i, 0] == 0:
                    touched.append(i)
                    buf[i, 0] = 1
                buf[i, 40] = rank + 1
        # Backfill scans beyond 100 if popular items are disallowed.
        available = 0
        for j in range(len(popular)):
            i = popular[j]
            if buf[i, 0] < 0:
                continue
            if buf[i, 0] == 0:
                touched.append(i)
                buf[i, 0] = 1
            buf[i, 16] = j + 1
            available += 1
            if available >= 160:
                break
        city = loc[a]
        for j in range(loc_ptr[city], min(loc_ptr[city + 1], loc_ptr[city] + 50)):
            i = byloc[j]
            if buf[i, 0] == 0:
                touched.append(i)
                buf[i, 0] = 1
            buf[i, 17] = j - loc_ptr[city] + 1

        valid = []
        scores = []
        for i in touched:
            b = buf[i]
            if b[0] < 0 or not active[i]:
                continue
            score = 0.0
            if b[1] > 0:
                score += (3 + 3 * b[3] + np.log1p(b[1])) / ((b[5] + 2) ** 0.75 * (1 + b[2] / DAY) ** 0.5)
            score += 0.5 * b[15] * (1 + min(stats[i, 11], 5) * 0.15) / (1 + stats[i, 5] / 100) ** 0.25
            if b[16] > 0:
                score += 0.85 / (b[16] + 2) ** 0.78
            if b[17] > 0:
                score += 0.55 / (b[17] + 2) ** 0.8
            if loc[i] == city:
                score *= 1.25
            if variant == 1 and b[39] > 0:
                score += 0.52 / (b[39] + 2) ** 0.78
            if variant >= 2:
                if b[40] > 0:
                    score += 0.7 / (b[40] + 2) ** 0.78
                # Favour recency, multi-seed support and contacted or repeatedly viewed items.
                score += 0.34 * (b[36] + 4 * b[37]) * (1 + b[33] ** 0.5) / (1 + stats[i, 5] / 50) ** 0.45
                if b[3] > 0:
                    score += 1.3 / (1 + b[26]) ** 0.8
                if b[1] >= 2:
                    score += 0.21 / (1 + b[5]) ** 0.6
                score *= (1 + 0.3 * min(4, stats[i, 11])) / (1 + stats[i, 0] / DAY) ** 0.44
                if variant == 3:
                    b[69] = (b[43] + 0.7 * b[51] + 4 * b[52] + 0.3 * b[44]) / (2 + stats[i, 5]) ** 0.35
                    score += 1.2 * b[69]
                    if b[1] > 0:
                        score += 0.10 / (1 + b[5] / 20)
            b[18] = score
            valid.append(i)
            scores.append(-score)
        initial = np.asarray(scores)
        if len(valid) > limit:
            cutoff = np.partition(initial, limit - 1)[limit - 1]
            head = np.flatnonzero(initial <= cutoff)
            order = head[np.argsort(initial[head], kind="mergesort")]
        else:
            order = np.argsort(initial, kind="mergesort")
        max_vote = 0.0
        best_hist = 0.0
        for i in valid:
            max_vote = max(max_vote, buf[i, 69])
            best_hist = max(best_hist, buf[i, 29])
        chosen = []
        # During bootstrap, the untrained retrieval stage uses 160 heuristic
        # candidates plus 40 from the graph. The learned stage only needs 100 ranks.
        prefix = 160 if not len(table) and limit == 200 else 100
        for r in range(min(prefix, limit, len(valid))):
            i = valid[order[r]]
            chosen.append(i)
            buf[i, 130] = r + 1
        me = owner[start] if start < stop else -1
        bridges = walk(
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
            0,
            anchor_time,
        )
        walk(
            item,
            t,
            e,
            cut,
            bridges,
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
            1,
            anchor_time,
        )
        extras = []
        weights = []
        for i in touched:
            b = buf[i]
            if b[0] < 0 or not active[i] or b[130] > 0:
                continue
            extras.append(i)
            weights.append(-(0.75 * b[123] + b[126] + 0.035 * b[18] + 0.07 * (b[1] > 0)))
        for idx in np.argsort(np.asarray(weights), kind="mergesort"):
            if len(chosen) >= limit:
                break
            chosen.append(extras[idx])
        if len(table):
            # Preserve the old heuristic rank as a feature, never truncate by it.
            chosen = choose_gate(
                touched,
                active,
                buf,
                stats,
                loc,
                geo,
                city,
                quality,
                profile,
                max_vote,
                contact_rate,
                table,
                min(limit, 240),
            )
            # Preserve the original 100 exactly. Add an independent local, fresh source.
            if limit > 240:
                for i in chosen:
                    buf[i, 131] = 1
                for j in range(loc_ptr[city], loc_ptr[city + 1]):
                    if len(chosen) >= limit:
                        break
                    i = recommendations[j, 0]
                    if buf[i, 0] < 0 or buf[i, 131] > 0 or stats[i, 5] == 0:
                        continue
                    if buf[i, 0] == 0:
                        touched.append(i)
                        buf[i, 0] = 1
                    chosen.append(i)

        for r in range(len(chosen)):
            i = chosen[r]
            result[row, r] = i
            f = X[row, r]
            s, b = stats[i], buf[i]
            f[:17] = s[:17]
            f[17] = (s[4] + 0.5) / (s[2] + 20)
            f[18] = (s[3] + 1) / (s[2] + 15)
            f[19] = (s[9] + 1) / (s[6] + 7)
            f[20] = s[2] / (s[5] + 1)
            f[21] = loc[i] == city
            f[22:24] = geo[loc[i]]
            f[24], f[25], f[26], f[27] = stop - start, fav, msg, recent
            f[28], f[29], f[30], f[31], f[32] = (
                cut - anchor_time,
                stats[a, 2],
                stats[a, 4],
                stats[a, 16],
                anchor_msg,
            )
            f[33:48] = b[1:16]
            f[48] = b[8] / np.sqrt(1 + stats[i, 5])
            f[49] = b[15] / (s[2] + 5)
            f[50:53] = b[16:19]
            f[53] = r + 1
            if len(table):
                f[53] = b[130] if b[130] > 0 else 200.0
            f[54:63] = b[19:28]
            f[63], f[64], f[65] = recency, nfav, last_message
            f[66], f[67] = int(last_message > b[2] and b[2] > 0), b[28]
            f[68] = int(b[2] > s[0])
            f[69] = (s[10] + 0.5) / (s[9] + 5)
            f[70] = (s[11] + 0.25) / (s[9] + 10)
            f[71] = (s[15] + 0.1) / (s[12] + 1)
            f[72:75] = s[17:20]
            f[75] = int(s[0] == b[2])
            f[76] = b[29] / (s[2] + 0.1)
            f[77] = b[33]
            f[78:84] = b[35:41]
            f[84:99] = b[42:57]
            f[99] = b[69] / (max_vote + 1e-8)
            f[100] = b[42] / (s[5] + 2)
            f[101] = b[43] / (s[20] + 2)
            f[102] = b[51] / (b[43] + 0.005)
            f[103:112] = profile[:9]
            f[112] = profile[1] / (msg + 0.2)
            f[113] = profile[2] / (msg + 0.2)
            f[114] = b[59]
            f[115] = profile[8] - b[58] if b[1] > 0 else -1
            f[116:119] = b[62:65]
            f[119] = b[65]
            f[120:122] = b[67:69]
            f[122] = b[66]
            f[123] = b[57]
            f[124] = anchor_time - (cut - s[0])
            f[125] = s[0] / (cut - anchor_time)
            span = 1 + min(s[1], DAY) / 3600
            f[126] = (s[10] + 0.1) / span
            f[127] = s[20] / span
            f[128] = s[9] / span
            f[129:131] = s[25:27]
            f[131] = b[29] / (best_hist + 0.01)
            f[132] = b[5] / (recency + 1)
            f[133] = market_size
            f[134] = (s[1] - s[0]) / 3600
            f[135] = (s[6] - s[9]) / (s[2] + 2)
            f[136] = (s[13] + 0.2) / (s[21] + 4)
            f[137] = (recent + 0.2) / (stop - start + 1)
            f[138] = contact_rate
            f[139] = volume
            f[140:143] = s[20:23]
            f[143] = (s[21] + 1) / (s[20] + 4)
            f[144] = s[20] / (s[9] + 0.5)
            f[145] = (s[11] + 0.2) / (s[20] + 6)
            f[146] = (s[1] - s[0]) / (1 + s[5])
            f[147] = max(0, s[24] - s[0])
            f[148] = s[1] - (cut - anchor_time)
            f[149] = b[69]
            f[150] = b[45] / (recency + 1)
            graph_fields(f, b, s, quality[i], recency, contact_rate, cut, anchor_time)
        for i in touched:
            buf[i, :] = 0
        for j in range(start, stop):
            geo[loc[item[j]], :] = 0
    return X, result
