"""Candidate votes from buyers with common rare interests, calculated within a market."""

import numpy as np
from numba import njit

from data import DAY


@njit(cache=True)
def buyer_index(u, t, cut):
    # Dense buyer indexes are used only for array lookup. Before-cutoff bounds are explicit.
    owner = np.empty(len(u), np.int32)
    starts = np.empty(len(u) + 1, np.int32)
    ends = np.empty(len(u) + 1, np.int32)
    k = -1
    for j in range(len(u)):
        if j == 0 or u[j - 1] != u[j]:
            k += 1
            starts[k] = j
            ends[k] = j
        if t[j] < cut:
            ends[k] = j + 1
        owner[j] = k
    return owner, starts[: k + 1].copy(), ends[: k + 1].copy()


@njit(cache=True)
def votes(u, item, t, e, uid, cut, seeds, offsets, postings, owner, starts, ends, acc, buf, touched):
    found = []
    # Number of shared distinct items and affinity. Cap activity per seed and compress repeats.
    for rank in range(len(seeds)):
        i = seeds[rank]
        a, z = offsets[i], offsets[i + 1]
        step = max(1, (z - a + 119) // 120)
        interest = 1 + 1.6 * (buf[i, 0] < 0) + 1.2 * (buf[i, 3] > 0) + 0.4 * (buf[i, 1] > 1)
        weight = interest / ((4 + z - a) ** 0.48 * (1 + rank / 10) ** 0.55)
        prev = -1
        best = 0.0
        for pos in range(a, z, step):
            j = postings[pos]
            if u[j] == uid or cut - t[j] > 14 * DAY:
                continue
            other = owner[j]
            s = acc[other]
            v = weight * (1 + 0.7 * e[j]) / np.sqrt(1 + (cut - t[j]) / DAY / 4)
            if other != prev:
                if s[0] == 0:
                    found.append(other)
                s[0] += 1
                s[1] += v
                s[2] += int(buf[i, 0] < 0 and e[j] == 2)
                if rank < 5:
                    s[3] += 1
                prev = other
                best = v
            elif v > best:
                s[1] += v - best
                best = v
    score = np.empty(len(found), np.float32)
    for k in range(len(found)):
        other = found[k]
        s = acc[other]
        length = ends[other] - starts[other]
        score[k] = s[1] * np.sqrt(s[0]) * (1 + 0.3 * s[2]) / (10 + length) ** 0.57
    # Only the strongest profiles may nominate items.
    size = min(96, len(found))
    if size:
        top = np.argpartition(-score, size - 1)[:size]
        for k in top:
            other = found[k]
            s = acc[other]
            left, right = starts[other], ends[other]
            for j in range(right - 1, max(left - 1, right - 181), -1):
                age = cut - t[j]
                if age > 7 * DAY:
                    break
                i = item[j]
                b = buf[i]
                if b[0] < 0:
                    continue
                if b[0] == 0:
                    touched.append(i)
                    b[0] = 1
                strength = score[k] / (1 + age / DAY) ** 0.85
                # One vote per buyer, separate sums for favorites and contacts.
                if b[41] != k + 1:
                    b[41] = k + 1
                    b[42] += 1
                    b[43] += strength
                    b[44] = max(b[44], strength)
                    b[45] = max(b[45], s[0])
                    b[46] += s[0]
                    b[47] += s[3]
                    b[48] += int(s[0] > 1)
                    b[49] += int(age < 21600)
                    b[50] += strength * strength
                if e[j] == 1:
                    b[51] += strength
                if e[j] == 2:
                    b[52] += strength
                    b[53] += 1
                    b[54] = max(b[54], s[0])
                    b[55] += s[2]
                b[56] += strength
    for other in found:
        acc[other, :] = 0


@njit(cache=True)
def session_features(u, item, t, e, cut, start, stop, buf):
    # Profile of previous messages and returns in this market. All visits precede the cutoff.
    summary = np.zeros(16, np.float32)
    prev = -1
    session = 0
    for j in range(start, stop):
        i = item[j]
        b = buf[i]
        if prev < 0 or t[j] - t[prev] > 1800:
            session += 1
            summary[0] = 0
        summary[0] += 1
        if b[57] == 0:
            b[57] = cut - t[j]
        if b[58] != session:
            b[58] = session
            b[59] += 1
        if e[j] == 2:
            summary[1] += int(b[60] > 0)
            summary[2] += int(b[61] >= 2)
            summary[3] += int(b[59] > 1)
            summary[4] += int(cut - t[j] < DAY)
            summary[5] += int(cut - t[j] < 21600)
        if e[j] == 1:
            b[60] += 1
            summary[6] += int(cut - t[j] < DAY)
            b[62] = b[61]
        if e[j] == 0:
            b[61] += 1
            if j + 1 < stop:
                gap = t[j + 1] - t[j]
                b[63] = gap
                if gap < 1800:
                    b[64] = max(b[64], gap)
                else:
                    b[65] += 1
                if e[j + 1] == 1 and item[j + 1] == i:
                    b[66] = gap
            else:
                b[65] += 1
            b[67] += int(cut - t[j] <= DAY)
            b[68] += int(cut - t[j] <= 21600)
        if cut - t[j] <= DAY:
            summary[7] += 1
        prev = j
    summary[8] = session
    return summary
