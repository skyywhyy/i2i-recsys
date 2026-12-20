"""Cross-market buyer behaviour and within-query competition. All times precede the cutoff."""

import numpy as np
from numba import njit

from data import DAY

HABITS = [
    "delayed_contact_rate",
    "favorite_contact_rate",
    "instant_contact_rate",
    "repeat_contact_rate",
    "typical_delay",
    "contacts_per_session",
    "idle_seconds",
    "last_session_size",
    "recent_sessions",
    "recent_contacts",
    "repeat_view_share",
]
PAIR_SIGNALS = [
    "return_prior",
    "favorite_prior",
    "delay_distance",
    "attention_share",
    "personal_interest",
    "personal_interest_share",
    "revisit_position",
    "audience_per_recent_viewer",
    "co_contact_confidence",
    "overlap_per_buyer",
    "fresh_contact_rate",
    "recent_demand",
    "market_contact_lift",
    "early_traction",
    "new_since_last_view",
    "new_in_session",
    "ordinal_share",
    "direct_share",
    "recent_local_share",
    "discovery_share",
]


N_HABITS = len(HABITS)
N_PAIRS = len(PAIR_SIGNALS)


@njit(cache=True)
def habits(users, cut, u, t, e, item):
    """Estimate how often the buyer returns before messaging across all categories."""
    out = np.zeros((len(users), N_HABITS), np.float32)
    for r in range(len(users)):
        lo = np.searchsorted(u, users[r])
        end = np.searchsorted(u, users[r], side="right")
        hi = lo + np.searchsorted(t[lo:end], cut)
        if lo == hi:
            continue
        first = {}
        views = {}
        favorites = set()
        sessions = 0
        messages = 0
        delays = []
        repeated = 0
        a = out[r]
        for j in range(lo, hi):
            if j == lo or t[j] - t[j - 1] > 1800:
                sessions += 1
                a[7] = 0
                a[8] += t[j] >= cut - DAY
            a[7] += 1
            i = item[j]
            if e[j] == 0:
                if i not in first:
                    first[i] = t[j]
                    views[i] = 1
                else:
                    views[i] += 1
                    repeated += 1
            elif e[j] == 1:
                favorites.add(i)
            else:
                messages += 1
                a[9] += t[j] >= cut - 3600
                a[1] += i in favorites
                if i in first:
                    delay = t[j] - first[i]
                    delays.append(delay)
                    a[0] += delay >= 1800
                    a[2] += delay < 60
                    a[3] += views[i] > 1
        # Shrink extreme estimates from buyers with few historical messages.
        for col in range(4):
            a[col] = (a[col] + 0.5) / (messages + 2)
        if delays:
            a[4] = np.median(np.asarray(delays))
        a[5] = messages / (sessions + 1)
        a[6] = cut - t[hi - 1]
        a[10] = repeated / (hi - lo)
    return out


@njit(cache=True)
def competition(x, profile):
    """Compare revisits and discovery separately, so a favorite needn't dominate both."""
    out = np.zeros((len(x), x.shape[1], N_PAIRS), np.float32)
    for r in range(len(x)):
        p = profile[r]
        seen = 0
        for k in range(x.shape[1]):
            f = x[r, k]
            if not f[53]:
                break
            a = out[r, k]
            if f[33] > 0:
                seen += 1
                a[0] = p[0] * np.sqrt(f[33])
                a[1] = p[1] * f[35]
                a[2] = abs(np.log1p(f[34] + f[36]) - np.log1p(p[4]))
                a[3] = f[60] / (f[24] + 1)
                a[4] = (f[33] + 2 * f[35] + 0.25 * np.log1p(f[60])) / np.sqrt(1 + f[34] / 3600)
                a[5] = a[4]
                a[6] = seen
            a[7] = f[242] / (f[140] + 1)
            a[8] = (f[94] + f[155]) / (0.01 + f[85] + f[152])
            a[9] = f[87] / (f[84] + 1)
            a[10] = (f[14] + 0.3) / (f[141] + 4)
            a[11] = (f[141] + 1) / (f[140] + 2)
            a[12] = a[10] / (f[138] + 0.01)
            a[13] = (1 + f[15] + 2 * f[13] + 6 * f[14] + 0.3 * f[9] + 3 * f[11] + 0.2 * f[140]) / (
                (1 + f[1] / DAY) ** 0.55 * (1 + f[0] / 7200) ** 0.75 * (1 + f[5]) ** 0.25
            )
            a[14] = 0 < f[1] < f[28]
            a[15] = 0 < f[1] < p[6] + 1800
            a[16] = f[33] / (f[24] + 1)
            a[17] = f[152]
            a[18] = a[13] * f[21]
            if not f[33]:
                a[19] = (f[203] + 0.35 * f[206] + f[85]) / (1 + f[5]) ** 0.25
        for col in (5, 17, 18, 19):
            total = out[r, :, col].sum()
            if total > 0:
                out[r, :, col] /= total
    return out
