"""Assemble ranker inputs in batches and draw the training sample.

The 3-D NumPy arrays have axes [request, candidate, feature]. In the raw array
columns 0..241 come from retrieval and 242..284 from the buyer graph. Timeline,
relative scores and intent are computed later. See reports/feature_map.csv for
the mapping from source columns to the two branches of the ranker.
"""

import csv

import numpy as np

from data import CACHE, DAY, REPORT, SHARDS, connect
from intent import HABITS, PAIR_SIGNALS, competition, habits
from retrieval import FEATURES
from sequence import VECTOR
from timeline import TIMELINE, enrich, timeline

# Fixed feature subset, for low RAM training.
BASE = [
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    21,
    22,
    23,
    24,
    25,
    26,
    27,
    28,
    29,
    30,
    31,
    32,
    33,
    34,
    35,
    36,
    37,
    38,
    39,
    40,
    41,
    42,
    44,
    46,
    47,
    49,
    50,
    51,
    52,
    53,
    54,
    55,
    56,
    57,
    58,
    59,
    60,
    61,
    62,
    63,
    64,
    65,
    67,
    69,
    70,
    72,
    73,
    75,
    76,
    77,
    79,
    80,
    84,
    85,
    86,
    87,
    90,
    93,
    94,
    95,
    99,
    100,
    101,
    103,
    104,
    105,
    106,
    107,
    108,
    109,
    110,
    111,
    114,
    115,
    116,
    117,
    118,
    119,
    120,
    121,
    122,
    123,
    124,
    126,
    127,
    129,
    130,
    131,
    132,
    133,
    135,
    137,
    138,
    139,
    140,
    143,
    145,
    146,
    147,
    148,
    150,
    151,
    152,
    153,
    155,
    157,
    161,
    165,
    166,
    169,
    170,
    174,
    177,
    178,
    180,
    181,
    183,
    193,
    195,
    196,
    197,
    203,
    204,
    205,
    206,
    207,
    208,
    209,
    211,
    213,
    214,
    217,
    220,
    222,
    223,
    225,
    230,
    231,
    232,
    233,
    234,
    235,
    237,
    239,
    240,
    241,
]
COLUMNS = BASE + list(range(242, 242 + len(VECTOR)))
REL = [33, 35, 60, 84, 94, 99, 151, 155, 170, 177, 196, 242, 243, 251, 268, 300]
NAMES = (
    [FEATURES[i] for i in BASE]
    + VECTOR
    + TIMELINE
    + ["relative_" + (FEATURES + VECTOR + TIMELINE)[i] for i in REL]
)
CTX = [
    NAMES.index(FEATURES[i])
    for i in (
        24,
        25,
        26,
        27,
        28,
        29,
        30,
        31,
        32,
        63,
        64,
        65,
        103,
        104,
        105,
        106,
        107,
        108,
        109,
        110,
        111,
        133,
        137,
        138,
        139,
    )
]
CTX += list(range(len(COLUMNS), len(COLUMNS) + 15))
CTX.extend(range(len(NAMES), len(NAMES) + len(HABITS)))
NAMES += HABITS + PAIR_SIGNALS
MASK = BASE.index(53)
SEEN = BASE.index(33)


def scoring_users():
    with connect() as db:
        return dict(db.execute("select request_id,user_id from requests").fetchall())


def folder(day):
    return CACHE / f"day{day}"


def write_feature_map():
    """Translate numeric offsets in compiled kernels to names and final model columns."""
    relative = ["relative_" + (FEATURES + VECTOR + TIMELINE)[i] for i in REL]
    sources = {
        "raw": FEATURES + VECTOR,
        "timeline": TIMELINE,
        "relative": relative,
        "habits": HABITS,
        "competition": PAIR_SIGNALS,
    }
    if len(set(NAMES)) != len(NAMES):
        raise ValueError("Duplicate ranker feature name")
    REPORT.mkdir(exist_ok=True)
    with (REPORT / "feature_map.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["matrix", "column", "name", "ranker_column", "encoder_branch"])
        for source, names in sources.items():
            for column, name in enumerate(names):
                if name in NAMES:
                    idx = NAMES.index(name)
                    writer.writerow([source, column, name, idx, "query" if idx in CTX else "pair"])
                else:
                    writer.writerow([source, column, name, "", ""])


def make_x(X, users, day, times):
    cut = -day * DAY
    global_x = enrich(X, users, cut, *times[:3])
    extras = np.empty((*X.shape[:2], len(REL)), np.float32)
    for k, i in enumerate(REL):
        a = X[:, :, i] if i < X.shape[2] else global_x[:, :, i - X.shape[2]]
        extras[:, :, k] = a / (a.max(axis=1, keepdims=True) + 1e-6)
    profile = habits(users, cut, *times)
    history = np.broadcast_to(profile[:, None], (*X.shape[:2], len(HABITS)))
    pairs = competition(X, profile)
    return np.concatenate([X[:, :, COLUMNS], global_x, extras, history, pairs], axis=2)


def batches(X, users, day, times, batch_size=64):
    for start in range(0, len(users), batch_size):
        span = slice(start, start + batch_size)
        features = make_x(X[span], users[span], day, times)
        if not np.isfinite(features).all() or features.shape[2] != len(NAMES):
            raise ValueError(f"Bad features at day {day}, row {start}")
        yield span, features


def pack(day, shard, times):
    """Keep positives and a uniform 5.5% sample of competing negatives."""
    root = folder(day)
    with np.load(root / f"{shard}.npz") as z:
        users, y, n, X = z["uid"], z["y"], z["n"], z["X"]
    rng = np.random.default_rng([660, day, shard])
    valid = X[:, :, 53] > 0
    mask = valid & ((y > 0) | (rng.random(y.shape) < 0.055)) & (y.sum(1) > 0)[:, None]
    sizes = mask.sum(1)
    keep = sizes > 0
    rows = [f[mask[span]] for span, f in batches(X, users, day, times)]
    tmp = root / f"train{shard}.tmp"
    with tmp.open("wb") as stream:
        np.savez(stream, X=np.concatenate(rows), y=y[mask], n=n[keep], sizes=sizes[keep])
    tmp.replace(root / f"train{shard}.npz")


def prepare(days, resume=False):
    write_feature_map()
    times = timeline()
    for shard in range(SHARDS):
        for day in days:
            target = folder(day) / f"train{shard}.npz"
            if not resume or not target.exists():
                pack(day, shard, times)
        print("Features", shard, flush=True)
