"""LambdaRank gate compiled to arrays so Numba can score the full candidate pool."""

import numpy as np
from numba import njit

# Only features available for every nominated item. Keep this order for deterministic
# LightGBM feature sampling. choose_gate fills the same positions during retrieval.
GATE_COLUMNS = [
    *range(18), 19, 21, 22, 23, 33, 34, 35, 36, 37, 39, 40, 41, 42, 43, 47, 52,
    54, 55, 61, 62, 69, 70, 77, 79, 80, 84, 85, 86, 87, 88, 89, 90, 93, 94, 95,
    99, 100, 103, 151, 152, 153, 154, 155, 156, 159, 165, 166, 168, 173, 177,
    178, 179, 180, 181, 182, 185, 191, 203, 204, 206, 207, 209, 210, 214, 222,
    223, 224, 225, 230, 231, 232, 233, 234, 235, 241,
]  # fmt: skip


def compile_trees(model):
    """Encode splits as [original column, threshold, left, right], leaves as [-1, value, 0, 0]."""
    trees = model.dump_model()["tree_info"]
    width = max(t["num_leaves"] for t in trees) * 2
    table = np.zeros((len(trees), width, 4), dtype=np.float64)

    def visit(t, j, node):
        if "leaf_value" in node:
            table[t, j, :2] = [-1, node["leaf_value"]]
            return j + 1
        assert node["decision_type"] == "<="
        right = visit(t, j + 1, node["left_child"])
        table[t, j] = [GATE_COLUMNS[node["split_feature"]], node["threshold"], j + 1, right]
        return visit(t, right, node["right_child"])

    for t, tree in enumerate(trees):
        visit(t, 0, tree["tree_structure"])
    return table


def fit_gate(x, y, sizes):
    """Train on a fixed subset of markets and verify the compiled scores before saving."""
    import lightgbm as lgb

    params = {
        "objective": "lambdarank",
        "lambdarank_truncation_level": 10,
        "learning_rate": 0.115,
        "max_depth": 4,
        "num_leaves": 10,
        "max_bin": 63,
        "lambda_l2": 3,
        "min_data_in_leaf": 70,
        "feature_fraction": 0.88,
        "verbosity": -1,
        "num_threads": 2,
        "deterministic": True,
        "force_col_wise": True,
        "seed": 417,
    }
    inputs = x[:, GATE_COLUMNS]
    model = lgb.train(params, lgb.Dataset(inputs, label=y, group=sizes), num_boost_round=78)
    table = compile_trees(model)
    np.testing.assert_allclose(
        [score_tree(table, row) for row in x[:1000]],
        model.predict(inputs[:1000], raw_score=True, num_threads=2),
        atol=1e-8,
    )
    np.save("gate.npy", table)


@njit(cache=True)
def score_tree(table, x):
    score = 0.0
    for t in range(len(table)):
        j = 0
        while table[t, j, 0] >= 0:
            f = int(table[t, j, 0])
            j = int(table[t, j, 2]) if x[f] <= table[t, j, 1] else int(table[t, j, 3])
        score += table[t, j, 1]
    return score


@njit(cache=True)
def choose_gate(
    touched, active, buf, stats, loc, geo, city, quality, profile, max_vote, contact_rate, table, limit
):
    x = np.zeros(242, np.float32)
    ids = []
    scores = []
    for i in touched:
        b = buf[i]
        if b[0] < 0 or not active[i]:
            continue
        s = stats[i]
        x[:17] = s[:17]
        x[17] = (s[4] + 0.5) / (s[2] + 20)
        x[19] = (s[9] + 1) / (s[6] + 7)
        x[21] = loc[i] == city
        x[22:24] = geo[loc[i]]
        x[33:48] = b[1:16]
        x[52] = b[18]
        x[54:56] = b[19:21]
        x[61:63] = b[26:28]
        x[69] = (s[10] + 0.5) / (s[9] + 5)
        x[70] = (s[11] + 0.25) / (s[9] + 10)
        x[77] = b[33]
        x[79:81] = b[36:38]
        x[84:99] = b[42:57]
        x[99] = b[69] / (max_vote + 1e-8)
        x[100] = b[42] / (s[5] + 2)
        x[103] = profile[0]
        x[151:209] = b[70:128]
        x[209] = b[70] / (s[5] + 1)
        x[210] = b[75] / (s[20] + 1)
        x[214] = b[96] / (s[5] + 1)
        x[222:234] = quality[i]
        x[234] = s[0] / (s[1] + 1)
        x[235] = (s[11] + 0.2) / (5 + s[9]) / (contact_rate + 0.005)
        x[241] = s[0] * (s[5] + 1) / (s[1] + 60)
        ids.append(i)
        scores.append(-score_tree(table, x))
    a = np.asarray(scores)
    if len(ids) > limit:
        idx = np.flatnonzero(a <= np.partition(a, limit - 1)[limit - 1])
        order = idx[np.argsort(a[idx], kind="mergesort")]
    else:
        order = np.argsort(a, kind="mergesort")
    return [ids[order[r]] for r in range(min(limit, len(order)))]
