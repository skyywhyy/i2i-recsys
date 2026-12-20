import numpy as np
import pytest

from check import read_answer
from data import DAY
from retrieval import FEATURES, historical_queries
from samples import group_data, labels, retrieve
from train import metrics


def events(rows):
    return {
        name: np.array(col, dtype=np.int8 if name == "e" else np.int32)
        for name, col in zip(
            ("u", "i", "t", "e", "loc"), zip(*sorted(rows, key=lambda x: (x[0], x[2], x[1], x[3])))
        )
    }


def bans(*rows):
    return tuple(np.asarray(col, dtype=np.int32) for col in zip(*rows))


def test_ndcg_includes_unretrieved_items():
    y = np.zeros((3, 100), np.uint8)
    y[0, [0, 2]] = 1
    y[1, :10] = 1
    score = np.tile(-np.arange(100, dtype=float), (3, 1))
    result = metrics(y, np.array([3, 12, 1]), score)
    np.testing.assert_allclose(result[0], [1.5 / (1.5 + 1 / np.log2(3)), 2 / 3, 2 / 3])
    np.testing.assert_allclose(result[1], [1, 10 / 12, 10 / 12])
    np.testing.assert_equal(result[2], 0)


@pytest.mark.parametrize("variant", [3])
def test_cutoff_and_future_invariance(variant):
    cut = -DAY
    past = [
        (1, 11, cut - 80, 0, 7),
        (1, 12, cut - 50, 0, 7),
        (2, 12, cut - 30, 0, 7),
        (2, 13, cut - 29, 0, 8),
    ]
    future = [
        (1, 12, cut, 2, 7),
        (1, 13, cut + 1, 2, 8),
        (2, -30, cut + 4, 0, 5),
        (2, 13, cut + 6, 1, 1),
        (1, 9, cut + DAY, 2, 8),
        (1, 14, cut + 1, 2, 7),
    ]
    group = group_data(events(past + future))
    u, item, t, e, _, _, _, ids = group
    q, _ = historical_queries(u, ids[item], t, e, cut)
    assert q == [(1, 12, cut - 50)]
    queries = np.array(q)
    blacklist = bans((1, 9, cut + DAY), (1, 12, cut), (1, 13, cut + 1), (1, 14, cut + 1))
    X, idx = retrieve(group, queries, cut, blacklist, variant)
    before = group_data(events(past))
    X0, idx0 = retrieve(before, queries, cut, bans((99, 1, cut - 1)), variant)
    np.testing.assert_array_equal(X, X0)
    np.testing.assert_array_equal(ids[idx[idx >= 0]], before[-1][idx0[idx0 >= 0]])
    assert set(ids[idx[idx >= 0]]) == {11, 13}
    assert X[0, :, FEATURES.index("anchor_co")].max() > 0
    hits, n = labels(queries, cut, *blacklist, ids, item, t, e, u, idx)
    assert hits.sum() == 1 and n[0] == 2
    assert X[0, :, FEATURES.index("knn_users")].max() == 1


def test_catalog_fallback_exclusion_and_seen_allowed():
    h = events([(1, 5, -12, 0, 1), (1, 7, -10, 0, 1), (2, 4, -9, 0, 1)])
    catalog = {"i": np.array([-3, 5, 7, 9], np.int32), "loc": np.ones(4, np.int32)}
    group = group_data(h, catalog)
    # 4 is inactive. 9 has a prior message elsewhere. -3 has no history. 7 is the anchor.
    _, idx = retrieve(group, np.array([[1, 7, -10]]), 0, bans((1, 9, -123)))
    assert sorted(group[-1][idx[idx >= 0]]) == [-3, 5]
    _, idx = retrieve(group, np.array([[1, 7, -10]]), 0, bans((1, -3, -40), (1, 5, -60), (1, 9, -123)))
    assert (idx == -1).all()


@pytest.mark.parametrize("bad", ["1 1", "1  2", "1.0", " ".join(map(str, range(11)))])
def test_bad_csv(tmp_path, bad):
    path = tmp_path / "answer.csv"
    path.write_text(f"request_id,item_ids\nr_1,{bad}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_answer(path)


def test_consistent_batch_and_one_vote():
    cutoff = -DAY
    past = [
        (1, 10, cutoff - 80, 0, 1),
        (1, 11, cutoff - 35, 0, 1),
        (2, 11, cutoff - 70, 0, 1),
        (2, 12, cutoff - 32, 0, 1),
        (2, 12, cutoff - 20, 1, 1),
        (2, 12, cutoff - 10, 2, 1),
    ]
    group = group_data(events(past))
    q = np.array([[1, 11, cutoff - 35], [2, 12, cutoff - 32], [1, 11, cutoff - 35]])
    X, idx = retrieve(group, q, cutoff, bans((2, 12, cutoff - 10)))
    np.testing.assert_array_equal(X[0], X[2])
    np.testing.assert_array_equal(idx[0], idx[2])
    candidate = X[0, np.where(idx[0] == 2)[0][0]]
    assert candidate[FEATURES.index("knn_users")] == 1
    assert candidate[FEATURES.index("knn_msg_users")] == 1


def test_standardization_masks_padding():
    from train import combine

    raw = np.array([[0, -3, -np.inf], [2, -np.inf, -np.inf], [-np.inf] * 3])
    z = combine([raw, raw * 5 + 10])
    np.testing.assert_allclose(z[0, :2], [1, -1])
    assert z[1, 0] == 0
    assert np.array_equal(np.isfinite(z), np.isfinite(raw))


def test_bridge_retrieval_and_future():
    cut = -DAY
    history = [
        (1, 11, cut - 140, 0, 1),
        (2, 11, cut - 115, 0, 1),
        (2, 12, cut - 100, 0, 1),
        (3, 12, cut - 80, 0, 1),
        (3, 13, cut - 60, 2, 1),
    ]
    # No direct connection from 11 to 13. Only the common listing 12 reveals it.
    q = np.array([[1, 11, cut - 140]])
    base = group_data(events(history))
    added = group_data(events(history + [(1, 13, cut, 2, 1), (4, 14, cut + 10, 1, 1)]))
    X, idx = retrieve(base, q, cut, bans((3, 13, cut - 60)))
    X2, _ = retrieve(added, q, cut, bans((1, 13, cut), (3, 13, cut - 60)))
    np.testing.assert_array_equal(X, X2)
    pos = np.flatnonzero(idx[0] == 2)[0]
    assert X[0, pos, FEATURES.index("direct_buyers")] == 0
    assert X[0, pos, FEATURES.index("second_buyers")] == 1
    assert X[0, pos, FEATURES.index("second_msg")] > 0


def test_learned_stage_competes_beyond_100():
    # Many highly viewed items fill the manual top; a rare contacted item must be retrievable.
    cut = -DAY
    history = [
        (1, 11, cut - 140, 0, 1),
        (2, 11, cut - 110, 0, 1),
        (2, 12, cut - 100, 0, 1),
        (3, 12, cut - 80, 0, 1),
        (3, 13, cut - 2 * DAY, 2, 1),
    ]
    for i in range(100, 300):
        history.extend((i, i, cut - k, 0, 1) for k in range(1, 21))
    q = np.array([[1, 11, cut - 140]])
    group = group_data(events(history))
    # One binary tree that prioritizes a second-hop contact.
    table = np.array([[[FEATURES.index("second_msg"), 0, 1, 2], [-1, -1, 0, 0], [-1, 1, 0, 0]]], np.float64)
    X, idx = retrieve(group, q, cut, bans((3, 13, cut - 2 * DAY)), limit=100, table=table)
    assert group[-1][idx[0, 0]] == 13
    assert X[0, 0, FEATURES.index("graph_position")] == 0
    assert len(set(idx[0])) == 100
    blocked = bans((1, 13, cut - 5), (3, 13, cut - 2 * DAY))
    _, idx2 = retrieve(group, q, cut, blocked, limit=100, table=table)
    assert 13 not in group[-1][idx2[0]]


def test_full_timeline_is_causal():
    from timeline import TIMELINE, enrich

    x = np.zeros((1, 1, 285), np.float32)
    x[0, 0, 28] = 10
    x[0, 0, 55] = 25
    x[0, 0, 53] = 1
    u = np.array([1, 1, 1, 1, 1])
    t = np.array([-125, -121, -110, -100, -90])
    e = np.array([0, 1, 0, 2, 2])
    a = enrich(x, np.array([1]), -100, u, t, e)
    b = enrich(x, np.array([1]), -100, u[:3], t[:3], e[:3])
    np.testing.assert_array_equal(a, b)
    assert a[0, 0, TIMELINE.index("global_pause")] == 4
    assert a[0, 0, TIMELINE.index("buyer_messages")] == 0


def test_masked_output_and_signed_ids():
    from predict import top10

    out = dict(
        top10(
            ["one", "two"],
            np.array([[0, -2, 99], [3, 4, 5]]),
            np.array([[0, 1, -np.inf], [-np.inf, -np.inf, -np.inf]]),
        )
    )
    assert out == {"one": "-2 0", "two": ""}


def test_listwise_gradient():
    from encoder import IDCG, softmax_gradient

    z = np.array([0.0, -2.0, 1.0, 0.0, 1.0])
    y = np.array([0, 0, 1, 1, 1])

    def loss(a):
        return (
            sum(
                (y[sl].sum() * np.log(np.exp(a[sl]).sum()) - a[sl] @ y[sl]) / IDCG[n]
                for sl, n in [(slice(0, 3), 1), (slice(3, 5), 3)]
            )
            / 2
        )

    g = softmax_gradient(z, y, np.array([0, 3]), np.array([3, 2]), np.array([1, 3]))
    numeric = [(loss(z + v) - loss(z - v)) / 2e-6 for v in np.eye(5) * 1e-6]
    np.testing.assert_allclose(g, numeric, atol=1e-6)


def test_dual_encoder_gradient():
    from encoder import backward, forward, initialize

    rng = np.random.default_rng(42)
    x = rng.normal(size=(4, 3))
    weights = [w.astype(float) for w in initialize(rng, 3, 7, 2)]
    h, y = forward(x, weights)
    grad = backward(x, weights, h, y)
    for w, g in zip(weights, grad):
        delta = rng.normal(size=w.shape) * 1e-6
        w += delta
        hi = (forward(x, weights)[1] ** 2).sum() / 2
        w -= 2 * delta
        lo = (forward(x, weights)[1] ** 2).sum() / 2
        w += delta
        assert abs((hi - lo) / 2 - (g * delta).sum()) < 1e-10


def test_buyer_habits_use_only_the_past():
    from intent import HABITS, habits

    # A previous favorite was contacted after a 40 minute pause. The contact
    # at the cutoff must be excluded, including from the recency counters.
    u = np.full(6, -57, np.int32)
    t = np.array([-3000, -2970, -600, -500, 0, 5], np.int32)
    e = np.array([0, 1, 2, 0, 2, 1], np.int8)
    i = np.array([11, 11, 11, 12, 12, 12], np.int32)
    buyers = np.array([-57, 123])
    a = habits(buyers, 0, u, t, e, i)
    b = habits(buyers, 0, u[:4], t[:4], e[:4], i[:4])
    np.testing.assert_array_equal(a, b)
    assert a[0, HABITS.index("typical_delay")] == 2400
    assert a[0, HABITS.index("recent_contacts")] == 1
    assert not a[1].any()


def test_selection_recall_counts_every_target():
    from ranking import retained
    from shortlist import policies

    x = np.zeros((2, 280, 285), np.float32)
    x[0, :240, 53] = 1
    x[1, :3, 53] = 1
    selector = np.where(x[:, :, 53] > 0, np.arange(280), -np.inf)
    raw = [selector, selector, selector]
    mask = retained(selector, 100)
    idx = policies(x, raw)["mix"]
    np.testing.assert_array_equal(mask.sum(1), [100, 3])
    np.testing.assert_array_equal(np.flatnonzero(mask[0]), idx[0])
    assert mask[0, 239] and not mask[0, 139]
    y = np.zeros_like(selector)
    y[0, [0, 239]] = 1
    score = np.where(mask, selector, -np.inf)
    val = metrics(y, np.array([4, 1]), score)
    assert val[0, 2] == 0.25 and val[1, 2] == 0


def test_retrieval_training_and_scoring_masks_agree():
    from ranking import ranked_scores, retained

    rng = np.random.default_rng(16)
    first = rng.normal(size=(4, 280))
    first[1, 3:] = -np.inf
    first[2, :] = -np.inf
    first[3, :] = 0
    raw = {name: rng.normal(size=first.shape) for name in ("linear", "binary", "lambda", "network")}
    for width in (100, 160, 280):
        full = ranked_scores(raw, first, width)
        idx = np.sort(np.argsort(-first, axis=1, kind="stable")[:, :width], axis=1)
        subset = {k: np.take_along_axis(v, idx, 1) for k, v in raw.items()}
        part = ranked_scores(subset, np.take_along_axis(first, idx, 1), width)
        for k in full:
            np.testing.assert_array_equal(np.isfinite(full[k]), retained(first, width))
            np.testing.assert_allclose(np.take_along_axis(full[k], idx, 1), part[k], atol=1e-10)


def test_target_breakdown_keeps_unseen_targets():
    from targets import summarize

    counts = np.array([[0, 0, 1], [1, 0, 1]])
    hits = np.array([0, 1])
    summary = summarize(
        counts,
        {
            "ndcg": np.array([0, 1 / (1 + 1 / np.log2(3))]),
            "hit10": hits,
            "hit10_seen": hits,
            "hit100": hits,
            "hit100_seen": hits,
        },
    )
    assert summary["all_targets"]["queries"] == 2
    assert summary["all_targets"]["recall100"] == 0.25
    assert summary["known_only_sensitivity"]["ndcg10"] == pytest.approx(1.0)


def test_catalogue_to_top10_with_exported_weights():
    """Smoke test the same chain as a real request, without the full parquet inputs."""
    from features import make_x
    from predict import top10
    from ranking import config, evaluate_batch, predict_scores
    from shortlist import load_selectors, stage_scores
    from train import load_models

    h = events([(1, 5, -12, 0, 1), (1, 7, -10, 0, 1), (2, 4, -9, 0, 1)])
    catalog = {"i": np.array([-3, 5, 7, 9], np.int32), "loc": np.ones(4, np.int32)}
    group = group_data(h, catalog)
    q = np.array([[1, 7, -10]])
    times = (h["u"], h["t"], h["e"], h["i"])
    X, idx = retrieve(group, q, 0, bans((1, 9, -123)), limit=280, table=np.load("gate.npy"))
    selector = stage_scores(X, load_selectors())
    models = load_models(False)
    choice = config()
    score = predict_scores(models, X, q[:, 0], times, selector, choice)
    comparison = evaluate_batch(models, make_x(X, q[:, 0], 0, times), selector)
    key = f"{choice['method']}_{choice['width']}"
    np.testing.assert_allclose(score, comparison[key], atol=1e-5)
    found = dict(top10(["one"], group[-1][idx], score))
    assert set(found["one"].split()) == {"-3", "5"}
