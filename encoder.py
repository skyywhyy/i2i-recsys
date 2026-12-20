"""Listwise linear baseline and contextual dual encoder. NumPy, explicit softmax gradient."""

import numpy as np

from features import CTX, NAMES

PAIR = [i for i in range(len(NAMES)) if i not in CTX]
IDCG = np.r_[0.0, (1 / np.log2(2 + np.arange(10))).cumsum()]


def scale(x):
    return np.arcsinh(x)


def softmax_gradient(s, y, starts, sizes, n):
    exp = np.exp(s - np.repeat(np.maximum.reduceat(s, starts), sizes))
    total = np.add.reduceat(exp, starts)
    num = np.add.reduceat(y.astype("f"), starts)
    norm = IDCG[np.minimum(n, 10)].astype("f")
    return (exp * np.repeat(num / total, sizes) - y) / np.repeat(norm, sizes) / len(n)


def relu(z):
    return np.maximum(z, 0)


def initialize(rng, inputs, hidden, output):
    return [
        (rng.standard_normal((inputs, hidden)) * np.sqrt(2 / inputs)).astype("f"),
        np.zeros(hidden, "f"),
        (rng.standard_normal((hidden, output)) * 0.06).astype("f"),
        np.zeros(output, "f"),
    ]


def forward(x, w):
    h = relu(x @ w[0] + w[1])
    return h, h @ w[2] + w[3]


def backward(x, w, h, dy):
    dh = (dy @ w[2].T) * (h > 0)
    return [x.T @ dh, dh.sum(0), h.T @ dy, dy.sum(0)]


def update(params, avg, var, grads, rate, step):
    rate *= np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
    for p, m, v, g in zip(params, avg, var, grads):
        m *= 0.9
        m += 0.1 * g
        v *= 0.999
        v += 0.001 * g * g
        p -= rate * m / (np.sqrt(v) + 1e-8)


def fit(path, x, y, n, sizes, epochs=9):
    rng = np.random.default_rng(515)
    # Fit scaling on train only, in small blocks.
    ref = scale(x[::7])
    mu, sigma = ref.mean(0), ref.std(0).clip(min=0.005)
    z = np.empty(x.shape, np.float32)
    for a in range(0, len(x), 8192):
        section = slice(a, a + 8192)
        z[section] = np.clip((scale(x[section]) - mu) / sigma, -6, 6)
    starts = np.r_[0, sizes.cumsum()[:-1]]
    query = np.ascontiguousarray(z[starts][:, CTX])
    # Place columns in contiguous blocks for minibatch access.
    for a in range(0, len(z), 8192):
        z[a : a + 8192, : len(PAIR)] = z[a : a + 8192, PAIR]
    params = initialize(rng, len(CTX), 24, 16) + initialize(rng, len(PAIR), 48, 16)
    params[3][0] = 1
    params.append(np.zeros(len(PAIR), np.float32))
    avg, var = [[np.zeros_like(p) for p in params] for _ in range(2)]
    step = 0
    for epoch in range(epochs):
        for a in rng.permutation(np.arange(0, len(n), 128)):
            b = min(a + 128, len(n))
            start = starts[a]
            end = starts[b] if b < len(n) else len(z)
            pos = starts[a:b] - start
            count = sizes[a:b]
            batch = z[start:end, : len(PAIR)]
            labels = y[start:end]
            q = query[a:b]
            hq, uq = forward(q, params[:4])
            hx, vx = forward(batch, params[4:8])
            wide = np.repeat(uq, count, axis=0)
            s = (wide * vx).sum(1)
            g = softmax_gradient(s, labels, pos, count, n[a:b])[:, None]
            dq = np.add.reduceat(g * vx, pos, axis=0)
            grads = backward(q, params[:4], hq, dq) + backward(batch, params[4:8], hx, g * wide)
            linear = softmax_gradient(batch @ params[-1], labels, pos, count, n[a:b])
            grads.append(batch.T @ linear)
            step += 1
            update(params, avg, var, grads, 0.003 * (1 - 0.85 * epoch / epochs), step)
        print("Encoder epoch", epoch + 1, flush=True)
    np.savez(path, *params, mu=mu, sigma=sigma)


class Encoder:
    def __init__(self, path):
        with np.load(path) as src:
            self.params = [src[f"arr_{i}"] for i in range(9)]
            self.mu, self.sigma = src["mu"], src["sigma"]

    def predict(self, X):
        p = self.params
        z = np.clip((scale(X) - self.mu) / self.sigma, -6, 6)
        q = np.ascontiguousarray(z[:, 0, CTX])
        pair = np.ascontiguousarray(z.reshape(-1, len(NAMES))[:, PAIR])
        uq = forward(q, p[:4])[1]
        vx = forward(pair, p[4:8])[1].reshape(len(X), X.shape[1], -1)
        return (pair @ p[-1]).reshape(X.shape[:2]), (uq[:, None, :] * vx).sum(2)
