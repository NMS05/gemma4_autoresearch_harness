"""Reference solution of the equation-discovery task (the reward-0.5 anchor): SINDy with fixed settings.
Savitzky-Golay derivatives of the noisy training data, a library of all monomials of the states up to degree 3,
sequentially thresholded least squares, then the fitted model integrated from each query start (LSODA, stepped
under a deadline). Never copied into
an agent workspace."""
import itertools, time

import numpy as np
from scipy.integrate import LSODA
from scipy.signal import savgol_filter

DEGREE, THRESHOLD, WINDOW = 3, 0.05, 11


def library(X):
    d = X.shape[1]
    cols = [np.ones(len(X))]
    for deg in range(1, DEGREE + 1):
        for idx in itertools.combinations_with_replacement(range(d), deg):
            cols.append(np.prod(X[:, idx], axis=1))
    return np.stack(cols, 1)


def solve(data, time_limit_s, seed):
    t_end = time.time() + 0.8 * time_limit_s
    t, Xs = data["train_t"], data["train_x"]
    dt = t[1] - t[0]
    X = np.concatenate([savgol_filter(x, WINDOW, 3, axis=0) for x in Xs])
    dX = np.concatenate([savgol_filter(x, WINDOW, 3, deriv=1, delta=dt, axis=0) for x in Xs])
    Th = library(X)
    scale = np.linalg.norm(Th, axis=0)
    A = Th / scale
    W = np.linalg.lstsq(A, dX, rcond=None)[0]
    for _ in range(10):  # sequential thresholding, per equation, relative to that equation's derivative scale
        for j in range(dX.shape[1]):
            small = np.abs(W[:, j] / scale) * Th.std(0) < THRESHOLD * dX[:, j].std()
            small[0] = False
            W[small, j] = 0.0
            big = ~small
            W[big, j] = np.linalg.lstsq(A[:, big], dX[:, j], rcond=None)[0]
    W = W / scale[:, None]
    lo, hi = X.min(0), X.max(0)
    bound = (lo - 0.5 * (hi - lo), hi + 0.5 * (hi - lo))  # stop once a state leaves the training range widened by half
    f = lambda _, x: library(x[None])[0] @ W  # noqa: E731
    t = data["query_t"]
    preds = []
    for q, x0 in enumerate(data["query_x0"]):
        deadline = time.time() + (t_end - time.time()) / (len(data["query_x0"]) - q)  # a fair share of the time left
        preds.append(integrate(f, x0, t, deadline, bound))
    return np.array(preds)


def integrate(f, x0, t, deadline, bound):
    """The model's trajectory at times t, stepping LSODA until the deadline; after a failure, a state outside the
    bound or the deadline, the last state is held."""
    out = np.repeat(np.asarray(x0, float)[None], len(t), 0)
    s, k = LSODA(f, t[0], np.asarray(x0, float), t[-1], rtol=1e-6, atol=1e-8), 1
    while s.status == "running" and time.time() < deadline:
        s.step()
        if s.status == "failed" or not np.all(np.isfinite(s.y)) or np.any(s.y < bound[0]) or np.any(s.y > bound[1]):
            break
        sol = s.dense_output()
        while k < len(t) and t[k] <= s.t:
            out[k] = sol(t[k])
            k += 1
    out[k:] = out[k - 1]
    return out
