"""Equation-discovery task: the scoring used at grade time, and helpers to simulate a model written as equations.

A system has states x0, x1 (and x2) and right-hand sides written as Python expressions in them, e.g.
    ["x1", "1.5*(1 - x0**2)*x1 - 0.8*x0"]          (numpy functions available: sin, cos, exp, tanh, sqrt, log, abs)
Scoring of one system: pred and truth have shape (n_query, n_times, n_states).
    error(pred, truth)  root mean square over queries, times and states of (pred - truth) / sd, where sd is the
                        per-state standard deviation of truth over all queries and times
    score = 1 - error(pred) / error(persistence), kept within 0 and 1, where persistence predicts every query's start
            state at all times. A forecast no better than standing still scores 0; the exact trajectories score 1.
            A prediction of the wrong shape, or with a non-finite value, scores 0.
"""
import numpy as np
from scipy.integrate import solve_ivp

NAMES = {k: getattr(np, k) for k in ("sin", "cos", "exp", "tanh", "sqrt", "log", "abs")}


def compile_rhs(rhs):
    """A function x -> dx/dt (numpy array) from a list of expression strings in x0, x1, x2."""
    code = [compile(e, "<rhs>", "eval") for e in rhs]

    def f(x):
        env = {**NAMES, **{f"x{i}": x[i] for i in range(len(x))}}
        return np.array([eval(c, NAMES, env) for c in code], dtype=float)
    return f


def simulate(rhs, x0, t, max_calls=2_000_000):
    """Trajectory (len(t), n_states) of the system from x0 at times t (t[0] is the start), or None if it fails
    (overflow, an invalid value, or more than max_calls evaluations of the right-hand side)."""
    f, calls = compile_rhs(rhs), [0]

    def g(_, x):
        calls[0] += 1
        if calls[0] > max_calls:
            raise OverflowError("too many steps")
        return f(x)
    with np.errstate(all="raise"):
        try:
            r = solve_ivp(g, (t[0], t[-1]), np.asarray(x0, float), t_eval=t, method="LSODA", rtol=1e-10, atol=1e-12)
        except (FloatingPointError, OverflowError, ZeroDivisionError, ValueError):
            return None
    return r.y.T if r.success and r.y.shape[1] == len(t) else None


def persistence(x0, t):
    """The trivial forecast: every query's start state at every time."""
    x0 = np.asarray(x0, float)
    return np.repeat(x0[:, None, :], len(t), axis=1)


def error(pred, truth):
    sd = truth.reshape(-1, truth.shape[2]).std(0)
    return float(np.sqrt(np.mean(((pred - truth) / sd) ** 2)))


def score(pred, truth, t):
    pred = np.asarray(pred, dtype=float) if pred is not None else None
    if pred is None or pred.shape != truth.shape or not np.all(np.isfinite(pred)):
        return 0.0
    return max(0.0, min(1.0, 1.0 - error(pred, truth) / error(persistence(truth[:, 0], t), truth)))
