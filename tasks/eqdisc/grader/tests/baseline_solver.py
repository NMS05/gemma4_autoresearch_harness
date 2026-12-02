"""The trivial solver: persistence, every query's start state at all times (score 0). Shows the contract."""
import numpy as np


def solve(data, time_limit_s, seed):
    x0 = np.asarray(data["query_x0"], float)
    return np.repeat(x0[:, None, :], len(data["query_t"]), axis=1)
