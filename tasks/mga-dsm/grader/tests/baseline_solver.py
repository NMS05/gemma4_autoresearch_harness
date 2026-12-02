"""The trivial solver: uniform random sampling until the time is up. It shows the contract of solver.py."""
import random, time

import mga_dsm


def solve(mission, time_limit_s, seed):
    t_end = time.time() + 0.8 * time_limit_s
    rng = random.Random(seed)
    best_x, best = None, float("inf")
    while time.time() < t_end:
        x = [rng.uniform(lo, hi) for lo, hi in mission["bounds"]]
        dv = mga_dsm.total_dv(x, mission)
        if dv < best:
            best_x, best = x, dv
    return best_x
