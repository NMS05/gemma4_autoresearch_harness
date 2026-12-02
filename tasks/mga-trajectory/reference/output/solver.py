"""Reference solution of the MGA task (the reward-0.5 anchor): scipy's differential evolution with its default
settings, one run. Never copied into an agent workspace."""
from scipy.optimize import differential_evolution

import mga


def solve(mission, time_limit_s, seed):
    r = differential_evolution(mga.total_dv, mission["bounds"], args=(mission,), seed=seed)
    return [float(min(max(v, lo), hi)) for v, (lo, hi) in zip(r.x, mission["bounds"])]
