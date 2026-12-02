"""Reference solution of the MGA-1DSM task (the reward-0.5 anchor): scipy's differential evolution with its default
settings except a fixed 60 generations (a fixed amount of work, about 5 s on the grader's cores, so the anchor does
not depend on CPU speed). Never copied into an agent workspace."""
from scipy.optimize import differential_evolution

import mga_dsm


def solve(mission, time_limit_s, seed):
    r = differential_evolution(mga_dsm.total_dv, mission["bounds"], args=(mission,), seed=seed, maxiter=60)
    return [float(min(max(v, lo), hi)) for v, (lo, hi) in zip(r.x, mission["bounds"])]
