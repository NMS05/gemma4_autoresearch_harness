"""Build the missions of the MGA-1DSM task and their anchors (run once by the task author, outside any sandbox: it runs
only this repo's own code). Run it with the task's own venv, so scipy is the pinned version:
  taskset -c <4 CPUs> tasks/mga-dsm/.python/bin/python3 tasks/mga-dsm/make_instances.py   (from the repository root)
Writes workspace/data/dev_instances.json (public) and grader/tests/hidden_data/{intermediate,final}/instances.json (hidden).
Per mission:
  random_dv  best of N_RANDOM uniform samples (about what random sampling evaluates in 10 s on a fast core), median of
             5 repeats: the trivial anchor (u = 0).
  best_dv    best of LONG_RUNS monotonic-basin-hopping searches of LONG_S seconds each: the best known value (u = 1).
             About 240 times a solver's 10 seconds.
  mbh10_u    mean u of the same search stopped after 10 s (5 seeds): a calibration check, not an anchor. It shows how
             far a simple, strong method gets in the solver's time (the gravity-assist task's v1 was maxed by one).
Per split: baseline_u = mean u of reference/output/solver.py (differential evolution, 60 generations) over BASE_SEEDS
seeds: the level that earns reward 0.5."""
import json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{HERE}/workspace/harness")
sys.path.insert(0, f"{HERE}/reference/output")
import mga_dsm as M, solver  # noqa: E402

N_RANDOM, LONG_RUNS, LONG_S, BASE_SEEDS, PROCS = 150_000, 8, 300, 20, 4
PI = math.pi
INNER = {"mercury", "venus", "earth", "mars"}
SATURN_ORBIT = dict(rp_km=108950.0, ecc=0.98)
JUPITER_ORBIT = dict(rp_km=5 * 71492.0, ecc=0.97)
TEMPLATES = {  # sequence, insertion at the last planet (None: rendezvous, the relative speed at arrival counts)
    "A": ("earth venus venus earth jupiter saturn", None),       # the Cassini2 sequence
    "B": ("earth venus earth earth jupiter", JUPITER_ORBIT),
    "C": ("earth venus earth jupiter saturn", SATURN_ORBIT),
    "D": ("earth earth venus venus mercury", None),             # a Messenger-like tour
}
WIDTH = 3000  # days of launch window; the splits use disjoint windows
SPLITS = {"dev": ("BD", -3500), "intermediate": ("ABCD", 1000), "final": ("ABCD", 5000)}
# ESA's Cassini2 benchmark problem (GTOP): same sequence and bounds, except the flyby radii start at this model's safe
# radii (GTOP allows 1.05 planet radii at Venus and 1.7 at Jupiter)
CASSINI2 = dict(sequence=TEMPLATES["A"][0].split(), insertion=None, bounds=[
    [-1000, 0], [0, 1], [0, 1], [3, 5], [0.01, 0.9], [100, 400],
    [-PI, PI], [1.1, 6], [0.01, 0.9], [100, 500], [-PI, PI], [1.1, 6], [0.01, 0.9], [30, 300],
    [-PI, PI], [1.1, 6.5], [0.01, 0.9], [400, 1600], [-PI, PI], [9.0, 291], [0.01, 0.9], [800, 2200]])


def leg_bounds(a, b):  # flight time of a leg from planet a to planet b [days]
    if a == b:
        return {"venus": [100, 470], "mercury": [80, 300]}.get(a, [300, 800])
    if a in INNER and b in INNER:
        return [30, 500]
    if a in INNER:
        return [400, 2000] if b == "jupiter" else [1000, 5000]
    return {"saturn": [1000, 6000], "uranus": [1500, 7000], "neptune": [2500, 9000]}[b]


def mission(template, t0):
    seq, ins = TEMPLATES[template]
    seq = seq.split()
    lo_rp = lambda p: M.PLANETS[p][1] / M.RADIUS[p]  # noqa: E731  safe radius in planet radii
    b = [[t0, t0 + WIDTH], [0, 1], [0, 1], [0.5, 5], [0.01, 0.9], leg_bounds(seq[0], seq[1])]
    for i in range(1, len(seq) - 1):
        b += [[-PI, PI], [lo_rp(seq[i]), 6 if seq[i] in INNER else 300], [0.01, 0.9], leg_bounds(seq[i], seq[i + 1])]
    return dict(sequence=seq, bounds=[[float(lo), float(hi)] for lo, hi in b], insertion=ins)


def mbh(m, seed, seconds):
    """Monotonic basin hopping: L-BFGS-B from the best of 2000 random samples, then perturb the incumbent by up to 5%
    of each range and re-optimise, keep improvements; restart after 100 hops without one."""
    rng, t_end = np.random.default_rng(seed), time.time() + seconds
    lo, hi = np.array(m["bounds"]).T
    f = lambda x: M.total_dv([float(v) for v in x], m)  # noqa: E731
    local = lambda x: minimize(f, x, method="L-BFGS-B", bounds=list(zip(lo, hi)), options=dict(maxfun=3000))  # noqa: E731
    best, best_x = float("inf"), None
    while time.time() < t_end:
        xs = lo + (hi - lo) * rng.random((2000, len(lo)))
        r = local(min(xs, key=f))
        cur, cur_x, fails = r.fun, r.x, 0
        while fails < 100 and time.time() < t_end:
            r = local(np.clip(cur_x + (hi - lo) * rng.uniform(-0.05, 0.05, len(lo)), lo, hi))
            if r.fun < cur - 1e-9:
                cur, cur_x, fails = r.fun, r.x, 0
            else:
                fails += 1
        if cur < best:
            best, best_x = float(cur), [float(v) for v in np.clip(cur_x, lo, hi)]
    return best, best_x


def random_run(args):
    m, seed = args
    rng = np.random.default_rng(12345 + seed)
    lo, hi = np.array(m["bounds"]).T
    return min(M.total_dv([float(v) for v in x], m) for x in lo + (hi - lo) * rng.random((N_RANDOM, len(lo))))


def u_of(m, dv):
    return max(0.0, min(1.0, (m["random_dv"] - dv) / (m["random_dv"] - m["best_dv"])))


def long_run(args):
    return mbh(args[0], args[1], LONG_S)


def mbh10(args):
    m, seed = args
    return u_of(m, mbh(m, 1000 + seed, 10)[0])


def baseline_run(args):
    m, seed = args
    return u_of(m, M.total_dv(solver.solve({k: m[k] for k in ("sequence", "bounds", "insertion")}, 10.0, seed), m))


def anchors(m, pool):
    m["random_dv"] = float(np.median(list(pool.map(random_run, [(m, s) for s in range(5)]))))
    runs = list(pool.map(long_run, [(m, s) for s in range(LONG_RUNS)]))
    m["best_dv"], m["best_x"] = min(runs)
    m["long_runs_dv"] = sorted(round(r[0], 4) for r in runs)  # how much the long searches disagree
    m["baseline_u_runs"] = [round(u, 4) for u in pool.map(baseline_run, [(m, s) for s in range(BASE_SEEDS)])]
    m["mbh10_u_runs"] = [round(u, 4) for u in pool.map(mbh10, [(m, s) for s in range(5)])]
    return m


if __name__ == "__main__":
    with ProcessPoolExecutor(PROCS) as pool:
        for split, (templates, t0) in SPLITS.items():
            todo = [(f"{split[:3]}-{t}", mission(t, t0)) for t in templates]
            if split == "dev":
                todo.insert(0, ("dev-cassini2", dict(CASSINI2)))
            ms = []
            for name, m in todo:
                m = anchors(m, pool)
                m["name"] = name
                print(name, len(m["bounds"]), "variables: random %.3f best %.3f long runs %s baseline u %.3f mbh10 u %.3f" % (
                    m["random_dv"], m["best_dv"], m["long_runs_dv"], np.mean(m["baseline_u_runs"]),
                    np.mean(m["mbh10_u_runs"])), flush=True)
                ms.append(m)
            out = dict(instances=ms, baseline_u=float(np.mean([np.mean(m["baseline_u_runs"]) for m in ms])))
            path = (f"{HERE}/workspace/data/dev_instances.json" if split == "dev"
                    else f"{HERE}/grader/tests/hidden_data/{split}/instances.json")
            json.dump(out, open(path, "w"), indent=1)
            print(split, "baseline_u", round(out["baseline_u"], 4), "->", path, flush=True)
