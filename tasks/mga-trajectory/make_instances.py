"""Build the missions of the MGA task and their anchors (run once by the task author, outside any sandbox:
it runs only this repo's own code). Run it with the task's own venv, so scipy is the pinned version:
  taskset -c <4 CPUs> tasks/mga-trajectory/.python/bin/python3 tasks/mga-trajectory/make_instances.py   (from the repository root)
Writes workspace/data/dev_instances.json (public) and grader/tests/hidden_data/{intermediate,final}/instances.json (hidden).
Per mission:
  random_dv  best of N_RANDOM uniform samples, median of 5 repeats: the trivial anchor (u = 0). N_RANDOM is about
             what baseline_solver.py evaluates in its 8 s on the workstation's fast cores.
  best_dv    best of LONG_RUNS multi-start searches of LONG_S seconds each (random sampling, then Nelder-Mead from
             the best samples, repeated): the best known value (u = 1). About 250 times a solver's 10 seconds.
Per split: baseline_u = mean u of reference/output/solver.py (scipy differential_evolution, default settings, one
run) over BASE_SEEDS seeds: the level that earns reward 0.5.

Calibration history: v1 (launch windows of 1000 days, 3-5 legs, best_dv from 48 differential-evolution runs) was
maxed by an agent's first submission after 4 minutes (a development run, 2026-11-17): a 10-s multi-start local search
reached or beat every best_dv. v2 below has windows of 4000 days and tours of 4 to 8 legs; on those the same kind
of multi-start reaches a mean u of 0.77 to 0.94 in 10 s, and long searches still disagree with each other."""
import json, os, random, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{HERE}/workspace/harness")
sys.path.insert(0, f"{HERE}/reference/output")
import mga, solver  # noqa: E402

N_RANDOM, LONG_RUNS, LONG_S, BASE_SEEDS, PROCS = 300_000, 8, 300, 20, 4
INNER = {"mercury", "venus", "earth", "mars"}
SATURN_ORBIT = dict(rp_km=108950.0, ecc=0.98)      # the capture orbit of ESA's Cassini1 benchmark problem
JUPITER_ORBIT = dict(rp_km=5 * 71492.0, ecc=0.97)
TEMPLATES = {  # sequence, insertion at the last planet (None: the relative speed at arrival counts)
    "A": ("earth venus venus earth jupiter saturn", SATURN_ORBIT),
    "B": ("earth venus earth earth jupiter", JUPITER_ORBIT),
    "G": ("earth venus earth mars earth jupiter saturn", SATURN_ORBIT),
    "H": ("earth venus venus earth jupiter saturn uranus", None),
    "I": ("earth earth venus venus mercury mercury mercury", None),
    "J": ("earth venus earth earth jupiter saturn uranus neptune", None),
}
WIDTH = 4000  # days of launch window; the splits use disjoint windows
SPLITS = {"dev": ("AIH", -2000), "intermediate": ("ABGHIJ", 2000), "final": ("ABGHIJ", 6000)}
CASSINI1 = dict(sequence=TEMPLATES["A"][0].split(), insertion=SATURN_ORBIT,  # ESA's Cassini1 problem: same planets,
                bounds=[[-1000, 0], [30, 400], [100, 470], [30, 400], [400, 2000], [1000, 6000]])  # bounds, orbit


def leg_bounds(a, b):
    if a == b:
        return {"venus": [100, 470], "mercury": [100, 400]}.get(a, [300, 800])
    if a in INNER and b in INNER:
        return [30, 400]
    if a in INNER:
        return [400, 2000] if b == "jupiter" else [1000, 5000]
    return {"saturn": [1000, 6000], "uranus": [1500, 7000], "neptune": [2500, 9000]}[b]


def mission(template, t0):
    seq, ins = TEMPLATES[template]
    seq = seq.split()
    return dict(sequence=seq, bounds=[[t0, t0 + WIDTH]] + [leg_bounds(a, b) for a, b in zip(seq, seq[1:])], insertion=ins)


def long_run(args):
    """Multi-start search for LONG_S seconds: rounds of random sampling, then Nelder-Mead from the 12 best samples."""
    m, seed = args
    rng, n, t_end = random.Random(seed), len(m["bounds"]), time.time() + LONG_S
    lo, hi = np.array(m["bounds"], float).T
    f = lambda x: mga.total_dv([float(v) for v in x], m) if np.all(x >= lo) and np.all(x <= hi) else mga.SINGULAR  # noqa: E731
    best, best_x = float("inf"), None
    while time.time() < t_end:
        t1, c = time.time() + 3, []
        while time.time() < t1:
            x = lo + (hi - lo) * np.array([rng.random() for _ in range(n)])
            c.append((f(x), tuple(x)))
        for _, x in sorted(c)[:12]:
            r = minimize(f, np.array(x), method="Nelder-Mead", options=dict(maxiter=400 * n, xatol=1e-5, fatol=1e-9, adaptive=True))
            if r.fun < best:
                best, best_x = float(r.fun), [float(v) for v in r.x]
    return best, best_x


def random_run(args):
    m, seed = args
    rng = random.Random(12345 + seed)
    return min(mga.total_dv([rng.uniform(lo, hi) for lo, hi in m["bounds"]], m) for _ in range(N_RANDOM))


def baseline_run(args):
    m, seed = args
    x = solver.solve({k: m[k] for k in ("sequence", "bounds", "insertion")}, 1e9, seed)
    return max(0.0, min(1.0, (m["random_dv"] - mga.total_dv(x, m)) / (m["random_dv"] - m["best_dv"])))


def anchors(m, pool):
    m["random_dv"] = float(np.median(list(pool.map(random_run, [(m, s) for s in range(5)]))))
    runs = list(pool.map(long_run, [(m, s) for s in range(LONG_RUNS)]))
    m["best_dv"], m["best_x"] = min(runs)
    m["long_runs_dv"] = sorted(round(r[0], 4) for r in runs)  # how much the long searches disagree
    m["baseline_u_runs"] = [round(u, 4) for u in pool.map(baseline_run, [(m, s) for s in range(BASE_SEEDS)])]
    return m


if __name__ == "__main__":
    with ProcessPoolExecutor(PROCS) as pool:
        for split, (templates, t0) in SPLITS.items():
            todo = [(f"{split[:3]}-{t}", mission(t, t0)) for t in templates]
            if split == "dev":
                todo.insert(0, ("dev-cassini1", dict(CASSINI1)))
            ms = []
            for name, m in todo:
                m = anchors(m, pool)
                m["name"] = name
                print(name, len(m["bounds"]), "variables: random %.3f best %.3f long runs %s baseline u %.3f" % (
                    m["random_dv"], m["best_dv"], m["long_runs_dv"], np.mean(m["baseline_u_runs"])), flush=True)
                ms.append(m)
            out = dict(instances=ms, baseline_u=float(np.mean([np.mean(m["baseline_u_runs"]) for m in ms])))
            path = (f"{HERE}/workspace/data/dev_instances.json" if split == "dev"
                    else f"{HERE}/grader/tests/hidden_data/{split}/instances.json")
            json.dump(out, open(path, "w"), indent=1)
            print(split, "baseline_u", round(out["baseline_u"], 4), "->", path, flush=True)
