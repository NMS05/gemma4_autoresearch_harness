"""Build the systems of the equation-discovery task and their anchors (run once by the task author, outside any
sandbox: it runs only this repo's own code). Run it with the task's own venv, so numpy/scipy are the pinned versions:
  taskset -c <4 CPUs> tasks/eqdisc/.python/bin/python3 tasks/eqdisc/make_instances.py   (from the repository root)
Writes workspace/data/dev_systems.{json,npz} (public, with the true equations) and grader/tests/hidden_data/{intermediate,final}/
systems.{json,npz} (hidden: true equations and the true query trajectories).

A system is an autonomous ODE dx/dt = f(x) with 2 or 3 states, from one of FAMILIES with random parameters, and in
half of the cases one extra random term. Its time axis is rescaled so that its oscillation period is about PERIOD.
A system is kept only if (1) its trajectories stay bounded, (2) they keep oscillating (no collapse onto a fixed
point), and (3) it is predictable over the horizon: a 1e-4 relative perturbation of each query start changes the
forecast by less than 2% of the persistence error, so a model with the right equations can score close to 1.
Data per system: N_TRAIN noisy training trajectories (Gaussian noise, NOISE x the per-state std), N_QUERY query
starts and the true trajectories from them (hidden). Training covers 2 periods, forecasts 5. Starts are points of a
long reference trajectory after its transient, perturbed by 10% (training) or 30% (queries) of the per-state std,
so forecasts also start outside the region the training data covers.
Per split: baseline_u = mean score of reference/output/solver.py (SINDy with a cubic polynomial library): reward 0.5.
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{HERE}/workspace/harness")
sys.path.insert(0, f"{HERE}/reference/output")
import eqdisc, solver  # noqa: E402

PERIOD, T_TRAIN, T_QUERY, DT = 6.0, 12.0, 30.0, 0.1   # 2 periods of training data, forecasts over 5 periods
N_TRAIN, N_QUERY, NOISE, SPREAD_TRAIN, SPREAD_QUERY = 3, 4, 0.05, 0.1, 0.3
EXTRA_P = 0.5

U = lambda rng, a, b: float(rng.uniform(a, b))  # noqa: E731
# name -> (parameter sampler, right-hand sides in x0, x1, x2 with {parameter} slots, base start)
FAMILIES = {
    "vanderpol": (lambda r: dict(mu=U(r, 0.5, 2.5), w=U(r, 0.5, 2.0)),
                  ["x1", "{mu}*(1 - x0**2)*x1 - {w}*x0"], [2.0, 0.0]),
    "brusselator": (lambda r: (lambda A: dict(A=A, B=1 + A * A + U(r, 0.3, 1.5)))(U(r, 0.8, 1.5)),
                    ["{A} - ({B} + 1)*x0 + x0**2*x1", "{B}*x0 - x0**2*x1"], [1.0, 1.0]),
    "predator_prey": (lambda r: dict(K=U(r, 4, 8), a=U(r, 1, 3), h=U(r, 0.5, 2), e=U(r, 0.4, 0.8), m=U(r, 0.1, 0.3)),
                      ["x0*(1 - x0/{K}) - {a}*x0*x1/(1 + {h}*x0)", "{e}*{a}*x0*x1/(1 + {h}*x0) - {m}*x1"], [1.0, 0.5]),
    "fitzhugh_nagumo": (lambda r: dict(I=U(r, 0.4, 1.0), a=U(r, 0.6, 0.8), b=U(r, 0.6, 0.9), eps=U(r, 0.06, 0.12)),
                        ["x0 - x0**3/3 - x1 + {I}", "{eps}*(x0 + {a} - {b}*x1)"], [0.0, 0.0]),
    "selkov": (lambda r: dict(a=U(r, 0.05, 0.12), b=U(r, 0.4, 0.8)),
               ["-x0 + {a}*x1 + x0**2*x1", "{b} - {a}*x1 - x0**2*x1"], [0.5, 0.5]),
    "pendulum_vdp": (lambda r: dict(mu=U(r, 0.3, 1.5), w=U(r, 0.5, 2.0)),
                     ["x1", "{mu}*(1 - x0**2)*x1 - {w}*sin(x0)"], [1.0, 0.0]),
    "repressilator": (lambda r: dict(al=U(r, 10, 50), n=U(r, 2.5, 4.0), a0=U(r, 0.0, 1.0)),
                      ["{al}/(1 + x2**{n}) + {a0} - x0", "{al}/(1 + x0**{n}) + {a0} - x1",
                       "{al}/(1 + x1**{n}) + {a0} - x2"], [1.0, 2.0, 3.0]),
    "rossler": (lambda r: dict(a=U(r, 0.1, 0.2), b=0.2, c=U(r, 2.2, 3.5)),
                ["-x1 - x2", "x0 + {a}*x1", "{b} + x2*(x0 - {c})"], [1.0, 1.0, 0.0]),
}
EXTRA = ["x{j}", "x{j}**2", "x{j}*x{k}", "sin(x{j})"]
SEEN = ["vanderpol", "brusselator", "predator_prey", "fitzhugh_nagumo"]  # in the dev kit, with their equations
SPLITS = {"dev": (SEEN * 2, 100), "intermediate": (list(FAMILIES) * 2, 200), "final": (list(FAMILIES) * 2, 300)}


def fmt(v):
    return f"{v:.6g}"


def draw(family, rng):
    sample, rhs, base = FAMILIES[family]
    p = sample(rng)
    eqs = [e.format(**{k: fmt(v) for k, v in p.items()}) for e in rhs]
    if rng.random() < EXTRA_P:  # one extra term, small against the system's own terms
        i, j, k = rng.integers(len(eqs)), rng.integers(len(eqs)), rng.integers(len(eqs))
        c = U(rng, 0.05, 0.3) * rng.choice([-1, 1])
        eqs[i] = f"{eqs[i]} + {fmt(c)}*{rng.choice(EXTRA).format(j=j, k=k)}"
    return dict(family=family, params=p, rhs=eqs, base=base)


def period(x, t):
    """Mean time between upward crossings of the first state's mean, or None."""
    s = x[:, 0] - x[:, 0].mean()
    up = t[1:][(s[:-1] < 0) & (s[1:] >= 0)]
    return float(np.diff(up).mean()) if len(up) >= 3 else None


def make(family, rng):
    """One accepted system with its data, or None if the draw fails a check."""
    sys_ = draw(family, rng)
    t_long = np.arange(0, 400, 0.05)
    ref = eqdisc.simulate(sys_["rhs"], sys_["base"], t_long)
    if ref is None or not np.all(np.isfinite(ref)) or np.abs(ref).max() > 1e3:
        return None
    tail = ref[len(ref) // 2:]
    if tail.std(0).min() < 0.05 * (1 + np.abs(tail).mean(0)).min():  # collapsed onto a fixed point
        return None
    T = period(tail, t_long[len(ref) // 2:])
    if T is None:
        return None
    k = T / PERIOD                                          # time rescaling: dx/dt' = k f(x)
    sys_["rhs"] = [f"{fmt(k)}*({e})" for e in sys_["rhs"]]
    sys_["time_scale"] = k
    pool = ref[len(ref) // 4:]
    sd = pool.std(0)
    t_tr, t = np.arange(0, T_TRAIN + DT / 2, DT), np.arange(0, T_QUERY + DT / 2, DT)
    starts = lambda n, w: pool[rng.integers(len(pool), size=n)] + w * sd * rng.standard_normal((n, len(sd)))  # noqa: E731
    train, truth, x0q = [], [], starts(N_QUERY, SPREAD_QUERY)
    for x0, tt, out in [(x, t_tr, train) for x in starts(N_TRAIN, SPREAD_TRAIN)] + [(x, t, truth) for x in x0q]:
        y = eqdisc.simulate(sys_["rhs"], x0, tt)
        if y is None or np.abs(y).max() > 1e3 or (sys_["family"] == "repressilator" and y.min() < 0):
            return None
        out.append(y)
    train, truth = np.array(train), np.array(truth)
    noise_sd = NOISE * train.reshape(-1, train.shape[2]).std(0)
    train_noisy = train + noise_sd * rng.standard_normal(train.shape)
    # predictability: perturbed starts must stay close compared with the persistence error
    pert = [eqdisc.simulate(sys_["rhs"], x0 * (1 + 1e-4 * rng.standard_normal(len(x0))), t) for x0 in x0q]
    if any(p is None for p in pert) or eqdisc.score(np.array(pert), truth, t) < 0.98:
        return None
    return sys_, dict(train_t=t_tr, train_x=train_noisy, query_t=t, query_x0=truth[:, 0], truth=truth)


def build(split, families, seed):
    rng = np.random.default_rng(seed)
    meta, arrays = [], {}
    for i, fam in enumerate(families):
        tries = 0
        while True:
            tries += 1
            out = make(fam, rng)
            if out:
                break
            assert tries < 500, f"{fam}: no acceptable draw in 500 tries"
        s, data = out
        name = f"{split[:3]}-{i}"
        s.update(name=name, tries=tries, dim=data["truth"].shape[2])
        for key, v in data.items():
            arrays[f"{name}/{key}"] = v
        public = {k: data[k] for k in ("train_t", "train_x", "query_t", "query_x0")}
        pred = solver.solve(public, 30.0, 0)
        s["baseline_u"] = round(eqdisc.score(pred, data["truth"], data["query_t"]), 4)
        print(split, name, fam, "tries", tries, "k %.3f" % s["time_scale"], "baseline u", s["baseline_u"], s["rhs"], flush=True)
        meta.append(s)
    return dict(systems=meta, baseline_u=float(np.mean([s["baseline_u"] for s in meta]))), arrays


if __name__ == "__main__":
    for split, (families, seed) in SPLITS.items():
        meta, arrays = build(split, families, seed)
        d = f"{HERE}/workspace/data" if split == "dev" else f"{HERE}/grader/tests/hidden_data/{split}"
        stem = "dev_systems" if split == "dev" else "systems"
        json.dump(meta, open(f"{d}/{stem}.json", "w"), indent=1)
        np.savez_compressed(f"{d}/{stem}.npz", **arrays)
        print(split, "baseline_u", round(meta["baseline_u"], 4), "->", d, flush=True)
