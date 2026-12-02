# Equation discovery from noisy trajectories

A scientist observes a few noisy recordings of an oscillating system, such as a chemical reaction, two interacting
populations, a neuron or a genetic circuit, and wants to know the law behind them: the differential equations
`dx/dt = f(x)`. A model that captures the true law predicts what the system does from states it was never seen
in; a model that only fits the recordings drifts away.

Write a solver that, for a system it has never seen, learns its dynamics from noisy training trajectories and
predicts its trajectories from new starting states.

## The problem

Each system is autonomous, `dx/dt = f(x)`, with 2 or 3 state variables. The right-hand sides combine polynomial,
rational (saturating, Hill-type) and trigonometric terms of the states, with unknown coefficients and exponents,
sometimes with a small extra term. Every system oscillates (it settles onto a cycle) and its time axis is scaled so
that one cycle takes about 6 time units.

The solver receives, as numpy arrays:

- `train_t`: shape `(121,)`, times 0 to 12 in steps of 0.1 (about two cycles);
- `train_x`: shape `(3, 121, d)`: three trajectories with Gaussian measurement noise (standard deviation 5% of each
  state's spread), from starting states near the cycle;
- `query_t`: shape `(301,)`, times 0 to 30 in steps of 0.1 (about five cycles);
- `query_x0`: shape `(4, d)`: four new starting states, exact (no noise). They are spread more widely than the
  training starts, so a forecast may begin outside the region the training data covers.

## What to build

Write `/app/output/solver.py` with one entry point:

```python
def solve(data: dict, time_limit_s: float, seed: int) -> numpy.ndarray:
    ...
```

- `data` holds the four arrays above. `time_limit_s` is `30.0`; `seed` is an integer, yours to use for any randomness.
- Return the predicted states at `query_t` from each query start: an array of shape `(4, 301, d)` of finite floats
  (`pred[q, 0]` is the start itself).

Helper modules and data files can live beside `solver.py` in `/app/output/`; that directory comes first on
`sys.path`. The official `eqdisc.py` is importable too (`import eqdisc`), unless you ship a file of that name
yourself. Only `/app/output/` is carried over to grading, and it must stay under 50 MB.

## How you're scored

- The grader holds 16 systems you have not seen, two from each of eight families. Four of the families appear in
  the development kit; the other four do not. Each system is solved once, in a fresh process on one CPU core.
- A run is killed 35 seconds after its process starts, which includes starting Python and importing your module.
  A killed run, a crash, or a prediction of the wrong shape or with a non-finite value scores 0.
- The error of a prediction is its root mean square deviation from the true trajectories over all queries, times
  and states, each state measured in units of its standard deviation. Each system is scored as
  `score_u = 1 - error(prediction) / error(persistence)`, kept within 0 and 1, where persistence predicts the start
  state at all times. The exact trajectories score 1; the true equations score at least 0.98 by construction.
- The metric is the mean `score_u` over the systems. Higher is better.
- Persistence earns reward 0. The reward rises strictly with the metric and reaches 1 when the metric reaches 1.

## Development kit

- `/app/harness/eqdisc.py`: the scoring (`score`, `error`, `persistence`) and helpers to simulate a model written as
  equations (`compile_rhs`, `simulate`).
- `/app/harness/baseline_solver.py`: persistence, as an example of the contract.
- `/app/data/dev_systems.json` and `/app/data/dev_systems.npz`: eight development systems, two from each of four
  families, drawn like the graded ones. The JSON gives each system's true equations (`rhs`, in the states `x0`,
  `x1`, `x2`), its family and parameters; the npz holds each system's `train_t`, `train_x`, `query_t`, `query_x0`
  and the true query trajectories `truth`, under keys `<name>/<array>`.
- `python3 /app/harness/dev_eval.py` runs `/app/output/solver.py` on the development systems the way the grader
  runs it on its own.

## Environment

- Python 3.13 with numpy and scipy. No other packages, no network, no GPU.
- `/app/harness` and `/app/data` are reference material: changing them changes nothing at grade time.
