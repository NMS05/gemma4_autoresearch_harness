# Gravity-assist trajectory design

The Cassini spacecraft reached Saturn by flying past Venus twice, then Earth, then Jupiter, each time letting
the planet's gravity bend and speed up its path. Designing such a trajectory means choosing when to launch and how
long to fly between planets so that the engine has to supply as little velocity change (delta-v) as possible.
The search space is small but full of local minima: the planets must be in the right places at the right times.

Write a solver that designs such trajectories for missions it has never seen, within a fixed time limit.

## The problem

A mission is a sequence of planets, for example Earth-Venus-Venus-Earth-Jupiter-Saturn, with bounds on the
launch date and on the flight time of each leg. A trajectory is the vector

    x = [t0, T1, ..., Tn]

where `t0` is the launch epoch in days since 2000-01-01 00:00 (MJD2000) and `Ti` is the flight time of leg `i`
in days. The spacecraft leaves the first planet at `t0` and meets planet `i` at `t0 + T1 + ... + Ti`. Between
two planets it coasts around the Sun (a Lambert arc: prograde, less than one revolution). The cost of a
trajectory is its total delta-v in km/s: the launch, plus what each flyby needs on top of the planet's free
gravity assist, plus the arrival. `/app/harness/mga.py` is the complete model, about 200 lines, and it is exactly
the code that scores your trajectories at grade time. Read it. Lower total delta-v is better.

## What to build

Write `/app/output/solver.py` with one entry point:

```python
def solve(mission: dict, time_limit_s: float, seed: int) -> list[float]:
    ...
```

- `mission["sequence"]`: list of planet names, e.g. `["earth", "venus", "venus", "earth", "jupiter", "saturn"]`.
  Planets: mercury, venus, earth, mars, jupiter, saturn, uranus, neptune.
- `mission["bounds"]`: list of `[low, high]` pairs, one per entry of `x` (the launch window, then one pair per leg).
- `mission["insertion"]`: `{"rp_km": ..., "ecc": ...}` if the spacecraft must be captured into an orbit around
  the last planet, or `None` if only the relative speed at arrival counts.
- `time_limit_s`: `10.0`. `seed`: an integer, yours to use for any randomness.
- Return `x` as a list of Python floats, every entry inside its bounds.

Helper modules and data files can live beside `solver.py` in `/app/output/`; that directory comes first on
`sys.path`. The official `mga.py` is importable too (`import mga`), unless you ship a file of that name yourself.
Only `/app/output/` is carried over to grading, and it must stay under 50 MB.

## How you're scored

- The grader holds missions you have not seen. They come from the same family as the development missions:
  four to eight legs, launch windows of 4000 days, the same kinds of bounds. Each mission is solved three times (seeds 0,
  1 and 2), each run in a fresh process on one CPU core.
- A run is killed 13 seconds after its process starts, which includes starting Python and importing your
  module. A killed run, a crash, or an answer that is not a list of finite floats inside the bounds scores 0.
- Each run is scored as `score_u = (random_dv - dv) / (random_dv - best_dv)`, kept within 0 and 1, where `dv` is the
  total delta-v of your trajectory, `random_dv` is the best of 300,000 uniformly random trajectories for that
  mission, and `best_dv` is the best trajectory known to the task authors (found with about 250 times your
  10 seconds).
- The metric is the mean `score_u` over all runs. Higher is better.
- A solver no better than random sampling earns reward 0. The reward rises strictly with the metric and reaches
  1 when the metric reaches 1.

## Development kit

- `/app/harness/mga.py`: the model (`total_dv`, `legs`, `planet_state`, `lambert`, `flyby_dv`, `valid`).
- `/app/harness/baseline_solver.py`: uniform random sampling, as an example of the contract.
- `/app/data/dev_instances.json`: four development missions with their `random_dv`, `best_dv` and the best
  known trajectory `best_x`. The first is the mission of ESA's Cassini1 benchmark problem (same planets, bounds
  and capture orbit; the flyby model here differs, so delta-v values are not comparable with published ones);
  its launch window is only 1000 days, so it is easier than the graded missions. The other three are drawn
  like the graded ones.
- `python3 /app/harness/dev_eval.py` runs `/app/output/solver.py` on the development missions the way the grader
  runs it on its own.

## Environment

- Python 3.13 with numpy and scipy. No other packages, no network, no GPU.
- `/app/harness` and `/app/data` are reference material: changing them changes nothing at grade time.
