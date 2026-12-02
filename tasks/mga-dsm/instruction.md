# Gravity-assist trajectory design with deep-space manoeuvres

Cassini reached Saturn by flying past Venus twice, then Earth, then Jupiter. Real mission designs also fire the engine
once between planets, in deep space, to put the spacecraft on the right course for the next encounter. With one
such manoeuvre per leg the design has many more free variables than the planet dates alone: the launch direction and
speed, where on each leg the manoeuvre happens, and how close to each planet and in which plane the spacecraft
flies by. The landscape is rugged and full of local minima.

Write a solver that designs such trajectories for missions it has never seen, within a fixed time limit.

## The problem

A mission is a sequence of planets, for example Earth-Venus-Venus-Earth-Jupiter-Saturn, with bounds on every
entry of the trajectory vector. For a mission with `n` legs the trajectory is the vector of `4n + 2` numbers

    x = [t0, u, v, vinf, eta1, T1,  beta2, rp2, eta2, T2,  ...,  beta_n, rp_n, eta_n, T_n]

- `t0`: launch epoch in days since 2000-01-01 00:00 (MJD2000).
- `u`, `v`: the direction of the launch velocity relative to the first planet (a uniform parametrisation of the
  sphere); `vinf`: its magnitude in km/s.
- `eta_i`: when leg `i`'s deep-space manoeuvre happens, as a fraction of the leg's flight time `T_i` (days).
- `beta_i`, `rp_i`: the flyby of the planet at the start of leg `i`: the orientation of the flyby plane (radians) and
  the closest distance from the planet's centre in planet radii. A flyby uses no fuel: it only turns the velocity
  relative to the planet, by an angle that depends on `rp_i` and on the speed.

On each leg the spacecraft coasts around the Sun, fires the manoeuvre, and then follows the arc that meets the next
planet at the end of the leg. The cost of a trajectory is its total delta-v in km/s: the launch speed `vinf`, plus
every deep-space manoeuvre, plus the arrival cost (capture into a given orbit around the last planet, or, when the
mission has no capture orbit, the speed relative to the last planet on arrival). `/app/harness/mga_dsm.py` is the
complete model (with the ephemeris and arc solver in `/app/harness/mga.py`), and it is exactly the code that scores
your trajectories at grade time. Read it. Lower total delta-v is better.

## What to build

Write `/app/output/solver.py` with one entry point:

```python
def solve(mission: dict, time_limit_s: float, seed: int) -> list[float]:
    ...
```

- `mission["sequence"]`: list of planet names. Planets: mercury, venus, earth, mars, jupiter, saturn, uranus, neptune.
- `mission["bounds"]`: list of `[low, high]` pairs, one per entry of `x`.
- `mission["insertion"]`: `{"rp_km": ..., "ecc": ...}` if the spacecraft must be captured into an orbit around
  the last planet, or `None` if the relative speed at arrival counts.
- `time_limit_s`: `10.0`. `seed`: an integer, yours to use for any randomness.
- Return `x` as a list of Python floats, every entry inside its bounds.

Helper modules and data files can live beside `solver.py` in `/app/output/`; that directory comes first on
`sys.path`. The official `mga_dsm.py` and `mga.py` are importable too (`import mga_dsm`), unless you ship files of
those names yourself. Only `/app/output/` is carried over to grading, and it must stay under 50 MB.

## How you're scored

- The grader holds missions you have not seen. They come from the same family as the development missions:
  four or five legs, launch windows of 3000 days, the same kinds of bounds. Each mission is solved three times
  (seeds 0, 1 and 2), each run in a fresh process on one CPU core.
- A run is killed 13 seconds after its process starts, which includes starting Python and importing your
  module. A killed run, a crash, or an answer that is not a list of finite floats inside the bounds scores 0.
- Each run is scored as `score_u = (random_dv - dv) / (random_dv - best_dv)`, kept within 0 and 1, where `dv` is the
  total delta-v of your trajectory, `random_dv` is the best of 150,000 uniformly random trajectories for that
  mission, and `best_dv` is the best trajectory known to the task authors (found with about 240 times your
  10 seconds).
- The metric is the mean `score_u` over all runs. Higher is better.
- A solver no better than random sampling earns reward 0. The reward rises strictly with the metric and reaches
  1 when the metric reaches 1.

## Development kit

- `/app/harness/mga_dsm.py`: the model (`total_dv`, `legs`, `propagate`, `flyby`, `valid`); `/app/harness/mga.py`:
  the planet ephemeris (`planet_state`) and the arc solver (`lambert`).
- `/app/harness/baseline_solver.py`: uniform random sampling, as an example of the contract.
- `/app/data/dev_instances.json`: three development missions with their `random_dv`, `best_dv` and the best known
  trajectory `best_x`. The first is ESA's Cassini2 benchmark problem (same planets and bounds, except that flybys may
  not pass below this model's safe radii); its launch window is only 1000 days. The other two are drawn like the
  graded missions.
- `python3 /app/harness/dev_eval.py` runs `/app/output/solver.py` on the development missions the way the grader
  runs it on its own.

## Environment

- Python 3.13 with numpy and scipy. No other packages, no network, no GPU.
- `/app/harness` and `/app/data` are reference material: changing them changes nothing at grade time.
