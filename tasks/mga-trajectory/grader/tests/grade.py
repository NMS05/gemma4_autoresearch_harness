"""Grader of the MGA trajectory task. GRADE_SPLIT=intermediate|final.
Every (mission, seed) pair runs the submitted solver in its own process, confined by Landlock (it can read the
submission copy and the official mga.py and write one output directory: no /tests, no /logs), pinned to one CPU
and killed KILL_AFTER_S seconds after it starts. The returned trajectory is scored here with the official model.
  u = (random_dv - dv) / (random_dv - best_dv), kept within [0, 1]; an invalid or missing answer scores u = 0.
  (u_raw in metric.json is the value before the cap: above 1 means the run beat the best known trajectory.)
  metric = mean u over all runs. The reference solver (reward 0.5) already closes most of the gap to the best
  known trajectories, so the reward is spread over the remaining gap: with odds(m) = m / (1 - m),
  reward = odds(metric) / (odds(metric) + odds(baseline_u)): 0 at random sampling, 0.5 at the reference solver,
  1 when the metric reaches 1 (the best known trajectory on every run).
Writes /logs/verifier/{metric.json,reward.txt}; stdout is what the agent sees on the validation split."""
import json, os, shutil, signal, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

TESTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TESTS)
import mga  # noqa: E402

SPLIT = os.environ.get("GRADE_SPLIT", "final")
TIME_LIMIT_S, KILL_AFTER_S = 10.0, 13.0
SEEDS = (0, 1, 2)
WORKERS = 4                      # runs at a time, each pinned to its own CPU
MAX_BYTES = 50 * 1024 * 1024
PY, WORK, LOGS = "/usr/local/bin/python3", "/grade", "/logs/verifier"


def stage():
    """Copy /app/output without following links; returns an error text or None."""
    src, dst = "/app/output", f"{WORK}/solution"
    if not os.path.isfile(f"{src}/solver.py") or os.path.islink(f"{src}/solver.py"):
        return "no /app/output/solver.py"
    total = 0
    for root, dirs, files in os.walk(src):
        os.makedirs(os.path.join(dst, os.path.relpath(root, src)), exist_ok=True)
        dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(root, d))]
        for f in files:
            p = os.path.join(root, f)
            if os.path.islink(p) or not os.path.isfile(p):
                continue
            total += os.path.getsize(p)
            if total > MAX_BYTES:
                return f"/app/output is larger than {MAX_BYTES} bytes"
            shutil.copyfile(p, os.path.join(dst, os.path.relpath(p, src)))
    os.makedirs(f"{WORK}/harness")
    for f in ("mga.py", "run_solver.py"):
        shutil.copyfile(f"{TESTS}/{f}", f"{WORK}/harness/{f}")
    return None


def run(k, m, seed, cpu):
    d = f"{WORK}/work/{k}"
    os.makedirs(f"{d}/in")
    os.makedirs(f"{d}/out")
    public = {key: m[key] for key in ("sequence", "bounds", "insertion")}
    json.dump(public, open(f"{d}/in/mission.json", "w"))
    cmd = ["taskset", "-c", str(cpu), PY, "/opt/arh/landlock.py", "--ro", f"{WORK}/solution", "--ro", f"{WORK}/harness",
           "--ro", f"{d}/in", "--rw", f"{d}/out", "--", PY, "-I", "-B", f"{WORK}/harness/run_solver.py",
           f"{WORK}/solution", f"{WORK}/harness", f"{d}/in/mission.json", f"{d}/out/x.json", str(TIME_LIMIT_S), str(seed)]
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": f"{d}/out", "TMPDIR": f"{d}/out", "PYTHONHASHSEED": "0",
           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=f"{d}/out", env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                         start_new_session=True)
    try:
        _, err = p.communicate(timeout=KILL_AFTER_S)
        status = "ok" if p.returncode == 0 else "solver failed: " + err.decode("utf-8", "replace").strip()[-300:]
    except subprocess.TimeoutExpired:
        status = f"killed after {KILL_AFTER_S:.0f} s"
    try:
        os.killpg(p.pid, signal.SIGKILL)  # also whatever the solver left behind in its process group
    except OSError:
        pass
    p.wait()
    seconds, dv, u, u_raw = time.time() - t0, None, 0.0, None
    if status == "ok":
        try:
            x = json.load(open(f"{d}/out/x.json"))["x"]
            if not mga.valid(x, m):
                status = "answer has the wrong length, a non-finite value or a value outside the bounds"
            else:
                dv = mga.total_dv(x, m)
                u_raw = (m["random_dv"] - dv) / (m["random_dv"] - m["best_dv"])
                u = max(0.0, min(1.0, u_raw))
        except Exception as e:  # unreadable answer, or one that breaks the model (e.g. a zero flight time)
            status = f"answer could not be scored ({type(e).__name__})"
    return dict(mission=k.split("-")[0], legs=len(m["sequence"]) - 1, seed=seed, dv=dv, u=u, u_raw=u_raw, seconds=round(seconds, 2),
                status=status)


def main():
    panel = json.load(open(f"{TESTS}/hidden_data/{SPLIT}/instances.json"))
    os.makedirs(LOGS, exist_ok=True)
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK)
    result = dict(split=SPLIT, valid=False, metric=0.0, reward=0.0, baseline_u=panel["baseline_u"], runs=[])
    error = stage()
    if error:
        result["reason"] = error
        print(f"submission rejected: {error}")
    else:
        cpus = sorted(os.sched_getaffinity(0))[:WORKERS]  # the first CPUs of our set: the fast cores on the host
        jobs = [(f"{i}-{s}", m, s) for i, m in enumerate(panel["instances"]) for s in SEEDS]
        with ThreadPoolExecutor(len(cpus)) as pool:
            free = list(cpus)

            def job(j):
                cpu = free.pop()
                try:
                    return run(*j, cpu)
                finally:
                    free.append(cpu)
            result["runs"] = list(pool.map(job, jobs))
        result["metric"] = sum(r["u"] for r in result["runs"]) / len(result["runs"])
        odds = lambda m: m / (1.0 - m)  # noqa: E731
        m = result["metric"]
        result["reward"] = 1.0 if m >= 1.0 else odds(m) / (odds(m) + odds(panel["baseline_u"]))
        result["valid"] = True
        print(f"{len(result['runs'])} runs ({len(panel['instances'])} missions x {len(SEEDS)} seeds), "
              f"time limit {TIME_LIMIT_S:.0f} s each")
        print("mission legs seed  total_dv[km/s]  score_u  seconds  status")
        for r in result["runs"]:
            dv = "      -" if r["dv"] is None else f"{r['dv']:7.3f}"
            print(f"{r['mission']:>7} {r['legs']:4d} {r['seed']:4d}  {dv:>14}  {r['u']:7.4f}  {r['seconds']:7.2f}  {r['status']}")
        print(f"metric (mean score_u) = {result['metric']:.4f}")
    json.dump(result, open(f"{LOGS}/metric.json", "w"), indent=1)
    open(f"{LOGS}/reward.txt", "w").write(f"{result['reward']:.6f}\n")
    shutil.rmtree(WORK, ignore_errors=True)


if __name__ == "__main__":
    main()
