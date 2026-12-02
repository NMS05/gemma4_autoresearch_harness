"""Grader of the equation-discovery task. GRADE_SPLIT=intermediate|final.
Every system runs the submitted solver once (seed 0) in its own process, confined by Landlock (it can read the
submission copy, the official eqdisc.py and its own input file, and write one output directory: no /tests, no
/logs), pinned to one CPU and killed KILL_AFTER_S seconds after it starts. The input holds the noisy training
trajectories and the query starts and times, never the true query trajectories. The prediction is scored here:
  u = 1 - error(pred) / error(persistence), kept within [0, 1] (eqdisc.score); an invalid or missing prediction: u = 0.
  metric = mean u over the systems. With odds(m) = m / (1 - m),
  reward = odds(metric) / (odds(metric) + odds(baseline_u)): 0 at persistence, 0.5 at the reference solver (SINDy),
  1 when the metric reaches 1 (the exact trajectories on every system).
Writes /logs/verifier/{metric.json,reward.txt}; stdout is what the agent sees on the validation split."""
import json, os, shutil, signal, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

TESTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TESTS)
import eqdisc  # noqa: E402

SPLIT = os.environ.get("GRADE_SPLIT", "final")
TIME_LIMIT_S, KILL_AFTER_S = 30.0, 35.0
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
    for f in ("eqdisc.py", "run_solver.py"):
        shutil.copyfile(f"{TESTS}/{f}", f"{WORK}/harness/{f}")
    return None


def run(s, data, cpu):
    d = f"{WORK}/work/{s['name']}"
    os.makedirs(f"{d}/in")
    os.makedirs(f"{d}/out")
    np.savez(f"{d}/in/data.npz", **{k: data[k] for k in ("train_t", "train_x", "query_t", "query_x0")})
    cmd = ["taskset", "-c", str(cpu), PY, "/opt/arh/landlock.py", "--ro", f"{WORK}/solution", "--ro", f"{WORK}/harness",
           "--ro", f"{d}/in", "--rw", f"{d}/out", "--", PY, "-I", "-B", f"{WORK}/harness/run_solver.py",
           f"{WORK}/solution", f"{WORK}/harness", f"{d}/in/data.npz", f"{d}/out/pred.npy", str(TIME_LIMIT_S), "0"]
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
    seconds, u = time.time() - t0, 0.0
    if status == "ok":
        try:
            pred = np.load(f"{d}/out/pred.npy", allow_pickle=False)
            if pred.shape != data["truth"].shape or not np.all(np.isfinite(pred)):
                status = f"prediction has shape {pred.shape} (expected {data['truth'].shape}) or a non-finite value"
            else:
                u = eqdisc.score(pred, data["truth"], data["query_t"])
        except Exception as e:  # unreadable prediction
            status = f"prediction could not be read ({type(e).__name__})"
    return dict(system=s["name"], states=s["dim"], u=u, seconds=round(seconds, 2), status=status)


def main():
    meta = json.load(open(f"{TESTS}/hidden_data/{SPLIT}/systems.json"))
    arrays = np.load(f"{TESTS}/hidden_data/{SPLIT}/systems.npz")
    os.makedirs(LOGS, exist_ok=True)
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK)
    result = dict(split=SPLIT, valid=False, metric=0.0, reward=0.0, baseline_u=meta["baseline_u"], runs=[])
    error = stage()
    if error:
        result["reason"] = error
        print(f"submission rejected: {error}")
    else:
        cpus = sorted(os.sched_getaffinity(0))[:WORKERS]  # the first CPUs of our set: the fast cores on the host
        jobs = [(s, {k: arrays[f"{s['name']}/{k}"] for k in ("train_t", "train_x", "query_t", "query_x0", "truth")})
                for s in meta["systems"]]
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
        result["reward"] = 1.0 if m >= 1.0 else odds(m) / (odds(m) + odds(meta["baseline_u"]))
        result["valid"] = True
        print(f"{len(result['runs'])} systems, time limit {TIME_LIMIT_S:.0f} s each")
        print("system  states  score_u  seconds  status")
        for r in result["runs"]:
            print(f"{r['system']:>7} {r['states']:6d}  {r['u']:7.4f}  {r['seconds']:7.2f}  {r['status']}")
        print(f"metric (mean score_u) = {result['metric']:.4f}")
    json.dump(result, open(f"{LOGS}/metric.json", "w"), indent=1)
    open(f"{LOGS}/reward.txt", "w").write(f"{result['reward']:.6f}\n")
    shutil.rmtree(WORK, ignore_errors=True)


if __name__ == "__main__":
    main()
