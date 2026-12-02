"""Run /app/output/solver.py on the development systems the way the grader runs it on its own systems: one process
per system, killed 35 s after it starts, scored with eqdisc.score.   python3 /app/harness/dev_eval.py"""
import json, os, subprocess, sys, tempfile, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eqdisc  # noqa: E402

TIME_LIMIT_S, KILL_AFTER_S = 30.0, 35.0
CALL = ("import sys, numpy as np; sys.path[:0]=['/app/output', %r]; import solver; d=dict(np.load(sys.argv[1])); "
        "np.save(sys.argv[2], np.asarray(solver.solve(d, float(sys.argv[3]), 0), dtype=float))" % HERE)

if __name__ == "__main__":
    meta = json.load(open("/app/data/dev_systems.json"))
    arrays = np.load("/app/data/dev_systems.npz")
    us = []
    for s in meta["systems"]:
        data = {k: arrays[f"{s['name']}/{k}"] for k in ("train_t", "train_x", "query_t", "query_x0", "truth")}
        with tempfile.TemporaryDirectory() as d:
            np.savez(f"{d}/data.npz", **{k: data[k] for k in ("train_t", "train_x", "query_t", "query_x0")})
            t0, status, u = time.time(), "ok", 0.0
            try:
                p = subprocess.run([sys.executable, "-c", CALL, f"{d}/data.npz", f"{d}/pred.npy", str(TIME_LIMIT_S)],
                                   timeout=KILL_AFTER_S, capture_output=True, text=True)
                if p.returncode != 0:
                    status = "solver failed: " + p.stderr.strip()[-300:]
            except subprocess.TimeoutExpired:
                status = f"killed after {KILL_AFTER_S:.0f} s"
            if status == "ok":
                u = eqdisc.score(np.load(f"{d}/pred.npy"), data["truth"], data["query_t"])
        us.append(u)
        print(f"{s['name']} ({s['family']}, {s['dim']} states): score_u {u:.4f}  {time.time() - t0:.1f} s  {status}", flush=True)
    print(f"mean score_u = {sum(us) / len(us):.4f}")
