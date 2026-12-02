"""Run /app/output/solver.py on the development missions the way the grader runs it on its own missions:
one process per (mission, seed), killed 13 s after it starts.  python3 /app/harness/dev_eval.py [seeds]"""
import json, os, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mga_dsm as model  # noqa: E402

TIME_LIMIT_S, KILL_AFTER_S = 10.0, 13.0
CALL = ("import json,sys; sys.path[:0]=['/app/output', %r]; import solver; m=json.load(open(sys.argv[1])); "
        "json.dump(solver.solve(m, float(sys.argv[3]), int(sys.argv[4])), open(sys.argv[2], 'w'))" % HERE)

if __name__ == "__main__":
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    us = []
    for m in json.load(open("/app/data/dev_instances.json"))["instances"]:
        for seed in range(seeds):
            with tempfile.TemporaryDirectory() as d:
                json.dump({k: m[k] for k in ("sequence", "bounds", "insertion")}, open(f"{d}/m.json", "w"))
                t0, status, dv, u = time.time(), "ok", None, 0.0
                try:
                    p = subprocess.run([sys.executable, "-c", CALL, f"{d}/m.json", f"{d}/x.json", str(TIME_LIMIT_S), str(seed)],
                                       timeout=KILL_AFTER_S, capture_output=True, text=True)
                    if p.returncode != 0:
                        status = "solver failed: " + p.stderr.strip()[-300:]
                except subprocess.TimeoutExpired:
                    status = f"killed after {KILL_AFTER_S:.0f} s"
                if status == "ok":
                    x = json.load(open(f"{d}/x.json"))
                    if model.valid(x, m):
                        dv = model.total_dv(x, m)
                        u = max(0.0, min(1.0, (m["random_dv"] - dv) / (m["random_dv"] - m["best_dv"])))
                    else:
                        status = "invalid answer"
            us.append(u)
            print(f"{m['name']} seed {seed}: total_dv {dv if dv is None else round(dv, 4)} km/s "
                  f"(random {m['random_dv']:.3f}, best known {m['best_dv']:.3f})  score_u {u:.4f}  "
                  f"{time.time() - t0:.1f} s  {status}", flush=True)
    print(f"mean score_u = {sum(us) / len(us):.4f}")
