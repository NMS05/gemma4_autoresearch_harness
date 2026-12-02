"""Grader of the template task. The agent never sees this folder.

The harness imports this file and calls grade(output, split, run), outside the sandbox:
  output   a directory holding a copy of the agent's /app/output
  split    "val" (graded at every submit; the feedback goes back to the agent) or "test" (once, at the end)
  run      sandbox.run with the task's Python mounted: the only way to execute what the agent wrote
Return {"reward": float, "feedback": str}, optionally with "metric" (the raw measurement). Higher rewards are
better. The included tasks map their metric to [0, 1], with 0 for the starting deliverable.

This code is trusted and what it grades is not. Never import, exec or unpickle anything from `output` or from the
files it wrote: run it with run(), then read what it wrote as plain data (JSON, CSV) and check it."""
import json, math, os, shutil, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def grade(output, split, run):
    pred_dir = tempfile.mkdtemp()
    r = run("python3 output/predict.py /input/x.json /predictions/y.json", cwd="/app", timeout=60, cpus=1,
            binds=[(output, "/app/output", "ro"),                     # the agent's code, as it will be graded
                   (f"{HERE}/../workspace/data", "/app/data", "ro"),  # the pristine public data, not the agent's copy
                   (f"{HERE}/{split}/x.json", "/input/x.json", "ro"), # this split's inputs, without the answers
                   (pred_dir, "/predictions", "rw")])                 # where the deliverable writes
    try:
        if r["timed_out"] or r["exit"] != 0:
            return dict(reward=0.0, feedback=f"predict.py failed (exit code {r['exit']}):\n{r['stderr'][-2000:]}")
        y = json.load(open(f"{HERE}/{split}/y.json"))
        if not os.path.isfile(f"{pred_dir}/y.json") or os.path.getsize(f"{pred_dir}/y.json") > 1_000_000:
            return dict(reward=0.0, feedback="predict.py did not write /predictions/y.json (or it is larger than 1 MB)")
        pred = json.load(open(f"{pred_dir}/y.json"))
        if not (isinstance(pred, list) and len(pred) == len(y)
                and all(isinstance(p, (int, float)) and math.isfinite(p) for p in pred)):
            return dict(reward=0.0, feedback=f"/predictions/y.json must be a list of {len(y)} finite numbers")
        mean = sum(y) / len(y)
        r2 = 1 - sum((p - t) ** 2 for p, t in zip(pred, y)) / sum((t - mean) ** 2 for t in y)
        return dict(reward=max(0.0, r2), metric=r2, feedback=f"R2 = {r2:.4f} on {len(y)} points ({r['seconds']:.1f} s)")
    except ValueError as e:  # the output is not JSON
        return dict(reward=0.0, feedback=f"/predictions/y.json could not be read: {e}")
    finally:
        shutil.rmtree(pred_dir)
