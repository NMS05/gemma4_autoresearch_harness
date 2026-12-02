"""Grading in the layout of the AutoResearchExam benchmark (ARE), which the six included tasks share.

Such a task keeps the /tests directory of its grader image in tasks/<name>/grader/tests/:
  intermediate.sh   grades /app/output on the validation split (hidden_data/intermediate)
  test.sh           grades it on the sealed test split (hidden_data/final)
Both write /logs/verifier/reward.txt (the reward in [0, 1]) and metric.json (the raw metric), and print feedback.
The agent sees the last 8192 characters of that output, as in ARE. The scripts run the agent's code in child
processes under Landlock (landlock.py, mounted at /opt/arh/landlock.py), which hides /tests and /logs from it.
A task's grader/grade.py calls grade() below with the settings of its grader image.
"""
import json, os, tempfile

ROOT = os.path.dirname(os.path.abspath(__file__))
FEEDBACK_CHARS = 8192   # ARE_FEEDBACK_TAIL_CHARS
MEM_GB = 14             # the grader images' memory limit


def grade(tests, output, split, run, timeout, env, dirs=(), binds=()):
    """tests: the task's grader/tests directory. env: the grader image's environment variables.
    dirs: empty writable directories the grader image provides. binds: (file in tests/, path in the sandbox) pairs."""
    final = f"{tests}/hidden_data/final"
    if split == "test" and not os.path.isdir(final):  # without this check test.sh would report reward 0 as if graded
        raise FileNotFoundError(f"{final} is missing: the test splits are not part of the repository (README, Test splits)")
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(f"{tmp}/logs")
        b = [(tests, "/tests", "ro"), (f"{ROOT}/landlock.py", "/opt/arh/landlock.py", "ro"),
             (output, "/app/output", "ro"), (f"{tmp}/logs", "/logs/verifier", "rw")]
        for i, d in enumerate(dirs):
            os.makedirs(f"{tmp}/dir{i}")
            b.append((f"{tmp}/dir{i}", d, "rw"))
        b += [(f"{tests}/{src}", dst, "ro") for src, dst in binds]
        if split == "val" and os.path.isdir(final):  # ARE's validation image has neither the test split nor test.sh
            os.makedirs(f"{tmp}/empty")
            open(f"{tmp}/empty.sh", "w").close()
            b += [(f"{tmp}/empty", "/tests/hidden_data/final", "ro"), (f"{tmp}/empty.sh", "/tests/test.sh", "ro")]
        script = "intermediate.sh" if split == "val" else "test.sh"
        r = run(f"bash /tests/{script}", b, cwd="/tests", timeout=timeout, mem_gb=MEM_GB, env=env, ro_root=False)
        try:
            reward = float(open(f"{tmp}/logs/reward.txt").read().strip() or 0)
        except (OSError, ValueError):
            reward = 0.0
        try:
            metric = json.load(open(f"{tmp}/logs/metric.json"))
        except (OSError, ValueError):
            metric = {}
    error = None
    if r["timed_out"]:
        error = f"grader timed out after {timeout} s"
    elif not metric:
        error = "the grader wrote no metric.json: " + r["stderr"][-2000:]
    return dict(reward=reward, metric=metric.get("metric"), feedback=r["stdout"][-FEEDBACK_CHARS:], error=error)
