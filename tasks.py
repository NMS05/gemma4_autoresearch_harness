"""Tasks. A task is a folder:

  tasks/<name>/
    instruction.md      what the agent is told (its first line, a "# Title", names the task in the dashboard);
                        the agent also finds it at /app/instruction.md
    workspace/          the agent's starting files, copied to /app in its sandbox.
                        workspace/output/ is the deliverable: the only thing that gets graded (it may start empty).
    grader/grade.py     hidden from the agent. Defines grade(output, split, run) -> {"reward": float, "feedback": str}
    grader/...          hidden data: the validation split ("val") and the sealed test split ("test")
    requirements.txt    pinned pip packages of the task's Python (optional)
    env.json            environment variables for the agent's commands (optional), e.g. {"OMP_NUM_THREADS": "1"}
    reference/output/   a reference deliverable that `verify` grades too (optional; never shown to the agent)

grade.py is trusted code, written by the task's author: the harness imports it and calls grade() outside the sandbox.
It must never import, execute or unpickle anything the agent wrote. It runs the deliverable with `run`, which is
sandbox.run with the task's Python mounted, and then only reads the files the deliverable wrote. Higher reward = better.

  python tasks.py                      list the tasks
  python tasks.py verify <name>        build the task's Python, grade its starting deliverable (and reference) on val and test
  python tasks.py new <name>           start a new task from task_template/
"""
import glob, importlib.util, json, os, re, shutil, subprocess, sys, tempfile, time

import sandbox

ROOT = os.path.dirname(os.path.abspath(__file__))
PYTHON, PYLIB = "3.13.18", "python3.13"  # the Python inside every sandbox (the validation runs used 3.13.18):
PYTHONS = f"{ROOT}/.python"              # a standalone build that uv downloads once into this directory
NAME = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def names():
    return sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(f"{ROOT}/tasks/*/instruction.md"))


def prepare(name):
    """Build the task's Python in tasks/<name>/.python: a copy of the standalone Python (hard links, so no extra disk)
    with the task's packages installed into it. The sandbox mounts it at /usr/local, as in the task images, so
    /usr/local/bin/python3 works even for a grader that clears the environment. Needs uv and, the first time, the
    network. Does nothing if the environment is up to date."""
    d = f"{ROOT}/tasks/{name}"
    env = {**os.environ, "UV_PYTHON_INSTALL_DIR": PYTHONS, "UV_PYTHON_PREFERENCE": "only-managed"}
    if not glob.glob(f"{PYTHONS}/cpython-{PYTHON}-*"):
        print(f"downloading Python {PYTHON} into {PYTHONS} ...", flush=True)
        subprocess.run(["uv", "python", "install", "--no-bin", PYTHON], check=True, env=env)  # no launcher in ~/.local/bin
    reqs = open(f"{d}/requirements.txt").read() if os.path.exists(f"{d}/requirements.txt") else ""
    stamp = f"{d}/.python/.requirements"  # the requirements this environment was built from
    if os.path.exists(stamp) and open(stamp).read() == reqs:
        return
    shutil.rmtree(f"{d}/.python", ignore_errors=True)
    shutil.copytree(glob.glob(f"{PYTHONS}/cpython-{PYTHON}-*")[0], f"{d}/.python", symlinks=True, copy_function=os.link)
    if any(l.strip() and not l.strip().startswith("#") for l in reqs.splitlines()):
        print(f"installing the packages of task {name} into tasks/{name}/.python ...", flush=True)
        # every version is pinned exactly, so searching all indexes (as pip does) is safe: torch's CPU index, PyPI
        subprocess.run(["uv", "pip", "install", "-q", "--python", f"{d}/.python/bin/python3", "--compile-bytecode",
                        "--index-strategy", "unsafe-best-match", "--target", f"{d}/.python/lib/{PYLIB}/site-packages",
                        "-r", f"{d}/requirements.txt"], check=True, env=env)
    open(stamp, "w").write(reqs)


def load(name):
    d = f"{ROOT}/tasks/{name}"
    instruction = open(f"{d}/instruction.md").read()
    return dict(name=name, dir=d, instruction=instruction, title=instruction.splitlines()[0].lstrip("# ").strip(),
                env=json.load(open(f"{d}/env.json")) if os.path.exists(f"{d}/env.json") else {},
                binds=[(f"{d}/.python", "/usr/local", "ro")])  # mounted read-only into every sandbox of this task


def grade(task, output, split):
    """Grade the directory `output` (a copy of the agent's /app/output) on "val" or "test".
    Returns the grader's dict plus `seconds`. Test results must be kept where no agent can read them."""
    assert split in ("val", "test")
    spec = importlib.util.spec_from_file_location(f"grader_{task['name']}".replace("-", "_"), f"{task['dir']}/grader/grade.py")
    grader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(grader)
    run = lambda cmd, binds=(), **kw: sandbox.run(cmd, task["binds"] + list(binds), **kw)  # noqa: E731
    t0 = time.time()
    r = grader.grade(os.path.abspath(output), split, run)
    return {**r, "reward": float(r["reward"]), "feedback": str(r.get("feedback", "")), "seconds": round(time.time() - t0, 1)}


def verify(name):
    """Does the task work? Grade its starting deliverable, and its reference if it has one, on both splits, and keep
    the result for the dashboard. The start should score about 0, the reference what the task says it scores."""
    prepare(name)
    task, out = load(name), {"time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    for what, src in (("start", f"{task['dir']}/workspace/output"), ("reference", f"{task['dir']}/reference/output")):
        if what == "reference" and not os.path.isdir(src):
            continue
        with tempfile.TemporaryDirectory() as tmp:
            if os.path.isdir(src):
                shutil.copytree(src, f"{tmp}/output", symlinks=True)
            else:
                os.makedirs(f"{tmp}/output")  # an empty starting deliverable (git keeps no empty folders)
            for split in ("val", "test"):
                try:
                    r = grade(task, f"{tmp}/output", split)
                except FileNotFoundError as e:  # a task without its test split (README, Test splits)
                    if split == "val":
                        raise
                    out.setdefault(what, {})[split] = dict(reward=None, seconds=None)
                    print(f"--- {name}: {what} deliverable on {split}: not graded: {e}", flush=True)
                    continue
                out.setdefault(what, {})[split] = dict(reward=r["reward"], seconds=r["seconds"])
                print(f"--- {name}: {what} deliverable on {split}: reward {r['reward']:.4f} ({r['seconds']:.0f} s)\n"
                      f"{r['feedback'][-3000:]}", flush=True)
    json.dump(out, open(f"{task['dir']}/.verify.json", "w"), indent=1)
    return out


def new(name, title=None, instruction=None):
    """Copy task_template/ to tasks/<name>/: a tiny task that works as it is, to be edited into yours."""
    assert NAME.match(name), "task names: lower-case letters, digits, - and _"
    d = f"{ROOT}/tasks/{name}"
    assert not os.path.exists(d), f"tasks/{name} exists already"
    shutil.copytree(f"{ROOT}/task_template", d)
    if title or instruction:
        text = instruction.strip() if instruction else open(f"{d}/instruction.md").read().split("\n", 1)[1].strip()
        open(f"{d}/instruction.md", "w").write(f"# {title or name}\n\n{text}\n")
    return d


if __name__ == "__main__":
    if sys.argv[1:2] == ["verify"]:
        verify(sys.argv[2])
    elif sys.argv[1:2] == ["new"]:
        print(f"created {new(sys.argv[2])}: edit instruction.md, workspace/ and grader/, then: python tasks.py verify {sys.argv[2]}")
    else:
        for n in names():
            print(f"{n:28s} {load(n)['title']}")
