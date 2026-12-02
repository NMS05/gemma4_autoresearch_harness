"""Browser dashboard: watch runs climb, read what the agent did, inspect its submissions, add and verify tasks.

  python dash.py [--port 8010]        then open http://localhost:8010

A small local web server (stdlib only, bound to 127.0.0.1). It reads runs/ and tasks/ on every request, so the
page is live while a run is going. The page is dash.html; everything it shows comes from these JSON endpoints:
  GET  /api/runs                           every run: task, state, the points of its hill-climbing curve
  GET  /api/run?name=R                     one run: submissions, time line, context sizes, sealed test reward
  GET  /api/events?name=R&start=I          the transcript, 200 events per page (long texts cut)
  GET  /api/diff?name=R&a=N&b=M            git diff between two submissions (0 = the starting workspace)
  GET  /api/files?name=R&n=N               the files of submission N and the grader's output for it
  GET  /api/file?name=R&n=N&path=P         one of those files;  /api/file?name=R&what=notes  the agent's NOTES.md
  GET  /api/tasks                          every task: instruction, last verification, its runs
  POST /api/new_task {name, title, instruction}    create tasks/<name>/ from task_template/
  POST /api/verify {task}                  build the task's environment, grade its starting deliverable on val and test
It shows sealed test rewards: this page is for you, not for the agent. Nothing here is reachable from a sandbox.
"""
import argparse, glob, json, os, re, subprocess, time, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import tasks

ROOT = os.path.dirname(os.path.abspath(__file__))
PAGE, CUT, LIVE_S = 200, 20_000, 180
NAME = re.compile(r"^\w[\w.@+-]*$")  # run and task names from the browser: no slashes, no leading dots
_cache = {}


def jl(path):
    """Parsed JSONL file, re-read only when it grew or changed."""
    if not os.path.exists(path):
        return []
    s = os.stat(path)
    key = (s.st_size, s.st_mtime)
    if _cache.get(path, (None,))[0] != key:
        _cache[path] = (key, [json.loads(l) for l in open(path) if l.strip()])
    return _cache[path][1]


def js(path, default=None):
    return json.load(open(path)) if os.path.exists(path) else default


def cut(s):
    s = s if isinstance(s, str) else json.dumps(s)
    return s if len(s) <= CUT else s[:CUT // 2] + f"\n[... {len(s) - CUT} characters cut by the dashboard ...]\n" + s[-CUT // 2:]


def run(name, detail=True):
    """One run as the page needs it. detail=False leaves out the time line (for the overview's cards)."""
    d = f"{ROOT}/runs/{name}"
    cfg, st, ev = js(f"{d}/config.json", {}), js(f"{d}/state.json", {}), jl(f"{d}/events.jsonl")
    subs, segs, ctx, marks, best = [], [], [], [], None
    for i, e in enumerate(ev):
        end = e["elapsed_s"] / 60
        if e["ev"] == "submission":
            improved = best is None or e["reward"] > best
            best = e["reward"] if improved else best
            subs.append(dict(n=e["n"], min=round(end, 1), reward=e["reward"], best=best, improved=improved,
                             grade_s=e["grade_s"], note=e.get("note", ""), event=i))
        elif not detail:
            continue
        elif e["ev"] == "llm":
            segs.append([round(end - e["latency_s"] / 60, 2), round(e["latency_s"] / 60, 2), "llm", i])
            ctx.append([round(end, 2), e["usage"]["prompt"] + e["usage"]["completion"]])
        elif e["ev"] == "tool" and e["name"] in ("bash", "submit") and e["seconds"] >= 1:
            segs.append([round(end - e["seconds"] / 60, 2), round(e["seconds"] / 60, 2),
                         "grading" if e["name"] == "submit" else "sandbox", i])
        elif e["ev"] in ("compaction", "nudge", "malformed", "truncated", "resume", "duplicate_submit", "llm_error", "tool_crash"):
            marks.append([round(end, 2), e["ev"], i])
    last = ev[-1]["t"] if ev else 0
    task = cfg.get("task", "")
    title = open(f"{ROOT}/tasks/{task}/instruction.md").readline().lstrip("# ").strip() if os.path.exists(f"{ROOT}/tasks/{task}/instruction.md") else task
    return dict(name=name, task=task, title=title, started=cfg.get("started"), budget_min=cfg.get("budget_s", 0) / 60,
                llm=cfg.get("llm_settings"), harness=cfg.get("harness"), seed=cfg.get("seed"),
                state={k: v for k, v in st.items() if k != "sub_hashes"}, subs=subs, segs=segs, ctx=ctx, marks=marks,
                test=js(f"{d}/test.json"), start=js(f"{ROOT}/tasks/{task}/.verify.json", {}).get("start"), n_events=len(ev),
                live=bool(ev) and not st.get("stop") and time.time() - last < LIVE_S, idle_s=round(time.time() - last))


def runs():
    names = [os.path.basename(os.path.dirname(p)) for p in sorted(glob.glob(f"{ROOT}/runs/*/config.json"), key=os.path.getmtime, reverse=True)]
    return [run(n, detail=False) for n in names]


def events(name, start):
    ev = jl(f"{ROOT}/runs/{name}/events.jsonl")
    out = []
    for i, e in enumerate(ev[start:start + PAGE], start):
        o = dict(i=i, ev=e["ev"], min=round(e["elapsed_s"] / 60, 1))
        if e["ev"] == "llm":
            o.update(reasoning=cut(e["reasoning"]), content=cut(e["content"]), latency_s=e["latency_s"], usage=e["usage"],
                     finish=e["finish_reason"], calls=[c["name"] for c in e["tool_calls"]])
        elif e["ev"] == "tool":
            o.update(name=e["name"], arguments=cut(e["arguments"]), ok=e["ok"], seconds=e["seconds"], output=cut(e["output"]))
        else:
            o.update({k: cut(v) if isinstance(v, (str, dict, list)) else v for k, v in e.items()
                      if k not in ("t", "elapsed_s", "ev", "before", "after", "msg_ids", "reasoning", "usage")})
        out.append(o)
    return dict(events=out, total=len(ev), next=start + PAGE if start + PAGE < len(ev) else None)


def diff(name, a, b):
    """git diff between two submissions. The git dir was made by the harness and lies outside the agent's workspace."""
    g = ["git", f"--git-dir={ROOT}/runs/{name}/git"]
    ref = lambda n: (f"sub-{n}" if n else subprocess.run(g + ["rev-list", "--max-parents=0", "HEAD"],  # noqa: E731
                                                         capture_output=True, text=True).stdout.strip())
    r = subprocess.run(g + ["diff", "--no-ext-diff", "--no-textconv", "--stat", "--patch", ref(a), ref(b)],
                       capture_output=True, text=True, errors="replace")
    return dict(diff=cut(r.stdout) if r.returncode == 0 else r.stderr[-2000:])


def files(name, n):
    base = f"{ROOT}/runs/{name}/submissions/{n}/output"
    paths = sorted(os.path.relpath(os.path.join(r, f), base) for r, _, fs in os.walk(base) for f in fs)
    return dict(files=paths, feedback=js(f"{ROOT}/runs/{name}/submissions/{n}/grade.json", {}).get("feedback", ""))


def file(name, n=None, path=None, what=None):
    if what == "notes":
        p = f"{ROOT}/runs/{name}/workspace/NOTES.md"
    else:
        base = os.path.realpath(f"{ROOT}/runs/{name}/submissions/{int(n)}/output")
        p = os.path.realpath(os.path.join(base, path))  # the agent wrote these files: links must not lead us elsewhere
        assert p.startswith(base + "/"), "not a file of this submission"
    return dict(text=cut(open(p, errors="replace").read()) if os.path.isfile(p) else "(no such file)")


def task_list():
    by_task = {}
    for r in runs():
        by_task.setdefault(r["task"], []).append(dict(name=r["name"], best=r["state"].get("best_reward"), n_sub=r["state"].get("n_sub")))
    return [dict(name=n, title=tasks.load(n)["title"], instruction=tasks.load(n)["instruction"],
                 prepared=os.path.exists(f"{ROOT}/tasks/{n}/.python/.requirements"),
                 verify=js(f"{ROOT}/tasks/{n}/.verify.json"), runs=by_task.get(n, [])) for n in tasks.names()]


def new_task(name, title, instruction):
    tasks.new(name, title.strip() or None, instruction.strip() or None)
    return dict(created=f"tasks/{name}")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path == "/":
            return self.send(200, open(f"{ROOT}/dash.html", "rb").read(), "text/html; charset=utf-8")
        route = {"/api/runs": runs, "/api/tasks": task_list,
                 "/api/run": lambda: run(q["name"]),
                 "/api/events": lambda: events(q["name"], int(q.get("start", 0))),
                 "/api/diff": lambda: diff(q["name"], int(q["a"]), int(q["b"])),
                 "/api/files": lambda: files(q["name"], int(q["n"])),
                 "/api/file": lambda: file(q["name"], q.get("n"), q.get("path"), q.get("what"))}.get(u.path)
        self.answer(route, q)

    def do_POST(self):
        # These two change files, so they are only for this page: a JSON body and our own Host and Origin are
        # required, which a form on some other web site cannot produce.
        port = self.server.server_address[1]
        ours = (f"localhost:{port}", f"127.0.0.1:{port}")
        origin = self.headers.get("Origin")
        if (self.headers.get("Host") not in ours or self.headers.get("Content-Type") != "application/json"
                or (origin and origin.split("//")[-1] not in ours)):
            return self.send(403, b'{"error": "forbidden"}', "application/json")
        q = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        route = {"/api/new_task": lambda: new_task(q["name"], q.get("title", ""), q.get("instruction", "")),
                 "/api/verify": lambda: tasks.verify(q["task"])}.get(urlparse(self.path).path)
        self.answer(route, {"name": q.get("name") or q.get("task", "")})

    def answer(self, route, q):
        if route is None:
            return self.send(404, b'{"error": "not found"}', "application/json")
        try:
            assert "name" not in q or NAME.match(q["name"]), "bad name"
            self.send(200, json.dumps(route()).encode(), "application/json")
        except Exception as e:  # e.g. a half-written file during a live run (the page retries), or a grader that fails
            print(traceback.format_exc(), flush=True)
            self.send(500, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode(), "application/json")

    def send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8010)
    port = ap.parse_args().port
    print(f"dashboard on http://localhost:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
