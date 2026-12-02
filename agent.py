"""The agent loop: run_agent(task, llm, budget_s, workdir) -> dict of counters.

A while loop over chat completions. The model gets five tools (bash, read_file, write_file, edit_file, submit) and
works in a copy of the task's workspace until its time budget is used up. `submit` grades a snapshot of
workspace/output on the validation split; the best submission is the result of the run.

Everything is plain files in workdir, enough to see exactly what happened afterwards:
  config.json     task, budget, model and its settings, prompt hashes, git commit of the harness
  events.jsonl    every LLM call (reply, thinking, token counts, latency, seed), tool call, submission, compaction
  messages.jsonl  every message sent to the model, once, by id (events refer to these ids)
  state.json      counters and the budget clock, rewritten after every step
  results.tsv     one row per submission
  workspace/      the agent's files;  git/  their history, one tag `sub-N` per submission
  submissions/N/  output/ (the graded snapshot) and grade.json (the grader's result)
Calling run_agent again on the same workdir resumes: the model starts with a fresh conversation built from the
system prompt, results.tsv and its own NOTES.md.

task: the dict from tasks.load().  llm: the dict from llm.connect().
"""
import hashlib, inspect, json, os, shutil, subprocess, time, traceback

import sandbox, tasks
from llm import LLMError, ContextFull, RAW_TOOL_CALL

ROOT = os.path.dirname(os.path.abspath(__file__))
MOUNT = "/app"                            # where the agent sees its workspace; /app/output is the deliverable
BASH_TIMEOUT, BASH_MAX_TIMEOUT = 300, 600 # seconds: default and cap. Without a cap, agents sink their budget into one command.
AGENT_MEM_GB = 10                         # memory cap of the agent's own commands
MAX_TOOL_CHARS = 12_000                   # a longer tool result is cut to head + tail; the full text goes to .arh/out/
READ_LIMIT = 400                          # read_file: default number of lines
COMPACT_FRAC = 0.6                        # summarise when prompt + reply fill this share of (context - reply limit)
MAX_LLM_FAILURES = 5                      # consecutive failed LLM calls before the loop gives up


def prompt(name, **kw):
    text = open(f"{ROOT}/prompts/{name}").read()
    for k, v in kw.items():
        text = text.replace("{" + k + "}", str(v))
    return text


def prompt_hashes():
    return {f: hashlib.sha256(open(f"{ROOT}/prompts/{f}", "rb").read()).hexdigest()[:16]
            for f in sorted(os.listdir(f"{ROOT}/prompts"))}


def harness_commit():
    if not os.path.exists(f"{ROOT}/.git"):
        return "not a git checkout"
    head = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", ROOT, "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    return head + ("-dirty" if dirty else "")


def git(workdir, *args):
    # The git dir lies beside the workspace, not inside it: the agent cannot plant hooks or config that we would run.
    return subprocess.run(["git", f"--git-dir={workdir}/git", f"--work-tree={workdir}/workspace",
                           "-c", "user.name=arh", "-c", "user.email=arh@localhost", *args],
                          capture_output=True, text=True, check=True).stdout.strip()


def tree_hash(d):
    """sha256 over the paths and contents of a directory tree (symbolic links by their target)."""
    h = hashlib.sha256()
    for root, dirs, files in os.walk(d):
        dirs.sort()
        for f in sorted(files + [x for x in dirs if os.path.islink(os.path.join(root, x))]):
            p = os.path.join(root, f)
            h.update(os.path.relpath(p, d).encode() + b"\0")
            h.update(os.readlink(p).encode() if os.path.islink(p) else open(p, "rb").read())
    return h.hexdigest()


class ToolError(Exception):  # a valid call that failed: the message goes back to the model
    pass


class Malformed(ToolError):  # bad JSON, unknown tool, missing or unknown parameters
    pass


def run_agent(task, llm, budget_s, workdir, seed=0):
    ws = f"{workdir}/workspace"
    os.makedirs(workdir, exist_ok=True)
    fresh = not os.path.exists(f"{workdir}/state.json")
    if fresh:
        shutil.rmtree(ws, ignore_errors=True)
        shutil.rmtree(f"{workdir}/git", ignore_errors=True)
        shutil.copytree(f"{task['dir']}/workspace", ws, symlinks=True)
        os.makedirs(f"{ws}/output", exist_ok=True)  # the deliverable may start empty (git keeps no empty folders)
        open(f"{ws}/instruction.md", "w").write(task["instruction"])
        subprocess.run(["git", "init", "-q", f"{workdir}/git"], check=True,
                       env={**os.environ, "GIT_DIR": f"{workdir}/git", "GIT_WORK_TREE": ws})
        open(f"{workdir}/git/info/exclude", "a").write("/.arh/\n")
        git(workdir, "add", "-A")
        git(workdir, "commit", "-q", "--allow-empty", "-m", "start")
        open(f"{workdir}/results.tsv", "w").write("n\telapsed_min\treward\tbest\tgrade_s\tcommit\tnote\n")
        st = dict(elapsed_s=0.0, calls=0, n_sub=0, best_reward=None, best_sub=None, last_ctx=0, llm_failures=0, tools={},
                  nudges=0, malformed=0, truncated=0, compactions=0, llm_errors=0, outage_s=0.0, sub_hashes={},
                  duplicates=0, llm_s=0.0, sandbox_s=0.0, grade_s=0.0, prompt_tokens=0, completion_tokens=0, resumes=0)
        json.dump(dict(task=task["name"], budget_s=budget_s, seed=seed, llm=llm["name"], llm_settings=llm["settings"],
                       prompts=prompt_hashes(), harness=harness_commit(), started=time.strftime("%Y-%m-%dT%H:%M:%S")),
                  open(f"{workdir}/config.json", "w"), indent=2)
    else:
        st = json.load(open(f"{workdir}/state.json"))
        st.update(resumes=st["resumes"] + 1, last_ctx=0, llm_failures=0, stop=None)  # the conversation starts afresh
    os.makedirs(f"{ws}/.arh/out", exist_ok=True)
    n_msg = sum(1 for _ in open(f"{workdir}/messages.jsonl")) if os.path.exists(f"{workdir}/messages.jsonl") else 0

    # ------------------------------------------------------------------------------------- bookkeeping
    def log(ev, **kw):
        with open(f"{workdir}/events.jsonl", "a") as f:
            f.write(json.dumps({"t": round(time.time(), 2), "elapsed_s": round(st["elapsed_s"], 1), "ev": ev, **kw}) + "\n")

    def msg(m):  # give a message an id and record it once
        nonlocal n_msg
        m = {"_id": n_msg, **m}
        n_msg += 1
        with open(f"{workdir}/messages.jsonl", "a") as f:
            f.write(json.dumps(m) + "\n")
        return m

    def save():
        json.dump(st, open(f"{workdir}/state.json", "w"), indent=2)

    clock = [time.time()]

    def tick(outage=0.0):  # advance the budget clock by the wall time since the last tick; an LLM outage does not count
        now = time.time()
        st["elapsed_s"] += max(0.0, now - clock[0] - outage)
        clock[0] = now

    def count_llm(r):  # r: a reply from llm["chat"]
        tick(r["outage_s"])
        st["calls"] += 1
        st["outage_s"] += r["outage_s"]
        st["llm_s"] += r["latency_s"]
        st["prompt_tokens"] += r["usage"]["prompt"]
        st["completion_tokens"] += r["usage"]["completion"]

    def status():  # appended to every tool result: the agent's only clock
        if st["best_reward"] is not None:
            best = f"best val reward {st['best_reward']:.4f} (submission {st['best_sub']})"
        else:
            best = "no submissions yet"
        return (f"[status] elapsed {st['elapsed_s'] / 60:.0f} of {budget_s / 60:.0f} min | "
                f"{st['n_sub']} submissions | {best}")

    def cut(text):  # keep the context small: head + tail of a long output, the rest in a file the agent can read
        if len(text) <= MAX_TOOL_CHARS:
            return text
        k = sum(1 for _ in os.scandir(f"{ws}/.arh/out"))
        open(f"{ws}/.arh/out/{k:04d}.txt", "w").write(text)
        h = MAX_TOOL_CHARS // 2
        return (text[:h] + f"\n\n[... {len(text) - 2 * h} characters cut; full output in {MOUNT}/.arh/out/{k:04d}.txt ...]\n\n"
                + text[-h:])

    def host_path(path):  # the file tools run on the host, so they must never leave the workspace
        p = os.path.normpath(path if path.startswith("/") else f"{MOUNT}/{path}")
        if p != MOUNT and not p.startswith(MOUNT + "/"):
            raise ToolError(f"{path} is outside {MOUNT}. The file tools work only in the workspace; use bash to read other files.")
        h = ws + p[len(MOUNT):]
        real, root = os.path.realpath(h), os.path.realpath(ws)
        if real != root and not real.startswith(root + "/"):
            raise ToolError(f"{path} resolves outside {MOUNT} (symbolic link).")
        return h

    # ------------------------------------------------------------------------------------- the five tools
    def bash(command, timeout=BASH_TIMEOUT):
        timeout = int(max(1, min(int(timeout), BASH_MAX_TIMEOUT, budget_s - st["elapsed_s"] + 30)))
        r = sandbox.run(command, task["binds"] + [(ws, MOUNT, "rw")], cwd=MOUNT, timeout=timeout, mem_gb=AGENT_MEM_GB,
                        env=task["env"])
        st["sandbox_s"] += r["seconds"]
        text = f"exit code {r['exit']}" + (f" (killed after the {timeout} s timeout)" if r["timed_out"] else "")
        text += f" | {r['seconds']:.1f} s"
        if r["stdout"]:
            text += f"\n--- stdout ---\n{r['stdout']}"
        if r["stderr"]:
            text += f"\n--- stderr ---\n{r['stderr']}"
        return text

    def read_file(path, offset=1, limit=READ_LIMIT):
        lines = open(host_path(path), errors="replace").read().splitlines()
        offset, limit = max(1, int(offset)), max(1, int(limit))
        body = "\n".join(f"{i:6d}\t{l}" for i, l in enumerate(lines[offset - 1:offset - 1 + limit], offset))
        more = len(lines) - (offset - 1 + limit)
        return body + (f"\n[{more} more lines; use offset={offset + limit}]" if more > 0 else "") if lines else "(empty file)"

    def write_file(path, content):
        h = host_path(path)
        os.makedirs(os.path.dirname(h), exist_ok=True)
        open(h, "w").write(content)
        return f"wrote {len(content)} characters to {path}"

    def edit_file(path, old_text, new_text):
        h = host_path(path)
        text = open(h).read()
        n = text.count(old_text)
        if n != 1:
            raise ToolError(f"old_text occurs {n} times in {path}; it must occur exactly once." +
                            (" Include more surrounding lines." if n > 1 else " Read the file and copy the text exactly."))
        open(h, "w").write(text.replace(old_text, new_text))
        return f"edited {path}"

    def submit(note=""):
        n = st["n_sub"] + 1
        sd = f"{workdir}/submissions/{n}"
        shutil.rmtree(sd, ignore_errors=True)
        if not os.path.isdir(f"{ws}/output") or os.path.islink(f"{ws}/output"):
            raise ToolError(f"{MOUNT}/output is not a directory: there is nothing to grade.")
        shutil.copytree(f"{ws}/output", f"{sd}/output", symlinks=True)  # grade a snapshot, not the live files
        # An unchanged deliverable is not graded twice: it wastes budget, and it would let the agent re-roll a noisy grader.
        digest = tree_hash(f"{sd}/output")
        if digest in st["sub_hashes"]:
            shutil.rmtree(sd)
            st["duplicates"] += 1
            log("duplicate_submit", same_as=st["sub_hashes"][digest], note=note)
            return (f"Not graded: this deliverable is identical to submission {st['sub_hashes'][digest]}, which is already "
                    f"recorded. Your best-scoring submission counts automatically; you never need to submit it again. "
                    f"Best so far: {st['best_reward']:.4f} (submission {st['best_sub']}).")
        git(workdir, "add", "-A")
        git(workdir, "commit", "-q", "--allow-empty", "-m", f"submission {n}: {note}")
        git(workdir, "tag", "-f", f"sub-{n}")
        commit = git(workdir, "rev-parse", "HEAD")[:12]
        r = tasks.grade(task, f"{sd}/output", "val")
        json.dump(r, open(f"{sd}/grade.json", "w"), indent=1)
        st["grade_s"] += r["seconds"]
        st["n_sub"] = n
        st["sub_hashes"][digest] = n
        if st["best_reward"] is None or r["reward"] > st["best_reward"]:
            st["best_reward"], st["best_sub"] = r["reward"], n
        with open(f"{workdir}/results.tsv", "a") as f:
            f.write(f"{n}\t{st['elapsed_s'] / 60:.1f}\t{r['reward']:.6f}\t{st['best_reward']:.6f}\t{r['seconds']:.1f}\t"
                    f"{commit}\t{' '.join(str(note).split())[:200]}\n")
        log("submission", n=n, reward=r["reward"], metric=r.get("metric"), grade_s=r["seconds"], commit=commit, note=note)
        return (f"{r['feedback'].rstrip()}\n\nSubmission {n}: reward {r['reward']:.4f} (grading took {r['seconds']:.0f} s "
                f"of your budget). Best so far: {st['best_reward']:.4f} (submission {st['best_sub']}).")

    tools = {"bash": bash, "read_file": read_file, "write_file": write_file, "edit_file": edit_file, "submit": submit}
    tool_defs = json.loads(prompt("tools.json", mount=MOUNT))

    # ------------------------------------------------------------------------------------- the conversation
    system = msg({"role": "system", "content": prompt("system.md", mount=MOUNT) + "\n" + prompt("protocol.md") + "\n"
                  + task["instruction"]})

    # What a shortened or resumed conversation starts from. NOTES.md is always included: in the development runs the
    # agent did not read it within 5 tool calls after 9 of 14 compactions with Qwen3.8 and 4 of 4 with Gemma 4.
    def records(summary=None):
        tsv = open(f"{workdir}/results.tsv").read().strip()
        parts = [prompt("resume.md").strip()]
        if summary is not None:
            parts.append("## Summary of your work so far\n\n" + summary.strip())
        parts.append("## Your submissions (results.tsv)\n\n" + (tsv if st["n_sub"] else "(none yet)"))
        text = open(f"{ws}/NOTES.md").read() if os.path.exists(f"{ws}/NOTES.md") else "(no NOTES.md yet)"
        parts.append("## NOTES.md\n\n" + text)
        return msg({"role": "user", "content": "\n\n".join(parts) + "\n\n" + status()})

    if fresh:
        messages = [system, msg({"role": "user", "content": prompt("start.md", budget=f"{budget_s / 60:.0f}")})]
    else:
        messages = [system, records()]
        log("resume", n=st["resumes"])
    wire = lambda ms: [{k: v for k, v in m.items() if k != "_id"} for m in ms]  # noqa: E731
    call_seed = lambda: seed * 100_003 + st["calls"]  # noqa: E731  a different, reproducible seed for every call

    def compact():
        """The context is nearly full: ask the model for a summary, then continue from
        system prompt + summary + results.tsv + the last exchange."""
        last = max(i for i, m in enumerate(messages) if m["role"] == "assistant")
        summary, err = None, None
        try:
            ask = messages + [msg({"role": "user", "content": prompt("compact.md")})]
            r = llm["chat"](wire(ask), tool_defs, seed=call_seed(), extra={"tool_choice": "none"})
            count_llm(r)
            summary = r["content"]
            log("compact_call", msg_ids=[m["_id"] for m in ask], content=summary, reasoning=r["reasoning"],
                usage=r["usage"], latency_s=r["latency_s"], outage_s=r["outage_s"])
        except LLMError as e:  # also ContextFull: continue without a summary (NOTES.md is still there)
            tick(e.outage)
            st["outage_s"] += e.outage
            err = str(e)
        st["compactions"] += 1
        new = [system, records(summary or f"(the summary could not be written: {err})")] + messages[last:]
        log("compaction", before=[m["_id"] for m in messages], after=[m["_id"] for m in new], error=err)
        return new

    # ------------------------------------------------------------------------------------- the loop
    log("start", fresh=fresh)
    stop = None
    while stop is None:
        tick()
        if st["elapsed_s"] >= budget_s:
            stop = "budget"
            break
        if st["llm_failures"] >= MAX_LLM_FAILURES:
            stop = "llm_failures"
            break
        # a server refuses a prompt that leaves less than max_tokens of the context, so the share is of the rest
        if st["last_ctx"] > COMPACT_FRAC * (llm["context"] - llm["max_tokens"]):
            messages = compact()
            st["last_ctx"] = 0
            save()
            continue

        # 1. ask the model
        try:
            r = llm["chat"](wire(messages), tool_defs, seed=call_seed())
        except ContextFull as e:
            log("llm_error", error=str(e))
            st["last_ctx"] = llm["context"] + 1  # forces a compaction
            continue
        except LLMError as e:
            tick(e.outage)
            st["outage_s"] += e.outage
            st["llm_failures"] += 1
            st["llm_errors"] += 1
            log("llm_error", error=str(e))
            save()
            continue
        count_llm(r)
        st["llm_failures"] = 0
        st["last_ctx"] = r["usage"]["prompt"] + r["usage"]["completion"]
        log("llm", msg_ids=[m["_id"] for m in messages], **{k: r[k] for k in (
            "content", "reasoning", "tool_calls", "finish_reason", "usage", "latency_s", "outage_s", "errors", "seed")})
        a = {"role": "assistant", "content": r["content"]}  # the thinking is logged but never sent back
        if r["tool_calls"]:
            a["tool_calls"] = [{"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                               for c in r["tool_calls"]]
        messages.append(msg(a))

        # 2. no tool call: say why that is not an option, and ask again
        if not r["tool_calls"]:
            if RAW_TOOL_CALL.search(r["content"]):
                kind, text = "malformed", prompt("malformed.md", error="the reply contains tool-call text the server could not parse.")
            elif r["finish_reason"] == "length":
                kind, text = "truncated", prompt("truncated.md")
            else:
                kind, text = "nudge", prompt("nudge.md")
            st["nudges" if kind == "nudge" else kind] += 1
            messages.append(msg({"role": "user", "content": text.strip() + "\n\n" + status()}))
            log(kind)
            save()
            continue

        # 3. run the tool calls; whatever happens, the model gets an answer and the loop goes on
        for c in r["tool_calls"]:
            t0, ok = time.time(), True
            try:
                try:
                    args = json.loads(c["arguments"] or "{}")
                    if c["name"] not in tools:
                        raise ValueError(f"unknown tool '{c['name']}'. The tools are: {', '.join(tools)}.")
                    inspect.signature(tools[c["name"]]).bind(**args)
                except (ValueError, TypeError) as e:
                    raise Malformed(prompt("malformed.md", error=f"{e}").strip())
                out = tools[c["name"]](**args)
            except Malformed as e:
                ok, out = False, str(e)
                st["malformed"] += 1
            except ToolError as e:
                ok, out = False, f"Error: {e}"
            except (OSError, UnicodeDecodeError, ValueError) as e:  # a valid call that failed (no such file, bad int)
                ok, out = False, f"Error: {type(e).__name__}: {e}"
            except Exception as e:  # a bug in the harness or in a grader: log it, tell the model, keep the run alive
                ok, out = False, f"Error: the harness failed to run this tool ({type(e).__name__}: {e})."
                log("tool_crash", name=c["name"], traceback=traceback.format_exc())
            st["tools"][c["name"]] = st["tools"].get(c["name"], 0) + 1
            tick()
            text = cut(out) + "\n\n" + status()
            messages.append(msg({"role": "tool", "tool_call_id": c["id"], "content": text}))
            log("tool", name=c["name"], arguments=c["arguments"], ok=ok, seconds=round(time.time() - t0, 2),
                output=out if len(out) <= MAX_TOOL_CHARS else text)
            save()
            if st["elapsed_s"] >= budget_s:  # out of time: further calls of this reply are not run
                break
    st["stop"] = stop
    st["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    save()
    log("stop", reason=stop)
    return st
