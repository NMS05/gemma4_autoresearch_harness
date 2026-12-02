# AGENTS.md

Guidance for coding agents working in this repository. The README explains what the harness does and how it was validated; this file covers what you need to change it safely.

## Repository map

| path | what it is |
|---|---|
| `agent.py` | `run_agent(task, llm, budget_s, workdir)`: the loop, the five tools, compaction, resume, all logging |
| `llm.py` | `connect(base_url, model, context, extra_body)` returns a dict with `chat()`; stdlib HTTP client |
| `sandbox.py` | `run(cmd, binds, cwd, timeout, mem_gb, cpus, env, ro_root)`: the only way model-written code is executed |
| `tasks.py` | task format, `prepare` (builds `tasks/<name>/.python/`), `load`, `grade`, `verify`, `new` |
| `are.py` | `grade(tests, output, split, run, timeout, env, dirs, binds)`: runs an ARE-style `/tests` directory |
| `landlock.py` | mounted into grader sandboxes at `/opt/arh/landlock.py`; graders wrap the graded code with it |
| `run.py` | CLI for one agent on one task, followed by the sealed test |
| `dash.py`, `dash.html` | local dashboard on 127.0.0.1:8010; reads `runs/` and `tasks/` |
| `fake_llm.py` | scripted OpenAI-compatible server for tests without a model |
| `prompts/` | every text the model sees (`*.md`) and the tool schemas (`tools.json`); `{mount}` is substituted |
| `tasks/<name>/` | the six tasks; `grader/grade.py` calls `are.grade` on `grader/tests/` |
| `task_template/` | the minimal native task that `tasks.py new` copies |
| `results/` | records of the development harness's runs; not produced by this code |

## Commands

```bash
python3 sandbox.py                                  # sandbox self-test; every line must say ok
python3 tasks.py                                    # list tasks
python3 tasks.py verify <name>                      # build the task's Python, grade start (and reference) on val and test
python3 tasks.py new <name>                         # copy task_template/ to tasks/<name>/
python3 fake_llm.py --port 8099 &                   # then a 2-minute smoke run without a model (one server per run):
python3 run.py --task <name> --name smoke-<name> --budget-min 2 --base-url http://127.0.0.1:8099/v1
python3 llm.py <base_url> "" '<extra_body JSON>'    # tool-call round trip against a real endpoint
python3 dash.py                                     # dashboard
```

There is no test suite beyond these. After a change to `agent.py`, `llm.py`, `sandbox.py`, `tasks.py` or `are.py`, run the sandbox self-test, `verify` on an affected task and one fake-LLM smoke run. Then read `runs/<name>/events.jsonl` and `results.tsv`, not only the exit code. Delete smoke runs from `runs/` afterwards.

## How the research loop works

`run.py` calls `tasks.prepare` and `tasks.load`, connects to the endpoint and calls `agent.run_agent`. Each iteration sends the conversation and `prompts/tools.json` to the model, executes the returned tool calls, and appends each result with a status line. `submit` snapshots `workspace/output` into `submissions/N/output`, calls `tasks.grade(task, ..., "val")` and records the reward in `results.tsv` and `events.jsonl`. When `last_ctx > COMPACT_FRAC * (context - max_tokens)`, the model writes a summary and the conversation restarts from `records()` (resume prompt, summary, `results.tsv`, `NOTES.md`). After the budget, `run.py` grades the best submission once on `"test"` and writes `runs/<name>/test.json`.

## Adding a task

1. `python3 tasks.py new <name>` and edit `instruction.md`, `workspace/` (the deliverable lives in `workspace/output/`), `grader/grade.py` and the hidden data, and `requirements.txt` (exact pins).
2. `grade(output, split, run)` returns `{"reward": float, "feedback": str}`, optionally `"metric"`. It executes the deliverable only through `run(...)` and reads the results as data.
3. `python3 tasks.py verify <name>`: the starting deliverable should score about 0 on both splits, a reference (in `reference/output/`) clearly more.
4. Run a fake-LLM smoke run on the task. A real-model calibration run comes before any reported result.

## Conventions

- The code is flat and small: plain functions and dicts, constants in an UPPERCASE block at the top of each file, comments that say why. Add no frameworks, class hierarchies or dependencies; the harness itself uses only the standard library.
- Prompts are code. Change them in `prompts/`, never inline long strings. Each run logs prompt hashes, so a prompt change is visible in `config.json`.
- Terms: the agent's workspace is `/app`, its deliverable `/app/output`, the splits `"val"` and `"test"`, and a grader returns a `reward` (higher is better; the included tasks use [0, 1] with 0 at the trivial and 0.5 at the reference solution) and optionally the raw `metric`.
- Everything a run does goes to plain files in `runs/<name>/`. A run with the same `--name` resumes; never overwrite one silently.

## Pitfalls

- Never execute model-written code outside `sandbox.run`, also not while debugging. `grade.py` runs on the host and must never import, exec or unpickle what the agent wrote.
- The test split is sealed. Do not tune prompts, code or tasks on `test.json`, and never bind `grader/` or hidden data into the agent's sandbox. The dashboard shows test rewards; it is for humans only.
- The test splits of the six tasks (`grader/tests/hidden_data/final/`) are not in the repository and are gitignored; they are published as `test_splits.zip` in a GitHub release (README, Test splits). Never commit them. Without them `verify` prints `not graded` for the test split, and `run.py` exits before the sealed test and keeps the run for a later rerun with the same `--name`. `tasks/TEST_SPLITS.sha256` checks restored files.
- Graders of the six tasks call `landlock.py`, which needs Landlock ABI 6 (Linux 6.12+). On an older kernel every grading fails with `need Landlock ABI >= 6` and reward 0.
- `tasks/<name>/.python/` is a hard-linked copy of `.python/cpython-3.13.18-*` with the task's packages added. Do not install packages into it by hand or modify the root `.python/`, because files are shared between tasks. Change `requirements.txt` instead; `prepare` rebuilds when it differs from `tasks/<name>/.python/.requirements`.
- uv must be able to download CPython 3.13.18 (uv 0.13.8 can, 0.12.13 cannot).
- `sandbox.run` passes the command as a file because `systemd-run` would expand `${VAR}` in arguments. Keep it that way.
- Rewards of time-limited tasks depend on the CPU. Pin a run with `taskset -c <8 CPUs>` and do not run heavy jobs next to it.
- vLLM rejects a request whose prompt plus `max_tokens` exceeds the context; `llm.connect` caps `max_tokens` at a quarter of the context and compaction leaves room for one reply. A server that does not report its context needs `--context`.
- Gemma 4 needs `--extra-body '{"chat_template_kwargs": {"enable_thinking": true}}'` for thinking and vLLM's `gemma4` tool-call and reasoning parsers. Tool-call text left in a reply (`llm.RAW_TOOL_CALL`) means the server's parser missed a call.
