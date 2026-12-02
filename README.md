# gemma4_autoresearch_harness: a small autoresearch harness for open-weight models

## Overview

The harness gives a language model an open-ended research task with a fixed evaluator, a sandbox and a wall-clock budget. The model works without supervision. It reads and edits code, runs experiments, submits its deliverable, receives a validation reward and continues until the budget is used. After the budget, the harness grades the best validation submission once on a sealed test split that the model never sees. The gap between validation and test reward shows whether the model's gains generalize.

The harness is plain Python with no dependencies beyond the standard library (about 1,200 lines without the dashboard page). It talks to any OpenAI-compatible endpoint. It was developed with Gemma 4 31B, served by vLLM on one GPU. The repository includes the six tasks on which it was validated: three from the AutoResearchExam benchmark (ARE; Ramesh et al., 2026) and three written for this project. It also includes the records of the validation run on these tasks (`results/`).

## Design

The agent is a `while` loop over chat completions (`agent.py`). The model has five tools: `bash`, `read_file`, `write_file`, `edit_file` and `submit`. Every tool result ends with a status line that reports the time used, the time left and the best validation reward so far. This line is the model's only clock.

```
run.py ── builds the task's Python, runs the agent, grades the sealed test at the end
  agent.py ── while time is left:
      reply = llm(conversation, tools)                        # llm.py
      for each tool call:
          bash                  -> one command in a fresh sandbox            # sandbox.py
          read/write/edit_file  -> the agent's workspace
          submit                -> snapshot /app/output, grade it on val     # tasks.py -> the task's grader
      append the results and the status line
```

The agent's world is a bubblewrap sandbox (`sandbox.py`). It sees its workspace read-write at `/app`, the task's Python with its pinned packages at `/usr/local`, and the host's `/usr` and `/etc` read-only. It has no network and no view of the home directory, the repository, the grader or the hidden data, and its commands run under a memory cap of 10 GB. Each `bash` call starts a new sandbox; only `/app` persists. A command may run for at most 10 minutes.

`submit` copies `/app/output/`, the deliverable, and grades the copy on the validation split. The model receives the grader's feedback and its reward. A deliverable identical to an earlier submission is not graded again, so the model cannot re-roll a noisy grader with unchanged code. Grading time counts against the budget.

When the prompt and the reply fill 60% of the context that remains after the reply limit, the harness asks the model for a summary. The conversation then restarts from the system prompt, the summary, the submission record (`results.tsv`) and the model's `NOTES.md`. A run interrupted for any reason resumes from the same records. If the endpoint goes away, the budget clock pauses for up to an hour.

Every call to the model carries a seed derived from the run seed and the call index; sampling otherwise uses the server's defaults. Everything the model is told is in `prompts/` as markdown, and each run logs the sha256 of every prompt file.

| file | lines | role |
|---|---|---|
| `agent.py` | 380 | the loop, the five tools, logging, compaction, resume |
| `llm.py` | 116 | chat completions over `urllib`, retries, outage handling, a tool-call round-trip check |
| `sandbox.py` | 122 | `run(cmd, binds)`: one shell command inside bubblewrap, with a self-test |
| `tasks.py` | 130 | the task format, the task's Python, `grade`, `verify`, `new` |
| `are.py` | 51 | grading through the scripts of an ARE-style grader image (all six included tasks) |
| `landlock.py` | 60 | confines the graded code inside a grader sandbox (Linux Landlock) |
| `run.py` | 61 | command line: one agent on one task, then the sealed test |
| `dash.py`, `dash.html` | 199 + 400 | a local dashboard (stdlib web server and one page) |
| `fake_llm.py` | 76 | a scripted stand-in for an LLM server, to test the harness without a model |
| `prompts/` | 9 files | system prompt, research protocol, nudges, compaction request, tool definitions |

## Requirements

Operating system. Linux with bubblewrap (`bwrap`) and git. Unprivileged user namespaces must be allowed for bwrap. Ubuntu 24.04 and later restrict them through AppArmor, and the distribution's `bubblewrap` package is permitted by default. Bubblewrap usually does not work inside a Docker container. The graders of the six included tasks also need Landlock ABI 6, that is, Linux 6.12 or later with `landlock` listed in `/sys/kernel/security/lsm`. A systemd user session (any desktop or ssh login) gives every sandbox its memory cap; without one the sandboxes run uncapped and `sandbox.py` says so. The harness was developed on Ubuntu 26.04 (Linux 7.0, bubblewrap 0.11.1).

Python and packages. Python 3.10 or later runs the harness, which needs no packages. [uv](https://docs.astral.sh/uv/) builds what the sandboxes contain: a standalone CPython 3.13.18 in `.python/` and each task's Python with its pinned packages in `tasks/<name>/.python/`. uv 0.13.8 was used; uv 0.12.13 cannot download Python 3.13.18. The first build needs network access to PyPI and, for causalpfn, to download.pytorch.org.

Hardware for the harness. The validation run gave each agent 8 logical CPUs, shared by the agent's commands and its graders. The graders of carps and sketched-newton run 8 solver processes at a time, those of the three own tasks 4. One grading sandbox may use 14 GB of memory and the agent's commands 10 GB; within one agent the two never run at the same time. The task environments take 1.5 GB of disk, 1.0 GB of which is PyTorch for causalpfn. The tasks use no GPU.

Model. The validated configuration is Gemma 4 31B instruction-tuned in FP8 (`RedHatAI/gemma-4-31B-it-FP8-dynamic` on Hugging Face) on vLLM 0.31.0, with thinking enabled. It ran on one NVIDIA RTX PRO 6000 (96 GB) with a context of 262,144 tokens and served two agents at once. On a 48 GB RTX 6000 Ada, vLLM fits 36,864 tokens per request at two concurrent requests; no validation run used that setting. Other OpenAI-compatible endpoints with tool calling should work but were not tested with this version of the harness. The repository contains no model weights. Google's Gemma 4 model cards list the Apache 2.0 license.

## Setup

```bash
cd gemma4_autoresearch_harness
python3 sandbox.py                      # every line must say ok
python3 tasks.py                        # lists the six tasks
python3 tasks.py verify mga-trajectory  # builds .python/ and tasks/<name>/.python/, grades the starting and reference deliverables
```

`verify` prints the feedback of each grading and lines such as `--- mga-trajectory: reference deliverable on val: reward 0.6166 (11 s)`. The expected rewards are given under "Tasks". The test splits are not part of the repository (see "Test splits"); without them, the lines for the test split read `not graded`. The first call downloads Python (34 MB) and the task's packages.

The model server of the validation run was started as follows (vLLM 0.31.0; the speculative-decoding drafter is optional):

```bash
vllm serve RedHatAI/gemma-4-31B-it-FP8-dynamic --host 127.0.0.1 --port 8000 --language-model-only \
  --enable-prefix-caching --reasoning-parser gemma4 --enable-auto-tool-choice --tool-call-parser gemma4 \
  --enable-prompt-tokens-details --max-model-len 262144 --max-num-batched-tokens 2048 --max-num-seqs 16 \
  --gpu-memory-utilization 0.95 --kv-cache-dtype fp8 \
  --speculative-config '{"method":"gemma4_mtp","model":"google/gemma-4-31B-it-assistant","num_speculative_tokens":3}'
```

`--kv-cache-dtype fp8` needs an Ada or newer GPU, and a GPU with less memory needs a smaller `--max-model-len`. One tool-call round trip checks the endpoint:

```bash
python3 llm.py http://localhost:8000/v1 "" '{"chat_template_kwargs": {"enable_thinking": true}}'
```

## Usage

```bash
taskset -c 0-7 python3 run.py --task mga-trajectory --name demo --budget-min 120 \
    --base-url http://localhost:8000/v1 --extra-body '{"chat_template_kwargs": {"enable_thinking": true}}'
python3 dash.py                         # in a second terminal: http://localhost:8010
```

`run.py` prints a line at the start and at the end. The dashboard shows the run while it is going: the best validation reward over time, the transcript, every submission with its files and diff, and the agent's notes. `taskset` pins the agent, its commands and its graders to 8 CPUs, as in validation; several tasks or seeds run as several processes on disjoint CPU sets. A run with an existing `--name` resumes. Long runs should outlive the terminal, for example under `systemd-run --user` or `tmux`. `--seed` sets the seed sequence of the LLM calls, `--context` sets the context length when the server does not report it, and `$OPENAI_API_KEY` is sent if set and never logged.

The harness can be tested without a model. `fake_llm.py` plays a fixed script that exercises every path of the loop, including a nudge, malformed tool calls, a long output, a duplicate submission and a compaction. It plays the script once per process, so each run needs a new server:

```bash
python3 fake_llm.py --port 8099 &
python3 run.py --task mga-trajectory --name smoke --budget-min 2 --base-url http://127.0.0.1:8099/v1
```

A run leaves everything in `runs/<name>/`:

```
config.json      task, budget, model and request settings, prompt hashes, harness commit
events.jsonl     every LLM call (reply, thinking, token counts, latency, seed), tool call with output, submission, compaction
messages.jsonl   every message sent to the model, once, by id
state.json       counters and the budget clock
results.tsv      one row per submission
workspace/       the agent's files;  git/  their history, tag sub-N per submission
submissions/N/   output/ as graded, grade.json with the grader's result
test.json        the sealed test reward of the best validation submission
```

## Tasks

All six tasks share the layout of the ARE benchmark. The agent's deliverable is code in `/app/output/`. A grader runs it in child processes under Landlock, which hides the grader and the hidden data from it, and maps its metric to a reward in [0, 1]. Reward 0 corresponds to the task's trivial solution and 0.5 to a reference solution. The validation split ("intermediate" in ARE) gives feedback at every submission; the test split ("final") is graded once.

| task | source | the agent writes | metric (direction) |
|---|---|---|---|
| carps | ARE `carps-star-discrepancy-subset-select` | `select(points, k, seed, time_budget_s)`: k of 800 to 4,000 points in the unit cube with low star discrepancy, 10 s per call | mean star discrepancy (lower) |
| causalpfn | ARE `causalpfn-cate-pehe-ihdp-surfaceb` | `estimate_cate(X_train, t_train, y_train, X_test)`: conditional average treatment effects from observational data | PEHE over 200 sealed datasets (lower) |
| sketched-newton | ARE `sketched-newton-cov-estimator` | `estimate(stream, config)`: the limiting covariance of an online sketched Newton method from one pass over its records | relative error of a variance (lower) |
| mga-trajectory | this project | `solve(mission, time_limit_s, seed)`: launch date and leg times of a gravity-assist tour through 4 to 8 planets, 10 s per mission | mean score between random search (0) and the best known trajectory (1) (higher) |
| mga-dsm | this project | `solve(mission, time_limit_s, seed)`: the same with one deep-space maneuver per leg (the Cassini2 formulation, 18 to 22 variables) | as mga-trajectory (higher) |
| eqdisc | this project | `solve(data, time_limit_s, seed)`: learn an unknown oscillating ODE system with 2 or 3 states from three noisy trajectories and forecast four new ones | mean forecast score against persistence (0) (higher) |

The three ARE tasks are copied from the benchmark at commit `23c0d92`. Their graders carry small patches, each with a one-line reason, in `tasks/<name>/patches/`; `tasks/<name>/SOURCE.md` describes the provenance of every file. The patches replace the container's privilege drop by Landlock and change no metric, time limit or split. The own tasks map their metric m (the mean over instances and seeds) to the reward odds(m) / (odds(m) + odds(m_ref)), with odds(m) = m / (1 - m) and m_ref the reference solver's mean, so that the reference scores 0.5. Their `make_instances.py` generates the instances and the anchors of all splits, and their reference solvers are in `reference/output/`.

`python3 tasks.py verify` was run on all six tasks with this repository. The starting deliverable received reward 0 on both splits for every task; all six tasks start with an empty `/app/output/`, so this check shows only that a missing deliverable scores 0. The reference deliverables received 0.6166 / 0.4118 (val / test) on mga-trajectory, 0.5004 / 0.4710 on mga-dsm and 0.5000 / 0.5000 on eqdisc, the same values the development harness measured. The trajectory references are anchors in expectation over solver seeds, so one run of a seed-dependent reference deviates from 0.5. The ARE tasks include no reference solution.

### Test splits

The test splits of the six tasks (`tasks/<name>/grader/tests/hidden_data/final/`) are not stored as files in this repository, so that crawls of the repository's contents do not collect them. They are published as one archive, `test_splits.zip` (5.9 MB, the 25 files of the test splits), attached to the release `test-splits-v1` on the repository's GitHub Releases page. The validation splits are included in the repository, because the agent's feedback depends on them. To install the test splits, download the archive into the repository root and run:

```bash
unzip test_splits.zip
sha256sum -c tasks/TEST_SPLITS.sha256   # every line must say OK
```

Without a task's test split, `verify` reports the test split as not graded, and `run.py` stops before the sealed test, keeps the run and prints the command that grades it once the split is in place (a rerun with the same `--name`). The test splits of the three ARE tasks are identical to those in the ARE repository at commit `23c0d92`.

## Validation results

The validation run was made on 2026-11-21 with the development version of this harness, from which this repository was derived (`results/README.md`). Each task ran once, with seed 0 and a budget of 120 minutes, on Gemma 4 31B as configured above. Table 1 reports the outcome per task.

Table 1. Validation run, one seed per task. Per task: the best validation reward with the number of that submission, the sealed test reward of that submission, its raw metric on both splits, the number of submissions, the LLM calls and tokens, and the minutes spent on LLM calls, on the agent's commands and on grading. Rewards are higher-is-better, with 0 at the trivial solution and 0.5 at the reference; the direction of each raw metric is given under "Tasks". Source: `results/validation/summary.json` and `sealed.jsonl`.

| task | best val reward (submission) | sealed test reward | raw metric val / test | submissions | LLM calls | prompt / completion tokens | LLM / commands / grading min |
|---|---|---|---|---|---|---|---|
| carps | 0.637 (10) | 0.687 | 0.1279 / 0.1136 | 19 | 105 | 6.19M / 243k | 99.0 / 1.2 / 19.9 |
| causalpfn | 0.323 (28) | 0.294 | 1.864 / 2.137 | 32 | 308 | 24.02M / 148k | 56.7 / 42.4 / 20.9 |
| sketched-newton | 0.503 (21) | 0.485 | 0.01231 / 0.01672 | 28 | 210 | 11.20M / 144k | 43.7 / 0.2 / 76.2 |
| mga-trajectory | 0.790 (11) | 0.868 | 0.8745 / 0.9118 | 49 | 199 | 13.23M / 198k | 76.9 / 5.2 / 38.6 |
| mga-dsm | 0.733 (24) | 0.625 | 0.7154 / 0.5795 | 30 | 193 | 12.74M / 226k | 98.5 / 7.0 / 14.6 |
| eqdisc | 0.564 (20) | 0.364 | 0.3826 / 0.2933 | 44 | 181 | 12.23M / 279k | 110.0 / 0.4 / 9.7 |

The agent improved on the trivial solution in all six tasks and reached a test reward of at least 0.5 in three (carps, mga-trajectory, mga-dsm). On causalpfn it stayed below the reference (test PEHE 2.14 against the reference's 0.58). Validation reward overstated test reward by 0.11 on mga-dsm and by 0.20 on eqdisc. The harness sends the submission with the best validation reward to the test, and the agent submitted 30 and 44 variants on these two tasks. eqdisc's grader is deterministic, so its gap reflects selection on 16 validation systems, not grading noise. During development the best submission of every task was read by hand; none contained hardcoded outputs, read grader files or exploited timing.

These results come from one seed per task and do not measure run-to-run variance. An earlier run with the same seed and a slightly older harness (`results/pilot/sealed.jsonl`) reached test rewards between 0.292 and 0.659 on the same tasks, and 0.491 instead of 0.868 on mga-trajectory.

### Checks of this repository

Because the validation run used the development harness, this repository was checked against it on every task (Table 2). The re-grading shows that the graders reproduce the recorded rewards; the smoke runs show that the ported loop works end to end, first with the scripted `fake_llm.py` (2 minutes per task) and then with Gemma 4 31B (8 minutes per task, on a 48 GB GPU with a context of 36,864 tokens). Details and raw records are in `results/README.md`.

Table 2. Checks of this repository per task. Re-grading: the best validation submission of Table 1 graded again by this repository, as the difference to the recorded val / test reward. Fake LLM: every scripted path ran (tool calls, a nudge, malformed calls, a compaction, a graded and a duplicate submission, the sealed test). Gemma smoke: best val reward / sealed test reward after 8 minutes; these runs are too short to measure the agent and only show that the loop works with a real model.

| task | re-grading difference val / test | fake LLM | Gemma smoke val / test |
|---|---|---|---|
| carps | +0.0003 / +0.0002 | passed | 0.525 / 0.554 |
| causalpfn | 0.0000 / 0.0000 | passed | 0.314 / 0.287 |
| sketched-newton | 0.0000 / 0.0000 | passed | 0.446 / 0.495 |
| mga-trajectory | -0.0015 / -0.0350 (timing noise, see `results/README.md`) | passed | 0.317 / 0.332 |
| mga-dsm | 0.0000 / 0.0000 | passed | 0.496 / 0.546 |
| eqdisc | 0.0000 / 0.0000 | passed | 0.533 / 0.461 |

The setup was also followed in a clean environment on 2026-12-02: a fresh clone of this repository, Python 3.10.22 (the oldest supported version), uv 0.13.8, an empty home directory and uv cache, and no other packages. The sandbox self-test passed. `verify` built all six task environments from the network (1.5 GB) and reproduced the starting and reference rewards above. A 2-minute fake-LLM run passed on every task, and a run interrupted after 40 s resumed from its records under the same `--name` and finished. The steps of "Adding a task" were followed with a throwaway task (the template with a cubic target, numpy pinned and a least-squares reference). Its starting deliverable scored 0 and the reference 0.9999 / 0.9998, a fake-LLM run on it finished, and the dashboard listed it. After the test splits were withheld, an export of exactly the files staged for publication was checked again. `verify` reproduced the validation rewards above on all six tasks and reported the test split as not graded. A fake-LLM run on mga-trajectory stopped before the sealed test and kept its records. After `test_splits.zip` was unzipped and matched `tasks/TEST_SPLITS.sha256`, a rerun with the same `--name` graded the sealed test.

## Adding a task

A task is a folder under `tasks/`. `python3 tasks.py new my-task` copies `task_template/`, a small task that works as it is, for editing:

```
tasks/my-task/
  instruction.md      what the agent is told; line 1 ("# Title") names the task. The agent also finds it at /app/instruction.md
  workspace/          the agent's starting files, copied to /app
    output/             the deliverable and the only thing graded; start it with a simple working baseline
  grader/             hidden from the agent
    grade.py            grade(output, split, run) -> {"reward": float, "feedback": str} (optionally "metric")
    val/, test/         the hidden data of the two splits, in any format grade.py reads
  requirements.txt    pinned pip packages of the task's Python (optional)
  env.json            environment variables of the agent's commands (optional)
  reference/output/   a reference deliverable that verify also grades (optional)
  make_data.py        how the hidden data was made
```

The harness imports `grader/grade.py` and calls `grade(output, split, run)` outside the sandbox. `output` is a directory holding a copy of the agent's `/app/output`. `split` is `"val"` at every submission, when `feedback` goes back to the agent, or `"test"` once at the end. `run(cmd, binds=[(host_path, sandbox_path, "ro" | "rw"), ...], cwd=..., timeout=..., cpus=..., mem_gb=..., env=...)` executes a shell command in a fresh sandbox with the task's Python at `/usr/local` and returns `exit`, `stdout`, `stderr`, `seconds` and `timed_out`. The template's `grade.py` shows the pattern in about 40 lines: bind the deliverable read-only, bind the split's inputs without the answers, bind an empty directory for the results, run, and compare what was written with the hidden answers. A task in the ARE layout, like the six included ones, keeps its grader image's `/tests` directory in `grader/tests/` and calls `are.grade` from its `grade.py`.

`python3 tasks.py verify my-task` then builds the task's Python and grades the starting deliverable, and the reference if there is one, on both splits. The dashboard offers both steps under "Tasks". The following rules keep a task sound; they come from failures observed while the included tasks were built.

1. `grade.py` is trusted code that handles untrusted files. It never imports, executes or unpickles anything from `output` or from what the deliverable wrote. It runs the deliverable only through `run()` and reads the results as plain data with checked sizes and types.
2. The sandbox of the deliverable binds only what the deliverable may see: inputs without answers, never `grader/`, and for public files the pristine copy in `tasks/<name>/workspace/` rather than the agent's.
3. The public data, the validation split and the test split are three disjoint samples of one distribution.
4. The reward is calibrated before use. The starting deliverable scores about 0, and a reference scores well below 1. The first version of mga-trajectory was solved to reward 1 by the agent's first submission, after four minutes.
5. One grading takes seconds to a few minutes, because it is paid from the agent's budget at every submission.

## Limitations

The validation results were produced by the development harness, not by this repository. This repository ports its agent loop, prompts, tasks and graders, and the checks in Table 2 compare the two. Two differences are visible to the model. The result of a `bash` call reports the command's duration but not its peak memory, and `results.tsv` has no column that marks a failed grading (the error is kept in `submissions/N/grade.json`). No run of 120 minutes, and no run at the validated context of 262,144 tokens, was made with this repository; its real-model test consists of the 8-minute smoke runs in Table 2.

The test splits are published only as a release archive ("Test splits"). This does not keep them out of reach of data collection, and those of the three ARE tasks are also public as plain files in the ARE repository, so a future model may have been trained on them, which would make its test rewards on these tasks optimistic. The validation splits of all six tasks are published.

Bubblewrap with Landlock contains an agent's mistakes and casual tampering. It is not a virtual machine and does not protect against a model that actively tries to escape. The sandbox exposes the host's `/usr` and `/etc`, so the tools installed on the host (a C compiler, for example) are available to the agent, and the same task can play out differently on two machines. Time-limited tasks (carps, mga-trajectory, mga-dsm, eqdisc) score lower on slower CPUs, so runs are comparable only on the same machine and CPU set.

Validation rewards are optimistic because the agent selects on them; the test reward is the number to report. One run is one seed. A submission that starts before the deadline is graded to completion, so a run can exceed its budget by one grading.

## Licensing

This repository is licensed under the Apache License 2.0 (`LICENSE`). The three ARE tasks (`tasks/carps`, `tasks/causalpfn`, `tasks/sketched-newton`) are redistributed under the Apache License 2.0 (`tasks/ARE-LICENSE`), with their modifications listed in `SOURCE.md` and `patches/`. According to its name, the causalpfn data derives from the IHDP benchmark; the license of that upstream data was not checked. The trajectory tasks use JPL's approximate planetary elements, and their missions follow ESA's Cassini benchmark problems.

ARE is cited as follows:

```
Ramesh, A., Devic, S., Garg, S., Parulekar, A., Mahnot, D., Pimpalgaonkar, S., Suresh, V., Dimakis, A.,
Sathiamoorthy, M. AutoResearchExam, 2026. https://github.com/bespokelabsai/AutoResearchExam
```
