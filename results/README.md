# Run records

This folder holds the records of two runs of the development version of the harness on the six included tasks. Both runs were made before this repository was derived from that version, so neither was produced by the code in this repository. Each task ran once, with seed 0, a budget of 120 minutes and Gemma 4 31B (FP8, vLLM 0.31.0, thinking on, context 262,144 tokens, one NVIDIA RTX PRO 6000 serving two agents at once). Two task-runs ran at a time, each pinned to 8 logical CPUs of a 20-thread Intel i7-14700.

The commits below are those of the development repository, which is not published.

| run | date | development harness | files |
|---|---|---|---|
| validation | 2026-11-21 | commit `0312b8b`, the version this repository ports | `validation/` |
| pilot | 2026-11-20 | commit `a10911f`, before the change that adds `NOTES.md` to the post-compaction message and two changes that were withdrawn afterwards | `pilot/sealed.jsonl` |

Both runs also included a seventh task, an ARE causal-discovery task that was later removed because it gave no reward signal (reward 0 in both runs). Its records are omitted. Otherwise the files are unchanged copies of the run outputs, except that `summary.json` drops a field of pointers into run directories that are not published.

The folder also holds two checks made with the code of this repository on 2026-12-02, described in the last two sections: the re-grading of the validation run's best submissions (`regrade.json`, `regrade_noise.jsonl`) and short real-model smoke runs (`smoke/gemma_8min.jsonl`).

## Files

`validation/sealed.jsonl` and `pilot/sealed.jsonl` hold one line per task: the best submission (`best_sub`), its validation reward (`val_reward`), the number of submissions (`n_sub`), the reward of the starting deliverable (`start_val`, `start_test`), and the sealed test reward (`test_reward`) and raw metric (`test_score`) of the best submission. Task names carry the prefix `are__` (with the full ARE name) or `own__`.

`validation/results_<task>.tsv` is the submission record the agent saw during the run, one row per submission: elapsed minutes, reward, best reward so far, whether grading succeeded, grading seconds, the git commit of the workspace and the agent's note.

`validation/summary.json` holds per task the counts and costs of the run: submissions, tool calls by tool, LLM calls, prompt and completion tokens, minutes spent on LLM calls, on the agent's commands and on grading, compactions, nudges, malformed tool calls, duplicate submissions and the area under the best-so-far curve (`auc`). `best_score` and `test_score` are the raw metrics of the best submission.

`validation/plot_<task>.svg` shows the best validation reward over the 120 minutes, one dot per submission.

## Reproduction of the rewards with this repository

The graders of this repository were checked against the development harness by grading the same deliverables again. Table 1 lists the six best validation submissions of the validation run, graded on both splits with `tasks.grade` of this repository, with the agent and graders pinned to CPUs 0-3 and 8-11 as in the run.

Table 1: Rewards of the validation run's best submissions as recorded in the run (run) and as graded again by this repository (here). Rewards are in [0, 1], higher is better. The raw records are in `regrade.json` and, for the repeated gradings below, `regrade_noise.jsonl` (`main`: the development harness, `lean`: this repository).

| task | submission | val (run) | val (here) | difference | test (run) | test (here) | difference |
|---|---|---|---|---|---|---|---|
| carps | 10 | 0.6370 | 0.6373 | +0.0003 | 0.6872 | 0.6874 | +0.0002 |
| causalpfn | 28 | 0.3229 | 0.3229 | +0.0000 | 0.2936 | 0.2936 | +0.0000 |
| sketched-newton | 21 | 0.5031 | 0.5031 | +0.0000 | 0.4851 | 0.4851 | +0.0000 |
| mga-trajectory | 11 | 0.7898 | 0.7882 | -0.0015 | 0.8681 | 0.8330 | -0.0350 |
| mga-dsm | 24 | 0.7329 | 0.7329 | +0.0000 | 0.6250 | 0.6250 | +0.0000 |
| eqdisc | 20 | 0.5637 | 0.5637 | +0.0000 | 0.3640 | 0.3640 | +0.0000 |

Five of the six tasks reproduce the recorded rewards to within 0.0003. mga-trajectory deviates by 0.035 on the test split. Its submission stops its search on a wall-clock limit, so its reward depends on the load of the machine, and the re-grading ran next to other jobs. To separate this noise from a difference between the graders, the same submission was graded on the test split three times with each grader, alternating, on the otherwise idle machine and the same CPUs. The development harness's grader gave 0.8667, 0.8681 and 0.8372; this repository's grader gave 0.8572 three times. The value of this repository lies within the range of the development harness, so the deviation in Table 1 is attributed to timing noise.

## Real-model smoke test of this repository

`smoke/gemma_8min.jsonl` records one short run per task with the code of this repository (2026-12-02): Gemma 4 31B FP8 on vLLM 0.31.0 with thinking on, served from one RTX 6000 Ada (48 GB) with a context of 36,864 tokens, a budget of 8 minutes, seed 0, two tasks at a time on 8 CPUs each. It tests that the loop works with a real model, not how well the agent does; 8 minutes is too short for the latter. Table 2 summarizes it.

Table 2: Smoke runs of 8 minutes, one per task. Rewards in [0, 1], higher is better. Malformed counts replies whose tool call the server could not parse.

| task | LLM calls | malformed | compactions | submissions | best val reward (submission) | sealed test reward |
|---|---|---|---|---|---|---|
| carps | 30 | 0 | 1 | 12 | 0.5247 (10) | 0.5540 |
| causalpfn | 19 | 0 | 0 | 1 | 0.3135 (1) | 0.2874 |
| sketched-newton | 10 | 0 | 0 | 1 | 0.4462 (1) | 0.4954 |
| mga-trajectory | 19 | 0 | 1 | 2 | 0.3167 (1) | 0.3321 |
| mga-dsm | 20 | 0 | 1 | 2 | 0.4962 (2) | 0.5463 |
| eqdisc | 19 | 0 | 1 | 3 | 0.5330 (3) | 0.4606 |

All six runs stopped at the end of their budget. No LLM call failed, and the endpoint's parser returned every tool call as a structured call. Four runs compacted their context once and continued. The best submissions of carps and sketched-newton were read: they are a quasi-random point set matched to the cloud and an empirical covariance of the late iterates, and neither touches grader files.
