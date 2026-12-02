"""Run the agent on one task.

  python run.py --task mga-trajectory --name demo --budget-min 120 --base-url http://localhost:8000/v1 \
      --extra-body '{"chat_template_kwargs": {"enable_thinking": true}}'

What happens: the task's environment is built if needed, the agent works for --budget-min minutes of wall-clock time
(agent.py), then its best validation submission is graded once on the sealed test split. Everything lands in
runs/<name>/ (see agent.py for the files); the test reward goes to runs/<name>/test.json, which no sandbox can read.
Rerun with the same --name to resume an interrupted run. To run several tasks or seeds, start several processes.
"""
import argparse, json, os, sys, time

import agent, llm, tasks

ROOT = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", help="a folder under tasks/ (not needed when resuming)")
    ap.add_argument("--name", help="run name = folder under runs/ (default: <task>-<time>); an existing name resumes")
    ap.add_argument("--budget-min", type=float, default=30, help="the agent's wall-clock budget in minutes")
    ap.add_argument("--base-url", help=f"OpenAI-compatible endpoint (default: $OPENAI_BASE_URL or {llm.BASE_URL})")
    ap.add_argument("--model", help="model name (default: the first model the endpoint lists)")
    ap.add_argument("--context", type=int, help="context length in tokens (default: what the endpoint reports, or "
                                                 f"{llm.DEFAULT_CONTEXT})")
    ap.add_argument("--extra-body", type=json.loads, default={}, metavar="JSON",
                    help='extra request fields; Gemma 4 with thinking: \'{"chat_template_kwargs": {"enable_thinking": true}}\'')
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    name = a.name or f"{a.task}-{time.strftime('%m%d-%H%M')}"
    workdir = f"{ROOT}/runs/{name}"
    if os.path.exists(f"{workdir}/test.json"):
        sys.exit(f"runs/{name} is finished. Pick another --name for a new run.")
    if os.path.exists(f"{workdir}/config.json"):  # resume: the task and the budget are the ones the run started with
        cfg = json.load(open(f"{workdir}/config.json"))
        a.task, a.budget_min, a.seed = cfg["task"], cfg["budget_s"] / 60, cfg["seed"]
        print(f"resuming runs/{name} (task {a.task}, budget {a.budget_min:.0f} min)", flush=True)
    elif not a.task:
        ap.error("--task is required for a new run")
    tasks.prepare(a.task)
    task = tasks.load(a.task)
    model = llm.connect(a.base_url, a.model, a.context, a.extra_body)
    print(f"run {name}: task {a.task}, {a.budget_min:.0f} min, model {model['name']} (context {model['context']} tokens)\n"
          f"watch it: python dash.py   or   tail -f runs/{name}/results.tsv", flush=True)

    st = agent.run_agent(task, model, a.budget_min * 60, workdir, seed=a.seed)
    print(f"agent stopped ({st['stop']}): {st['n_sub']} submissions, best val reward {st['best_reward']}", flush=True)
    if st["stop"] != "budget":  # the LLM endpoint failed repeatedly: not a finished run, resume it later
        sys.exit(f"not finished. Resume with: python run.py --name {name}")

    # The sealed test: once, on the best validation submission only, written where the agent could never look.
    test = dict(best_sub=st["best_sub"], val_reward=st["best_reward"], test_reward=None, time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    if st["best_sub"]:
        try:
            r = tasks.grade(task, f"{workdir}/submissions/{st['best_sub']}/output", "test")
        except FileNotFoundError as e:  # the test split is not in place: keep the run unfinished, so it can be graded later
            sys.exit(f"sealed test not graded: {e}\nPut the test split in place, then rerun: python run.py --name {name}")
        test.update(test_reward=r["reward"], test_metric=r.get("metric"), seconds=r["seconds"], feedback=r["feedback"])
        print(f"sealed test reward of submission {st['best_sub']}: {r['reward']:.4f}", flush=True)
    json.dump(test, open(f"{workdir}/test.json", "w"), indent=1)
