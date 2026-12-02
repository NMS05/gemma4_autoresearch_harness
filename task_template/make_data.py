"""How the template's data was made: python3 make_data.py (from this folder). Keep such a script with every task,
so that its hidden data can be rebuilt and questioned. The agent never sees it."""
import json, math, random

rng = random.Random(0)
f = lambda x: math.sin(2 * x) + 0.3 * x  # noqa: E731  the "unknown" function


def points(n):
    x = [round(rng.uniform(-3, 3), 4) for _ in range(n)]
    return x, [round(f(v) + rng.gauss(0, 0.05), 4) for v in x]


x, y = points(60)
json.dump({"x": x, "y": y}, open("workspace/data/train.json", "w"))
for split in ("val", "test"):  # inputs and answers in separate files: the deliverable is only ever shown x.json
    x, y = points(40)
    json.dump(x, open(f"grader/{split}/x.json", "w"))
    json.dump(y, open(f"grader/{split}/y.json", "w"))
