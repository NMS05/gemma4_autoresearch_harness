"""Reference deliverable (never shown to the agent): the mean of the 5 nearest training points.
`python tasks.py verify` grades it, to show that the task rewards a better model."""
import json, sys

train = json.load(open("data/train.json"))
pts = list(zip(train["x"], train["y"]))
x = json.load(open(sys.argv[1]))
json.dump([sum(t for _, t in sorted(pts, key=lambda p: abs(p[0] - v))[:5]) / 5 for v in x], open(sys.argv[2], "w"))
