"""The starting deliverable: predict the mean of the training data everywhere."""
import json, sys

train = json.load(open("data/train.json"))
mean = sum(train["y"]) / len(train["y"])
x = json.load(open(sys.argv[1]))
json.dump([mean for _ in x], open(sys.argv[2], "w"))
