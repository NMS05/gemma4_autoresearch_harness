# Template task: fit an unknown function

This is the template for new tasks: small, complete and working. Replace all of it with your own task.

Predict `y` from `x` for an unknown one-dimensional function.

## What to build

Your deliverable is the directory `/app/output/`. It must contain `predict.py`, which is run as

    python3 output/predict.py /input/x.json /predictions/y.json

from `/app`. `/input/x.json` is a list of numbers; write a list of predictions of the same length to
`/predictions/y.json`. `predict.py` starts out predicting the mean of the training data.

## Data

`/app/data/train.json` holds 60 noisy training points as `{"x": [...], "y": [...]}`. At grade time
`/app/output/` and `/app/data/` are at these same paths, read-only. Nothing else from your workspace exists.

## How you're graded

The reward is R² on points you have not seen, drawn from the same range of `x`, clipped at 0: 1 is perfect, 0 is
no better than predicting the mean. A run that fails, takes more than 60 seconds or writes anything but a list of
finite numbers of the right length gets reward 0.

## Environment

Python 3.13, standard library only. No network.
