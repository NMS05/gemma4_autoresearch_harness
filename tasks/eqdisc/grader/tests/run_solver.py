"""One graded call, in its own process: import the submitted solver.py, call solve(), write the prediction.
argv: solution_dir harness_dir data.npz out.npy time_limit_s seed"""
import sys

import numpy as np

solution_dir, harness_dir, data_path, out_path, time_limit, seed = sys.argv[1:7]
sys.path[:0] = [solution_dir, harness_dir]  # the submission first, then the official eqdisc.py
data = dict(np.load(data_path))
import solver  # noqa: E402

np.save(out_path, np.asarray(solver.solve(data, float(time_limit), int(seed)), dtype=float))
