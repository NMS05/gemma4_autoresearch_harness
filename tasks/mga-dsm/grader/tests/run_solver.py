"""One graded call, in its own process: import the submitted solver.py, call solve(), write the answer.
argv: solution_dir harness_dir mission.json out.json time_limit_s seed"""
import json, sys

solution_dir, harness_dir, mission_path, out_path, time_limit, seed = sys.argv[1:7]
sys.path[:0] = [solution_dir, harness_dir]  # the submission first, then the official mga.py and mga_dsm.py
mission = json.load(open(mission_path))
import solver  # noqa: E402

x = solver.solve(mission, float(time_limit), int(seed))
json.dump({"x": [float(v) for v in x]}, open(out_path, "w"))
