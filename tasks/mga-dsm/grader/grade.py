"""Gravity-assist trajectory design with deep-space manoeuvres: graded by the scripts of its grader image in tests/ (see are.py)."""
import os

import are

TESTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests")
ENV = {"PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONPATH": "", "PYTHONSAFEPATH": "1"}


def grade(output, split, run):
    return are.grade(TESTS, output, split, run, timeout=1200, env=ENV,
                     dirs=[], binds=[])
