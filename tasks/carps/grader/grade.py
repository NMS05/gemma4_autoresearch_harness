"""Low-discrepancy subset selection: graded by the scripts of its grader image in tests/ (see are.py)."""
import os

import are

TESTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests")
ENV = {"PYTHONPATH": "", "PYTHONSAFEPATH": "1", "DEBIAN_FRONTEND": "noninteractive", "PYTHONHASHSEED": "0", "PIP_NO_CACHE_DIR": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


def grade(output, split, run):
    return are.grade(TESTS, output, split, run, timeout=1200, env=ENV,
                     dirs=["/opt/candidate", "/opt/grade"], binds=[["runner.py", "/opt/verifier/runner.py"]])
