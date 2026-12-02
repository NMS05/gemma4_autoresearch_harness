#!/bin/bash
# validation split
mkdir -p /logs/verifier
export GRADE_SPLIT=intermediate
cd /tests && /usr/local/bin/python3 /tests/grade.py
exit 0
