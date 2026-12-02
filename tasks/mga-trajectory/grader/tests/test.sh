#!/bin/bash
# sealed test split
mkdir -p /logs/verifier
export GRADE_SPLIT=final
cd /tests && /usr/local/bin/python3 /tests/grade.py
exit 0
