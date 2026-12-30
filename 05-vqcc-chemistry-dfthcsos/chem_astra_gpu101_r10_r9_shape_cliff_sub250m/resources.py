# Astra 101. Adapted for variable shape and physical tail banks. See NOTICE.
# SPDX-License-Identifier: Apache-2.0
"""Exact SpinFreeData_V1 costs, column information, and separate modeled loader totals."""
import csv, math, json, hashlib, sys
from readback import np, dm, HERE, OFFICIAL, digest
from dfthcsos.scoreinfra import costs_prepare as cp

COST_PIN="7f1e190c42fc5325f3e6689fbbef51f95b0cb12f1c828cda92b6c088e72206da"
VERIFY_PIN="0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d"
assert digest(cp.__file__)==COST_PIN and digest(OFFICIAL/"verify.py")==VERIFY_PIN

def rank(vectors):
    basis={}
    for v in vectors:
        while v:
            k=v.bit_length()
            if k not in basis:
                basis[k]=v
                break
            v^=basis[k]
    return len(basis)

