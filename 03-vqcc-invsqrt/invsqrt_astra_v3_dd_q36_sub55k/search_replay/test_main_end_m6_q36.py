# SPDX-License-Identifier: Apache-2.0
# Local adaptation for this 36-wire generator. See NOTICE.
#!/usr/bin/env python3
"""Adapted V3 circuit-generation utilities. See NOTICE for provenance."""
import json, os, sys
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"
WORK = Path(__file__).resolve().parent
SRC = WORK / "v155_src/srcM"; TOOLS = WORK / "v155_src/tools"
sys.path.insert(0, str(SRC)); sys.path.append(str(TOOLS))

import invsqrt_fc_kit as K
import invsqrt_fc_arith as A
import invsqrt_fc_narrow as NW
import invsqrt_fc_g8 as F8
import invsqrt_fc2_patch_norm as PN


# Patch a_top for m=6
F8.a_top = lambda cfg: {6: 12, 7: 10, 8: 8}[cfg["m"]] - (5 - int(cfg.get("F1", 5)))

# --- 1. Clean peak-34 NORM ---
def st_norm_q34(c, X):
    code8 = PN._OPT.get("code8") and hasattr(c, "blocks")
    if code8:
        bid8 = len(c.blocks); c.blocks[bid8] = None; c.ops.append(("BBEG", bid8))
    P = [None] + c.alloc(10)
    top = X[2:22]
    for w in top: c.x(w)
    c.cx(X[21], P[1]); c.cx(X[20], P[1]); c.x(P[1])
    Lodd = c.alloc(1)[0]
    c.x(Lodd); c.cx(X[21], Lodd); c.cx(Lodd, X[21])
    for j in range(2, 11):
        a, b = X[23 - 2 * j], X[22 - 2 * j]
        q = c.and_compute(P[j - 1], a)
        c.and_compute(q, b, P[j])
        c.cx(P[j - 1], Lodd); c.cx(q, Lodd)
        c.cx(P[j - 1], a); c.cx(q, a)
        c.cx(P[j], q); c.cx(P[j], P[j - 1])
        c.x(Lodd); c.and_erase(P[j - 1], Lodd, q); c.x(Lodd)
        c.cx(P[j], P[j - 1])
    c.x(X[1]); q = c.and_compute(P[10], X[1]); c.x(X[1])
    c.cx(P[10], Lodd); c.cx(q, Lodd)
    c.cx(P[10], X[1]); c.cx(q, X[1])
    c.x(Lodd); c.and_erase(P[10], Lodd, q); c.x(Lodd)
    for w in top: c.x(w)
    s = c.alloc(1)[0]
    def sel(terms):
        for j in terms:
            if j == 0: c.x(s)
            else: c.cx(P[j], s)
    for (_, a, b, terms) in PN.NET:
        sel(terms); c.cswap(s, X[2 * a], X[2 * b]); sel(terms)
    for (_, a, b, terms) in PN.NET10:
        sel(terms); c.cswap(s, X[2 * a + 1], X[2 * b + 1]); sel(terms)
    c.cx(Lodd, X[21]); c.cx(X[21], Lodd); c.free_([Lodd]); c.free_([s])
    F0, F1 = c.alloc(2)
    for j in range(1, 11): c.cx(P[j], F0)
    for j in (2, 4, 6, 8, 10): c.cx(P[j], F1)
    F3 = P[8]
    c.cx(F3, P[4]); F2 = P[4]
    F = [F0, F1, F2, F3]
    bid = len(c.blocks); c.blocks[bid] = None; c.ops.append(("BBEG", bid))
    mb = {j: c.hmr(P[j]) for j in (3, 5, 7, 9)}
    c.free_([P[9], P[7], P[5], P[3]])
    c.cx(P[2], P[1]); c.cx(F[0], P[1]); c.and_erase(P[2], F[0], P[1])
    for w in (F[2], F[1], P[6], P[10]): c.cx(w, P[2])
    c.cx(F[3], P[6]); c.and_erase(F[2], F[1], P[6])
    c.and_erase(F[3], F[1], P[10])
    c.free_([P[2]])
    c.ops.append(("BEND", bid)); c.blocks[bid] = []
    ids = c.alloc(8); c.free_(ids)
    c.ops.append(("BEND", bid8))
    c.blocks[bid8] = PN._code8_undo(c, X, F, mb, ids)
    return F


