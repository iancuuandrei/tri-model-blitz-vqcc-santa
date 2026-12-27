# SPDX-License-Identifier: Apache-2.0
"""Synthesize differential controls on the 24-bit division field."""
import json
from itertools import product
import numpy as np
from prefix import states
from vendor.invsqrt_fk_minand_sb import encode, extract, evaluate, Solver
from pathlib import Path
ROOT=Path(__file__).resolve().parent


def synth(inputs, result, k, limit=50000, internal=None, seed='cadical195'):
    a = np.unique(np.stack(inputs+[result],axis=1),axis=0)
    pats={tuple(map(int,x[:-1])):(int(x[-1]),) for x in a}
    if len(pats)!=len(a): return
    n=len(inputs)
    clauses,coef=encode(pats,n,1,k)
    if internal is not None:
        for i in range(internal,k):
            for j in range(i+1,k):
                for f in 'LR': clauses.append([-coef[j,f,n+i]])
    with Solver(name=seed,bootstrap_with=clauses) as so:
        if limit is None:
            ok=so.solve()
        else:
            so.conf_budget(limit)
            ok=so.solve_limited()
        if ok:
            p=extract({i for i in so.get_model() if i>0},coef,n,1,k)
            assert all(evaluate(p,n,x)==z for x,z in pats.items())
            return p
