# SPDX-License-Identifier: Apache-2.0
"""Truth-table synthesis for the in-place correction."""
from decisions import synth
import itertools,json
from pathlib import Path
import numpy as np
from logic import factors
from prefix import compact, solve
ROOT=Path(__file__).resolve().parent

def factorization(xx,y):
    r=compact(xx,y)
    if r is None:return
    data,z,one=r
    keys=[()]+[(i,) for i in range(len(data))]+list(itertools.combinations(range(len(data)),2))
    ans=solve([one]+data+[data[i]&data[j] for i,j in keys[1+len(data):]],z)
    if ans is not None:
        terms=[k for j,k in enumerate(keys) if ans>>j&1]
        l,prod=factors(terms)
        return len(prod),terms
