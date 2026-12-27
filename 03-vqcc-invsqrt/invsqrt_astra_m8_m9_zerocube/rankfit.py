# SPDX-License-Identifier: Apache-2.0
"""Search quadratic interpolation column orders and select by binary rank."""
from core import *
from rare import synth,cols
from logic import factors
from prefix import compact,solve
from itertools import combinations
import json

def pick(inputs,goal,perm):
    p=[inputs[j] for j in perm]
    xx,y,one=compact(p,goal)
    keys=[()]+[(i,) for i in perm]+list(combinations(perm,2))
    ans=solve([one]+xx+[v&w for v,w in combinations(xx,2)],y)
    if ans is None:return None
    return [[],[sorted(t) for i,t in enumerate(keys) if ans>>i&1]]

