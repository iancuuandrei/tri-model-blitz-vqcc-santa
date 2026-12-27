# SPDX-License-Identifier: Apache-2.0
"""Synthesize digital control from the reachable high-limb intervals."""
from decisions import synth
from prefix import compact, solve, anf
from core import *
from logic import factors
import scheduler as CP
import json,itertools,time

def patterns():
    v=np.repeat(np.arange(128,dtype=np.int64),256)
    u=np.tile(np.arange(-128,128,dtype=np.int64)*4096,128)
    d=257+2*v
    use=(u<=(1<<27)//(d-1)+16)&(u+4095>=-(1<<27)//(d+1)-16)
    v,d,u=v[use],d[use],u[use]
    bits={f'v{j}':v>>j&1 for j in range(7)}
    V=(1<<27)+u
    for t in range(18,9,-1):
        a=(V<0).astype(np.int64)
        bits[f'y{19-t}']=1-a
        bits[f'r{t}']=V>>23&1
        V-=(1-2*a)*(d<<t)
    return bits

def work():
    s=patterns()
    assert np.all((s['v6']^s['y3'])==(1^(s['v5']&s['y4'])))
    for t in [16,15,14]:
        yield str(t),[f'v{i}' for i in range(6,2,-1)]+[f'r{t}'],s[f'y{19-t}']^s[f'y{18-t}'],2,False,3
    yield 'y4','v6 v5 v4 v3 v2 y6'.split(),s['y4'],1,True,4
    yield 'y5','v6 v5 v4 v3 v2 y6'.split(),s['y5'],2,False,4
    yield 'exchange','y3 y4 y6 v4 v3 v2'.split(),s['v5']^s['y5'],1,False,4
    yield 'v4','y3 y4 y5 y6 y7 v3'.split(),s['v4'],1,True,4
    yield 'v3','y3 y4 y5 y6 y7 y8 v2'.split(),s['v3'],2,True,5
    yield 'y6','v6 v5 v4 v3 v2 v1 y7'.split(),s['y6'],2,True,6
    yield 'y7','v6 v5 v4 v3 v2 v1 v0 y8'.split(),s['y7'],3,True,7
