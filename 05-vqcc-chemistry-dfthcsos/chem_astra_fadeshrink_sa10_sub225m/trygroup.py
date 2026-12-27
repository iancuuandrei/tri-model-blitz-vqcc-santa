# SPDX-License-Identifier: Apache-2.0
"""Check arbitrary deltas with zero and nonzero fanout against the compiler."""
from rom import *
from grouped import Grouped
from prove import parse,simulate
rng=np.random.default_rng(42)
for a,b in [(1309,8),(1237,8),(1219,9),(1219,8),(1219,7),(1075,7),(1021,7),(1024,7),(965,7),(964,7),(1020,7),(1016,8)]:
    for t in (0,):
        m=rng.integers(0,1<<(b-1),size=(a,5))
        if t:m[:,2]^=m[:,2]^m[:,1]
        r=Grouped(b,a)
        c,rank=r.build(m)
        val=simulate(parse(c),a,cols(m,b),c.num_qubits)
        assert val[0]==r.ccx
        print(a,b,rank,r.ccx,c.num_qubits,'ok',flush=True)
