# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
p=Path('vendor/invsqrt_fc_narrow.py')
s=p.read_text()
a=s.index('    if not cands and 1 <= L')
b=s.index('    if not cands:',a)
s=s[:a]+'''    if not cands and L<=10:
        from schedule import search
        mv=search(L,C)
        if mv:
            cost=run_moves(L,C,mv)
            if cost is not None:cands.append((cost,1,mv))
'''+s[b:]
p.write_text(s)
from core import *
for L in range(2,10):
 print(L,[NW.plan(L,C)[1] for C in range(2,7)],flush=True)
from front import *
c=Tape(36);F,d,v=front_start(c);D=div1(c,d,v);P=div2(c,D,v)
print(c.summary(),c.free,flush=True)
for nm,tgt,src,cin,k,C,f,r in c.rows:print(nm,k,C,f,r,flush=True)

