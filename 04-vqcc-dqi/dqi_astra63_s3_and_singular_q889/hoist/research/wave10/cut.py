# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from half_search import *
from itertools import product
from pathlib import Path
import json
L=[6,2,7,1,4,5];R=[5,4,6,3,1,2]
x,h,c,d=[pack(i) for i in range(4)]
r=[lin(x[:3],u)&lin(x[3:],v) for u,v in zip(L,R)]
y=[u^v for u,v in zip(c,d)]+d
P=x+h+r
gates={}
for row in Path('tmp/gates.txt').read_text().splitlines():
 q,z,a,b,v=map(int,row.split())
 assert lin(P,a)&lin(P,b)==v
 gates.setdefault((q,z),[]).append((a,b,v))
print('choices', [len(v) for v in gates.values()])
assert len(gates)==8 and len(rref(P))==15
best=99;optimal=99;out=[]
def rank(xs):
 b={}
 for v in xs:
  while v:
   j=v.bit_length()
   if j not in b:b[j]=v;break
   v^=b[j]
 return len(b)
for G in product(*gates.values()):
 inputs=P+[u[2] for u in G]
 outputs=[rowrep(i,inputs) for i in y]
 assert all(not v for w,v in outputs)
 outputs=[u[0]for u in outputs]
 gateset=[list(g[:2])+[sum((w>>(15+i)&1)<<j for j,w in enumerate(outputs))] for i,g in enumerate(G)]
 assert all(g[2] for g in gateset)
 signals=[a for g in gateset for a in g[:2]]
 fixed=[1<<i for i in range(9)]
 base=[w&32767 for w in outputs]
 def need(m,keep=True):
    p=[w&(32767|(m<<15)) for w in outputs]
    q=[a for i,g in enumerate(gateset) if not m>>i&1 for a in g[:2]]
    return rank(p+q+(fixed if keep else []))
 def cut(keep):
    dp=[(need(0,keep),[])]
    for m in range(1,256):
        r=need(m,keep)
        dp.append(min((max(dp[m^(1<<i)][0],r),dp[m^(1<<i)][1]+[i]) for i in range(8) if m>>i&1))
    v,o=dp[-1]
    return v,o,[need(sum(1<<j for j in o[:i]),keep)for i in range(9)]
 if need(0,False)<=optimal:
    peak,order,ranks=cut(False)
    optimal=min(optimal,peak)
 if need(0)<=best:
    peak,order,ranks=cut(True)
    if peak<=best:
        if peak<best:out=[]
        best=peak
        out.append(dict(gates=gateset,linear=base,rank=ranks,order=order))
print('best',best,optimal,len(out))
print(out[0])
Path('receipts/inv17_layouts.json').write_text(json.dumps(out,indent=2))

