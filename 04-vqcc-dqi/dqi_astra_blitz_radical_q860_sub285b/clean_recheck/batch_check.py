# SPDX-License-Identifier: Apache-2.0
"""Montgomery product tree and independent reciprocal checks at decoder field sizes."""
import random,json
from pathlib import Path
w=Path(__file__).resolve().parent
log=[0]*4096;ex=[0]*8190
x=1
for i in range(4095):
    ex[i]=ex[i+4095]=x;log[x]=i
    x=(x<<1)^(0x1053 if x&2048 else 0)
assert len(set(ex))==4095 and x==1
def mul(x,y):
    return ex[log[x]+log[y]] if x and y else 0
def inv(x):
    assert x
    return ex[4095-log[x]]
def product_tree(t):
    if len(t)==1:return [inv(t[0])]
    u=[mul(x,y) for x,y in zip(t[::2],t[1::2])]
    if len(t)%2:u.append(t[-1])
    v=product_tree(u);r=[]
    for a,b,z in zip(t[::2],t[1::2],v):
        r.extend((mul(z,b),mul(z,a)))
    if len(t)%2:r.append(v[-1])
    return r
gen=random.Random(74117)
z=[]
for n in (2,3,4,8,15,16,17,33,35):
    for k in range(1024):
        t=[gen.randrange(1,4096) for _ in range(n)]
        assert product_tree(t)==list(map(inv,t))
    z.append(dict(words=n,tests=k+1,serial_inv66=66*n,montgomery_no_cleanup=66+3*(n-1)*42,
                  added_T_before_cleanup=(n-1)*(3*42-66),extra_bits_tree_if_operands_held=12*(n-1)))
result=dict(note='All denominators are available up front. Individual masks, in-place operation and cleanup are not priced. Excludes zeros.',rows=z)
(w/'batch.json').write_text(json.dumps(result,indent=2))
print('Check count',sum(v['tests'] for v in z),'eight cells',z[3])