# SPDX-License-Identifier: Apache-2.0
"""Find Wronskian output directions directly removable by a general binary-linear endpoint correction."""
from pathlib import Path
from functools import cache
import argparse,json,time
from aligned_wronskian import F,M
from projected_derivative import tensors,MASK
P=Path(__file__).resolve().parent
def xx(a,b):return sum(b<<(24*i)for i in range(24)if a>>i&1)
def basis(cols):
    b={}
    for i,x in enumerate(cols):
        c=1<<i
        while x:
            j=x.bit_length()-1
            if j not in b:b[j]=x,c;break
            y,v=b[j];x^=y;c^=v
    return b
def reduce(x,b):
    c=0
    for j in sorted(b,reverse=True):
        if x>>j&1:y,v=b[j];x^=y;c^=v
    return x,c
def pack(x):return x[0]|(x[1]<<12)
def un(x):return x&4095,x>>12
def target(fn):
    cols=[pack(fn(un(1<<i),un(1<<j)))for i in range(24)for j in range(24)]
    return [sum((x>>k&1)<<i for i,x in enumerate(cols))for k in range(24)]
def paid(terms):return [xx(a,b)for a,b,w in terms if w&MASK]
def matrix(t,terms):
    return [xor(xx(a,b)for a,b,w in terms if w>>(i+24*t)&1)for i in range(24)]
def xor(xs):
    v=0
    for x in xs:v^=x
    return v
def run():
    t=time.monotonic();ja,jb=tensors();U=target(lambda h,n:F.kmul(F.ksqrt(h),n))
    old=matrix(0,jb);grad=matrix(1,jb)
    assert old==target(F.kmul)
    reports={}
    for name,terms in [('A',jb),*[(k,v)for k,v in ja.items()]]:
        core=paid(terms);orig=matrix(1,terms);b=basis(core);t0=basis(core+U)
        assert all(not reduce(x,b)[0]for x in old)
        ext=[reduce(x,t0)[0]for x in orig]
        reports[name]=dict(paid=len(core),orig_rank_outside=len(basis(reduce(x,b)[0]for x in orig)),resid_after_free_potential=len(basis(ext)),target_rows=sum(not x for x in ext),rank_core=len(b),rank_core_plus_free=len(t0))
    out=dict(exact_576_basis=True,cells=reports,seconds=time.monotonic()-t)
    (P/'free_potential_rank.json').write_text(json.dumps(out,indent=1)+'\n');print(reports)
if __name__=='__main__':run()
