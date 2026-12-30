# SPDX-License-Identifier: Apache-2.0
"""Shared immutable trajectory input for the moment-access round."""
from pathlib import Path
import sys
HERE6=Path(__file__).resolve().parent
OLD5=HERE6.parent/'free_width_arch_05'
for path in (OLD5,OLD5/'chair'):sys.path.insert(0,str(path))
from five import *
from xwalk import inv_series
SITES=tuple(range(1,35,2))
def data6():
    a=np.load(HERE6/'tmp'/'tape.npy',allow_pickle=False,mmap_mode='r')
    assert a.shape==(103078,141) and a.dtype==np.uint16
    return a
def batches6(cohort='all',size=4096):
    for pos,x in pieces(data6()[COHORTS[cohort]],size):
        yield pos,dict(S=x[:70],level=x[70],f=x[71:141].reshape(35,2,-1))
def rows6(v,end):
    # The denominator and previous denominator at step end. Only
    # meaningful where level >= end. Coordinates increase in z order.
    N=len(v['level']);a=homogeneous(N);b=a[:0]
    for f in v['f'][:end]:
        nxt=blank(len(a)+1,N)
        nxt[:-1]=mul(a,f[0]);nxt[1:]^=mul(a,f[1])
        if len(b):nxt[2:]^=b
        a,b=nxt,a
    return a,b
def head6(S,m,a,b):
    # Reference only, using the full S. Return X, H and e in a 4-word window.
    assert 1<=m<=33 and a[0].all()
    e=np.stack([np.bitwise_xor.reduce(mul(a,S[m+i:2*m+i+1][::-1]),axis=0) for i in range(4)])
    x=ag.solve(e,a,4);h=x.copy();h[2:]^=mul(prod(a[:2],b[:2])[:2],sq(x[0]))
    return x,h,e
def site6(v,m):
    # Forward reference on ordinary inputs only. On the inactive branch,
    # use the original T as both input and output and arbitrary occupied rows.
    sel=v['level']>=m
    w=subset(v,sel)
    a,b=rows6(w,m);x,h,e=head6(w['S'],m,a,b)
    return dict(sel=sel,A=a,B=b,T=w['S'][2*m:2*m+4],X=x,H=h,e=e)
def rec6(key):return read(HERE6/'receipts'/(key+'.json'))
def done6(k,v,p):
    assert p['net_saving'] is None and p['build'] is False
    if '--fast' in sys.argv:return
    assert psutil.Process().memory_info().peak_wset<400000000
    dest=HERE6/'receipts'/(k+'.json')
    doc=json.dumps(dict(VERIFIED=v,PROJECTED=p),ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    if '--replay' in sys.argv:assert read(dest)==json.loads(doc)
    else:dest.write_text(doc,encoding='utf-8')
    print('VERIFIED',k,digest(dest),flush=True)
def score6(front_T):
    return score(889,front_T+COST+S3)
def room6(goal=290):
    return entry_budget(889,goal)['DN_exclusive_T']
