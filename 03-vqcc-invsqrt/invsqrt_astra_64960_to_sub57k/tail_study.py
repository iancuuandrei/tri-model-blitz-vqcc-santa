# SPDX-License-Identifier: Apache-2.0
"""Search simpler tapered row rules using the exact 64-bit phase LP."""
from screen import Chart,brief
from numeric import main,frontend
from folded import correction
from precision14 import correction as precise
from core import *
from router import observable
from vendor import imodel as M
import json,itertools,gc
from survey import evaluate
def prepare(t):
    f=ROOT/'tmp'/'tail.npz'
    if not f.exists():
        r=np.zeros(t.n,np.int16);hi=np.zeros(t.n,np.int32);z11=np.zeros(t.n,np.int8)
        for i in range(0,t.n,64000):
            x=np.arange(i+1,min(t.n,i+64000)+1,dtype=np.int64)
            ix=slice(i,i+len(x))
            k,n,q,dr=M.norm_root(x)
            ss,_=M.div1(q,dr)
            zz,V=M.div2(q,M.div2_dividend(ss,k*0),11)
            r[ix]=V;hi[ix]=t.p[ix]&~127;z11[ix]=zz[11]
        np.savez(f,r=r,hi=hi,z11=z11)
    with np.load(f) as d:return d['r'],d['hi'],d['z11']
def tweak(t,data,ops):
    r,hi,z11=data
    d=(t.q<<1)+1
    v=r+(z11^(t.q&1))
    out=hi.copy()
    for j,k in enumerate(ops,2):
        s=v<0
        a,b=d>>(j-2)&1,d>>(j-1)&1
        z=(np.where(s,b,a) if k=='m' else a if k=='a' else b if k=='b' else
           a^b if k=='x' else s if k=='s' else ~s if k=='z' else 0 if k=='0' else 1)
        v=(v+(s.astype(np.int16)*2-1)*((d>>k2(j))+z))
        v=((v+(1<<(9-j)))&((1<<(10-j))-1))-(1<<(9-j))
        out+=(v>=0).astype(np.int32)<<(8-j)
    return out
def k2(j):return j
def study(t,subset=('m','a','b','s','z')):
    data=prepare(t);raw=t.p.copy()
    orig=tweak(t,data,'mmmmmmm')
    print('oracle',np.sum(orig!=raw), flush=True)
    assert np.array_equal(orig,raw)
    for h in [correction(),precise()]:
        results=[]
        for j in range(6,-1,-1):
            for f in subset[1:]:
                ctl='m'*j+f+'m'*(6-j)
                t.p[:]=tweak(t,data,ctl);t.raw=t.p[:255].copy()
                ans=evaluate(t,h)
                print(ctl,brief(ans),flush=True)
                if not ans['rejected']:results.append((ans['charge'],ctl))
        print('solutions',sorted(results),flush=True)
        for _,c in sorted(results)[:2]:
            for _,e in sorted(results):
                if c==e: continue
                ctl=''.join(a if a!='m' else b for a,b in zip(c,e))
                if ctl.count('m')!=5:continue
                t.p[:]=tweak(t,data,ctl);t.raw=t.p[:255].copy()
                ans=evaluate(t,h);print(ctl,brief(ans),flush=True)
        t.p[:]=raw;t.raw=t.p[:255].copy()
if __name__=='__main__':study(Chart('root'))
