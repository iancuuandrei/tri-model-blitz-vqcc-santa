# SPDX-License-Identifier: Apache-2.0
"""Isolated gate-level 32-angle lane test from arithmetic Y. Does not emit a submission."""
from router import lane
from core import *
from model import LIMIT,main,front,target
import json

def test32():
    folder=ROOT.parent/'work'
    a=json.loads((folder/'precision5.json').read_text())
    row=next(item for item in a if item['cut']==0 and item['bias']==3.)
    coeff=row['result']
    # Preserve the physical routing of every bit, replacing only the low gate
    # by zero. No test value or condition from the numerical reference is a gate.
    cfg=dict(angles=[0]+coeff['angles'])
    c=Tape(36)
    c.tag('router')
    c.alloc(12)
    W=list(range(25));F=list(range(25,29))
    lane(c,F,W,cfg,[29,30])
    c.ops=[op for op in c.ops if not (op[0]=='ZP' and op[2]==0)]
    n=sum(op[0]=='ZP' and bool(op[2]%(1<<61)) for op in c.ops)
    assert n==32
    # Exact fifth-order dyadic polynomial on integer P. Table is generated here and used for simulation only.
    scale=1<<25;den=256*scale**5
    def corr(i):
        num=(1<<27)*i**2*(96*scale**3+80*scale**2*i+70*scale*i**2+63*i**3)
        return (2*num+7*den)//(2*den)
    C=np.fromiter((corr(i) for i in range(-262144,262144)),dtype=np.int32)
    assert np.all(np.diff(C+2*np.arange(-262144,262144))>0)
    margin=1<<62;ratio=0
    for start in range(1,LIMIT+1,98304):
        x=np.arange(start,min(start+98304,LIMIT+1),dtype=np.int32)
        k,q,_,_,p,*_=front(x,5)
        u=2*p+C[p+262144]
        y,_=main(q,u)
        assert np.all((u>=-524288)&(u<524288)&(y>=2**25)&(y<2**26))
        s=K.Sim(len(x),36,seed=start)
        s.set_word(W,y);s.set_word(F,k);s.set_word(list(range(29,34)),q^x)
        old=s.q.copy();s.run(c.ops)
        assert np.array_equal(old,s.q) and not s.sign.any()
        tar,tol=target(x)
        errors=np.abs((s.ang-tar).view(np.int64))
        assert np.all(errors<tol)
        slack=tol-errors
        j=int(np.argmin(slack))
        if slack[j]<margin:
            margin=int(slack[j]);anchor=int(x[j])
        j=int(np.argmax(errors/tol))
        if errors[j]/tol[j]>ratio:
            ratio=float(errors[j]/tol[j]);worst=int(x[j])
    assert margin==coeff['margin']
    res=dict(scope='isolated W and k to phase, arithmetic input oracle, no complete H1 circuit',
             domain=LIMIT,peak=c.peak,rotation_count=n,direct_T=1,expected_router_toffoli=c.toffolis_exp(),
             min_margin=margin,worst_ratio=ratio,worst_x=worst,anchor=anchor,rotation_charge=coeff['charge'])
    print(res)
    (folder/'lane32.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':test32()

