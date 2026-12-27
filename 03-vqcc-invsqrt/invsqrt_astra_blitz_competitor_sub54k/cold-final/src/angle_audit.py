# SPDX-License-Identifier: Apache-2.0
"""Independent all-x phase accounting for a hypothetical dense correction or the emitted circuit."""
from pathlib import Path
import math,json,sys
import numpy as np
from model import ROOT,LIMIT,main,front,target

def evaluate(record=None):
    if record:
        assert record['cut']==0
        # The fifth-order polynomial is dyadic. Evaluate its quantizer with exact integer arithmetic.
        p0=np.arange(-262144,262144,dtype=np.int32)
        scale=1<<25;den=256*scale**5
        num_bias=int(2*record['bias'])
        def coeff(i):
            v=(1<<27)*i**2*(96*scale**3+80*scale**2*i+70*scale*i**2+63*i**3)
            return (2*v+(num_bias+1)*den)//(2*den)
        C=np.fromiter((coeff(i) for i in range(-262144,262144)),dtype=np.int32)
        assert np.all(np.diff(C+2*p0)>0)
        data=record['result']
    else:
        from curve import correction
        from scale import CODE
        C=correction()
        data=json.loads((ROOT/'angles.json').read_text())
    best=1<<62;ratio=0;worst=0;angles=data['angles'];start=33-len(angles)
    for begin in range(1,LIMIT+1,131072):
        x=np.arange(begin,min(begin+131072,LIMIT+1),dtype=np.int32)
        k,q,_,_,p,*_=front(x,5)
        if record:
            u=2*p+C[p+262144]
        else:
            u=2*p+C[(p>>7)+2048]
            u^=np.array(CODE,dtype=np.int32)[np.maximum(0,k-7)]
        y,_=main(q,u)
        assert np.all((u>=-524288)&(u<524288)&(y>=2**25)&(y<2**26))
        z=y.astype(np.int64)<<k
        phase=((z.astype(np.uint64)>>33)<<61)+np.uint64(1<<61)
        for j,a in enumerate(angles,start):
            phase+=((~z>>j)&1).astype(np.uint64)*np.uint64(a%(1<<64))
        tar,tol=target(x)
        err=np.abs((phase-tar).view(np.int64))
        assert np.all(err<tol)
        slack=tol-err
        if slack.min()<best:best=int(slack.min());anchor=int(x[slack.argmin()])
        m=int(np.argmax(err/tol))
        if err[m]/tol[m]>ratio:ratio=float(err[m]/tol[m]);worst=int(x[m])
    n=len(angles)
    q=n*(.56*math.log2((1<<64)*n/(math.pi*best))+5.3)/4
    res=dict(arithmetic_only=bool(record),rotations=n,margin=best,anchor=anchor,ratio=ratio,worst_x=worst,
             cost_rotations=q,domain=LIMIT,lp_margin=data['margin'],bias=record['bias'] if record else None)
    print(res,flush=True)
    return res
if __name__=='__main__':
    a=ROOT.parent/'work'
    pack=json.loads((a/'precision5.json').read_text())
    valid=[r for r in pack if r['cut']==0 and r['result'].get('margin',-1)>0]
    best=max(valid,key=lambda r:r['result']['margin'])
    (a/'exact_phase.json').write_text(json.dumps([evaluate(),evaluate(best)],indent=2))

