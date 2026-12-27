# SPDX-License-Identifier: Apache-2.0
"""Check every divider-specific lift on dense boundary samples and fit independent carry identities."""
import sys
from core import *
from oracle import *
import lift
from polynomial_dd import plan
def check(tag):
    m=setup(tag)['m'];c=Tape(29+m);P=list(range(26-m));c.alloc(8)
    spec=plan(dict(correction(tag)[0]),setup(tag)['mid'])
    U=lift.emit(c,P,spec)
    x=np.r_[np.arange(1,2049),np.arange(1,1771)**2,np.random.default_rng(42).integers(1,N+1,12000)]
    k,q,p,u,y,r=words(x,tag)
    sim=K.Sim(len(p),29+m)
    sim.set_word(P,p)
    vals={}
    def back(st,a):
        try:sim.run(a)
        except Exception as e:
            print(st,a,e,flush=True)
            raise
    steps=[];ops=c.ops;pos=0
    while pos<len(ops):
        start=pos
        if ops[pos][0]=='BBEG':
            bid=ops[pos][1];pos=ops.index(('BEND',bid),pos)+1
        else:pos+=1
        steps.append((start,ops[start:pos],sim.q.copy()))
        sim.run(ops[start:pos])
    target=lift.evaluate(p,spec)
    mismatch=np.flatnonzero(sim.get_word(U,True)!=target)
    print(tag,'bad out',len(mismatch),list(zip(p[mismatch[:5]],target[mismatch[:5]],sim.get_word(U,True)[mismatch[:5]])),flush=True)
    for start,raw,expected in reversed(steps):
        rev=c.rev(raw)
        for i,z in enumerate(rev):
            try:sim.run([z])
            except Exception:
                print(tag,start,raw[0],i,z,flush=True);raise
        d=np.any(sim.q!=expected,axis=0)
        if np.any(d):
            ix=np.flatnonzero(d)
            print(tag,'mismatch',start,raw[0],len(ix),np.flatnonzero(np.any(sim.q!=expected,axis=1)),list(zip(x[ix[:8]],p[ix[:8]],target[ix[:8]])),flush=True)
            return
    print(tag,'rejoined',sim.sign.sum(),flush=True)
if __name__=='__main__':
    for id in sys.argv[1:]:check(int(id))
