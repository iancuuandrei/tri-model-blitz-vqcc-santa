# SPDX-License-Identifier: Apache-2.0
"""Bounded-space multibit XOR lookup. Upper address bits are conditionally
clean inside a matched prefix, and are always restored by unitary gates.
No address, output or spectator is assumed to be disposable.
"""
from functools import lru_cache
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
ARCH=ROOT.parent
sys.path.insert(0,str(ARCH/'rethink_rate'))
from rate import np
from primitives import product,dirty,blank,add0
from core import Tape,K,ONE,plus

def guarded(c,guard,x,outs,word):
    if not word:return
    targets=[t for i,t in enumerate(outs)if word>>i&1]
    if x is None:
        for t in targets:c.cx(guard,t)
    else:
        z=targets[0]
        for t in targets[1:]:c.cx(z,t)
        c.ccx(guard,x,z)
        for t in targets[1:]:c.cx(z,t)

@lru_cache(maxsize=50000)
def plan(vals):
    # Local expansion. Choose the decision bit and the cheaper of Shannon
    # or positive/negative Davio forms. A constant is charged at the leaf.
    if len(set(vals))==1:return (int(bool(vals[0])),('leaf',vals[0]))
    n=len(vals).bit_length()-1
    best=None
    # Consider the high-to-low order and eliminate any redundant variables.
    for i in range(n-1,-1,-1):
        m=1<<i
        l=tuple(vals[t] for t in range(len(vals)) if not t&m)
        r=tuple(vals[t] for t in range(len(vals)) if t&m)
        if l==r:
            cost,f=plan(l);return cost,('pass',i,f)
    # Keep a natural decision order for full tables, with small exact leaves.
    for i in range(n-1,max(n-2,-1) if n>3 else -1,-1):
        m=1<<i
        l=tuple(vals[t] for t in range(len(vals)) if not t&m)
        r=tuple(vals[t] for t in range(len(vals)) if t&m)
        d=tuple(a^b for a,b in zip(l,r))
        lc,lf=plan(l);rc,rf=plan(r);dc,df=plan(d)
        # A product paying for both branches can use the XOR complement.
        cand=(lc+rc+2,('pair',i,lf,rf))
        if lc<=rc:base=lc;tree=lf;flip=False
        else:base=rc;tree=rf;flip=True
        alt=(base+dc+2,('delta',i,tree,df,flip))
        if alt[0]<=cand[0]:cand=alt
        if best is None or cand[0]<best[0]:best=cand
    return best

def subtree(c,guard,targets,controls,pool,node,active=None):
    k=node[0]
    if k=='leaf':
        guarded(c,guard,active,targets,node[1]);return
    i=node[1];x=controls[i];rest=controls[:i]+controls[i+1:]
    if k=='pass':
        subtree(c,guard,targets,rest,pool,node[2],active);return
    if k=='delta':
        subtree(c,guard,targets,rest,pool,node[2],active)
        if node[4]:c.x(x)
        if active is None:
            subtree(c,guard,targets,rest,pool,node[3],x)
        else:
            t=pool[-1]
            c.ccx(active,x,t)
            subtree(c,guard,targets,rest,pool[:-1],node[3],t)
            c.ccx(active,x,t)
        if node[4]:c.x(x)
    elif k=='pair':
        if active is None:
            subtree(c,guard,targets,rest,pool,node[3],x)
            c.x(x);subtree(c,guard,targets,rest,pool,node[2],x);c.x(x)
        else:
            t=pool[-1];c.ccx(active,x,t)
            subtree(c,guard,targets,rest,pool[:-1],node[3],t)
            c.cx(active,t)
            subtree(c,guard,targets,rest,pool[:-1],node[2],t)
            c.cx(active,t);c.ccx(active,x,t)
    else:raise ValueError(k)

def load(c,inputs,outputs,values,cut=None):
    """XOR a vector into uninitialized targets. Little endian, no HMR debt."""
    bits=len(inputs);width=len(outputs)
    assert len(set(inputs+outputs))==bits+width
    assert len(values)==1<<bits and c.free and not set(c.free)&set(inputs+outputs)
    if cut is None:cut=(bits+1)//2
    assert cut-1<=bits-cut
    vals=tuple(int(x)&((1<<width)-1) for x in values)
    low=inputs[:cut];hi=inputs[cut:]
    enable=c.alloc()[0]
    scratch=dirty(c,inputs+outputs+[enable],max(0,len(hi)-2))
    for j in range(1<<len(hi)):
        sub=vals[j<<cut:(j+1)<<cut]
        if not any(sub):continue
        # The matched address equals all ones during the calculation.
        neg=[x for i,x in enumerate(hi) if not j>>i&1]
        c.flip(neg);start=len(c.ops)
        product(c,hi,enable,scratch)
        undo=c.mirror(c.ops[start:])
        c.flip(hi)
        subtree(c,enable,outputs,low,hi,plan(sub)[1])
        c.flip(hi)
        c.ops.extend(undo);c.flip(neg)
    c.free_([enable])

def test():
    arr=np.load(ARCH/'rethink_rate/W12.npy').astype(np.int64)
    vals=np.roll(3*arr,4096)
    for n,nout,available in [(13,4,2),(13,3,1),(8,3,2),(9,4,1)]:
        c=blank(36,list(range(36-available)));c.tag('TEST')
        inp=list(range(n));out=list(range(n,n+nout))
        v=vals[:1<<n]&((1<<nout)-1)
        load(c,inp,out,v)
        sim=K.Sim(1<<n,36,seed=302)
        sim.set_word(inp,np.arange(1<<n))
        sim.set_word(range(n,36-available),np.random.default_rng(42).integers(0,1<<(36-available-n),1<<n))
        start=sim.q.copy();w0=sim.get_word(out)
        sim.run(c.ops)
        assert np.array_equal(sim.get_word(out),w0^v)
        sim.set_word(out,w0)
        assert np.array_equal(start,sim.q) and not sim.sign.any()
        print(n,nout,available,len(c.ops),c.toffolis_exp(),flush=True)
if __name__=='__main__':test()

