# SPDX-License-Identifier: Apache-2.0
"""A measured sum with one output bit. Lower two guard bits are
quadratic and cost zero to erase. Higher bits can be repaid by a
conditional walk only when the corresponding measurement fired.
"""
from env35 import *
import limb,sumlogic as S,algebra
from logic import plain
from recovery_fit import matrix
from pathlib import Path
import itertools
@lru_cache(None)
def tables(n,entries,e):
    raw=dict(entries)
    a,rows,top=S.select_rows(n,raw,e)
    x=np.arange(1<<n,dtype=np.int64)
    val=sum(k*np.bitwise_xor.reduce([(x>>i)&1 for i in S.terms(m)]or[np.ones_like(x)],0) for m,k in entries)
    quad=[tuple(tuple(S.terms(t)) for t in algebra.interpolate((val>>i)&1,n)) for i in range(2)]
    assert max(map(len,quad[1]))<=2
    return a,rows,top,quad
def synthesize(c,x,target,formula):
    e=formula['b']-1
    d={sum(1<<k for k in a):int(v)for a,v in zip(formula['terms'],formula['weights'])if v}
    a,rows,top,quad=tables(len(x),tuple(d.items()),e)
    s=c.alloc(e)
    def write(n,t):
        start=len(c.ops)
        for q,u in zip(s[:n],a):S.contribute(c,x,q,u)
        for row in rows:
            src,undo=S.basis(c,x,row[:n+1])
            S.ripple(c,src[1:],s[:n],src[0],t)
            undo()
        if n==e:S.contribute(c,x,t,top)
        else:
            S.contribute(c,x,t,a[n])
            for row in rows:S.contribute(c,x,t,row[n+1])
        return start
    write(e,target)
    mask=[]
    for i in reversed(range(e)):
        b=c.hmr(s[i])
        for prev in mask:c.bit_store0(b,prev)
        if i<=1:
            plain(c,None,x,quad[i],phase=b)
            continue
        mask.append(b)
        start=write(i,s[i])
        back=c.mirror(c.ops[start:])
        del c.ops[start:]
        c.push_cond(b)
        for op in back:
            if op[0]=='X' and op[1]==s[i]:c.neg()
            elif op[0]=='CX' and op[2]==s[i]:c.z(op[1])
            elif op[0]=='CCX' and op[3]==s[i]:c.cz(op[1],op[2])
            else:c.ops.append(op)
        c.pop_cond()
    c.free_(s)
def extract(c,x,target,formula):
    i=len(c.ops);synthesize(c,x,target,formula)
    c.install(i,lambda:synthesize(c,x,target,formula))
def test():
    for j,f in limb.DOCS.items():
        n=f['n']+f['m']+int(j==1)
        c=core.Tape(35);c.tag('A');z=18
        extract(c,list(range(n)),z,f)
        x=np.tile(np.arange(1<<n,dtype=np.int64),12)
        s=K.Sim(len(x),35)
        s.set_word(range(n),x);s.set_word([z],x>>3)
        init=s.q.copy()
        val=matrix(x,f['terms'])@f['weights']
        s.run(c.ops)
        expected=init.copy();expected[z]^=((val>>(f['b']-1))&1).astype(expected.dtype)
        assert np.array_equal(expected,s.q)
        assert not s.sign.any(),(j,s.sign.sum())
        s.run(c.rev(c.ops))
        assert not s.sign.any() and np.array_equal(init,s.q)
        print(j,price(c),flush=True)
def build():
    import tailored
    limb.extract_bit=extract
    return tailored.make('trim')
if __name__=='__main__':test();build()
