# SPDX-License-Identifier: Apache-2.0
"""Folded variable-width main divider with a two-wire carry bank."""
from core import *
from program import via,program
import json

def emit(c,U,v,spec):
    c.tag('MAIN_PREFIX')
    m=len(v)
    src=[ONE]+v+[ONE]
    w=U+c.alloc(24-len(U))
    assert len(c.free)==2 and len(U)==27-m
    for a in w[len(U):]:c.cx(U[-1],a)
    for t in (25-m,24-m):
        row(c,None,src,w[t:])
    c.owed={15:c.bit(),14:c.bit()}
    tables=json.loads((ROOT/f'analysis/head{m}.json').read_text())
    def frame(p,ins,flip,debts):
        i=len(c.ops)
        q=w[21-m]
        for x in w[22-m:23]:c.cx(q,x)
        if flip:c.x(q)
        via(c,ins,q,p,w[:3],initial_zero=False)
        for x in w[22-m:23]:c.cx(q,x)
        if debts:
            undo=c.mirror(c.ops[i:])
            def inv():
                for b in debts:c.z(q,b)
                c.ops.extend(undo)
                for b in debts:c.z(q,b)
            c.install(i,inv)
    for j in (23,22,21):
        frame(tables[f'f{j}'],v[::-1][:4]+[w[23]],j==23,[c.owed[15]] if j==21 else [])
        plus(c,src,w[j-m:])
    c.x(w[23])
    frame(program('w23'),v[::-1][:5]+[w[23]],False,list(c.owed.values()))
    c.x(w[23])
    c.tag('MAIN_FULL')
    for t in range(20-m,-1,-1):
        row(c,w[t+m+3],src,w[t:t+m+3])
        if m==6 and t==20-m:
            z=w[23]
            debt=c.bit()
            def restore():
                c.x(w[22])
                via(c,v[::-1]+[w[22]],z,program('w22'),w[:2])
                c.x(w[22]);c.x(z)
                c.z(z,debt)
            c.install(len(c.ops),restore)
            c.extra.append(z)
    c.tag('MAIN_TAIL')
    mode=spec['mode']
    for j in range(1,m+1):
        s=w[m+3-j]
        if j==2:ref=s
        win=w[:m+3-j]
        sub=src[j:]
        if not mode or j>mode:row(c,s,sub,win,src[j-1]);continue
        for a in win:c.xor(a,ONE,s)
        if j<=2:
            if j==2:c.x(s)
            plus(c,sub,win,s)
            if j==2:c.x(s)
        else:
            a,b=src[j-2:j]
            c.xor(s,a,ref)
            plus(c,[a]+sub,[b]+win,s)
            c.xor(s,a,ref)
            c.xor(b,s,ref)
        for a in win:c.xor(a,ONE,s)
    c.extra=[]
    def finish():
        if m==6:c.ops.append(('HMR',z,debt))
    return w,finish

if __name__=='__main__':
    from lift import config,evaluate
    from front import words
    from model import main
    for name in ['6162_81','5162_71','6052_71']:
        spec=config(name)
        m=spec['s'][0]
        c=Tape(29+m)
        c.alloc(8)
        U=list(range(27-m));v=list(range(27-m,27))
        w,finish=emit(c,U,v,spec)
        print(name,c.summary(),flush=True)
        s=K.Sim(30000,c.cap)
        x=np.arange(s.n)+1
        x[256:]=np.random.default_rng(42).integers(1,3133453,s.n-256)
        k,q,p=words(x,spec['s']);p^=np.array(spec['code'])[np.maximum(0,k-7)]
        u=evaluate(p,spec)
        y,r=main(2*q+1,m,u,mode=spec['mode'])
        s.set_word(U,u);s.set_word(v,q)
        start=s.q.copy();s.run(c.ops)
        truth=((~y<<2)|(r&3))&((1<<24)-1)
        ix=np.flatnonzero(truth!=s.get_word(w))
        print('bad',len(ix),[(int(x[i]),int(q[i]),int(truth[i]),int(s.get_word(w)[i])) for i in ix[:3]],flush=True)
        inv=c.rev(c.ops);pos=len(c.ops);finish()
        for b in c.owed.values():s.bits[b]=np.zeros(s.n,bool)
        s.run(c.ops[pos:]);s.run(inv)
        print('replay',np.sum(s.q!=start),np.sum(s.sign),flush=True)
