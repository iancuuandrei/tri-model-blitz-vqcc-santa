# SPDX-License-Identifier: Apache-2.0
"""Telescoping odd division for m=7, with explicit virtual carry windows."""
import numpy as np
from core import Tape, row, plus, ONE, test, NW
from front import front_start
from vendor import imodel as M
M.SPECIAL={}

def quotient(d,initial,positions,cut,mode=1):
    x=initial.astype(np.int64)<<cut
    if positions==8: x+=1<<(cut-1)
    bits=-(x<0).astype(np.int64)
    for t in range(positions,positions-18,-1):
        a=(x<0).astype(np.int64)
        j=-(t+cut)
        if j<=0:
            op=d<<(-j)
        else:
            lo=d>>(j-1)&1
            if j==2: ref=a
            if not mode: c=lo
            elif j==1:c=a
            elif j==2:c=1-a
            elif j<=7: c=np.where(a==ref,d>>(j-2)&1,lo)
            else:c=lo
            op=(d>>j)+c
        x=M._wrap(x-(1-2*a)*op,10-j)
        bits=bits*2+(x>=0)
    return bits, x

def model(x,f1=4,mode1=1,mode2=1):
    k,n,q,r=M.norm_root(x)
    d=q*2+1
    a,low=quotient(d,r,5,f1,mode1)
    b,low2=quotient(d,~a,8,1,mode2)
    return k,q,~a,b

def divide(c,v,data,top,cut,mode):
    d=[ONE]+v+[ONE]
    start=top+10
    assert start+1==len(data)
    r=dict(enumerate(data))
    def step(t,below=None):
        s=r[t+10]
        j=max(0,-cut-t)
        win=[r[q] for q in range(max(t,-cut),t+10)]
        if below is not None:win=win[:below]
        sub=d[j:]
        if not j:
            row(c,s,sub,win)
        elif mode and j in (1,2):
            for w in win:c.xor(w,ONE,s)
            if j==2:c.x(s)
            plus(c,sub,win,s)
            if j==2:c.x(s)
            for w in win:c.xor(w,ONE,s)
        elif not mode or j>=8:
            row(c,s,sub,win,d[j-1])
        else:
            # Treat the mux as an extra low majority position. No physical
            # carry wire is held across the adder or its checkpoint undo.
            a,b=d[j-2:j]
            ref=r[8-cut]
            for w in win:c.xor(w,ONE,s)
            c.xor(s,a,ref)
            if below is None:
                plus(c,[a]+sub,[b]+win,s)
            else:
                NW.hybrid_add(c,[a]+sub,[b]+win,s,{},len(c.free))
            c.xor(s,a,ref)
            c.xor(b,s,ref)
            for w in win:c.xor(w,ONE,s)
    for t in range(top,top-18,-1):
        if t<0 and t>=-cut:
            r[t]=c.alloc()[0]
            if top==8:c.x(r[t])
        if top==5 and -cut<=t<=-2:
            # Newly appended bit 0 and its predecessor 1 give opposite
            # inputs to MAJ, so the carry is simply d1.
            s=r[t+10]
            c.x(r[t])
            c.xor(r[t+1],v[0],s,ONE)
            row(c,s,d[2:],[r[i] for i in range(t+2,t+10)],v[0])
        else:step(t)
    low=start-18
    residue=[r[i] for i in range(-cut,low)]
    c.tag('D1_REC' if top==5 else 'D2_REC')
    def repay():
        if top==8:c.x(residue[0])
        for t in range(low-1,-cut-1,-1):
            # All joined wires are initially zero, except the D2 midpoint.
            win=[r[i] for i in range(t,low)]
            row(c,r[t+10],d,win)
        for t in range(-cut-1,top-18,-1):
            step(t,len(residue))
        for w,m in zip(residue,marks):c.z(w,m)
    j=len(c.ops)
    marks=[c.hmr(w) for w in residue]
    c.install(j,repay)
    c.free_(residue)
    return [r[i] for i in range(low,start+1)]

def emit(c,delta,v,f1=4,mode1=1,mode2=1):
    c.tag('D1')
    extra=c.alloc()[0]
    c.cx(delta[-1],extra)
    a=divide(c,v,delta+[extra],5,f1,mode1)
    c.x(a[-1])
    c.tag('D2')
    b=divide(c,v,a,8,1,mode2)
    c.flip(b[:-1])
    return b

if __name__=='__main__':
    for f in (4,5):
        c=Tape(36)
        k,r,v=front_start(c)
        b=emit(c,r,v,f)
        print(c.summary(),flush=True)
        test(c,[k,v,b],lambda x:[model(x,f)[i] for i in (0,1,3)])

