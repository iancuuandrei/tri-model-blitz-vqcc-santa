# SPDX-License-Identifier: Apache-2.0
"""Neon's delta/d and D19/d. Uses Fusion's virtual low majority and the FC carry bank."""
from core import NW, ONE, plus, row, Tape, test
from nrc import emit_nrc
import numpy as np

def divide(c,v,data,top,cut,rule='neon',mid=0):
    d=[ONE]+v+[ONE]
    r=dict(enumerate(data))
    assert len(data)==top+11
    def step(t, suffix=None):
        s=r[t+10]
        j=max(0,-cut-t)
        win=[r[q] for q in range(max(t,-cut),t+10)]
        if suffix is not None:win=win[:suffix]
        op=d[j:]
        if not j:
            row(c,s,op,win)
        elif rule=='round' or (rule=='ref' and j==8):
            row(c,s,op,win,d[j-1])
        elif j==1 or (rule=='ref' and j==2):
            for w in win:c.xor(w,ONE,s)
            if j==2:c.x(s)
            plus(c,op,win,s)
            if j==2:c.x(s)
            for w in win:c.xor(w,ONE,s)
        else:
            # MAJ(a,b,a XOR u) = a XOR (u AND (a XOR b)).
            # The virtual position b receives b XOR u and is restored linearly.
            a,b=d[j-2:j]
            ref=r[8-cut] if rule=='ref' else None
            for w in win:c.xor(w,ONE,s)
            c.xor(s,a,ref)
            if suffix is None:plus(c,[a]+op,[b]+win,s)
            else:NW.hybrid_add(c,[a]+op,[b]+win,s,{},len(c.free))
            c.xor(s,a,ref)
            c.xor(b,s,ref)
            for w in win:c.xor(w,ONE,s)
    for t in range(top,top-18,-1):
        if -cut<=t<0:
            r[t]=c.alloc()[0]
            if top==8 and mid:c.x(r[t])
        if top==5 and -cut<=t<=-2:
            # The previous low bit is one. The next fresh zero makes
            # the first variable carry equal to the divisor's bit 1.
            s=r[t+10]
            c.x(r[t])
            c.xor(r[t+1],v[0],s,ONE)
            row(c,s,d[2:],[r[i] for i in range(t+2,t+10)],v[0])
        else:step(t)
    low=top-8
    rem=[r[i] for i in range(-cut,low)]
    if rule=='round':
        # The low digit toggles by d[j] XOR d[j-1] on each tail row.
        # The accumulated residue is thus d[7] or d[8] XOR mid.
        if top==8:
            if not mid:c.x(rem[0])
        else:
            c.cx(v[6],rem[0])
            z=rem[1]
            def high():
                c.xor(z,ONE,v[0],r[5],ONE)
                for j in range(1,8):
                    s=r[5-j]
                    a,b=d[j-1:j+1]
                    c.xor(z,d[j+1],a)
                    c.xor(b,a)
                    c.x(s)
                    c.ccx(s,b,z)
                    c.x(s)
                    c.xor(b,a)
            start=len(c.ops)
            m=c.hmr(z)
            def rebuild():
                high()
                c.z(z,m)
            c.install(start,rebuild)
    else:
        def rebuild():
            if top==8 and mid:c.x(rem[0])
            for t in range(low-1,-cut-1,-1):
                row(c,r[t+10],d,[r[i] for i in range(t,low)])
            for t in range(-cut-1,top-18,-1):step(t,len(rem))
            for w,m in zip(rem,marks):c.z(w,m)
        j=len(c.ops)
        marks=[c.hmr(w) for w in rem]
        c.install(j,rebuild)
    c.free_(rem)
    return [r[i] for i in range(low,top+11)]

def emit(c,R,v,rule,mid):
    c.tag('DIV1')
    extra=c.alloc()[0]
    c.cx(R[-1],extra)
    a=divide(c,v,R+[extra],5,5,rule)
    c.x(a[-1])
    c.cx(31,a[0])
    if hasattr(c,"rec8"):
        from flags import park
        park(c,31,a+v,c.rec8)
    c.tag('DIV2')
    b=divide(c,v,a,8,1,rule,mid)
    c.flip(b[:-1])
    return b

if __name__=='__main__':
    from model import front
    for rule,mid in [('neon',0),('ref',1),('round',0)]:
        c=Tape(36)
        F,R,v=emit_nrc(c)
        b=emit(c,R,v,rule,mid)
        print(rule,c.summary())
        test(c,[b],lambda x:[front(x,rule,mid)[-1]])
