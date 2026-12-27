# SPDX-License-Identifier: Apache-2.0
"""Root and centered odd division. No coefficient or netlist inputs."""
from core import *
import model

def init(c):
    X=list(range(22))
    c.tag('norm')
    f=norm_root.st_norm(c,X)
    c.tag('root')
    root.st_root(c,X,7)
    c.tag('centre')
    root.st_centre(c,X,7)
    return f,X[:15],X[15:]

def div(c,tape,v,t,f,bias=0):
    # Given an explicit top sign and t+10 lower places, align the odd divisor at place t.
    a=[ONE]+v+[ONE]
    u=dict(enumerate(tape))
    signs=[]
    for j in range(18):
        at=t-j
        high=at+10
        s=u[high]; signs.append(s)
        if at>=-f:
            if at<0:
                u[at]=c.alloc()[0]
                if at==-1 and bias:c.x(u[at])
            win=[u[i] for i in range(at,high)]
            row(c,s,a,win)
        else:
            cut=-f-at
            win=[u[i] for i in range(-f,high)]
            if cut==1:
                row(c,s,a[cut:],win,s)
            else:
                # A virtual low add implements MAJ(x,y,x^s) = x ^ ((x^y)&s)
                # directly as the incoming carry. Its low sum y^s is undone by CX.
                x,y=a[cut-2:cut]
                for w in win:c.xor(w,ONE,s)
                c.xor(s,x)
                plus(c,[x]+a[cut:],[y]+win,s)
                c.xor(s,x)
                c.xor(y,s)
                for w in win:c.xor(w,ONE,s)
    signs.append(u[t-8])
    rest=[u[i] for i in range(-f,t-8)]
    assert len(rest) in (1,2)
    start=len(c.ops)
    ms=[c.hmr(w) for w in rest]
    def restore():
        if len(rest)==1:
            w=rest[0]
            c.xor(w,ONE,None if not bias else ONE)
            for cut in range(1,18-t-f):
                s=signs[t+f+cut]
                c.xor(w,a[cut])
                if cut==1:c.cx(s,w)
                else:
                    x,y=a[cut-2:cut]
                    c.xor(w,x)
                    c.xor(y,x);c.ccx(y,s,w);c.xor(y,x)
        else:
            # Rebuild just the low two places, using the retained branch signs.
            for j in range(t+f-1,18):
                off=max(t-j,-f)
                win=rest[off+f:]
                s=signs[j]
                cut=off-t+j
                if cut<2:
                    row(c,s,a[cut:],win,s if cut==1 else None)
                else:
                    x,y=a[cut-2:cut]
                    c.xor(y,x)
                    w=c.and_compute(y,s)
                    c.xor(y,x)
                    c.xor(w,x)
                    row(c,s,a[cut:],win,w)
                    c.xor(w,x)
                    c.xor(y,x);c.and_erase(y,s,w);c.xor(y,x)
        for w,b in zip(rest,ms):c.z(w,b)
    c.install(start,restore)
    c.free_(rest)
    return signs[::-1]

def stages(c,f=4,bias=0):
    F,delta,v=init(c)
    c.tag('div1')
    b=c.alloc()[0]
    c.cx(delta[-1],b)
    D=div(c,delta+[b],v,5,f)
    c.x(D[-1])
    c.tag('div2')
    P=div(c,D,v,8,1,bias)
    c.flip(P[:-1])
    return F,v,P

if __name__=='__main__':
    for w in (36,35):
        for f in (4,5):
            c=Tape(w)
            F,v,P=stages(c,f)
            def vals(x):
                k,q,r,b,p,*rest=model.front(x,f)
                return k,q,p
            print(c.summary(),flush=True)
            test(c,[F,v,P],vals,n=4096)

