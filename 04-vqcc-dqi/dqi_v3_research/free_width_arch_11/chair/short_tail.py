# SPDX-License-Identifier: Apache-2.0
"""Only q nonzero evaluations for a tail of length q. The missing low product
coefficients are supplied by differences on already changing registers.
Return header and HMR bookkeeping adapted from paired_gates and carry35.
"""
from recycle import *
from fixed13 import filtered
from functools import cache

@cache
def weights(n):
    w=table(n+1)
    mat=[[M.div(k,r) for k in w[r][1:]] for r in range(1,n+1)]
    c0=[0]*n;c1=[0]*n
    for i,line in enumerate(mat,1):
        for j,k in enumerate(line):
            c0[j]^=k;c1[j]^=M.mul(i,k)
    for d in range(n+2):
        test=c0.copy() if d==0 else c1.copy() if d==1 else [0]*n
        for r,line in enumerate(mat,1):
            t=powrow(r,d+1)[-1]
            for j,k in enumerate(line):test[j]^=M.mul(t,k)
        assert test==[int(d==j+2) for j in range(n)]
    return c0,c1,mat

def fanout(s,u,row,idx):
    for t,k in zip(row,weights(len(row))[idx],strict=True):axpy(s,u,t,k)
def f0(s,u,row):fanout(s,u,row,0)
def f1(s,u,row):fanout(s,u,row,1)

def quotient_product(s,z,a,b,src,dst):
    n=len(src);assert len(dst)==n
    for r,line in enumerate(weights(n)[2],1):
        t,done=hold(s,src,powrow(r,n))
        axpy(s,a,z,r);axpy(s,b,z,M.mul(r,r))
        ag.spread(s,z,t,dst,line)
        axpy(s,b,z,M.mul(r,r));axpy(s,a,z,r)
        done()

def low(s,m,x,y,a,b,w,j,Z):
    q=x[0]
    s.cx(Z,q[0])
    u=make(s,q,False)
    def gated(flag,alpha,src,dst):
        t,done=mask(s,flag,alpha)
        xorprod(s,t,src,dst);done()
    def second():
        if m:
            s.x(Z);gated(Z,a,x[1],b);s.x(Z)
    def third():
        if w is None:return
        if m:gated(j,b,x[1],w)
        if m>=2:
            f0(s,w,y[1:]);gated(j,a,x[2],w);f0(s,w,y[1:])
        filtered(s,j,q,u,w,True)
        s.cx(j,w[0])
    scale(s,q,u,a,True);second();scale(s,q,u,b,True);third()
    clear(s,q,u,False)
    s.cx(Z,q[0])


def closing_tail(s,m,x,y,a,b,w,j,Z,ds):
    if not m:return
    # The low word of x is not part of this product. On a pause it is 0.
    # It stores a while the second hidden word is parked on a clean row.
    t=s.alloc(12)
    cswap(s,Z,x[0],a);cswap(s,Z,t,b)
    if w is not None:
        z,finish=mask(s,j,w)
        s.cx(j,z[0]);cswap(s,j,z,b);cswap(s,j,z,a)
    else:z=s.alloc(12)
    def middle():
        # Add X when x0 was zero and a was nonzero. After parking, the
        # latter is tested on x0. Both inactive clocks keep b at zero.
        s.cx(Z,b[0]);zero(s,x[0],b[0],Z)
    def tap():
        if m>=2:f1(s,y[0],y[1:])
        if m>=3 and w is not None:xorprod(s,z,x[3],y[0])
        if m>=2:xorprod(s,a,x[2],y[0])
        if m>=2:f1(s,y[0],y[1:])
        xorprod(s,b,x[1],y[0])
    def tilt():
        # The marker is the actual first cofactor word, never an overwritten bit.
        s.x(Z);zero(s,y[0],b[0],Z);s.x(Z)
    middle()
    tap()
    if m>=2:
        s.pay_z(ds['tau'][0],b[0])
        tilt()
        pay(s,ds['tau'],[b[0]])
    for key,reg in [('z',z),('a',a),('b',b)]:pay(s,ds[key],reg)
    if m>=2:
        quotient_product(s,z,a,b,x[2:],y[1:]);tilt()
    middle()
    if w is not None:
        cswap(s,j,z,a);cswap(s,j,z,b);s.cx(j,z[0]);finish()
    else:s.release(z)
    cswap(s,Z,t,b);cswap(s,Z,x[0],a);s.release(t)


def awaken(s,m,words,debts):
    assert m
    k=s.t_count();ds=debts.pop(m)
    L=2*m+1
    x,y=layout(m);x=[words[i] for i in x];y=[words[i] for i in y]
    a,b=words[L:L+2];c,w=words[L+2:L+4] if m<34 else (None,None)
    j=s.alloc(1);Z=s.alloc(1)
    zero(s,x[0],Z)
    inject_from_flag(s,m,words,Z)
    pay(s,ds['Z'],[Z])
    if w is not None:
        s.x(Z);zero(s,a,j,Z);s.x(Z)
        pay(s,ds['j'],[j]);pay(s,ds['j2'],[j])
        cswap(s,j,a,c);cswap(s,j,b,w)
    low(s,m,x,y,a,b,w,j,Z)
    closing_tail(s,m,x,y,a,b,w,j,Z,ds)
    if w is not None:
        cswap(s,j,b,c);cswap(s,j,a,b)
        debts['j',m]=s.hmr(j)
    else:s.release(j)
    # The restored pair is empty exactly on Z and a=0.
    zero(s,a,x[0][0],Z)
    debts['z',m]=s.hmr(Z)
    return dict(m=m,T=s.t_count()-k)



def undo_short(s,regs,stash):
    return undo(s,regs,stash,step=awaken)

if __name__=='__main__':main(awaken,'short_tail')
