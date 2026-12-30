# SPDX-License-Identifier: Apache-2.0
"""Carry one packet and its bit across the two physically controlled steps.
The word layer handles the same nonregular cases, charts and degree code.
"""
from local8 import *
from padded import wire_layout,finish,unpack,g,pack,bitpack,ranges
import padded
from units import row,fallback,core
from routed import order
from pivot import zero,xorprod,add
from align import store_row,read_row
C=852
def predicate(s,x,y,t):
    # The two binary trees are live simultaneously before the final CCX.
    # No nonlinear data gates on the way back.
    bill=s.t_count()
    def nz(w):
        for i in w:s.x(i)
        r=w[0];book=[]
        for i in w[1:]:
            b=s.alloc(1)
            s.ccx(i,r,b)
            book.append((i,r,b));r=b
        s.x(r)
        def done():
            s.x(r)
            for i,j,b in reversed(book):
                m=s.hmr(b);s.pay_cz(m[0],i,j);s.settle(m)
            for i in w:s.x(i)
        return r,done
    a,da=nz(x)
    b,db=nz(y)
    s.ccx(a,b,t)
    db();da()
    assert s.t_count()-bill==23
def change(s,x,b,e,p):
    # From c = nz(x)nz(b), p = c/x to c' = nz(x)nz(e), p' = c'/x
    # or the opposite direction. inv0(0) is zero.
    start=s.t_count()
    f=s.alloc(1)
    zero(s,b,f);zero(s,e,f)
    s.cx(f,C);zero(s,x,C,f)
    s.swap([C],[f])
    y=core.norm_on(s,x,12)
    z=core.norm_on(s,y,6)
    t,finish=core.inverse8(s,z)
    q=core.conjugate(s,y,t)
    basis=g.quad_basis(12)
    for w in (x,p):s.apply_linear(w,basis['to_ops'])
    u,v=x[:6],x[6:]
    add(s,v,u)
    xorprod(s,u,q,p[:6]);xorprod(s,v,q,p[6:])
    add(s,v,u)
    for w in (x,p):s.apply_linear(w,basis['from_ops'])
    core.conjugate(s,y,t,q)
    finish()
    core.norm_off(s,y,z);core.norm_off(s,x,y)
    s.swap([C],[f])
    zero(s,e,f);zero(s,b,f);s.release(f)
    assert s.t_count()-start==123
def bridge(z,lev,k,back,stats):
    n=len(z);words,steps=wire_layout();no=np.zeros(n,bool)
    order0=order(k+2 if back else k)
    u=store_row(z,lev,no,k+2 if back else k,order0,order0)
    s=g.ExactGateSim(pack(u.T)+[0],n,36,853)
    start=sha(u);del u
    first=k+2 if back else k
    last=k if back else k+2
    a,b,e=steps[first]
    predicate(s,a[0],b[0] if back else e[0],C)
    p=core.reciprocal(s,a[0])
    rows={}
    for i in ((k+1,k) if back else (k,k+1)):
        ik=i+int(back);goal=i+int(not back)
        left,right=order(i),order(i+1)
        if i==(k if back else k+1):
            a,b,e=steps[k+1]
            change(s,a[0],b[0],e[0],p)
        sel=unpack(s,[[C]],n)[:,0].astype(bool)
        eq(sel,(lev==ik)&(z[:,2 if back else 2*i+1]!=0))
        eq(unpack(s,[p],n)[:,0],np.where(sel,I[z[:,0]],0))
        if back:
            fallback(z,lev,i,k+2,True,stats,~sel)
            u=store_row(z,lev,sel,i,left,right)
            # Word-level router on inactive branches, no replacement of the
            # active payload or the packet/control. Check the unaffected part.
            eq(unpack(s,words,n)[sel],u[sel])
            s.v[:852]=pack(u.T)
        else:
            u=unpack(s,words,n)
        tick=s.t_count()
        a,b,e=steps[i]
        p=row(s,a,b,e[:2*(k+2-i)],p,back,i==k)
        cost=s.t_count()-tick
        y=unpack(s,words,n)
        flag=unpack(s,[[C]],n)[:,0].astype(bool)
        eq(flag,sel)
        assert s.live==865 and not s.hmr_targets and s.phase==0
        after,dg=read_row(y,flag,i,left,left if back else right,goal)
        eq(y[~sel],u[~sel]);eq(after[~sel],z[~sel]);eq(dg[~sel],lev[~sel])
        assert (dg[sel]==goal).all()
        before_sha=sha(u);del u
        for sl,raw in ranges(z):
            ok=flag[sl]
            if ok.any():
                ref=ag.decode(raw[:2*k+5,ok],ik)
                expected=ag.encode(*(ag.backward if back else ag.forward)(*ref,1))
                eq(after[sl][ok,:2*k+5].T,expected)
                eq(after[sl][ok,2*k+5:].T,raw[2*k+5:,ok])
        z[:]=after;lev[:]=dg
        out_sha=sha(y);del after
        if not back:
            stats['jump_1']+=pop(flag)
            fallback(z,lev,i,k+2,False,stats,~flag)
            new=store_row(z,lev,no,i+1,right,right)
            eq(new[sel],y[sel])
            s.v[:852]=pack(new.T)
            del new
        del y
        eq(unpack(s,[p],n)[:,0],np.where(sel,I[z[:,0]],0))
        rows[i]=dict(control_sha=sha(flag.astype(np.uint16)),before_core=before_sha,after_core=out_sha,
                     active=pop(sel),inside_T=cost)
    a,b,e=steps[last]
    core.reciprocal(s,a[0],p)
    predicate(s,a[0],e[0] if back else b[0],C)
    assert not s.v[C]
    result=sha(unpack(s,words,n))
    rec=finish(s,n,853)
    assert rec['T']==sum(t['inside_T'] for t in rows.values())+273
    rec.update(input_sha=start,output_sha=result,steps=rows,active=rows[k]['active'],
               inside_T=rec['T']-273,selector_T=46,packet_T=104,handoff_T=123)
    if n==103078:
        prev=rec8('units')['VERIFIED']['sites'][str(k)]['piv_'+('b' if back else 'f')]
        for name in ('input_sha','output_sha','inside_T','peak_Q'):assert rec[name]==prev[name]
        for i,r in rows.items():
            for name in r:assert prev['steps'][str(i)][name]==r[name]
    return rec
if __name__=='__main__':padded.main(bridge,'remask')
