# SPDX-License-Identifier: Apache-2.0
"""Leave C in its public positions in the long rows. Express all three
shift choices as short multiplier polynomials. HMR for every shifted adjoint.
"""
from slim import *
from carry17 import powrow,table,hold,payprod
CUT=6

def front(s,a,c,j,z,x,up):
    k=len(c)
    if k<CUT:return select_three(s,a,c,j,z,x,up)
    if not up:
        zero(s,c[0],j)
        zero(s,c[1],z,j)
        zero(s,c[2],x,z);s.cx(z,x);s.cx(x,z)
        cswap(s,z,a[0],c[0]);cadd(s,j,c[1],c[0]);cadd(s,x,c[2],c[0])
    else:
        cadd(s,x,c[2],c[0]);cadd(s,j,c[1],c[0]);cswap(s,z,a[0],c[0])
        s.cx(x,z);s.cx(z,x);zero(s,c[2],x,z)
        zero(s,c[1],z,j);zero(s,c[0],j)
        s.release(j);s.release(z);s.release(x)

def select_next(s,j,x,c):
    # c[1] + j(c[1]+c[2]) + x(c[2]+c[3]).
    y=s.alloc(12);add(s,c[1],y)
    for a,b,h in ((c[1],c[2],j),(c[2],c[3],x)):
        add(s,a,b);cadd(s,h,b,y);add(s,a,b)
    def done():
        d=s.hmr(y)
        mw.refund(s,d,c[1],j,plain=True)
        mw.refund(s,d,c[2],j,x)
        mw.refund(s,d,c[3],x)
        s.settle(d)
    return y,done

def hybrid_head(s,a,c,j,inv,up,t,z,x):
    n = len(c)-1
    dst = a[2:][::-1]
    def outer():
        if n>=2:
            # The stored copy from the preceding shift contributes zero to alpha.
            # When this clock begins the second shift, suppress that copy in
            # the high-coefficient interpolation as well.
            if t is None:shift.fan(s,j,a[0],dst,shift.high_weights(n,n+1))
            else:
                h=s.alloc(1);s.cx(j,h);s.ccx(j,t,h)
                shift.fan(s,h,a[0],dst,shift.high_weights(n,n+1))
                debt=s.hmr(h);s.pay_z(debt[0],j);s.pay_cz(debt[0],j,t);s.settle(debt)
            shift.fan(s,None,a[1],dst,shift.high_weights(n,n))
    def inner():
        if n>=2:
            s.x(j)
            shift.fan(s,j,a[1],dst,shift.high_weights(n,n))
            s.x(j)
    # The last beta has no tail and no following diagonal off-diagonal.
    # Leave this independent word untouched in both traversals.
    if up:
        if n:
            scale(s,c[0],inv,a[1],False)
        inner()
    else:
        outer()
        scale(s,c[0],inv,a[0],True)
        mw.feedback(s,True,t,z,a)
    if n>=2:
        u,done = select_next(s,j,x,c)
        xorprod(s,a[0],u,a[1])
        done()
    elif n==1:
        xorprod(s,a[0],c[1],a[1])
    if up:
        mw.feedback(s,True,t,z,a)
        scale(s,c[0],inv,a[0],False)
        outer()
    else:
        inner()
        if n:
            scale(s,c[0],inv,a[1],True)




def delta_pay(s,z,src,row,powers):
    # The adjoint accumulated the product modulo the interpolation polynomial.
    # Terms above the crop therefore have to be reduced, including X^(m+1).
    m=len(src);d=s.hmr(z)
    for shift_by in powers:
        for i,v in enumerate(src):
            at=i+shift_by
            if at<m:payprod(s,v,row[at],d)
            else:
                y,done=hold(s,row,shift.high_weights(m,at))
                payprod(s,v,y,d);done()
    s.settle(d)

def row_tail(s,c,rows,j,x,transpose):
    src=c[1:][::-1];m=len(src)
    for r in rows:
        h=r[m];low=r[:m]
        if not transpose:
            t,close=mask(s,j,h)
            u,done=mask(s,x,h)
            for pt,weights in enumerate(table(m)):
                a,undo_a=hold(s,src,powrow(pt,m))
                b,undo_b=hold(s,[h,t,u],[1,1^pt,pt^M.mul(pt,pt)])
                ag.spread(s,a,b,low,weights)
                undo_b();undo_a()
            done();close()
        else:
            t=s.alloc(12);u=s.alloc(12)
            for pt,weights in enumerate(table(m)):
                a,undo_a=hold(s,src,powrow(pt,m))
                b,undo_b=hold(s,low,weights)
                ag.spread(s,a,b,[h,t,u],[1,1^pt,pt^M.mul(pt,pt)])
                undo_b();undo_a()
            cadd(s,j,t,h);cadd(s,x,u,h)
            delta_pay(s,u,src,low,(1,2))
            delta_pay(s,t,src,low,(0,1))

def den_product(s,a,c,j,x):
    # Multiplication by (beta+alpha X)*L.  The parity sums of the
    # resulting four coefficients are beta,alpha, swapped only at shift 1.
    alpha,beta=a[:2]
    def exchange():
        s.cx(x,j);cswap(s,j,alpha,beta);s.cx(x,j)
    exchange()
    q2,restore2=mask(s,j,beta)
    q3,restore3=mask(s,x,alpha)
    dst=a[2:][::-1];src=c[1:][::-1]
    m=len(dst)
    for pt,weights in enumerate(table(m)):
        u,undo=hold(s,src,powrow(pt,m))
        e=M.mul(pt,pt)^1
        v,done=hold(s,[beta,alpha,q2,q3],[1,pt,e,M.mul(pt,e)])
        ag.spread(s,u,v,dst,weights)
        done();undo()
    restore3();restore2()
    exchange()

def hybrid_step(s,step,rows,j,t,up,rev,price,z,x):
    a,c,prev=step;m=len(c)-1
    def tail():
        if up:bill(s,price,'out_control',mw.end_step,a,c,prev,j,t,True,True)
        bill(s,price,'den_tail',den_product,a,c,j,x)
        if not up:bill(s,price,'out_control',mw.end_step,a,c,prev,j,t,False,True)
    if up:
        tail()
        bill(s,price,'payload',row_tail,c,rows,j,x,up!=rev)
    u=make(s,c[0],False)
    if up:bill(s,price,'den_head',hybrid_head,a,c,j,u,True,t,z,x)
    def heads(s):
        for r in rows:
            if not up:shift.fan(s,j,r[m],r[:m],shift.high_weights(m,m),up!=rev)
            scale(s,c[0],u,r[m],not rev)
            if up:shift.fan(s,j,r[m],r[:m],shift.high_weights(m,m),up!=rev)
    bill(s,price,'payload',heads)
    if not up:bill(s,price,'den_head',hybrid_head,a,c,j,u,False,t,z,x)
    clear(s,c[0],u,False)
    price['reciprocal']+=102
    if not up:
        bill(s,price,'payload',row_tail,c,rows,j,x,up!=rev)
        tail()

def hybrid_middle(s,steps,rows,rev):
    # The leading coefficients are now (a), (0,a), or (0,0,a).
    # Decode just a sliding window from the physical tape.
    bits={}
    def joint(a,b):
        if a is None or b is None:return None
        r=s.alloc(1);s.ccx(a,b,r)
        return r
    def drop(x,a,b):
        if x is None:return
        m=s.hmr(x);s.pay_cz(m[0],a,b);s.settle(m)
    for i in (range(16,-1,-1) if rev else range(17)):
        k=N-i;q=steps[i][0][0]
        need=set(range(max(0,i-2),min(N,i+2)))
        def release(t):
            r=bits.pop(t)
            zero(s,steps[t][0][0],r);s.release(r)
        for t in sorted(set(bits)-need):release(t)
        for t in sorted(need-set(bits)):
            r=s.alloc(1);zero(s,steps[t][0][0],r);bits[t]=r
        p,j,now,nxt=[bits.get(t) for t in (i-2,i-1,i,i+1)]
        last3=joint(p,j)
        def col():
            first3=joint(now,nxt) if i+2<N else None
            if nxt is not None:cadd(s,now,steps[i+1][0][0],q)
            if first3 is not None:cadd(s,first3,steps[i+2][0][0],q)
            drop(first3,now,nxt)
        def interchange():
            for r in rows:
                if rev and last3 is not None:cswap(s,last3,r[k],r[k+1])
                if j is not None:cswap(s,j,r[k-1],r[k])
                if not rev and last3 is not None:cswap(s,last3,r[k],r[k+1])
        def offdiag():
            if j is not None:
                if last3 is not None and k+2<CUT:s.cx(last3,steps[i-1][0][1][0])
                z,done=mask(s,j,steps[i-1][0][1])
                for r in rows:xorprod(s,z,r[k],r[k-1])
                done()
                if last3 is not None and k+2<CUT:s.cx(last3,steps[i-1][0][1][0])
            if last3 is not None:
                z,done=mask(s,last3,steps[i-2][0][1])
                for r in rows:
                    xorprod(s,z,r[k+1],r[k-1])
                done()
        if rev:interchange()
        else:offdiag()
        drop(last3,p,j)
        col()
        iv=make(s,q,False)
        for r in rows:scale(s,q,iv,r[k-1],not rev)
        clear(s,q,iv,False)
        col()
        last3=joint(p,j)
        if rev:offdiag()
        else:interchange()
        drop(last3,p,j)
    for t in sorted(bits):release(t)


def hybrid(s,w,reverse):
    old=s.hmr_targets.copy(),s.hmr_paid.copy()
    price=Counter();begin=s.t_count()
    rows=[w[36:70:2],w[37:70:2]]
    steps=base.arrange(w)
    bill(s,price,'prepare_both',base.four.initial,w[:36:2],w[1:36:2],False)
    debts={};t=None;shift.HOLD=1
    def visit(i,j,t,up):
        if len(steps[i][1])<CUT:tight_step(s,steps[i],rows,j,t,up,reverse,price,z)
        else:hybrid_step(s,steps[i],rows,j,t,up,reverse,price,z,x)
    for i,(a,c,pr) in enumerate(steps):
        j,z,x=s.alloc(1),s.alloc(1),s.alloc(1)
        bill(s,price,'front',front,a,c,j,z,x,False)
        visit(i,j,t,False)
        debts[i]=dict(stop=s.hmr(z))
        if 3<=len(c)<CUT:bill(s,price,'rotation',rotate_one,x,a[2:],True)
        debts[i]['triple']=s.hmr(x)
        if i:debts[i]['tag']=s.hmr(t)
        t=j
    bill(s,price,'flags',zero,steps[-1][0][0],t);s.release(t)
    bill(s,price,'diagonal',hybrid_middle,steps,rows,reverse)
    j=s.alloc(1);bill(s,price,'flags',zero,steps[-1][0][0],j)
    z=s.alloc(1);s.cx(j,z);x=s.alloc(1)
    for i in range(16,-1,-1):
        a,c,pr=steps[i];note=debts.pop(i)
        if i:
            t=s.alloc(1);bill(s,price,'flags',zero,pr[0],t)
            base.settle_mask(s,note.pop('tag'),[t])
        else:t=None
        base.settle_mask(s,note.pop('stop'),[z])
        base.settle_mask(s,note.pop('triple'),[x])
        assert not note
        if 3<=len(c)<CUT:bill(s,price,'rotation',rotate_one,x,a[2:],False)
        visit(i,j,t,True)
        zp=xp=None
        if i:
            # Backward local recursion. A stop has an all-one suffix.
            # A triple has a run 110. A double has a run 10.
            zp=s.alloc(1);xp=s.alloc(1)
            s.ccx(t,z,zp);s.ccx(t,j,xp);s.cx(zp,xp);price['flags']+=2
        bill(s,price,'front',front,a,c,j,z,x,True)
        j,z,x=t,zp,xp
    assert not debts and s.live==852
    bill(s,price,'prepare_both',base.four.initial,w[:36:2],w[1:36:2],True)
    assert sum(price.values())==s.t_count()-begin
    assert old==(s.hmr_targets,s.hmr_paid)
    return dict(price)


if __name__=='__main__':check(hybrid,'hybrid')
