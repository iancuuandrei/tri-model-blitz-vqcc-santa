# SPDX-License-Identifier: Apache-2.0
"""Two-sided selector synthesis from the local data, independent of level.
The ordinary E gate is unchanged. Normalization of the word layout, exceptional
steps, compact label routing and the terminal remain unpriced.
"""
from local8 import *
from padded import (wire_layout, finish, unpack, select, process, ranges, make,
                    clear, last, mixed, bitpack, pack, g, CUTS8)
from align import store_row,read_row
from pivot import add,zero,xorprod,payprod
import padded
C=852
def both(s,x,y,t):
    # t ^= [x != 0] [y != 0].
    a=s.alloc(1)
    zero(s,x,a);s.x(a)
    s.cx(a,t);zero(s,y,t,a)
    s.x(a);zero(s,x,a)
    s.release(a)
def erase(s,w,pairs):
    signs=s.hmr(w)
    for a,b in pairs:payprod(s,a,b,signs)
    s.settle(signs)
def products(s,pairs):
    y=s.alloc(12)
    for x,w in pairs:xorprod(s,x,w,y)
    return y
def right(s,a,b):
    # M = b0^2 a2 + b1^2 a0 + b0 (a1 b1 + a0 b2).
    # If the two steps are ordinary, the new degree is k+2.
    f=s.alloc(1)
    both(s,a[0],b[0],f)
    src=[(a[1],b[1]),(a[0],b[2])]
    u=products(s,src)
    z=products(s,[(b[0],u)])
    ag.times_square(s,b[0],a[2],z)
    ag.times_square(s,b[1],a[0],z)
    s.cx(f,C);zero(s,z,C,f)
    ms=s.hmr(z)
    payprod(s,b[0],u,ms)
    ag.times_square(s,b[0],a[2],ms,True)
    ag.times_square(s,b[1],a[0],ms,True)
    s.settle(ms)
    erase(s,u,src)
    both(s,a[0],b[0],f);s.release(f)
def left(s,a,b,e):
    # P = [a e] mod x^3. N=P1^2+P0*P2+P0^2*b0*e0.
    # This never divides at zero. High terms are paid before reusing ports.
    p=products(s,[(a[0],e[0])])
    z=s.alloc(12)
    sqops=ag.square_ops()
    def square_cross(target,paying):
        for x,y in [(a[0],e[1]),(a[1],e[0])]:
            for w in (x,y):s.apply_linear(w,sqops)
            (payprod if paying else xorprod)(s,x,y,target)
            for w in (x,y):s.apply_linear(w,sqops[::-1])
    def tail(target,paying):
        terms=[(a[0],e[2]),(a[1],e[1]),(a[2],e[0])]
        u=products(s,terms)
        (payprod if paying else xorprod)(s,p,u,target)
        erase(s,u,terms)
        terms=[(b[0],e[0])]
        u=products(s,terms)
        ag.times_square(s,p,u,target,paying)
        erase(s,u,terms)
    square_cross(z,False);tail(z,False)
    both(s,p,z,C)
    ms=s.hmr(z)
    # No output bit other than C is read between shedding z and settling.
    square_cross(ms,True);tail(ms,True);s.settle(ms)
    erase(s,p,[(a[0],e[0])])
def flip(z,degree,k,back,prior):
    # The independent inverse-side predicate only sees a genuine final frame.
    # Use a fixed ordering for all input labels. No external bit is read by
    # either predicate besides the target C. The alignment is at word level.
    n=len(z)
    ww,steps=wire_layout()
    layout=list(range(71))
    u=store_row(z,degree,np.zeros(n,bool),k,layout,layout)
    original=sha(u)
    flags=0 if prior is None else bitpack(prior.astype(np.uint16))[0]
    s=g.ExactGateSim(pack(u.T)+[flags],n,36,853)
    a=ww[:1]+ww[1:2*k+1:2];b=ww[2:2*k+1:2]
    if back:right(s,a,b)
    else:left(s,a,b,ww[2*k+1:2*k+5])
    got=unpack(s,[[C]],n)[:,0].astype(bool)
    # The six logical bits can be read back directly from the position of
    # the first nonzero coefficient, even on a previously skipped lane.
    raw,restore=read_row(unpack(s,ww,n),np.zeros(n,bool),k,layout,layout,k)
    eq(raw,z);eq(restore,degree)
    rec=finish(s,n,853)
    rec.update(payload_sha=original,trigger_sha=sha((got if prior is None else prior).astype(np.uint16)))
    if prior is not None:assert not got.any()
    return got,rec
def order(k):
    _,steps=wire_layout()
    a,b,w=steps[k]
    seq=[a[0]]+[item for x,y in zip(a[1:],b) for item in (x,y)]+w
    return [r[0]//12 for r in seq]
def routed(z,lev,k,back,stats):
    n=len(z)
    words,steps=wire_layout()
    sel,opened=flip(z,lev,k+2 if back else k,back,None)
    eq(sel,select(z,lev,k,back))
    if back:process(z,lev,k,k+2,True,stats,~sel)
    init,final=order(k),order(k+2)
    src,dst=(final,init) if back else (init,final)
    u=store_row(z,lev,sel,k,init,src)
    ctrl=bitpack(sel.astype(np.uint16))[0]
    s=g.ExactGateSim(pack(u.T)+[ctrl],n,36,853)
    start=sha(u)
    a,b,e=steps[k];d,q,h=steps[k+1]
    t=make(s,steps[k+2 if back else k][0][0])
    if back:
        t=last(s,d,q,h[:2],t,True)
        t=mixed(s,a,b,e[:4],[],t,True)
    else:
        t=mixed(s,a,b,e[:4],[],t,False)
        t=last(s,d,q,h[:2],t,False)
    clear(s,steps[k if back else k+2][0][0],t)
    y=unpack(s,words,n);assert ctrl==s.v[C]
    flag_out=unpack(s,[[C]],n)[:,0].astype(bool)
    rec=finish(s,n,853)
    assert rec['T']==108+84*k+(1326 if back else 1302)
    after,dg=read_row(y,flag_out,k,init,dst,k if back else k+2)
    eq(u[~sel],y[~sel]);eq(after[~sel],z[~sel]);eq(dg[~sel],lev[~sel])
    assert np.all(dg[sel]==(k if back else k+2))
    rec.update(input_sha=start,output_sha=sha(y),control_sha=sha(sel.astype(np.uint16)),
               active=pop(sel),weighted_active=pop(sel[:102400]),inside_T=rec['T']-108)
    del s,u,y
    for sl,x in ranges(z):
        ok=sel[sl]
        if not ok.any():continue
        d0,q0,e0=ag.decode(x[:2*k+5,ok],k+2 if back else k)
        step=ag.backward if back else ag.forward
        expected=ag.encode(*step(*step(d0,q0,e0,1),1))
        actual=after[sl][ok].T
        eq(actual[:2*k+5],expected)
        eq(actual[2*k+5:],x[2*k+5:,ok])
    z[:]=after;lev[:]=dg
    if not back:
        stats['jump_1']+=2*pop(flag_out)
        process(z,lev,k,k+2,False,stats,~flag_out)
    _,closed=flip(z,lev,k if back else k+2,not back,flag_out)
    assert opened['trigger_sha']==closed['trigger_sha']==rec['control_sha']
    rec.update(open=opened,close=closed)
    return rec
if __name__=='__main__':padded.main(routed,'routed')
