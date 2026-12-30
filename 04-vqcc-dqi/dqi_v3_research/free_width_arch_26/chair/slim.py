# SPDX-License-Identifier: Apache-2.0
"""Single, double and triple blocks. Remove conditional tail-head restores by
carrying the leading pivot over successive shifts, including the second zero.
Reuses R25 triple.py and R11/max_weave. No sample-dependent choice of wires.
"""
from pathlib import Path
import sys
ROOT26=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT26.parent/'free_width_arch_25'/'chair'))
from triple import *
from patterns import histories,gate_test
from three_scan import all_path
from functools import partial
from carry17 import add
import json
def finish26(tag,data,deferred):
    if '--fast' in sys.argv:return
    q=ROOT26/'receipts'/(tag+'.json')
    doc=dict(VERIFIED=data,PROJECTED=dict(build=False,net_saving=None,new_score=None,
        full_T=None,full_Q=None,official_run=False,upload=False,missing=deferred))
    if '--replay' in sys.argv:assert json.loads(q.read_text('utf-8-sig'))==json.loads(json.dumps(doc))
    else:q.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('VERIFIED',tag,checksum(q),flush=True)
def head_den(s,a,c,j,inv,up,t,z):
    carry=True;delayed=False
    n = len(c)-1
    dst = a[2:][::-1]
    def outer():
        if not delayed and n>=2:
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
        if not delayed and n>=2:
            s.x(j)
            shift.fan(s,j,a[1],dst,shift.high_weights(n,n))
            s.x(j)
    # The last beta has no tail and no following diagonal off-diagonal.
    # Leave this independent word untouched in both traversals.
    if up:
        if n or not carry:
            scale(s,c[0],inv,a[1],False)
        inner()
    else:
        outer()
        scale(s,c[0],inv,a[0],True)
        mw.feedback(s,carry,t,z,a)
    if n>=2:
        u,done = shift.selected(s,j,c[1],c[2])
        xorprod(s,a[0],u,a[1])
        done()
    elif n==1:
        xorprod(s,a[0],c[1],a[1])
    if up:
        mw.feedback(s,carry,t,z,a)
        scale(s,c[0],inv,a[0],False)
        outer()
    else:
        inner()
        if n or not carry:
            scale(s,c[0],inv,a[1],True)



def tight_step(s,step,rows,j,t,up,rev,price,z):
    m=None;carry=True;delayed=False
    a,c,prev = step
    assert m is None or len(c) >= m+2
    def tail():
        if delayed:
            bill(s,price,'lag_head',head_end,a,c,j,up,carry)
        else:
            if up:
                bill(s,price,'out_control',mw.end_step,a,c,prev,j,t,True,carry)
            bill(s,price,'den_tail',shift.short_tail,a,c,j,t,False)
            if not up:
                bill(s,price,'out_control',mw.end_step,a,c,prev,j,t,False,carry)
    if up:
        tail()
    u = make(s,c[0],False)
    if up:
        bill(s,price,'den_head',head_den,a,c,j,u,True,t,z)
    if m is None:
        bill(s,price,'payload',mw.separate_payload,c,rows,j,u,up,rev)
    else:
        bill(s,price,'head_payload',head_payload,c,rows,j,m,u,up,rev)
    if not up:
        bill(s,price,'den_head',head_den,a,c,j,u,False,t,z)
    clear(s,c[0],u,False)
    price['reciprocal'] += 102
    if not up:
        tail()



def tight_middle(s,steps,rows,rev):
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
                if last3 is not None:s.cx(last3,steps[i-1][0][1][0])
                z,done=mask(s,j,steps[i-1][0][1])
                for r in rows:xorprod(s,z,r[k],r[k-1])
                done()
                if last3 is not None:s.cx(last3,steps[i-1][0][1][0])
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

def slim(s,w,reverse):
    old=s.hmr_targets.copy(),s.hmr_paid.copy()
    price=Counter();begin=s.t_count()
    rows=[w[36:70:2],w[37:70:2]]
    steps=base.arrange(w)
    bill(s,price,'prepare_both',base.four.initial,w[:36:2],w[1:36:2],False)
    debts={};t=None;shift.HOLD=1
    def visit(i,j,t,up):
        tight_step(s,steps[i],rows,j,t,up,reverse,price,z)
    for i,(a,c,pr) in enumerate(steps):
        j,z,x=s.alloc(1),s.alloc(1),s.alloc(1)
        bill(s,price,'front',select_three,a,c,j,z,x,False)
        visit(i,j,t,False)
        debts[i]=dict(stop=s.hmr(z))
        if len(c)>=3:bill(s,price,'rotation',rotate_one,x,a[2:],True)
        debts[i]['triple']=s.hmr(x)
        if i:debts[i]['tag']=s.hmr(t)
        t=j
    bill(s,price,'flags',zero,steps[-1][0][0],t);s.release(t)
    bill(s,price,'diagonal',tight_middle,steps,rows,reverse)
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
        if len(c)>=3:bill(s,price,'rotation',rotate_one,x,a[2:],False)
        visit(i,j,t,True)
        zp=xp=None
        if i:
            # Backward local recursion. A stop has an all-one suffix.
            # A triple has a run 110. A double has a run 10.
            zp=s.alloc(1);xp=s.alloc(1)
            s.ccx(t,z,zp);s.ccx(t,j,xp);s.cx(zp,xp);price['flags']+=2
        bill(s,price,'front',select_three,a,c,j,z,x,True)
        j,z,x=t,zp,xp
    assert not debts and s.live==852
    bill(s,price,'prepare_both',base.four.initial,w[:36:2],w[1:36:2],True)
    assert sum(price.values())==s.t_count()-begin
    assert old==(s.hmr_targets,s.hmr_paid)
    return dict(price)

def check(solver=slim,tag='slim'):
    q='--fast' in sys.argv
    out=[]
    for kind in ([2] if q else (0,1,2)):
        x,y,h=histories(kind)
        if q:
            ix=np.r_[np.arange(0,len(x),37),len(x)-1]
            x,y=x[ix],y[ix]
        print('VERIFIED generated',len(x),h,flush=True)
        a=gate_test(x,y,solver)
        print('VERIFIED',kind,a['sign_lane_pairs'],flush=True)
        out.append(dict(physical=a,histories=h))
    finish26(tag,dict(families=out),['Other degrees, global preparation, inverse and qualification'])
if __name__=='__main__':check()
