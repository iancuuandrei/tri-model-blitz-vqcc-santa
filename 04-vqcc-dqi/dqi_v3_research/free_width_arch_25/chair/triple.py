# SPDX-License-Identifier: Apache-2.0
"""Single, double and triple degree jumps at a fixed 17-clock interface.
No rank-completion address, no input prefix or geometric precondition.
Short modular products and their phase repayments come from max_weave.
"""
from repair import *
from lift import fresh,evaluate
from orientation import eq
from carry17 import make,scale,clear,xorprod
from carry17 import mask,rotate_one
def select_three(s,a,c,j,z,x,up):
    k=len(c)
    if k<3:
        if up:s.release(x)
        return shift.front(s,a,c,j,up,z)
    if not up:
        zero(s,c[0],j)
        zero(s,c[1],z,j)
        zero(s,c[2],x,z);s.cx(z,x);s.cx(x,z)
        rotate_one(s,x,c[1:],False)
        cswap(s,z,a[0],c[0]);cadd(s,j,c[1],c[0])
    else:
        cadd(s,j,c[1],c[0]);cswap(s,z,a[0],c[0])
        rotate_one(s,x,c[1:],True)
        s.cx(x,z);s.cx(z,x);zero(s,c[2],x,z)
        zero(s,c[1],z,j);zero(s,c[0],j)
        s.release(j);s.release(z);s.release(x)
def middle(s,steps,rows,rev):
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
        first3=joint(now,nxt) if i+2<N else None
        def col():
            if nxt is not None:cadd(s,now,steps[i+1][0][0],q)
            if first3 is not None:cadd(s,first3,steps[i+2][0][0],q)
        def interchange():
            for r in rows:
                if rev and last3 is not None:cswap(s,last3,r[k],r[k+1])
                if j is not None:cswap(s,j,r[k-1],r[k])
                if not rev and last3 is not None:cswap(s,last3,r[k],r[k+1])
        def offdiag():
            if j is not None:
                z,done=mask(s,j,steps[i-1][0][1])
                for r in rows:xorprod(s,z,r[k],r[k-1])
                done()
            if last3 is not None:
                z,done=mask(s,last3,steps[i-2][0][1])
                for r in rows:
                    xorprod(s,z,r[k+1],r[k-1])
                    # The second divisor is XC. Its quotient constant is q1+1.
                    cadd(s,last3,r[k],r[k-1])
                done()
        if rev:interchange()
        else:offdiag()
        col()
        iv=make(s,q,False)
        for r in rows:scale(s,q,iv,r[k-1],not rev)
        clear(s,q,iv,False)
        col()
        if rev:offdiag()
        else:interchange()
        drop(last3,p,j);drop(first3,now,nxt)
    for t in sorted(bits):release(t)
def triple(s,w,reverse):
    old=s.hmr_targets.copy(),s.hmr_paid.copy()
    price=Counter();begin=s.t_count()
    rows=[w[36:70:2],w[37:70:2]]
    steps=base.arrange(w)
    bill(s,price,'prepare_both',base.four.initial,w[:36:2],w[1:36:2],False)
    debts={};t=None;shift.HOLD=1
    def visit(i,j,t,up):
        stage(s,steps[i],rows,None,j,t,False,up,reverse,price,False)
    for i,(a,c,pr) in enumerate(steps):
        j,z,x=s.alloc(1),s.alloc(1),s.alloc(1)
        bill(s,price,'front',select_three,a,c,j,z,x,False)
        debts[i]=dict(stop=s.hmr(z))
        visit(i,j,t,False)
        if len(c)>=3:bill(s,price,'rotation',rotate_one,x,a[2:],True)
        debts[i]['triple']=s.hmr(x)
        if i:debts[i]['tag']=s.hmr(t)
        t=j
    bill(s,price,'flags',zero,steps[-1][0][0],t);s.release(t)
    bill(s,price,'diagonal',middle,steps,rows,reverse)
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
def triple_path(t,want,raw=None,roots=0):
    with_scan=raw is not None
    cap=889
    solver=triple
    scanner=scan_short
    n=len(t);regs=[list(range(12*i,12*(i+1))) for i in range(71)]
    s=g.ExactGateSim(pack(t.T),n,cap-852,852)
    before=s.v.copy();parts={}
    def charge(key,op,*args):
        t=s.t_count();result=op(s,*args)
        parts[key]=s.t_count()-t
        return result
    d=regs
    no_scratch(s)
    total_pending=s.hmr_targets.copy(),s.hmr_paid.copy()
    p=order(d)
    charge('inlet',inlet,d,False)
    charge('common',solver,d,False)
    no_scratch(s)
    charge('outlet',outlet,p,False)
    midwire=p[:36]+p[36:][::-1]
    equal(s,midwire,want.T)
    scan_pending=(s.hmr_targets.copy(),s.hmr_paid.copy())
    for i,part in enumerate(total_pending):
        assert all(scan_pending[i][k]==v for k,v in part.items())
    a=s.t_count();mid=s.next_mid;ops=s.ops.copy()
    if with_scan:phase,extra=scanner(s,midwire[:36],midwire[36:],raw,roots,cap-863)
    else:phase,extra=ag.phase_probe(s,852),dict(scan_T=0,scan_masks=0,nonzero_points=0,closures=0)
    parts['scan']=s.t_count()-a
    equal(s,midwire,want.T)
    assert (s.hmr_targets,s.hmr_paid)==scan_pending
    after=s.ops.copy();mid2=s.next_mid
    charge('undo_outlet',outlet,p,True)
    charge('undo_common',solver,d,True)
    assert not hasattr(s,'surviving_stop')
    no_scratch(s)
    charge('undo_inlet',inlet,d,True)
    assert (s.hmr_targets,s.hmr_paid)==total_pending
    assert s.v==before and s.phase==phase
    s.check_clean()
    assert s.hmr_checked_lanes==s.next_mid*n and sum(parts.values())==s.t_count()
    rec=dict(rows=n,peak_Q=s.peak,forward_T=a,return_T=s.t_count()-a-parts['scan'],total_T=s.t_count(),parts=parts,
             HMR_forward=mid,HMR_return=s.next_mid-mid2,pending_at_entry=len(scan_pending[0]),sign_lane_pairs=s.hmr_checked_lanes,
             forward_ops=dict(ops),scan_ops=dict(after-ops),return_ops=dict(s.ops-after),input_sha=sha(t),output_sha=sha(want),
             failed_values=0,failed_phases=0,unclean_scratch=0,**extra)
    print('VERIFIED',n,rec['peak_Q'],rec['total_T'],parts,rec['sign_lane_pairs'],extra['closures'],flush=True)
    return rec







def examples():
    d,p,meta=fresh()
    l=reference16.dw.encode(d,p,Counter());k=reference16.dw.apply(d,l)
    eq(tw.backward(d,k)[0],p)
    for i,(z,want) in enumerate(meta):eq(evaluate(k[:,i],z),want)
    src=np.vstack((d,p)).T.astype(np.uint16);dst=np.vstack((d,k)).T.astype(np.uint16)
    return src,dst
def main():
    src,dst=examples()
    x=triple_path(src,dst)
    print('VERIFIED triple path',x['total_T'],flush=True)
if __name__=='__main__':main()
