# SPDX-License-Identifier: Apache-2.0
"""Combine the entire upper interpolation at each restoring solver clock.
After the middle phase, the companion descent reconstructs the measured data.
"""
from shared17 import *
import shared17 as original
from carry35 import pay

def once(s,m,x,y,a,b,c,w,j,Z,debt):
    # Polynomial restore. The low two values were already oriented for J.
    # A stop has top scalar x[0] and a=b=0. Exchange the scalar first.
    t=s.alloc(1);zero(s,a+b,t)
    cswap(s,t,a,x[0]);s.cx(t,Z)
    debt['stop']=s.hmr(t)
    z=s.alloc(12)
    if w is not None:
        # a,b,c,w,z -> beta,gamma+1,0,0,alpha on a double jump.
        cswap(s,j,w,z);cswap(s,j,z,b);cswap(s,j,z,a)
        s.cx(j,b[0])
        debt['j']=s.hmr(j)
    else:s.release(j)
    h2=s.alloc(12)
    # Set the degree-two coefficient to 1 precisely on the completion tick.
    s.cx(Z,h2[0])
    if m>=2:
        tau=s.alloc(1)
        s.x(Z);zero(s,y[0],tau,Z);s.x(Z)
        s.cx(tau,b[0])
        # Only the coefficients of degree >=4 use the carried lift.
        for src,dst in [(x[0],h2),(x[1],y[0])]:
            for i,l in zip(src,dst):s.ccx(tau,i,l)
        debt['tau']=s.hmr(tau)
    h1=s.alloc(12)
    cswap(s,Z,a,h1);cswap(s,Z,b,h2)
    debt['Z']=s.hmr(Z)
    cost0=s.t_count()
    out=[h1,h2]+y
    # Degree 0 of (z+aX+bX²)F is zero except on a jump. Its destination
    # c is clean on that branch. It cancels exactly on the ordinary branch.
    if c is not None:out=[c]+out
    mat=table(m+3)
    for t in range(int(c is None),m+3):
        value,restore=hold(s,x,powrow(t,m+1))
        axpy(s,a,z,t);axpy(s,b,z,M.mul(t,t))
        ag.spread(s,z,value,out,mat[t][int(c is None):])
        axpy(s,b,z,M.mul(t,t));axpy(s,a,z,t)
        restore()
    count=s.t_count()-cost0
    assert count==42*(m+3-int(c is None))
    debt['a']=s.hmr(a,release=False);debt['b']=s.hmr(b,release=False)
    s.swap(a,h1);s.swap(b,h2);s.release(h1);s.release(h2)
    if c is not None:
        j=s.alloc(1);s.x(j);zero(s,z,j)
        cswap(s,j,a,w)
        debt['j2']=s.hmr(j)
    debt['z']=s.hmr(z)

def pay_tail(s,m,x,y,a,b,w,j,Z,back,debt):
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
        # Z is set only between two halves of a jump, never on a stop.
        s.cx(Z,b[0])
    def tap():
        if m>=3 and w is not None:xorprod(s,z,x[3],y[0])
        if m>=2:xorprod(s,a,x[2],y[0])
        xorprod(s,b,x[1],y[0])
    def tilt():
        # The marker is the actual first cofactor word, never an overwritten bit.
        zero(s,y[0],b[0])
    middle()
    if back:tap()
    if m>=2:
        if debt is not None:s.pay_z(debt['tau'][0],b[0])
        tilt()
        if debt is not None:pay(s,debt['tau'],[b[0]])
    if debt is not None:
        for name,value in [('z',z),('a',a),('b',b)]:pay(s,debt[name],value)
    if m>=2:
        add_polynomial(s,z,a,b,x[2:],y[1:]);tilt()
    if not back:tap()
    middle()
    if w is not None:
        cswap(s,j,z,a);cswap(s,j,z,b);s.cx(j,z[0]);finish()
    else:s.release(z)
    cswap(s,Z,t,b);cswap(s,Z,x[0],a);s.release(t)

def stage2(s,w,n,desc,reverse):
    if n==1:return original.stage(s,w,n,desc,reverse)
    later=(not desc and not reverse)
    paying=(desc and reverse)
    debt=s.central_debts.pop(n) if paying else None
    pending_before=len(s.hmr_targets)
    i=n-1;wire=denom_slots(w)
    U,V=pg.layout(i);x=[wire[k] for k in U];y=[wire[k] for k in V]
    a,b=wire[2*i+1:2*i+3]
    c,z=wire[2*i+3:2*i+5] if n<17 else (None,None)
    rows=[w[36:70:2],w[37:70:2]]
    j=s.alloc(1);Z=s.alloc(1);price=Counter()
    def bill(k,*args):
        fun=args[0];u=s.t_count();fun(*args[1:]);price[k]+=s.t_count()-u
    def top():
        # If both Q0 and Q1+D2 vanish, this is the terminal X^n monomial.
        def terminal(t):
            if i:
                add(s,y[0],x[1]);zero(s,x[1],t,Z);add(s,y[0],x[1])
            else:s.cx(Z,t)
        def common(t):
            s.cx(j,t);zero(s,a,t)
        t=s.alloc(1)
        if desc:
            zero(s,a,j);zero(s,x[0],Z)
            terminal(t)
            if paying:
                pay(s,debt['Z'],[Z]);pay(s,debt['stop'],[t])
                if c is not None:
                    pay(s,debt['j'],[j]);pay(s,debt['j2'],[j])
                # On a stop the forward formula used Z=1, whereas the
                # opposite tilt is one. Correct precisely that difference.
                s.pay_z(debt['tau' if i>=2 else 'b'][0],t)
            cswap(s,t,a,x[0]);s.cx(t,Z);common(t)
        else:
            common(t);s.cx(t,Z);cswap(s,t,a,x[0]);terminal(t)
            zero(s,x[0],Z);zero(s,a,j)
        s.release(t)
    def high_change():
        if c is not None:cswap(s,j,a,c);cswap(s,j,b,z)
    def low_change():
        if c is not None:
            if desc:cswap(s,j,b,c)
            cswap(s,j,a,b)
            if not desc:cswap(s,j,b,c)
    def bottom():
        zero(s,x[0],Z)
        if c is not None:zero(s,a,j);zero(s,a+b,j)
    def combined():
        start=s.t_count();s.cx(Z,x[0][0]);u=make(s,x[0],False)
        price['inverse']+=s.t_count()-start
        if desc:bill('low',den_low,s,i,x,a,b,z,j,Z,True,u)
        bill('rhs_heads',row_heads,s,n,x,rows,j,Z,reverse if desc else not reverse,not reverse,u)
        if not desc and not later:bill('low',den_low,s,i,x,a,b,z,j,Z,False,u)
        start=s.t_count()
        clear(s,x[0],u,False);s.cx(Z,x[0][0])
        price['inverse']+=s.t_count()-start
    if desc:
        bill('flags',top);bill('swaps',high_change)
        combined()
        bill('rhs_rows',shear,s,n,x,rows,j,Z,reverse)
        bill('tail',pay_tail,s,i,x,y,a,b,z,j,Z,True,debt)
        bill('swaps',low_change)
        s.travel[n]=(s.hmr(j),s.hmr(Z))
    else:
        bill('flags',bottom)
        mj,mz=s.travel.pop(n)
        pay(s,mj,[j]);pay(s,mz,[Z])
        bill('swaps',low_change)
        if not later:bill('tail',den_tail,s,i,x,y,a,b,z,j,Z,False)
        bill('rhs_diag',diagonal,s,n,a,b,rows,j,Z,reverse)
        bill('rhs_rows',shear,s,n,x,rows,j,Z,not reverse)
        combined()
        if later:
            s.central_debts[n]={}
            bill('one_restore',once,s,i,x,y,a,b,c,z,j,Z,s.central_debts[n])
        else:
            bill('swaps',high_change);bill('flags',top)
            s.release(j);s.release(Z)
    assert s.live==852
    return price

def solve_gates(s,w,reverse):
    if not reverse:
        s.previous=(s.hmr_targets.copy(),s.hmr_paid.copy())
        s.central_debts={};s.travel={}
    assert not s.travel
    charges=Counter();start=s.t_count()
    reduce_initial(s,w,False)
    a=s.t_count()
    for n in range(17,0,-1):charges.update(stage2(s,w,n,True,reverse))
    for n in range(1,18):charges.update(stage2(s,w,n,False,reverse))
    b=s.t_count()
    reduce_initial(s,w,True)
    charges['prepare_both']=a-start+s.t_count()-b
    assert sum(charges.values())==s.t_count()-start
    assert not s.travel
    if reverse:
        assert not s.central_debts and (s.hmr_targets,s.hmr_paid)==s.previous
    else:
        assert len(s.central_debts)==16
        assert len(s.hmr_targets)==len(s.previous[0])+sum(len(m) for a in s.central_debts.values() for m in a.values())
    return dict(charges)
def gate_test(src,tgt,solver=solve_gates):
    n=len(src);w=[list(range(12*i,12*(i+1))) for i in range(71)]
    s=g.ExactGateSim(pack(src.T),n,37,852)
    before=s.v.copy()
    f=solver(s,w,False);pending=len(s.hmr_targets)
    assert s.live==852 and all(not s.v[k] for k in s.spare)
    equal(s,order(w),tgt.T)
    mid=s.next_mid;ops=s.ops.copy();a=s.t_count()
    phase=ag.phase_probe(s,852);after=s.ops.copy()
    b=solver(s,w,True)
    rec=ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    rec.update(pending_at_phase=pending,forward_ledger=f,return_ledger=b,input_sha=sha(src),output_sha=sha(tgt))
    print('VERIFIED',n,rec['peak_Q'],a,rec['return_T'],rec['sign_lane_pairs'],f,b,flush=True)
    return rec
def main():
    check7();quick='--fast' in sys.argv
    x,y,c=inputs(quick)
    ans=gate_test(x,y,solve_gates)
    if quick:return
    base=read(ROOT10/'receipts'/'common.json')['VERIFIED']
    assert base['cohorts']==json.loads(json.dumps(c))
    for k in ('rows','input_sha','output_sha'):assert ans[k]==base['physical'][k]
    diff=sum(base['physical'][k]-ans[k] for k in ('forward_T','return_T'))
    print('VERIFIED same ports',diff,flush=True)
    finish10('unwind17',dict(cohorts=c,physical=ans,local_drop_T=diff,
           scope='Common solve only, both directions, unit and double reductions, arbitrary terminal monomial.'),
           dict(build=False,net_saving=None,new_score=None,missing=['long gaps','tape production','global qualification']))
if __name__=='__main__':main()
