# SPDX-License-Identifier: Apache-2.0
"""Share the reciprocal between the polynomial and both payloads.
The auxiliary and external HMR contracts equal dual_solver17.
"""
from dual_solver17 import *
from paired_gates import add_polynomial
def den_tail(s,m,x,y,a,b,w,j,Z,back):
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
        tilt();add_polynomial(s,z,a,b,x[2:],y[1:]);tilt()
    if not back:tap()
    middle()
    if w is not None:
        cswap(s,j,z,a);cswap(s,j,z,b);s.cx(j,z[0]);finish()
    else:s.release(z)
    cswap(s,Z,t,b);cswap(s,Z,x[0],a);s.release(t)

def den_low(s,m,x,a,b,w,j,Z,back,u):
    q=x[0]
    def gated(flag,alpha,src,dst):
        t,done=mask(s,flag,alpha)
        xorprod(s,t,src,dst);done()
    def second():
        if m:
            s.x(Z);gated(Z,a,x[1],b);s.x(Z)
    def third():
        if w is None:return
        if not back:
            s.cx(j,w[0])
            filtered(s,j,q,u,w,False)
        if m:gated(j,b,x[1],w)
        if m>=2:gated(j,a,x[2],w)
        if back:
            filtered(s,j,q,u,w,True)
            s.cx(j,w[0])
    if not back:
        third();scale(s,q,u,b,False);second();scale(s,q,u,a,False)
    else:
        scale(s,q,u,a,True);second();scale(s,q,u,b,True);third()

def row_heads(s,n,x,rows,j,Z,trans,undo,inv):
    # M^-1 or M^T on descent. M^-T or M on ascent.
    q=x[0]
    for r in rows:
        L,H=vector_parts(n,r)
        def lo():scale(s,q,inv,L,undo)
        def hi():
            if H is not None:filtered(s,j,q,inv,H,undo)
        def mix():
            if n>=2 and H is not None:
                if trans:gated(s,j,L,x[1],H)
                else:gated(s,j,H,x[1],L)
        if trans==undo:lo();mix();hi()
        else:hi();mix();lo()


def stage(s,w,n,desc,reverse):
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
            terminal(t);cswap(s,t,a,x[0]);s.cx(t,Z);common(t)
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
        if not desc:bill('low',den_low,s,i,x,a,b,z,j,Z,False,u)
        start=s.t_count()
        clear(s,x[0],u,False);s.cx(Z,x[0][0])
        price['inverse']+=s.t_count()-start
    if desc:
        bill('flags',top);bill('swaps',high_change)
        combined()
        bill('rhs_rows',shear,s,n,x,rows,j,Z,reverse)
        bill('tail',den_tail,s,i,x,y,a,b,z,j,Z,True)
        bill('swaps',low_change);bill('flags',bottom)
    else:
        bill('flags',bottom);bill('swaps',low_change)
        bill('tail',den_tail,s,i,x,y,a,b,z,j,Z,False)
        bill('rhs_diag',diagonal,s,n,a,b,rows,j,Z,reverse)
        bill('rhs_rows',shear,s,n,x,rows,j,Z,not reverse)
        combined()
        bill('swaps',high_change);bill('flags',top)
    s.release(j);s.release(Z)
    assert s.live==852 and len(s.hmr_targets)==pending_before
    return price

def solve_gates(s,w,reverse):
    external=(s.hmr_targets.copy(),s.hmr_paid.copy())
    charges=Counter();start=s.t_count()
    reduce_initial(s,w,False)
    a=s.t_count()
    for n in range(17,0,-1):charges.update(stage(s,w,n,True,reverse))
    for n in range(1,18):charges.update(stage(s,w,n,False,reverse))
    b=s.t_count()
    reduce_initial(s,w,True)
    charges['prepare_both']=a-start+s.t_count()-b
    assert sum(charges.values())==s.t_count()-start
    assert (s.hmr_targets,s.hmr_paid)==external
    return dict(charges)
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
    finish10('shared17',dict(cohorts=c,physical=ans,local_drop_T=diff,
           scope='Common solve only, both directions, unit and double reductions, arbitrary terminal monomial.'),
           dict(build=False,net_saving=None,new_score=None,missing=['long gaps','tape production','global qualification']))
if __name__=='__main__':main()
