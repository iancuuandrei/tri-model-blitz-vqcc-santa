# SPDX-License-Identifier: Apache-2.0
"""A complete fixed clock dual solve for ordinary and two-degree reductions.
All controls are reconstructed. No prefix, end degree, or gap is an input.
"""
from pathlib import Path
import sys
ROOT10=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT10.parent/'free_width_arch_09'/'chair'))
from dual35 import *
import dual35 as dw
import dual_frame35 as df
import paired_gates as pg
from pair import cadd
from functools import cache

def finish10(k,v,p):
    assert p['net_saving'] is None and not p['build']
    if '--fast' in sys.argv:return
    q=ROOT10/'receipts'/(k+'.json')
    doc=dict(VERIFIED=v,PROJECTED=p)
    if '--replay' in sys.argv:assert read(q)==json.loads(json.dumps(doc))
    else:q.write_text(json.dumps(doc,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print('VERIFIED',k,digest(q),flush=True)

def eligible(B,C):
    # This never controls the wires. Check the admitted set before testing.
    N=B.shape[1];ok=np.ones(N,bool);jumps=np.zeros(N,np.int32);stops=np.zeros(N,np.int32)
    def step(b,c,i):
        n=len(c)
        if not n:return
        for d,k in groups(degree(c)):
            j=i[k]
            if d<0:
                assert not b[:-1,k].any()
                stops[j]=n;continue
            if n-d>2:ok[j]=False;continue
            if n-d==2:jumps[j]+=1
            r=c[:d+1,k]
            step(r,rem(b[:,k],r),j)
    step(B,C,np.arange(N))
    return ok,jumps,stops

def inputs(quick,combine=False):
    r,p=dw.data()
    path=R9/'tmp'/'dual35-u16.bin'
    assert digest(path)==read(R9/'receipts'/'dual35.json')['VERIFIED']['fixture_sha256']
    h=np.memmap(path,dtype='<u2',mode='r',shape=(103078,35))
    tt=[];yy=[];report={};start=0
    for name,length in (('historical',14),('directed',664),('weighted',102400)):
        count=passed=jumps=0;ss=Counter()
        L=1024 if quick and name=='weighted' else length
        for pos in range(start,start+L,2048):
            sl=slice(pos,min(pos+2048,start+L));z=r[sl];pp=p[sl]
            d=ref.sqrt_table[z[:,:36].T];a=d[::2];b=d[1::2]
            w=ref.sqrt_table[pp.T]
            w[:34:2]=rem(w[::2],b);w[34]=mul(w[34],I[b[17]])
            ok,j,stops=eligible(b,rem(a,b))
            if combine:
                x=np.hstack((z[:,:36],pp));y=np.hstack((z[:,:36],z[:,71:]))
            else:
                x=np.vstack((d,w)).T;y=np.vstack((d,h[sl].T)).T
            tt.append(x[ok].astype(np.uint16));yy.append(y[ok].astype(np.uint16))
            count+=len(ok);passed+=pop(ok);jumps+=int(j[ok].sum());ss.update(map(int,stops[ok]))
        report[name]=dict(rows=count,linked=passed,excluded=count-passed,doubles=jumps,stops=dict(ss))
        start+=length
    if not quick:
        assert report['weighted']['linked']==102400 and report['weighted']['doubles']==356
        assert report['historical']['linked']==14
    return np.vstack(tt),np.vstack(yy),report

def order(w):
    # The upper solver consumes U,V in ascending order. The dual output uses
    # their opposite parity order, beta first, alpha second.
    return w[:36]+[w[36+(i^1)] for i in range(34)]+[w[-1]]
def denom_slots(w):
    i,j=pg.layout(17)
    wire=[None]*35
    for k,v in zip(i+j,w[1:36:2][::-1]+w[:34:2][::-1],strict=True):wire[k]=v
    return wire
def reduce_initial(s,w,back):
    # Normalize the leading coefficient of A by B17, then A += gamma B.
    a=w[:36:2];b=w[1:36:2]
    inv=make(s,b[17],False)
    def fix():
        for i,j in zip(a[:17],b[:17]):xorprod(s,a[17],j,i)
    def tilt():
        t=s.alloc(1);zero(s,a[16],t)
        for src,dst in zip(b[:16],a[:16]):cadd(s,t,src,dst)
        zero(s,a[16],t);s.release(t)
    if back:
        tilt();fix();scale(s,b[17],inv,a[17],False)
    else:
        scale(s,b[17],inv,a[17],True);fix();tilt()
    clear(s,b[17],inv,False)

def gated(s,k,a,x,y):
    v,done=mask(s,k,a);xorprod(s,v,x,y);done()
def vector_parts(n,r):
    return r[n-1],r[n] if n<17 else None

def shear(s,n,x,rows,j,Z,trans):
    if n==1:return
    # C is in descending order, of declared length n. Each row tail is
    # interpreted in descending order only inside this interpolation.
    for r in rows:
        L,H=vector_parts(n,r);low=r[:n-1][::-1]
        if not trans:
            s.x(Z);v,finish=mask(s,Z,L)
            if H is not None:
                z,done=mask(s,j,H)
                scatter(s,z,v,x[1:],low,0);done()
            else:
                for c,d in zip(x[1:],low):xorprod(s,c,v,d)
            finish();s.x(Z)
        else:
            d=s.alloc(12);a=s.alloc(12)
            if H is not None:
                mat=table(n)
                for k in range(n):
                    t,close=hold(s,x[1:],powrow(k,n-1))
                    u,end=hold(s,low,mat[k][1:])
                    ag.spread(s,t,u,[a,d],[k,1])
                    end();close()
            else:
                for c,q in zip(x[1:],low):xorprod(s,c,q,a)
            s.x(Z);cadd(s,Z,a,L);s.x(Z)
            if H is not None:cadd(s,j,d,H)
            ma=s.hmr(a);md=s.hmr(d)
            for i,q in enumerate(low):
                payprod(s,x[i+1],q,ma)
                if H is not None and i+2<n:payprod(s,x[i+2],q,md)
            s.settle(ma);s.settle(md)

def row_heads(s,n,x,rows,j,Z,trans,undo):
    # M^-1 or M^T on descent. M^-T or M on ascent.
    q=x[0];s.cx(Z,q[0]);inv=make(s,q,False)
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
    clear(s,q,inv,False);s.cx(Z,q[0])

def diagonal(s,n,a,b,rows,j,Z,reverse):
    # In ascending order J=[[beta,alpha],[alpha,0]] for a double.
    # The single is [alpha]. On a pause both RHS heads are zero.
    inv=make(s,a,False)
    for row in rows:
        L,H=vector_parts(n,row)
        def sw():
            if H is not None:cswap(s,j,L,H)
        def first():
            s.x(Z);filtered(s,Z,a,inv,L,not reverse);s.x(Z)
        def other():
            if H is not None:filtered(s,j,a,inv,H,not reverse)
        def add_beta():
            if H is not None:gated(s,j,L,b,H)
        if not reverse:sw();first();add_beta();other()
        else:other();add_beta();first();sw()
    clear(s,a,inv,False)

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
                add(s,y[0],x[1]);zero(s,x[0]+x[1],t);add(s,y[0],x[1])
            else:zero(s,x[0],t)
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
    if desc:
        bill('flags',top);bill('swaps',high_change)
        bill('low',pg.low,s,i,x,a,b,z,j,Z,True)
        bill('rhs_heads',row_heads,s,n,x,rows,j,Z,reverse,not reverse)
        bill('rhs_rows',shear,s,n,x,rows,j,Z,reverse)
        bill('tail',pg.tail,s,i,x,y,a,b,z,j,Z,True)
        bill('swaps',low_change);bill('flags',bottom)
    else:
        bill('flags',bottom);bill('swaps',low_change)
        bill('tail',pg.tail,s,i,x,y,a,b,z,j,Z,False)
        bill('rhs_diag',diagonal,s,n,a,b,rows,j,Z,reverse)
        bill('rhs_rows',shear,s,n,x,rows,j,Z,not reverse)
        bill('rhs_heads',row_heads,s,n,x,rows,j,Z,not reverse,not reverse)
        bill('low',pg.low,s,i,x,a,b,z,j,Z,False)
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
def gate_test(src,tgt,solver=solve_gates):
    n=len(src);w=[list(range(12*i,12*(i+1))) for i in range(71)]
    s=g.ExactGateSim(pack(src.T),n,37,852)
    before=s.v.copy()
    f=solver(s,w,False);s.check_clean()
    equal(s,order(w),tgt.T)
    mid=s.next_mid;ops=s.ops.copy();a=s.t_count()
    phase=ag.phase_probe(s,852);after=s.ops.copy()
    b=solver(s,w,True)
    rec=ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    rec.update(forward_ledger=f,return_ledger=b,input_sha=sha(src),output_sha=sha(tgt))
    print('VERIFIED',n,rec['peak_Q'],a,rec['return_T'],rec['sign_lane_pairs'],f,b,flush=True)
    return rec
def main():
    check7();quick='--fast' in sys.argv
    x,y,c=inputs(quick)
    print('COVERAGE',c,flush=True)
    ans=gate_test(x,y)
    finish10('common',dict(cohorts=c,physical=ans,scope='Common solve only, both directions, unit and double reductions, arbitrary terminal monomial.'),
             dict(build=False,net_saving=None,new_score=None,missing=['long gaps','tape production','global qualification']))
if __name__=='__main__':main()
