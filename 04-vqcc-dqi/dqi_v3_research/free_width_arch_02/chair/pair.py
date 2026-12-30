# SPDX-License-Identifier: Apache-2.0
"""Compact endpoint chart for the first four raw E slots. A common reversible
extension covers two ordinary steps or a first distance-two jump. Singular
outputs remain recoverable, with a determinant test, not a counted solution."""
from base import *
from pivot import TestSim,bitpack,g,xorprod,payprod,inv_into,zero,add
from chart import equal
from unit import mask,scale
nb=prior('neon_blocks')
def cadd(sim,c,a,b):
    for x,y in zip(a,b):sim.ccx(c,x,y)
def cswap(sim,c,a,b):
    add(sim,a,b);cadd(sim,c,b,a);add(sim,a,b)
def sqadd(sim,a,b):sim.xor_linear_cols(a,b,nb._lin_cols_mul(1,1))
def select_scale(sim,c,x,z,inv,divide):
    # z and its inverse are nonzero. After CSWAP the stale temporary is
    # either x' * z or x' / z. Reuse its measured slots to pay that sign.
    f,h=(inv,z) if divide else (z,inv)
    t=sim.alloc(12);xorprod(sim,x,f,t)
    cswap(sim,c,x,t)
    mids=sim.hmr(t)
    add(sim,f,h)
    factor,done=mask(sim,c,h)
    add(sim,f,factor)
    payprod(sim,x,factor,mids);sim.settle(mids)
    add(sim,f,factor);done()
    add(sim,f,h)
def predict(sim,D,Q,u,v,w,l):
    a,b,d=D
    # A= D*(1+vz)+z^2*Q*u. The correction at degrees 2,3 uses
    # u*(A1^2+A2), u*(A1^3+A3). No materialized series or full A.
    t=sim.alloc(12)
    xorprod(sim,a,v,t);add(sim,b,t)
    sqadd(sim,a,t);sqadd(sim,v,t)
    xorprod(sim,u,t,w)
    nb.xorprod_frob(sim,u,Q[0],w,1,0)
    add(sim,b,t);sqadd(sim,a,t);sqadd(sim,v,t)
    mids=sim.hmr(t);payprod(sim,a,v,mids);sim.settle(mids)
    t=sim.alloc(12)
    xorprod(sim,b,v,t);add(sim,d,t)
    add(sim,a,v)
    k=sim.alloc(12);sqadd(sim,v,k)
    xorprod(sim,k,v,t)
    xorprod(sim,u,t,l)
    nb.xorprod_frob(sim,u,Q[1],l,1,0)
    add(sim,d,t);mids=sim.hmr(t)
    payprod(sim,k,v,mids)
    sqadd(sim,v,k);sim.release(k)
    add(sim,a,v)
    payprod(sim,b,v,mids);sim.settle(mids)
def register_pair(sim,wires,back):
    d1,d2,d3,q0,q1,u,v,w,l=wires
    c=sim.alloc(1);zero(sim,u,c)
    fees=collections.Counter()
    def charged(k,fn,*args):
        t=sim.t_count();fn(*args);fees[k]+=sim.t_count()-t
    def first():
        if back:
            sim.x(c);cadd(sim,c,d1,v);sim.x(c)
        sim.cx(c,u[0])
        inv,done=inv_into(sim,u)
        scale(sim,u,inv,v,not back)
        done()
        sim.cx(c,u[0])
        if not back:
            sim.x(c);cadd(sim,c,d1,v);sim.x(c)
    def rotate():
        if not back:
            cswap(sim,c,v,l);cswap(sim,c,w,l)
        else:
            cswap(sim,c,w,l);cswap(sim,c,v,l)
    def head():
        # Now (v,w,l)=(old v,delta0,delta1) or (E3,E1,E2).
        bad=sim.alloc(1)
        zero(sim,w,bad);sim.cx(bad,w[0])
        inv,done=inv_into(sim,w)
        if back:add(sim,d1,l)
        scale(sim,w,inv,l,not back)
        if not back:add(sim,d1,l)
        select_scale(sim,c,v,w,inv,not back)
        done()
        sim.cx(bad,w[0]);zero(sim,w,bad);sim.release(bad)
    def combine():
        if not back:cswap(sim,c,v,w)
        if back:
            cswap(sim,c,v,l)
            sim.cx(c,u[0]);inv,done=inv_into(sim,u)
            scale(sim,u,inv,l,True);done();sim.cx(c,u[0])
            sim.x(c);cadd(sim,c,l,v);sim.x(c)
        else:
            sim.cx(c,u[0]);inv,done=inv_into(sim,u)
            scale(sim,u,inv,w,True);done();sim.cx(c,u[0])
        # w ^= l*(c ? D1 : v) + c*(l^2 + D2 + D1^2).
        add(sim,v,d1)
        p,release=mask(sim,c,d1)
        add(sim,v,p);xorprod(sim,l,p,w);add(sim,v,p)
        release();add(sim,v,d1)
        sqadd(sim,d1,d2);sqadd(sim,l,d2)
        cadd(sim,c,d2,w)
        sqadd(sim,l,d2);sqadd(sim,d1,d2)
        if not back:
            sim.x(c);cadd(sim,c,l,v);sim.x(c)
            sim.cx(c,u[0]);inv,done=inv_into(sim,u)
            scale(sim,u,inv,l,False);done();sim.cx(c,u[0])
            cswap(sim,c,v,l)
        else:
            sim.cx(c,u[0]);inv,done=inv_into(sim,u)
            scale(sim,u,inv,w,False);done();sim.cx(c,u[0])
            cswap(sim,c,v,w)
    ops=[('first',first),('prediction',lambda:predict(sim,[d1,d2,d3],[q0,q1],u,v,w,l)),
         ('rotation',rotate),('head',head),('combine',combine)]
    for tag,fn in (reversed(ops) if back else ops):charged(tag,fn)
    zero(sim,u,c);sim.release(c);fees['selector']=22
    sim.check_clean()
    return dict(fees)
def expected(inp):
    d,d2,d3,q,q1,u,x,y,z=inp.astype(np.int32)
    c=u==0
    v=mul(x,I[u^c])^np.where(c,0,d)
    a=d^v;b=d2^mul(d,v)^mul(q,u)
    g=d3^mul(d2,v)^mul(q1,u)
    w=y^mul(u,sq(a)^b)
    l=z^mul(u,mul(sq(a),a)^g)
    w0=np.where(c,x,w);l0=np.where(c,y,l)
    denom=I[w0^(w0==0)]
    m=d^mul(l0,denom)
    A=np.where(c,m,v^m)
    B=np.where(c,mul(z,denom)^sq(m)^mul(d,m)^d2^sq(d),mul(w,I[u])^mul(v,m))
    C=np.where(c,x,mul(u,m))
    det=sq(C)^mul(mul(A,u),C)^mul(B,sq(u))
    assert np.array_equal(det!=0,w0!=0)
    out=np.vstack((inp[:6],A,B,C))
    # Compare without any right-series oracle: the degree two congruence
    # is equivalent to the [2/2] prefix condition on all non-singular rows.
    L=len(x)
    aa=np.vstack([np.ones(L,np.int32),A^d,B^mul(d,A)^d2^mul(q,u),
             mul(d,B)^mul(d2,A)^d3^mul(q,C)^mul(q1,u)])
    ff=prod(aa,inp[5:].astype(np.int32))[:4]
    target=np.vstack([u,C,blank(2,L)])
    ok=det!=0
    eq(ff[:,ok],target[:,ok])
    return out,dict(normal=pop(ok&~c),jump_two=pop(ok&c),deferred=pop(~ok),nonzero_det=pop(ok))
def exercise(inputs):
    sim=TestSim(inputs,44,840)
    q=[list(range(i*12,12*i+12)) for i in range(9)]
    exp,counts=expected(inputs);orig=sim.v.copy()
    cost=register_pair(sim,q,False);equal(sim,q,exp)
    fx=sim.ops.copy();phase=0
    for bit in range(60,108,3):
        phase^=sim.v[bit]
        sim.z_ext(bit,sim.one)
    after=sim.ops.copy()
    rev=register_pair(sim,q,True)
    sim.check_clean()
    assert sim.ops-after==fx and rev==cost and sim.phase==phase and sim.v==orig
    assert sim.t_count()==2*sum(cost.values()) and sim.peak==884
    assert sim.hmr_checked_lanes==inputs.shape[1]*sim.next_mid
    return dict(rows=inputs.shape[1],classification=counts,peak_Q=sim.peak,fees_each=cost,T_each=sum(cost.values()),
                ops_each=dict(fx),HMR_both=sim.next_mid,HMR_checks=sim.hmr_checked_lanes,
                HMR_peak=sim.hmr_peak,sha_in=fingerprint(inputs),sha_out=fingerprint(exp),
                value_errors=0,phase_errors=0,dirty_scratch=0)
def select(src):
    blocks=[];excluded=collections.Counter()
    for pos,s in pieces(src):
        for ids,n,d,p1,q,e in packets(s):
            m=len(n)
            if m<3:
                excluded[m]+=len(ids);continue
            blocks.append(np.vstack([d[1:4],q[:2],e[:4]]).astype(np.uint16))
    return np.hstack(blocks),dict(excluded)
def main():
    src=source()
    local,x=select(small(src));assert not x
    extra,exclusion=select(extras())
    rng=np.random.default_rng(7635)
    y=rng.integers(0,4096,size=(9,4096),dtype=np.uint16)
    y[5,::2]=0;y[6,::4]=0
    y[:,1::29]=0
    trials={}
    for name,z in [('random',y),('directed',extra),('local',local)]:
        trials[name]=exercise(z)
        print('VERIFIED compact two-step',name,trials[name],flush=True)
    if '--fast' in sys.argv:return
    assert trials['local']['rows']==102414
    assert trials['directed']['rows']+sum(exclusion.values())==664
    assert all(v['ops_each']==trials['local']['ops_each'] for v in trials.values())
    write('pair',dict(scope='Physical D1,D2,D3,Q0,Q1 and four E inputs. Fixed degree-two Padé pair on nonzero determinant. Recoverable encoding only otherwise. Remaining tail untouched.',
          weighted=102400,historical=14,source_hash=sha(src),trials=trials,excluded_directed_m_lt_3=exclusion,
          HMR_total_checks=sum(a['HMR_checks'] for a in trials.values())),
          dict(extended_schedule_T=None,complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
