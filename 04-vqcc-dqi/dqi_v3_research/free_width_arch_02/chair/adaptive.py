# SPDX-License-Identifier: Apache-2.0
"""Coherent two-order prefix solve from D1..3,Q0..1 and E0..3.
The circuit exports a single computed bit. Defective outputs carry the shorter
convergent AND the unconsumed E words, exactly. The return erases that bit."""
from base import *
from pivot import TestSim,bitpack,g,xorprod,inv_into,zero,add
from chart import equal
from pair import cadd,cswap,sqadd,mask,scale,select_scale,predict,select
def when(sim,c,s,b,t,op):
    if not s:sim.x(c)
    if not t:sim.x(b)
    temp=sim.alloc(1)
    sim.ccx(c,b,temp)
    op(temp)
    mid=sim.hmr(temp)[0];sim.pay_cz(mid,c,b);sim.settle([mid])
    if not t:sim.x(b)
    if not s:sim.x(c)
def adaptive(sim,ports,bad,back,keep_discrepancies=False):
    d1,d2,d3,q0,q1,u,v,w,l=ports
    fees=collections.Counter()
    c=sim.alloc(1);zero(sim,u,c)
    def first():
        if back:
            sim.x(c);cadd(sim,c,d1,v);sim.x(c)
        sim.cx(c,u[0]);inv,done=inv_into(sim,u)
        scale(sim,u,inv,v,not back)
        done();sim.cx(c,u[0])
        if not back:
            sim.x(c);cadd(sim,c,d1,v);sim.x(c)
    def rotate():
        if not back:
            cswap(sim,c,v,l);cswap(sim,c,w,l)
        else:
            cswap(sim,c,w,l);cswap(sim,c,v,l)
    def head():
        if not back:zero(sim,w,bad)
        sim.cx(bad,w[0])
        inv,done=inv_into(sim,w)
        def border():
            sim.x(bad);cadd(sim,bad,d1,l);sim.x(bad)
        if back:border()
        scale(sim,w,inv,l,not back)
        if not back:border()
        select_scale(sim,c,v,w,inv,not back)
        done();sim.cx(bad,w[0])
        if back:zero(sim,w,bad)
    def tail():
        def q_aligned():
            sim.cx(c,u[0]);inv,done=inv_into(sim,u)
            scale(sim,u,inv,w,not back)
            done();sim.cx(c,u[0])
        def last():
            sim.cx(c,u[0]);inv,done=inv_into(sim,u)
            sim.x(bad)
            select_scale(sim,bad,l,u,inv,back)
            sim.x(bad)
            done();sim.cx(c,u[0])
        def finish():
            when(sim,c,1,bad,0,lambda ctrl:cswap(sim,ctrl,v,l))
            when(sim,c,1,bad,1,lambda ctrl:cswap(sim,ctrl,w,l))
        def v_add():when(sim,c,0,bad,0,lambda ctrl:cadd(sim,ctrl,l,v))
        if not back:
            cswap(sim,c,v,w);q_aligned()
        else:
            finish();last();v_add()
        add(sim,v,d1)
        p,clear=mask(sim,c,d1)
        add(sim,v,p)
        sim.x(bad);z,free=mask(sim,bad,p)
        xorprod(sim,l,z,w)
        free();sim.x(bad)
        add(sim,v,p);clear();add(sim,v,d1)
        sqadd(sim,d1,d2);sqadd(sim,l,d2)
        when(sim,c,1,bad,0,lambda ctrl:cadd(sim,ctrl,d2,w))
        sqadd(sim,l,d2);sqadd(sim,d1,d2)
        if not back:
            v_add();last();finish()
        else:
            q_aligned();cswap(sim,c,v,w)
    def restore_raw():
        # On the deficient rows the degree-one u,v remain unchanged, or u=0.
        # XOR the same two predictions only on those rows.
        z,done=mask(sim,bad,u)
        predict(sim,[d1,d2,d3],[q0,q1],z,v,w,l)
        done()
    ops=[('first',first),('prediction',lambda:predict(sim,[d1,d2,d3],[q0,q1],u,v,w,l)),
         ('rotation',rotate),('head',head),('combine',tail),('restore_unused',restore_raw)]
    if keep_discrepancies:ops=ops[:-1]
    for tag,fn in (reversed(ops) if back else ops):
        t=sim.t_count();fn();fees[tag]+=sim.t_count()-t
    zero(sim,u,c);sim.release(c);fees['selector']=22
    assert sim.live==sim.base_live+1 and not sim.hmr_targets
    return dict(fees)
def independent(x):
    # Test oracle only: classical Padé on the four leading coefficients. Neither
    # the coefficients nor the chosen degree are supplied to the gate simulator.
    D=np.vstack([np.ones_like(x[:1]),x[:3]]).astype(np.int32)
    Q=x[3:5].astype(np.int32);e=x[5:].astype(np.int32)
    ref=oracle(D,Q,e);deg=np.full(x.shape[1],-1,np.int32)
    state=x.copy()
    for ids,n,d,p1,q in convergents(ref,2):
        t=len(n);deg[ids]=t
        if t:
            state[5,ids]=n[0];state[6,ids]=d[1]
        if t==2:
            state[7,ids]=d[2];state[8,ids]=n[1]
        else:
            assert np.array_equal(state[5+2*t:,ids],x[5+2*t:,ids])
    assert np.min(deg)>=0
    return state,deg
def run(x):
    exp,deg=independent(x)
    sim=TestSim(x,44,840)
    q=[list(range(i*12,12*i+12)) for i in range(9)]
    original=sim.v.copy()
    b=sim.alloc(1)
    f=adaptive(sim,q,b,False)
    equal(sim,q,exp)
    assert sim.v[b]==bitpack((deg<2).astype(np.int32))[0]
    assert np.array_equal(np.where(deg<2,(exp[5]!=0).astype(np.int32),2),deg)
    assert sim.t_count()==sum(f.values())
    ops=sim.ops.copy();phase=0
    for bit in (b,*range(60,108,3)):
        phase^=sim.v[bit]
        sim.z_ext(bit,sim.one)
    after=sim.ops.copy()
    inv=adaptive(sim,q,b,True)
    sim.release(b);sim.check_clean()
    assert f==inv and sim.ops-after==ops and sim.phase==phase and sim.v==original
    assert sim.t_count()==2*sum(f.values()) and sim.peak==884
    assert sim.hmr_checked_lanes==x.shape[1]*sim.next_mid
    return dict(rows=x.shape[1],degrees=list(map(int,np.bincount(deg,minlength=3))),
        jump_two=pop((deg==2)&(x[5]==0)),peak_Q=sim.peak,live_output_Q=841,fees_each=f,T_each=sum(f.values()),
        ops_each=dict(ops),HMR_both=sim.next_mid,HMR_checks=sim.hmr_checked_lanes,unpaid_peak=sim.hmr_peak,
        input_sha=fingerprint(x),output_sha=fingerprint(exp),value_errors=0,phase_errors=0,dirty_scratch=0)
def main():
    src=source()
    local,x=select(small(src));assert not x
    extra,exclusion=select(extras())
    rng=np.random.default_rng(7635)
    y=rng.integers(0,4096,size=(9,4096),dtype=np.uint16)
    y[5,::2]=0;y[6,::4]=0;y[:,1::29]=0
    result={}
    for name,z in [('random',y),('directed',extra),('local',local)]:
        result[name]=run(z);print('VERIFIED adaptive',name,result[name],flush=True)
    if '--fast' in sys.argv:return
    g=read(ROUND/'receipts'/'pair.json')['VERIFIED']
    for name,run0 in result.items():
        prev=g['trials'][name]
        assert run0['input_sha']==prev['sha_in']
        assert sum(run0['degrees'][:2])==prev['classification']['deferred']
        assert run0['ops_each']==result['local']['ops_each']
    write('adaptive',dict(scope='One complete right prefix of order 2, supplied ports D1-D3,Q0-Q1,E0-E3. Last regular order 0/1/2 is recovered, unused tail intact. One live bit at exit, erased on return. No claim for subsequent steps.',
        weighted=102400,historical=14,source_hash=sha(src),trials=result,excluded_directed_m_lt_3=exclusion,
        HMR_total_checks=sum(o['HMR_checks'] for o in result.values())),
        dict(extended_schedule_T=None,complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
