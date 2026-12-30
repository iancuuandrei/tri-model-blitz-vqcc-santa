# SPDX-License-Identifier: Apache-2.0
"""A measured entrance and exit around an explicit WORD recurrence.
The bridge never forms F or calls a right-child oracle, including in its inverse."""
from base import *
from adaptive import adaptive,sqadd
from pivot import TestSim,bitpack,g,xorprod,payprod,add,zero
from chart import equal,pack
from compact import solve,recover
def extract(wires,n):
    out=np.zeros((len(wires)//12,n),np.uint16)
    for i,w in enumerate(wires):
        a=np.frombuffer(w.to_bytes((n+7)//8,'little'),np.uint8)
        out[i//12]|=np.unpackbits(a,bitorder='little',count=n).astype(np.uint16)<<(i%12)
    return out
def fetch(src):
    z=np.empty((70,len(src)),np.uint16)
    m=np.empty(len(src),np.int32)
    aligned=np.empty((9,len(src)),np.uint16)
    for pos,s in pieces(src):
        for ids,n,d,p1,q,e in packets(s):
            k=len(n);idx=pos+ids
            m[idx]=k
            z[:,idx]=np.vstack([d[1:],q,e])
            # Use five occupied input ports. If the polynomial is short, the
            # first 18-k E words are zero. E4..8 can then supply missing zeros.
            if k<3:assert not e[4:9].any()
            ds=np.vstack([d[1:],e[4:7]])[:3]
            qs=np.vstack([q,e[7:9]])[:2]
            aligned[:,idx]=np.vstack([ds,qs,e[:4]])
    return z,m,aligned
def toggle(sim,ports,bad):
    u0,u1,u2,v1,v2=ports
    t=sim.alloc(12);a=sim.alloc(12)
    add(sim,u2,t);xorprod(sim,u1,v1,t);xorprod(sim,u0,v2,t)
    xorprod(sim,u0,t,a);sqadd(sim,u1,a)
    zero(sim,a,bad)
    sqadd(sim,u1,a)
    mids=sim.hmr(a);payprod(sim,u0,t,mids);sim.settle(mids)
    add(sim,u2,t)
    mids=sim.hmr(t);payprod(sim,u1,v1,mids);payprod(sim,u0,v2,mids);sim.settle(mids)
    sim.check_clean()
def end_gate(data,flag):
    n=data.shape[1];pts=pack(data)
    sim=g.ExactGateSim(pts+[flag],n,34,841)
    regs=[list(range(12*i,12*(i+1))) for i in range(5)]
    toggle(sim,regs,60)
    assert sim.v[:61]==pts+[0]
    ops=sim.ops.copy();phase=0
    for bit in range(0,60,7):sim.z_ext(bit,sim.one);phase^=sim.v[bit]
    after=sim.ops.copy()
    toggle(sim,regs,60)
    assert sim.phase==phase and sim.v[:61]==pts+[flag] and sim.ops-after==ops
    assert sim.peak==875 and sim.t_count()==274
    assert sim.hmr_checked_lanes==n*sim.next_mid
    return sim.v[60],dict(Q=sim.peak,T_each=sim.t_count()//2,ops_each=dict(ops),
        HMR_both=sim.next_mid,HMR_checks=sim.hmr_checked_lanes)
def from_result(d,q,u,v):
    # Recover the *exact physical order-two boundary* without taking a
    # stored branch index or running the original forward circuit again.
    e=recover(d,q,u,v)
    u0,u1,u2,u3=u[:4];v1,v2,v3=v[1:4]
    a=u1^mul(u0,v1);b=u2^mul(u0,v2)
    det=mul(a,u1)^mul(u0,b)
    bad=det==0
    x=b^mul(a,v1);y=u3^mul(a,v2)^mul(u0,v3)
    vfirst=mul(mul(x,u1)^mul(u0,y),I[det])
    vsecond=mul(mul(a,y)^mul(b,x),I[det])
    usecond=a^mul(u0,vfirst)
    direct=np.vstack([u0,vfirst,vsecond,usecond])
    if bad.any():
        ids=bad
        vshort=mul(a[ids],I[u0[ids]])
        direct[1,ids]=vshort
        h=den_short(d[:,ids],q[:,ids],u0[ids],vshort)
        # When u0=0 and the cut is zero, vshort=0 and the predictor is zero.
        direct[2:,ids]=e[2:4,ids]^series(u0[None,ids],h,4)[2:]
    return e,direct,bad
def den_short(d,q,x,y):
    a=prod(d,np.vstack([np.ones_like(x),y]))
    if len(q):a[2:]^=mul(q,x)
    return a
def simulate(src):
    z,m,ports=fetch(src)
    N=len(src);sim=TestSim(ports,44,840);before=sim.v.copy()
    wires=[list(range(i*12,12*i+12)) for i in range(9)]
    f=sim.alloc(1)
    fees=adaptive(sim,wires,f,False,True)
    ops=sim.ops.copy();flag=sim.v[f]
    assert sum(fees.values())==sim.t_count()==1027
    first=extract(sim.v[:108],N);eq(first[:5],ports[:5])
    sel=extract([flag]+[0]*11,N)[0]
    start=np.where(sel==0,2,(first[5]!=0).astype(np.int32))
    assert np.all((start!=0)|(first[5]==0))
    prepared=first[5:].copy()
    normal=start==2
    prepared[:,normal]=prepared[[0,3,1,2]][:,normal]
    # The classical solver consumes precisely the first circuit's output.
    # No E0..E3 enter that solver from the pre-gate frame.
    out=np.zeros_like(z)
    stats=collections.Counter()
    for pos in range(0,N,2048):
        for k,sub in groups(m[pos:pos+2048]):
            ids=pos+np.arange(len(m[pos:pos+2048]))[sub]
            d=np.vstack([np.ones((1,len(ids)),np.int32),z[:k,ids]])
            q=z[k:2*k,ids].astype(np.int32)
            x=np.vstack([prepared[:,ids],z[2*k+4:,ids]]).astype(np.int32)
            u,v=solve(d,q,x,stats,start[ids])
            out[:len(u),ids]=u;out[35:35+len(u),ids]=v[1:]
    result_flag,end=end_gate(out[[0,1,2,35,36]],flag)
    # Independent inverse starting at the delivered right pair, D and Q only.
    reassembled=np.empty((4,N),np.uint16)
    for pos in range(0,N,2048):
        for k,sub in groups(m[pos:pos+2048]):
            ids=pos+np.arange(len(m[pos:pos+2048]))[sub]
            r=35-k
            d=np.vstack([np.ones((1,len(ids)),np.int32),z[:k,ids]])
            q=z[k:2*k,ids].astype(np.int32)
            u=out[:r,ids].astype(np.int32)
            v=np.vstack([np.ones((1,len(ids)),np.int32),out[35:35+r,ids]])
            restored,border,back_flag=from_result(d,q,u,v)
            eq(restored,z[2*k:,ids]);eq(back_flag,sel[ids]!=0)
            reassembled[:,ids]=border
    equal(sim,wires[5:],reassembled)
    assert sim.v[f]==result_flag
    phase=0
    for bit in (f,*range(60,108,3)):
        sim.z_ext(bit,sim.one);phase^=sim.v[bit]
    after=sim.ops.copy()
    rev=adaptive(sim,wires,f,True,True)
    sim.release(f);sim.check_clean()
    assert rev==fees and sim.ops-after==ops and sim.phase==phase and sim.v==before
    assert sim.peak==884 and sim.hmr_checked_lanes==N*sim.next_mid
    return dict(rows=N,degree_0_1_2=list(map(int,np.bincount(start,minlength=3))),
        jump_two=pop((start==2)&(ports[5]==0)),input_sha=fingerprint(ports),child_padded_sha=fingerprint(out),
        start_gate=dict(Q=sim.peak,T_each=sum(fees.values()),fees=fees,ops_each=dict(ops),
            HMR_both=sim.next_mid,HMR_checks=sim.hmr_checked_lanes),
        end_gate=end,total_isolated_T=2*(sum(fees.values())+end['T_each']),
        HMR_checks=sim.hmr_checked_lanes+end['HMR_checks'],value_errors=0,phase_errors=0,dirty_scratch=0,inverse_word_errors=0)
def main():
    src=source()
    gold=read(ROUND/'receipts'/'window.json')['VERIFIED']
    trials={}
    for name,data in [('designed',extras()),('local',small(src))]:
        trials[name]=simulate(data)
        print('VERIFIED hybrid',name,trials[name],flush=True)
        if name=='designed' or '--fast' not in sys.argv:
            assert trials[name]['child_padded_sha']==gold[name]['child_padded_sha']
    if '--fast' in sys.argv:return
    assert trials['local']['degree_0_1_2']==[0,14,102400]
    assert trials['local']['jump_two']==57
    write('hybrid',dict(scope='Measured first block, measured cleanup flag synthesized from the final child, word-only intervening arithmetic and inverse. Aligned input ports, no claimed circuit for routing or the remaining child.',
        weighted=102400,historical=14,source_hash=sha(src),trials=trials,HMR_all=sum(t['HMR_checks'] for t in trials.values())),
        dict(extended_schedule_T=None,complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
