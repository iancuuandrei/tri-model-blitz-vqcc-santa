# SPDX-License-Identifier: Apache-2.0
"""All regular segments of the 88,904-T screen. The eight unfinished
inter-segment actions are mathematical reference transformations ONLY."""
from local4 import *
from live import live
from pricepath import unit,leaf
from chart import pack,equal
from astra_pivot import check as pa
stops=(18,22,23,24,25,27,29,31,33,35)
def frames(z,control):
    # Evaluate from full unreduced tails in a reference implementation.
    starts={m:[] for m in stops};index=[]
    for pos,x in pieces(z,4096):
        ix=np.flatnonzero(control[pos:pos+x.shape[1]])
        if not len(ix):continue
        state=ag.decode(x[:,ix],18)
        memo={18:ag.encode(*state)}
        for m in range(18,35):
            sel=state[2][0]!=0
            ix=ix[sel]
            if not len(ix):break
            memo={k:a[:,sel] for k,a in memo.items()}
            state=ag.forward(*[a[:,sel] for a in state],1)
            if m+1 in stops:memo[m+1]=ag.encode(*state)
        if not len(ix):continue
        index.append(ix+pos)
        for k,r in memo.items():starts[k].append(r.astype(np.uint16))
    return np.concatenate(index),{m:np.hstack(v) for m,v in starts.items()}
def wire_layout():
    words=[list(range(12*k,12*(k+1))) for k in range(71)]
    d,q,e=[words[0]]+words[1:37:2],words[2:37:2],words[37:]
    steps={}
    for m in range(18,36):
        steps[m]=(d,q,e)
        d,q,e=e[:2]+q,d,e[2:]
    return words,steps
def edge(s,d,q,e,u,last,back):
    # Same masked reciprocal on both sides. Receive and emit it directly.
    a,b=e[:2]
    def exchange(t):
        v=s.alloc(12)
        ag.times_square(s,t,b,v)
        pa.pair_move(s,t,a,b,v)
        pa.erase_y(s,t,b,v)
    if back:
        t=u
        u=pa.rcpt(s,d[0])
    else:
        t=None if last else pa.rcpt(s,a)
    if last:
        assert t is None
        if back:pa.high(s,d,q,a,b,u,None,False)
        v=pa.rcpt(s,a,False)
        exchange(v)
        pa.unrcpt(s,a,v,False)
        if not back:pa.high(s,d,q,a,b,u,None,False)
    else:
        if not back:exchange(t)
        pa.high(s,d,q,a,b,u,t,False,True)
        if back:exchange(t)
    if back:
        if not last:pa.unrcpt(s,a,t)
        return u
    pa.unrcpt(s,d[0],u)
    return t
def test(first,end,bank,idx,states,compact=False):
    n=len(bank)
    words,steps=wire_layout()
    def positions(m):
        d,q,e=steps[m]
        return [r[0]//12 for r in [d[0]]+[v for pair in zip(d[1:],q) for v in pair]+e[:2*(end-m)]]
    x=bank.copy();target=bank.copy()
    for pos,m in [(x,first),(target,end)]:
        reg=positions(m)
        pos[np.ix_(idx,reg)]=states[m][:len(reg)].T
    flag=np.zeros(n,np.uint16);flag[idx]=1
    F=int.from_bytes(np.packbits(flag,bitorder='little').tobytes(),'little')
    sim=pa.g.ExactGateSim(pack(x.T)+[F],n,36,853);before=sim.v.copy()
    def check_held(t,m):
        if m in (18,35):
            assert t is None
        else:
            assert len(t)==12
            arr=np.zeros(n,np.uint16)
            arr[idx]=I[states[m][0]]
            equal(sim,[t],arr[None,:])
    def run(back,t):
        out={}
        for m in (range(end-1,first-1,-1) if back else range(first,end)):
            d,q,e=steps[m];e=e[:2*(end-m)]
            start=sim.t_count()
            if m+1==end:
                t=edge(sim,d,q,e,t,m==34,back)
                expected=leaf(m)
            else:
                t,_=pa.step(sim,d,q,e,t,m==18,False,back)
                expected=unit(m,end)[int(back)]
            out[str(m)]=sim.t_count()-start
            if compact:expected-=3 if m in (18,34) else 6
            delta=out[str(m)]-expected
            # The abstract row prices pair make and drop within a row.
            # Physically the final row releases its predecessor's packet.
            assert delta==((m==34)-(m==18))*(72 if back else 42),(m,back,delta)
            assert not sim.hmr_targets
        return out,t
    t=None if first==18 else pa.rcpt(sim,steps[first][0][0])
    check_held(t,first)
    prep=sim.t_count()
    fw,t=run(False,t);check_held(t,end)
    equal(sim,words,target.T);assert sim.v[852]==F
    ops=sim.ops.copy();mids=sim.next_mid;cost=sim.t_count()
    phase=ag.phase_probe(sim,853);after=sim.ops.copy()
    bw,t=run(True,t);check_held(t,first)
    cost0=sim.t_count()
    if first!=18:pa.unrcpt(sim,steps[first][0][0],t)
    erase=sim.t_count()-cost0
    assert (prep,erase)==((0,0) if first==18 else ((69,39) if compact else (72,42)))
    r=ag.measurement(sim,before,phase,ops,mids,n,cost,sim.t_count()-cost,after)
    assert r['peak_Q']<=889
    r.update(leaf_forward=fw,leaf_return=bw,setup_T=prep,release_T=erase,
             x_sha=sha(x),y_sha=sha(target),active=len(idx))
    print('VERIFIED',first,end,sum(fw.values()),sum(bw.values()),r['sign_lane_pairs'],r['peak_Q'],flush=True)
    return r
def main():
    fast='--fast' in sys.argv
    z=live(18)
    control=fixture(18)[:,0]
    if fast:z=z[99000:102400];control=control[99000:102400]
    idx,states=frames(z,control)
    print('VERIFIED inputs',len(z),len(idx),flush=True)
    tab={}
    for x,y in zip(stops,stops[1:]):tab[str(x)]=test(x,y,z,idx,states)
    if fast:return
    plan=rec4('pricepath')['PROJECTED']['selection']['floor']
    fw,bw=[sum(sum(r[k].values()) for r in tab.values()) for k in ('leaf_forward','leaf_return')]
    longs=[j for j in plan['tree'] if j[1]-j[0]>1]
    assert [r[:3] for r in longs]==[[18,a,b] for a,b in zip(stops[1:],stops[2:])]
    fees=sum(r[-1] for r in longs);base=fw+bw+6084
    assert base+fees==88904
    lim={str(k):budget3(889,k)-base for k in (300,295,290)}
    controls={k:pop((idx>=s.start)&(idx<s.stop)) for k,s in COHORTS.items() if k!='all'}
    seen=sum(t['sign_lane_pairs'] for t in tab.values())
    print('VERIFIED',fw,bw,seen,controls,'PROJECTED',fees,lim)
    done4('nine',dict(segments=tab,real_cohorts=controls,indices_hash=sha(idx.astype('<u4')),
         active=len(idx),rows=len(z),forward_sum_T=fw,reverse_sum_T=bw,total_signs=seen,
         scope='All 17 local rows in 9 separate segments, physical in/out packets, common control. 8 oracle joins are NOT gates. 8 start/end pairs at 114 T excluded only in joined projection.'),
         dict(joined_budget=lim,remaining_eight=longs,granted_T=fees,fixed_T=base,
            score_B=whole3(base+fees),complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
