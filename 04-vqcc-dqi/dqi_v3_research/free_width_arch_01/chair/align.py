# SPDX-License-Identifier: Apache-2.0
"""All 19 degrees in the same seventy word frame (five cut bits supplied).
The two adjacent degrees are connected to the single, fully reversible tail
at Q889 with a single supplied cut bit. Other tails tested on words only."""
from core import *
from cross import member,front
from direct import special
from lifting import convergents,series
from pivot import g,bitpack
from chart import pack
from twin import circuit
cuts=member('neon_cuts')
def shift(sim,width,back=False):
    # Physical labels 17..34 contain the 18 words of the prefix to rotate.
    # This includes the j prefix zeros of E. Only the supplied bits address swaps.
    swaps=[]
    for bit in range(width):
        seen=set();step=1<<bit
        for anchor in range(18):
            if anchor in seen:continue
            seen.add(anchor)
            i=(anchor+step)%18
            while i!=anchor:
                swaps.append((840+bit,12*(17+anchor),12*(17+i)))
                seen.add(i);i=(i+step)%18
    for ctrl,u,v in (reversed(swaps) if back else swaps):
        for j in range(12):
            sim.cx(u+j,v+j);sim.ccx(ctrl,v+j,u+j);sim.cx(u+j,v+j)
def joined(d,q,e):
    # Logical order [Q | E | D_m .. D_1]. Static assignment of physical ports.
    frame=np.vstack([q,e,d[1:][::-1]])
    assert len(frame)==70
    return np.vstack([frame[53:][::-1],frame[:53]])
def algebra(src):
    z=np.empty((70,len(src)),np.uint16)
    aligned=np.empty_like(z);out=np.empty_like(z)
    lbl=np.full(len(src),-1,np.int32)
    for i in range(0,len(src),2048):
        s=src[i:i+2048].T.astype(np.int32)
        for ix,n,d,_,expected in convergents(s[:36],18):
            t=s[:,ix];m=len(n);j=18-m
            ids=i+ix;lbl[ids]=j
            if m:
                e=front.residual(n[::-1],d[::-1],t[2*m:],False)
                q=front.flip(d[::-1],n[::-1])[::-1]
                assert np.array_equal(q,expected)
                f=series(e,prod(q,t)[2*m-2:68],70-2*m)
            else:
                e=t;f=t;q=n
            assert not e[:j].any() and not f[:j].any()
            x=e[j:];R=np.vstack([e[:j],q])
            assert len(R)==18 and len(x)==34+j
            den=np.zeros_like(x);den[0]=1;den[2:]=prod(R,x)[:len(x)-2]
            y=series(prod(d,x)[:len(x)],den,len(x))
            assert np.array_equal(y,f[j:])
            u=series(y,d,len(y))
            den[2:]=prod(R,u)[:len(u)-2]
            assert np.array_equal(series(u,den,len(u)),x)
            z[:,ids]=joined(d,q,e)
            aligned[:,ids]=joined(d,R,x)
            out[:,ids]=joined(d,q,f)
    assert np.min(lbl)>=0
    return z,aligned,out,lbl
def test(src):
    z,aligned,out,label=algebra(src)
    hist=collections.Counter(map(int,18-label))
    allinit=pack(z)+bitpack(label)[:5]
    sim=g.ExactGateSim(allinit,len(label),0,845)
    shift(sim,5)
    assert sim.v[:840]==pack(aligned)
    p=0
    for t in range(204,420,9):p^=sim.v[t];sim.z_ext(t,sim.one)
    shift(sim,5,True)
    sim.check_clean()
    assert sim.v==allinit and sim.phase==p and sim.next_mid==0 and sim.t_count()==1944
    del sim,allinit
    sel=label<2
    z=z[:,sel];out=out[:,sel]
    data=pack(z)+bitpack(label[sel])[:1]
    sim=g.ExactGateSim(data,len(z[0]),48,841)
    shift(sim,1)
    assert sim.v[:840]==pack(aligned[:,sel])
    cost=circuit(sim)
    shift(sim,1,True)
    assert sim.v[:840]==pack(out) and sim.v[840]==data[840]
    charge=sim.t_count()
    phase=0
    for t in range(0,840,13):
        phase^=sim.v[t]
        sim.z_ext(t,sim.one)
    shift(sim,1)
    assert circuit(sim,True)==cost
    shift(sim,1,True)
    sim.check_clean()
    assert sim.v[:841]==data and sim.phase==phase and sim.peak==889
    assert sim.t_count()==2*charge==60324 and sim.hmr_checked_lanes==13680*pop(sel)
    print('VERIFIED alignment and joint cases',len(src),pop(sel),charge,sim.peak,flush=True)
    return dict(total_rows=len(src),cuts=dict(hist),matched_gate_rows=pop(sel),unmatched_gate_rows=pop(~sel),
        alignment_all=dict(peak_Q=845,T_roundtrip=1944,HMR=0,errors=0),
        joint=dict(peak_Q=sim.peak,forward_T=charge,return_T=charge,alignment_each=408,
            HMR_both=sim.next_mid,HMR_checks=sim.hmr_checked_lanes,
            raw_input_sha=sha(z.T),raw_output_sha=sha(out.T),aligned_input_sha=sha(aligned[:,sel].T),
            phase_errors=0,value_errors=0,dirty_scratch=0))
def main():
    src=np.load(ROOT/'tmp'/'S.npy',allow_pickle=False,mmap_mode='r')
    gold=read(ROOT/'receipts'/'twin.json')['VERIFIED']
    assert sha(src)==gold['source_hash']
    fast='--fast' in sys.argv
    if fast:src=np.vstack([src[::137][:700],src[-14:]])
    _,other=cuts.make_long_jump_and_low_weight_witnesses()
    directed=np.column_stack([s for _,_,s in special()]+[np.zeros((70,1),np.int32),other]).T.astype(np.uint16)
    a=test(directed);b=test(src)
    assert a['total_rows']==664 and a['matched_gate_rows']==325 and len(a['cuts'])==19
    if fast:return
    assert b['joint']['aligned_input_sha']==gold['local']['input_hash']
    assert b['matched_gate_rows']==102414
    store('align',dict(VERIFIED=dict(
        scope='Supplied cut bits. All-cut rotations and word maps. Connected gates for m in {17,18} only. No credit for producing Q,E, cut or cleanup of cut.',
        weighted=102400,historical=14,source_hash=sha(src),directed_plus_targeted=a,local=b,
        HMR_checks=a['joint']['HMR_checks']+b['joint']['HMR_checks']),
        PROJECTED=dict(front_T=None,complete_Q=None,new_score=None,net_saving=None,build=False)))
if __name__=='__main__':main()
