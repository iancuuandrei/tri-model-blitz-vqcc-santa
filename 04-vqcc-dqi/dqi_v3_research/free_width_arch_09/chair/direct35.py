# SPDX-License-Identifier: Apache-2.0
"""From the original paired tape to the true D and P on contiguous physical wires.
Only the initial coefficients come from the reference. Every other state is computed.
"""
from carry35 import *
import entry35 as orient
import rot35 as rot

def joined(t,r,output):
    n=len(t)
    regs=[list(range(12*i,12*(i+1))) for i in range(70)]
    s=g.ExactGateSim(pack(t.T),n,49,840)
    before=s.v.copy()
    routing=rot.permute(s,regs);equal(s,regs,r.T)
    cost0=s.t_count()
    top=s.alloc(12);s.x(top[0]);w=[top]+regs
    debts={};steps=[front(s,i,w,debts) for i in range(35)]
    assert s.live==852 and all(s.v[i]==0 for i in s.spare)
    mid_a=len(s.hmr_targets)
    x,y=layout(35)
    x=[w[j] for j in x];y=[w[j] for j in y]
    synth=s.t_count()-cost0
    record=orient.opening(s,x,y)
    equal(s,x[::-1]+y[::-1],output.T)
    assert s.live==852 and all(s.v[i]==0 for i in s.spare)
    at_phase=len(s.hmr_targets);assert at_phase==mid_a+37
    a=s.t_count();mid=s.next_mid;ops=s.ops.copy()
    phase=ag.phase_probe(s,852);after=s.ops.copy()
    orient.closing(s,x,y,record)
    assert len(s.hmr_targets)==mid_a
    ori_back=s.t_count()-a
    back=[backstep(s,i,w,debts) for i in range(34,-1,-1)]
    s.x(top[0]);s.release(top);s.check_clean()
    equal(s,regs,r.T)
    assert rot.permute(s,regs)==routing
    rec=ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    assert not debts and synth==sum(k['T'] for k in steps)
    b=sum(k['T'] for k in back);assert b+ori_back+cost0==rec['return_T']
    rec.update(data_at_phase=852,pending_HMR_at_phase=at_phase,
               periods=dict(rotate=cost0,synthesis=synth,orientation=a-synth-cost0,undo_orientation=ori_back,
                            undo_synthesis=b,undo_rotate=cost0),
               input_sha=sha(t),reversed_sha=sha(r),last_sha=sha(output))
    print('VERIFIED',n,rec['peak_Q'],a,rec['return_T'],rec['periods'],rec['sign_lane_pairs'],flush=True)
    return rec
def main():
    check7();q='--fast' in sys.argv
    counts={};tt=[];rr=[];zz=[]
    for name in ('historical','directed','weighted'):
        src=data6()[COHORTS[name]]
        if q and name=='weighted':src=src[-256:]
        hh=Hs('supported_tape','supported_reversal','terminal_DP')
        selected=0;events=0
        for pos,s in pieces(src,4096):
            t,m=paired(s[:70],Counter());r,mm=rot.reverse_blocks(t)
            a,p,k,ok,j=normal(r);eq(k,m);eq(k,mm)
            y=orient.canonical(a[:,ok],p[:,ok],m[ok])
            tt.append(t[:,ok].T.astype(np.uint16))
            rr.append(r[:,ok].T.astype(np.uint16))
            zz.append(y.T.astype(np.uint16))
            selected+=pop(ok);events+=int(j[ok].sum())
            for h,z in zip(hh.values(),(t[:,ok],r[:,ok],y)):h.update(canonical_bytes(z))
        sums=hexes(hh)
        if not q:
            old=read(R9/'receipts'/'rot35.json')['VERIFIED']['cohorts'][name]
            assert selected==old['linked']
            for field in ('supported_tape','supported_reversal'):assert sums[field]==old['hashes'][field]
        counts[name]=dict(rows=len(src),linked=selected,excluded=len(src)-selected,doubles=events,hashes=sums)
    t=np.vstack(tt);r=np.vstack(rr);z=np.vstack(zz);del tt,rr,zz
    rec=joined(t,r,z)
    if not q:
        assert counts['weighted']['linked']==102400 and counts['historical']['linked']==14
        assert counts['weighted']['doubles']==731 and counts['directed']['excluded']==609
        assert rec['failed_values']==rec['failed_phases']==rec['unclean_scratch']==0
    finish9('direct35',dict(cohorts=counts,physical=rec,
        scope='Continuous measured gate path from original paired coefficients to direct true-degree D and numerator P, a phase probe and complete reversal. Excludes extraction, derivative division and Chien.'),
        dict(missing=['extraction of paired tape','gaps of length three or greater upstream','derivative division and scan','global gates and exact classical bits'],
            full_T=None,full_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
