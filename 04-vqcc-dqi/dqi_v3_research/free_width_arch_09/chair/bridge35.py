# SPDX-License-Identifier: Apache-2.0
"""Compose the 35-clock synthesis and the true-degree orientation with no simulator reset.
No intermediate data, measurement or phase information is replaced.
"""
from carry35 import *
import entry35 as orient

def joined(t,expected,canonical):
    N=len(t);w=[list(range(12*i,12*(i+1))) for i in range(71)]
    s=g.ExactGateSim(pack(np.vstack((homogeneous(N),t.T))),N,37,852)
    before=s.v.copy()
    debts={};steps=[front(s,i,w,debts) for i in range(35)]
    assert s.live==852 and all(s.v[i]==0 for i in s.spare)
    equal(s,w,expected.T)
    mid_a=len(s.hmr_targets)
    x,y=layout(35)
    x=[w[j] for j in x];y=[w[j] for j in y]
    synth=s.t_count()
    record=orient.opening(s,x,y)
    equal(s,x[::-1]+y[::-1],canonical.T)
    assert s.live==852 and all(s.v[i]==0 for i in s.spare)
    at_phase=len(s.hmr_targets);assert at_phase==mid_a+37
    a=s.t_count();mid=s.next_mid;ops=s.ops.copy()
    # Phases on both actual rows. Coefficient indices are physical, not a lane oracle.
    phase=ag.phase_probe(s,852);after=s.ops.copy()
    orient.closing(s,x,y,record)
    assert len(s.hmr_targets)==mid_a
    equal(s,w,expected.T)
    ori_back=s.t_count()-a
    back=[backstep(s,i,w,debts) for i in range(34,-1,-1)]
    rec=ag.measurement(s,before,phase,ops,mid,N,a,s.t_count()-a,after)
    assert not debts and synth==sum(k['T'] for k in steps)
    b=sum(k['T'] for k in back);assert b+ori_back==rec['return_T']
    rec.update(data_live=852,pending_HMR_at_phase=at_phase,
               periods=dict(synthesis=synth,orientation=a-synth,undo_orientation=ori_back,undo_synthesis=b),
               input_sha=sha(t),first_sha=sha(expected),last_sha=sha(canonical))
    print('VERIFIED',N,rec['peak_Q'],a,rec['return_T'],rec['periods'],rec['sign_lane_pairs'],flush=True)
    return rec
def main():
    check7();q='--fast' in sys.argv
    counts={};tt=[];yy=[];zz=[]
    for name in ('historical','directed','weighted'):
        src=data6()[COHORTS[name]]
        if q and name=='weighted':src=src[-256:]
        hh=Hs('supported_tape','boundary','unpacked')
        selected=0;events=0
        for pos,s in pieces(src,4096):
            t,m=paired(s[:70],Counter());a,b,k,ok,j=normal(t);eq(k,m)
            x=target(a[:,ok],b[:,ok],m[ok])
            y=orient.canonical(a[:,ok],b[:,ok],m[ok])
            tt.append(t[:,ok].T.astype(np.uint16))
            yy.append(x.T.astype(np.uint16))
            zz.append(y.T.astype(np.uint16))
            selected+=pop(ok);events+=int(j[ok].sum())
            for h,z in zip(hh.values(),(t[:,ok],x,y)):h.update(canonical_bytes(z))
        sums=hexes(hh)
        if not q:
            old=read(R9/'receipts'/'double35.json')['VERIFIED']['cohorts'][name]
            assert selected==old['supported']
            for r in ['supported_tape','boundary']:assert sums[r]==old['hashes'][r]
        counts[name]=dict(rows=len(src),linked=selected,excluded=len(src)-selected,doubles=events,hashes=sums)
    t=np.vstack(tt);y=np.vstack(yy);z=np.vstack(zz);del tt,yy,zz
    rec=joined(t,y,z)
    if not q:
        assert counts['weighted']['linked']==102400 and counts['historical']['linked']==14
        assert counts['weighted']['doubles']==731 and counts['directed']['excluded']==609
        assert rec['failed_values']==rec['failed_phases']==rec['unclean_scratch']==0
    finish9('bridge35',dict(cohorts=counts,physical=rec,
        scope='Continuous measured gate path from paired coefficients to direct true-degree D and B, a phase probe and complete reversal. Excludes extraction, weighted inversion and Chien.'),
        dict(missing=['extraction of paired tape','gaps of length three or greater upstream','weighted inverse and scan','global gates and exact classical bits'],
            full_T=None,full_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
