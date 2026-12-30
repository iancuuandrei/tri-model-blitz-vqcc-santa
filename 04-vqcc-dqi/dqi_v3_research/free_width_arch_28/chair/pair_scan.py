# SPDX-License-Identifier: Apache-2.0
"""Measured reversible chain. Nothing is reloaded between operations.
The input tape (when requested) is prepared by a separate word oracle.
"""
from direct17 import *
from dense_p import scan_short
from three_scan import reference
import first_column as fc
import placed
def inputs28(quick,tape):
    x,raw,oracle,sup=witness(quick)
    if not tape:return x,x,raw,oracle,dict(numerator='P',domain='all R27 rows')
    # The R13 simple clock is first tested on the entire weighted cohort,
    # including all actual stops. Do not select any inputs by their digits.
    n=len(x)-1337
    raw=raw[:n].copy();x=x[:n].copy();del oracle
    oracle=reference(quick)
    assert n==oracle[2] and oracle[3]==sup
    a=make_A(x,raw);t=np.empty((n,70),np.uint16)
    bad=[]
    for start in range(0,n,2048):
        ix=slice(start,start+2048)
        u,ok=placed.extraction(raw[ix].T[::-1].astype(np.int32))
        if not ok.all():bad.extend((start+np.flatnonzero(~ok)).tolist())
        t[ix]=u.T
        if ok.all():
            d,p=placed.synth_word(u)
            w=a[ix].T.astype(np.int32)
            lam=mul(d[35],I[w[35]])
            assert lam.all()
            eq(np.vstack((d,p)),mul(w,lam))
            a[ix]=np.vstack((d,p)).T
    assert not bad,(len(bad),bad[:8])
    print('VERIFIED supplied tape',n,sha(t),sha(a),flush=True)
    return t,a,raw,oracle,dict(numerator='A',domain='entire R27 weighted cohort, reversed',non_simple_on_cohort=0)
def integrated(quick,tape,cap,kernel=convert_gates,adapter=adapt,folded=None,make_input=inputs28,gain=None,word_oracle=convert):
    x,t,raw,oracle,details=make_input(quick,tape)
    column=fc if folded is None else folded
    n=len(x);inwidth=x.shape[1]*12
    raw_sha=sha(raw);x_sha=sha(x);t_sha=sha(t)
    opening,detail=dense_opening(oracle,raw);del raw
    layers=A.build_padding_family() if folded is None else folded.family()
    v,_=padded(t,layers)
    k,errors,reasons=word_oracle(v)
    assert not errors,errors[:5]
    gc.collect()
    s=g.ExactGateSim(pack(x.T),n,cap-inwidth,inwidth)
    before=s.v.copy();initial=[list(range(12*i,12*(i+1))) for i in range(inwidth//12)]
    ledger={};track={}
    def charge(key,op,*args):
        t=s.t_count();mid=s.next_mid;ops=s.ops.copy()
        ret=op(s,*args)
        ledger[key]=s.t_count()-t
        track[key]=dict(start=mid,end=s.next_mid,pending=len(s.hmr_targets),ops=dict(s.ops-ops),live=s.live)
        return ret
    if tape:w,stash,_=charge('column',column.synth,initial)
    else:w=initial
    compare(s,w,t if folded is None else v)
    base=s.hmr_targets.copy(),s.hmr_paid.copy()
    del x,t
    f={} if folded is not None else charge('adapt',adapter,w[:36],w[36:],layers,cap)
    compare(s,w,v);assert (s.hmr_targets,s.hmr_paid)==base
    front=charge('convert',kernel,w)
    compare(s,w,k)
    pending=s.hmr_targets.copy(),s.hmr_paid.copy()
    print('VERIFIED before scan',n,ledger,s.peak,len(pending[0]),flush=True)
    phase,scan=charge('scan',scan_short,w[:36],w[36:],oracle,int(oracle[1].sum()),cap-863,factors()[int(tape)] if gain is None else gain)
    assert scan.pop('phase_bits')==phase==s.phase
    compare(s,w,k)
    assert (s.hmr_targets,s.hmr_paid)==pending
    del pending
    back=charge('restore',kernel,w,True)
    compare(s,w,v);assert (s.hmr_targets,s.hmr_paid)==base
    b={} if folded is not None else charge('unadapt',adapter,w[:36],w[36:],layers,cap,True)
    assert b==f and (s.hmr_targets,s.hmr_paid)==base
    if tape:charge('undo_column',column.undo,initial,stash)
    s.check_clean()
    assert s.v==before and not s.hmr_targets and not s.hmr_paid
    assert s.t_count()==sum(ledger.values()) and s.phase==phase
    assert s.hmr_checked_lanes==s.next_mid*n and s.peak==cap
    phase^=opening
    detail.update(combined_phase_sha=hashlib.sha256(phase.to_bytes((n+7)//8,'little')).hexdigest(),
                  combined_phase_ones=phase.bit_count())
    if folded is not None and not quick:
        previous=load(ROOT/'receipts'/'tape_scan.json')['VERIFIED']
        assert detail==previous['opening']
        for field in ('mask_sha','phase_sha','support_sha','selector_lane_pairs','root_incidents','total_incidences'):
            assert scan[field]==previous['scan'][field],field
    if not tape and not quick and make_input is inputs28:
        dense=load(ROOT/'receipts'/'dense_p.json')['VERIFIED']
        for field in ('mask_sha','phase_sha','support_sha','selector_lane_pairs','root_incidents','total_incidences'):
            assert scan[field]==dense['physical'][field],field
        assert detail==dense['opening']
    r=dict(rows=n,peak_Q=s.peak,total_T=s.t_count(),ledger=ledger,lifetimes=track,forward_converter=front,
           return_converter=back,adapter_each_way=f,HMR=s.next_mid,sign_lane_pairs=s.hmr_checked_lanes,
           source_sha=x_sha,raw_sha=raw_sha,pair_sha=t_sha,padded_sha=sha(v),scan_sha=sha(k),
           scan=scan,opening=detail,failed_values=0,failed_phases=0,unclean_scratch=0,**details)
    print('VERIFIED connected',n,s.peak,ledger,s.t_count(),s.hmr_checked_lanes,flush=True)
    return r
def run(tape=False):
    v=integrated('--fast' in sys.argv,tape,877 if tape else 876)
    finish('tape_scan' if tape else 'pair_scan',v,
           scope='Reversible measured circuit from '+('the supplied simple tape' if tape else 'D*,P*')+' to phase and back. Raw preparation and general singularity handling are outside the circuit.')
if __name__=='__main__':run()
