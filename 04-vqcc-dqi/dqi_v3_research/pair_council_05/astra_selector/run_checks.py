# SPDX-License-Identifier: Apache-2.0
"""Local evidence for check.py. All quantum operations are in check.py."""
import time, json, hashlib
from pathlib import Path
import numpy as np
import psutil
from witness import certificate

def run(c):
    tick=time.monotonic()
    def log(*a):
        print('time',round(time.monotonic()-tick,2),*a,flush=True)
    stats=c.exhaustive()
    log('line and cleanup exhaustive',stats)
    basis_checks=c.verify_linear()
    log('affine transfer',basis_checks)
    cert=certificate()
    log('fixed A=B=0',cert['mixed'])
    old=c.OLD
    data=c.inputs()
    assert data.shape[0]>=102440
    assert c.sha(data[:102440])==old['pair_sha256']
    n=len(data)
    one=(1<<n)-1
    x=data[:,:35]
    assert np.all(x[:,1:]>=x[:,:-1])
    log('fixture',n)
    assert len(c.terms)==42
    for i in range(12):
        for j in range(12):
            assert c.product(c.bits012(1<<i),c.bits012(1<<j))==c.bits012(c.mul(1<<i,1<<j))
    # One fixture generator sweep produces all r suffix polynomials. It supplies D only.
    d=np.ones((n,1),dtype=np.uint16)
    levels={}
    for r in range(1,36):
        y=x[:,35-r]
        dnew=np.zeros((n,r+1),dtype=np.uint16)
        dnew[:,1:]=d
        dnew[:,:r]^=c.vmul(d,y[:,None])
        d=dnew
        if r not in c.LEVELS:continue
        sp=(r<9)
        timing=time.monotonic()
        ledger=c.ledger(r,sp)
        digest=c.sha(d[:102440,:r].copy())
        assert digest==old['cut_hashes'][str(r)][0]
        words=c.pack(d[:,:r])
        frozen=tuple(tuple(w) for w in words)
        assert np.all(d[:,-1]==1)
        # Exact simulation modulo common subexpressions, including the target translation.
        # All HMR coefficients are independent of the two targets AND measurement results.
        inv_input=x[:,35-r:37-r].copy()
        if sp:
            a,b=inv_input.T.copy()
            inv_input[:,0]=a^b
            inv_input[:,1]=c.vmul(a,b)
        target=c.pack(inv_input)
        zeros=[[0]*12,[0]*12]
        arbitrary=c.pack(data[:,35:37]^np.uint16(0x935))
        delta=c.op_pair(zeros,words,one,sp)
        assert delta==target
        def apply(u):
            return [c.xor_word(v,w) for v,w in zip(u,delta)]
        assert apply(target)==zeros
        assert apply(apply(arbitrary))==arbitrary
        assert apply(arbitrary)==c.pack((data[:,35:37]^np.uint16(0x935))^inv_input)
        assert frozen==tuple(tuple(w) for w in words)
        hist=np.bincount(np.count_nonzero(x[:,35-r:],axis=1),minlength=r+1)
        assert np.min(hist)>0
        # Independently re-run the physical core for both starts on small directed packets.
        y2=x[102400:,35-r:]
        d2=c.pack(d[102400:,:r])
        t2=c.pack(inv_input[102400:])
        one2=(1<<len(y2))-1
        assert c.op_pair(t2,d2,one2,sp)==zeros
        trial=c.pack(data[102400:,35:37]^np.uint16(0xA6B))
        assert c.op_pair(trial,d2,one2,sp)==[c.xor_word(e,v) for e,v in zip(t2,trial)]
        levels[r]=dict(**ledger,D_sha256_102440=digest,target_sha256=c.sha(inv_input),
                       k_hist=hist.tolist(),weighted_HMR_coeffs_unique=ledger['AB_HMR']*102400,
                       timing_s=round(time.monotonic()-timing,3))
        log('VERIFIED',r,ledger['layout'],ledger['T'],ledger['peak_Q'])
    op=sum(v['T'] for v in levels.values())
    hm=sum(v['HMR'] for v in levels.values())
    ub=sum(v['AB_HMR'] for v in levels.values())
    lowers={k:2*sum(v[k] for v in cert['emissions'] if v['r']>=9) for k in ('AB','ABH','ABblocks4','ABblocks5')}
    cost0=182794
    lim=290e9/1.1912604648115832/876**2-cost0
    assert lowers['ABblocks5']>lim
    result=dict(VERIFIED=dict(
        scope="16 D-only selectors AB35..9 and SP7,5. Both target starts share the same control and HMR traces. No H or R4 arithmetic replay.",
        weighted=102400,common_directed=40,additional_directed=n-102440,
        pair_sha256_102440=c.sha(data[:102440]),fixture_sha256=c.sha(data),
        values_errors=0,restoration_errors=0,phase_errors=0,
        forward_T=op,inverse_T=op,Q=max(v['peak_Q'] for v in levels.values()),
        HMR_per_direction=hm,weighted_HMR_coefficients_unique=102400*ub,
        shared_trace="Each AB trace executed once on full data. Same controls for forward, inverse and echoed AB calls in SP. Two more independent starts for directed cases.",
        levels=levels,rank_lines=stats,linear_transfer_bit_columns=basis_checks,
        fixed_top=cert,AB35_to_9_T_lower_bounds_both_ways=lowers,
        peak_RSS_bytes=psutil.Process().memory_info().peak_wset,
        time_s=round(time.monotonic()-tick,3)),
        PROJECTED=dict(AB_R4_import=cost0,Q_for_comparison=876,available_joint_exclusive=lim,
                       combined_excluding_H=cost0+2*op,H_forward=None,H_inverse=None,
                       total_T=None,global_Q=None,score=None,build=False))
    result['sources']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (c.HERE/'check.py',c.HERE/'run_checks.py',c.HERE/'witness.py')}
    (c.HERE/'receipt.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    log('T both',op*2,'Q',result['VERIFIED']['Q'],'bound',lowers,'HMR unique',102400*ub)

