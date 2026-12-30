# SPDX-License-Identifier: Apache-2.0
"""Conditional counting bounds, external checks of two council failure modes, and budgets."""
from pathlib import Path
import math, json, runpy, os, time, ctypes, hashlib
from math import comb
root=Path(__file__).resolve().parents[1]
assert __debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")==""
job=runpy.run_path(str(root/'chair'/'limit.py'))['limit_this_process']()
m=runpy.run_path(str(root/'chair'/'measure.py'))
np=m['np']; ps=m['ps']; dll=m['dll']; a=m['a2']
dll.obstacle_trials.argtypes=[ctypes.c_int,a,a,a,a]
dll.obstacle_trials.restype=None
def check(k,x,e):
    out=np.zeros((len(k),8),dtype=np.uint16)
    dll.obstacle_trials(len(k),k,x,e,out)
    return out
def collisions(fibers,size,k):
    # For additive maps on nonzero inputs, one fiber lacks x=0.
    short=fibers*size==4096
    assert fibers*size in (4095,4096)
    nd=comb(fibers,k)*size**k
    if short and k:nd-=comb(fibers-1,k-1)*size**(k-1)
    return (comb(4095,k)-nd)/comb(4095,k)
def projection(p):
    return {f:math.fsum(float(p[k])*collisions(cnt,b,k) for k in range(36))
        for f,cnt,b in (('s1',2048,2),('s2',1024,4),('s6',64,64),('norm65',63,65))}
def obstruction():
    N=comb(4095,35)
    covers={"any_fixed_nonzero_projection_raw":70**35,"one_slot_raw":70*comb(69,34),
        "same_coefficient_all_raw":comb(70,35),"nonconstant_projection_scaled":69**35}
    r={}
    for name,c in covers.items():
        h=((N-1)//c).bit_length()
        assert c*(1<<(h-1))<N<=c*(1<<h)
        r[name]={"max_supports_per_polynomial":c,"log2_ratio":math.log2(N/c),"min_support_bits":h}
    return r
def forced():
    f=runpy.run_path(str(root/'chair'/'scale.py'))
    mul=f['multiply'];pows=f['x'];lg=f['lg']
    w=np.arange(36,dtype=np.uint16)
    X=np.tile(np.arange(1,36,dtype=np.uint16),(36,1))
    E=np.zeros_like(X)
    for k in range(1,36):
        for x in range(1,k+1):
            v=x
            for y in range(1,k+1):
                if x!=y:v=mul(v,x^y)
            E[k,x-1]=pows[(-int(lg[v]))%4095]
    r=check(w,X,E)
    assert r[:,7].tolist()==[max(k-1,0) for k in range(36)]
    assert r[:,4].tolist()==[int(k>1) for k in range(36)]
    return dict(n=len(w),leading_zero_run_by_k=r[:,7].tolist(),support_k35=X[-1].tolist(),
                amplitudes_k35=E[-1].tolist())
def main():
    start=time.monotonic()
    p=m['prob']()
    rng=np.random.default_rng(m['seed'])
    n=m['n']
    sha=hashlib.sha256()
    data=[]
    for _ in range(0,n,512):
        k=rng.choice(36,size=512,p=p).astype(np.uint16)
        x=np.stack([rng.choice(4095,size=35,replace=False)+1 for _ in range(512)]).astype(np.uint16)
        e=rng.integers(1,4096,size=(512,35),dtype=np.uint16)
        mask=rng.integers(0,4096,size=(512,35),dtype=np.uint16)
        for t in (k,x,e,mask):sha.update(t.tobytes())
        data.append(check(k,x,e))
    old=json.loads((root/'receipts'/'unit_derivative.json').read_text(encoding="utf-8"))['VERIFIED']
    assert sha.hexdigest()==old['cohort_SHA256']
    allr=np.concatenate(data)
    expected=projection(p)
    event=list(expected)+["QD_denominator_zero","any_leading_minor_zero","even_leading_minor_zero"]
    rates={s:int(allr[:,i].sum()) for i,s in enumerate(event)}
    for f,pr in expected.items():assert abs(rates[f]/n-pr)<6*math.sqrt(pr*(1-pr)/n)+5/n
    v={"n":n,"shared_cohort_SHA256":sha.hexdigest(),"k35_probability_eigh":float(p[35]),
       "probabilities_exact_combinatorics_float_weight_law":expected,"event_counts":rates,
       "max_consecutive_zero_minors_hist":m['hist'](allr[:,7]),"crosscheck_every_minor_shots":n//256,
       "directed_inverse_derivative":forced(),"last_HMR_bounds_given_S_and_support_bits":obstruction(),
       "supports_k35":comb(4095,35),"promise_min_injective_bits":(sum(comb(4095,i)*4095**i for i in range(36))-1).bit_length()}
    scans=[json.loads((root/'receipts'/name).read_text(encoding="utf-8"))["VERIFIED"] for name in ("scan.json","scan_scaled.json")]
    assert scans[0]['cohorts']==scans[1]['cohorts']
    for scan in scans:
        assert scan["ledger"]["T"]==20125 and scan["ledger"]["peak_local_Q"]==861
        assert scan["phase_errors"]==scan["HMR_coefficient_errors"]==scan["pointer_errors"]==scan["input_or_reset_errors"]==0
        assert scan["ledger"]["classical_bits_total"]<699050
    R0=math.log(2)/-math.log(.5+2*math.sqrt(-math.expm1(-128*math.log(2)/102400)))
    v["R0"]=R0
    v["same_scan_inputs"]=True
    v["peak_RSS_bytes"]=ps.memory_info().peak_wset
    assert v["peak_RSS_bytes"]<400000000
    v["seconds"]=round(time.monotonic()-start,3)
    budgets={q:290e9/R0/q**2-20125 for q in (861,862,865,875,889)}
    out={"VERIFIED":v,"PROJECTED":{"combined_conversion_budget_exclusive":budgets,"achieved":False}}
    (root/'receipts'/'obstructions.json').write_text(json.dumps(out,indent=2)+'\n',encoding="utf-8")
    print(json.dumps({key:item for key,item in v.items() if key not in ('directed_inverse_derivative','last_HMR_bounds_given_S_and_support_bits')},indent=2))
if __name__=="__main__":main()
