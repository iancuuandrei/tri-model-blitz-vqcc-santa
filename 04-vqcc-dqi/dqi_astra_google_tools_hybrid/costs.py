# SPDX-License-Identifier: Apache-2.0
"""Exact scoring arithmetic and Google compiler controls for the DQI instance."""
import csv, dataclasses, hashlib, json, math, os, sys
from pathlib import Path
import numpy as np
import kickmix as km
from dqi import verify_submission_dqi as official
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, os.environ["GC"])
sys.path.insert(0, str(Path(os.environ["QT"]) / 'scripts'))
import register_allocator as reg
from dqi_fast_rank import r_of_k

def dump(name, data):
    (ROOT/name).write_text(json.dumps(data, indent=2)+'\n')

def score_control():
    assert official.DEFAULT_NUM_SHOTS==102400 and official.DEFAULT_LOG2_DELTA==-128
    overhead = [r_of_k(i, official) for i in range(7)]
    r=overhead[0]
    assert all(abs(r_of_k(i)-v)<1e-14 for i,v in enumerate(overhead))
    ex=[]
    for q,t in [(900,315398),(930,210045)]:
        ex.append(dict(Q=q,T=t,score=r*q*q*t,ratio_vs_archived_sample=24439463583672.93/(r*q*q*t)))
    budgets=[]
    for q in range(885,941):
        row={'Q':q}
        for target in [317.51,304.51,250,216.41]:
            for k in (0,1,3):
                row[f'T_below_{target}B_k{k}']=math.ceil(target*1e9/(q*q*overhead[k]))-1
        budgets.append(row)
    with (ROOT/'gate_limits.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=budgets[0])
        writer.writeheader()
        writer.writerows(budgets)
    dist=official.optimal_dqi_weights(4095,35,12,2016)**2
    dump('scoring.json',dict(examples=ex,epsilon_plus_0=official.clopper_pearson_upper_bound(0,102400),
        repetition_k0_to_k6=overhead,weight_probabilities=dist.tolist(),mass_below_17=sum(dist[:17]),
        precondition='Mean T is over executed gates. Limits for a strict inequality at each fixed k.'))
    print('score',ex,flush=True)

def google_control():
    import gf2_tower12 as gf
    import cirq_gf2_tower as cgt
    import cirq
    field=km.GF2Field(12)
    poly=field.modulus
    terms=cgt._field_mul_terms(12,poly)
    assert len(terms)==42
    for i in range(12):
        for j in range(12):
            x=0
            for u,v,w in terms:
                if u>>i&1 and v>>j&1:x^=w
            assert x==field.mul(1<<i,1<<j)
    circ,wires=gf.build_gf4096_mul_circuit(poly)
    rng=np.random.default_rng(9548)
    a=np.arange(4096,dtype=np.uint64)
    b=rng.integers(0,4096,size=len(a),dtype=np.uint64)
    c=rng.integers(0,4096,size=len(a),dtype=np.uint64)
    product=np.array([field.mul(int(x),int(y)) for x,y in zip(a,b)],dtype=np.uint64)
    def pack(*words):
        bits=np.concatenate([((w[None,:]>>np.arange(12,dtype=np.uint64)[:,None])&1) for w in words],axis=0)
        return np.packbits(bits,axis=1,bitorder='little').view('<u8')
    result=gf.simulate_circuit_bitsliced(circ,pack(a,b,c))
    assert np.array_equal(result,pack(a,b,product^c))
    count=sum(op.gate==cirq.CCX for op in circ.all_operations())
    assert count==42 and len(circ.all_qubits())==36 and not wires['anc']
    dump('tower_terms.json',dict(modulus=poly,terms=terms,ccx=count,wires=len(circ.all_qubits()),basis_pairs=144,accumulator_cases=len(a)))
    print('tower',poly,count,flush=True)
    import dqi_compiler as dc
    cases=[]
    for packed in [True,False]:
        bm=dc.exact_delta_log_bm_stats(12,35,poly,packed)
        for reuse in [True,False]:
            full=dc.exact_dqi_decoder_stats(12,35,poly,packed=packed,reuse_bm_anc=reuse)
            cases.append(dict(bm=dataclasses.asdict(bm),joint=dataclasses.asdict(full)))
    plans=[]
    for width in [12,24,48]:
        for steps in [3,7,16,33,35]:
            def plan(maxq):
                cap=(maxq-840)//width
                try:return dataclasses.asdict(reg.optimal_pebble_dp(steps,840,width,42 if width==12 else 99,q_exp=2,max_pebbles_cap=cap))
                except (RuntimeError, ValueError,AssertionError):return None
            plans.append(dict(step_width=width,steps=steps,unconstrained=plan(840+steps*width),at940=plan(940)))
    dump('google_controls.json',dict(poly=poly,compiled_models=cases,bennett_plans=plans,
         caveat='A checkpoint step is charged just one product. This is a line-pebbling control. The joint decoder has quantum locations and magnitudes, unlike the phase oracle.'))
    print('Google controls ready')

if __name__=='__main__':
    score_control()
    google_control()
