# SPDX-License-Identifier: Apache-2.0
"""Validate the final numerical ledgers. No fabricated score for m=6."""
from pathlib import Path
import hashlib,json,math
from stage import sha
from audit_cost import count
from binary import encode
HERE=Path(__file__).resolve().parent
def read(name):return json.loads((HERE/name).read_bytes())
def complete(name):
    folder=HERE/name/'output'
    kmx=folder/'invsqrt.kmx';kmb=folder/'invsqrt.kmb'
    assert encode(kmx.read_text())==kmb.read_bytes()
    stage=read(folder/'stages.json')
    audit=count(kmx)
    assert stage['expected_toffolis']==audit['expected']
    phase=stage['rotation_equivalents']+stage['direct_t']/4
    q=max(x['peak'] for x in stage['stages'])
    assert stage['expected_score']==q*(phase+audit['expected'])
    h=sha(kmb)
    assert h==stage['kmb_sha256']
    checks={}
    for f in ('google1','vqk','google64'):
        path=folder/(f+'.json')
        if not path.exists():continue
        row=read(path)
        assert row['circuit_sha256']==h and row['status']=='PASS'
        assert row['verified_shots']==3133452*(64 if f=='google64' else 1)
        checks[f]=dict(score=row['score'],shots=row['verified_shots'])
    if name=='skip':
        a=read(folder/'measurement_proof.json');b=read(folder/'domain.json')
        assert b['kmx_sha256']==sha(kmx)==a['kmx_sha256']
        assert len(a['scenarios'])==8 and a['domain']==b['rows']==3133452
        assert not a['residual_signs'] and not b['phase_mismatches'] and not b['mask_mismatches']
        assert 'google64' in checks
    return dict(name=name,qubits=q,arithmetic=audit['expected'],phase=phase,sha256=h,
        expected=stage['expected_score'],saved_to_reach_strict_target_more_than=(stage['expected_score']-58000)/q,checks=checks)

def summary():
    a=complete('engine');b=complete('skip')
    assert a['arithmetic']-b['arithmetic']==1
    u=complete('u5');su=complete('skip_u5')
    assert u['expected']==a['expected']+9 and su['expected']==b['expected']+9
    r=read('m6_0/u5_bridge.json');low=read('m6_0/compress6.json');proof=read('m6_0/u5_bound.json')
    previous=read('m6_0/clean_bridge.json')
    assert r['front']['expected']==previous['front']['expected']-2.75 and r['back']==previous['back']
    assert r['margin']==previous['margin'] and r['strict_budget_remaining']==previous['strict_budget_remaining']+2.75
    assert r['domain']==r['distinct_back_inputs']==3133452 and r['margin']==28958391
    for name,p in zip(('u5_front','back_without_t'),r['proofs']):
        path=HERE/'m6_0'/(name+'.kmx')
        assert sha(path)==p['kmx_sha256'] and not p['residual_signs']
        assert p['scratch_clean'] and p['input_restored']
        assert count(path)==r['front' if name=='u5_front' else 'back']
    assert sha(HERE/'m6_0/low6.kmx')==low['kmx_sha256']
    assert low['products']==count(HERE/'m6_0/low6.kmx')['expected']
    fixed=r['front']['expected']+r['back']['expected']+r['phase']
    lb=proof['forward_min']+proof['reverse_min']
    assert math.isclose(35*(fixed+low['products']+lb),proof['score_floor_for_fixed_stages'])
    v=dict(complete_circuit=False,Q=35,measured_front=r['front']['expected'],measured_back=r['back']['expected'],
        phase=r['phase'],strict_budget_for_missing_conversion=58000/35-fixed,
        missing='gate implementation of P to U and inverse; phase and scratch cleanup during that conversion',
        low_square=low['products'],remaining_if_separate=58000/35-fixed-low['products'],
        lower_bound_after_separate_low_square=lb,score_floor_separate=proof['score_floor_for_fixed_stages'],
        test_domain=r['domain'],margin=r['margin'])
    agents=read('agents.json')
    assert len({x['lane']for x in agents})==9
    assert all(x['executedModel']=='gemini-4-neon-xhigh' and x['terminalStatus']=='completed' for x in agents)
    doc=dict(control=a,complete_candidate=b,m6=v,agents=agents,norm_36_tests=[u,su])
    (HERE/'results.json').write_text(json.dumps(doc,indent=2)+'\n')
    print(a['expected'],b['expected'],v['strict_budget_for_missing_conversion'],v['score_floor_separate'])
if __name__=='__main__':summary()
