# SPDX-License-Identifier: Apache-2.0
"""Reconcile each receipt with the correct circuit and the budget gates."""
from pathlib import Path
import math,json,hashlib,sys
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def candidate(path):
    r=ROOT/path
    b,v,d,m,l,a=[read(r/(k+'.json')) for k in ('build','vqk','domain','measurement_proof','stages','affine_proof')]
    kmb=b['kmb_sha256']
    assert v['circuit_sha256']==l['kmb_sha256']==kmb
    if (r/'invsqrt.kmb').exists():assert sha(r/'invsqrt.kmb')==kmb
    if (r/'invsqrt.kmx').exists():assert sha(r/'invsqrt.kmx')==b['kmx_sha256']
    assert m['kmx_sha256']==a['kmx_sha256']==d['kmx_sha256']==b['kmx_sha256']
    assert v['status']=='PASS' and v['failed_shots']==m['residual_signs']==0
    assert v['verified_shots']==m['domain']==d['rows']==a['rows']==3133452
    assert m['scratch_clean'] and m['input_restored'] and d['input_restored'] and d.get('scratch_clean',d.get('clean_scratch'))
    assert v['num_qubits']==d['qubits']==b['peak'] and d['phase_mismatches']==d['mask_mismatches']==0
    assert v['min_margin_units']==d['margin'] and v['run']['threads']==2
    assert v['rotation_count']==d['observables'] and v['t_count']==l['direct_t']
    assert v['num_ops']==b['operations'] and sum(z['expected'] for z in l['stages'])==l['expected_toffolis']
    stages={}
    for z in l['stages']:
        name=z['stage']
        group=next((k for k,t in {'DIV1':('DIV1',),'DIV2':('DIV2',),'HO':('HO_','FIVE','LIFT','REC_','RECOVER'),'MAIN':('BM',)}.items() if name.startswith(t)),name)
        stages[group]=stages.get(group,0)+z['expected']
        assert z['expected']==z['forward']+z['reverse']
    q=b['peak'];rot=l['rotation_equivalents']+l['direct_t']/4
    assert abs(q*(sum(stages.values())+rot)-l['expected_score'])<1e-6
    assert abs(q*(v['toffoli_count']+rot)-v['score'])<1e-6
    return dict(circuit_sha256=kmb,kmx_sha256=b['kmx_sha256'],Q=q,phase_charge=rot,stages=stages,
                analytical=l['expected_score'],vqk=v['score'],failures=0,domain=d['rows'],residual_signs=m['residual_signs'],
                branch_intervals=m['conditional_intervals'],branch_assignments=m['assignments_checked'],
                margin=d['margin'],measurements=m['measurements'],arithmetic=l['expected_toffolis'],
                reductions_to_targets={str(t):(l['expected_score']-t)/q for t in (61000,58583.97,58500,57500)})
def main():
    all_results={k:candidate(k) for k in ['src/output','direct/lean','dd/balanced']}
    best=min(all_results,key=lambda k:all_results[k]['vqk'])
    z=all_results[best]
    assert best=='src/output' and z['vqk']>=61000
    r=ROOT/'receipts'
    ao=read(ROOT/best/'alloutcome.json')
    assert ao['n_rows']==z['domain'] and ao['verdict']=='EQUIVALENT_ON_ACTIVATING_SAMPLES'
    assert ao['child']==z['kmx_sha256'][:12] and not ao['targets_skipped'] and not ao['uncovered_targets']
    assert read(ROOT/best/'cost_proof.json')['analytical_score']==z['analytical']
    win,linux=[json.loads((r/('rebuild_'+p+'.log')).read_text().splitlines()[-1]) for p in ['win','wsl']]
    assert win['matched']==linux['matched']
    for path,digest in win['matched'].items():assert sha(ROOT/'src'/path)==digest
    dd=read(r/'dd_word.json');a=read(r/'adder_native.json')
    assert dd['adder']==a['symbolic'] and dd['inputs']==z['domain']
    assert dd['low_replay_errors']==dd['inverse_replay_errors']==dd['carry_recovery_errors']==0
    assert read(r/'carry.json')['high_add_failures']==0
    assert read(r/'workspace.json')['gross_available']==11.75
    info=dict(paths=all_results,winner=best,source=sha(ROOT/'source.zip'),rebuilds=[win,linux],
        verifier_trigger=61000,official_salts_run=[],uploads=0,
        note='All scores are local vqk screens. No score met the requested three-salt gate.')
    print(json.dumps(info,indent=2))
    (ROOT/'verification.json').write_text(json.dumps(info,indent=2)+'\n',newline='\n')
if __name__=='__main__':main()
