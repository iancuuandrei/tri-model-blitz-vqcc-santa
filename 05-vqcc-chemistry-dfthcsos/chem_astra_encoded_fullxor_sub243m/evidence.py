# SPDX-License-Identifier: Apache-2.0
"""Bind a family to the independent symbolic checks and the official salts."""
import hashlib,json,math,zipfile,sys
from pathlib import Path
import numpy as np
from window import GENERIC,extract,FREE,span
from synth import deadmask
from chem import decode,step
from gauges import ranks
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):
    return json.loads(Path(p).read_text())
def record():
    old=load('seed/best.default.json')
    proof=load('best.proof.json')
    checks=load('best.negative.json')
    assert set(checks.values())=={'rejected'}
    rec=load('best.receipt.json')
    assert digest('best.zip')==rec['zip_sha256']
    with zipfile.ZipFile('best.zip') as z:
        assert len(z.namelist())==16 and z.testzip()==None
        for f,h in rec['sha256'].items():
            assert digest(Path('best')/f)==h==hashlib.sha256(z.read('dfthcsos/'+f)).hexdigest()
    inputs=load('official-inputs.json')
    assert inputs==load('seed/official-inputs.json')
    assert inputs['verifiers/dfthcsos/verify.py']==rec['official_verifier_sha256']
    results=[]
    for s in rec['salts']:
        r=load('best.'+(s or 'default')+'.json')
        assert r['status']=='PASS' and r['submission_sha256']==rec['canonical_sha256']
        assert r['verified_shots']==78016 and r['batch_size']==5 and r['brot']==7
        assert r['resources']['angles_toffoli_per_pass']==proof['ccx_per_pass']
        assert r['score']==r['toffoli_count']*r['lambda_eff']*r['num_qubits']
        assert r['metrics']['error_1']<=.02 and r['metrics']['error_2']<=.02 and r['lambda_eff']<=46.87
        results.append(dict(salt=s,shots=r['verified_shots'],score=r['score'],status=r['status']))
    assert len(set(t['score'] for t in results))==1 and len(results)==3
    assert sum(t['shots'] for t in results)==rec['total_shots']==234048
    txt=Path('best.engine.log').read_text().splitlines()
    info=json.loads(txt[0])['engine_info']
    engine=json.loads('\n'.join(txt[1:]))
    assert all(r[j]==engine[j] for j in ('score','submission_sha256','verified_shots','status'))
    z=np.load('best/submission.npz')
    t0=np.load('seed/plans/factor.npz')
    for key in z:
        if key!='angle_words':assert np.array_equal(z[key],t0[key])
    w=z['angle_words'];orig=t0['angle_words'];edges=z['tree_edges']
    assert z['W'].shape==(9,127,45) and w.shape==(1219,75) and z['U'].shape==(9,127,76)
    dm=deadmask(orig,edges);different=w!=orig
    assert not np.any(different&~dm)
    changes=int(different.sum())
    du=float(np.max(abs(decode(w*step,edges)-decode(orig*step,edges))))
    assert du<1.e-14
    ranks47=ranks(w)
    source=load('plans/plan.json')
    audit=load('best.qhdl.json')
    report=[]
    for k,row in enumerate(proof['loaders']):
        assert row['k']==k and row['word_controls']==row['z_pow']==0
        assert row['arbitrary_target_bits']==35 and row['valid_addresses']==1219
        assert row['phase_coefficients_zero'] and row['clean_workspace'] and row['qubits']<=128
        assert row['sha256']==rec['sha256'][f'angle_k_{k}.kmb']
        meta=source['plans'][k]
        assert meta['cost']==row['ccx'] and meta['sha256']==digest(f'plans/angle_k_{k}.plan')
        assert audit[k]['measure_first']['toffoli_saving_static']==0 and audit[k]['free_total']==0
        assert audit[k]['recolour']['equivalence']['status']=='EQUIVALENT'
        assert audit[k]['recolour']['proof']['phase_coefficients_zero']
        additional={}
        if k in GENERIC:
            terms,made,indices=extract(f'plans/angle_k_{k}.plan')
            demand=[h for y,z1,a,b,f in terms for h in (a,b)]
            needed=len(span(FREE+demand))-len(FREE)
            assert len(made)+4+len(terms)==row['ccx']
            additional=dict(bank_creations=len(made),distinct_bank_directions=needed,low_products=4,
                mixed_products=len(terms),fixed_cover_floor=4+needed+len(terms),method='3|8 encoded scratch')
        else:
            additional=dict(fixed_cover_floor=row['ccx'],method='4|7 C-4',cache=79,mixed_products=row['ccx']-79)
        report.append(dict(**row,**additional,mixed_rank_47=ranks47[k],base=meta['base'],saved=meta['base']-row['ccx'],from_plan=meta['source']))
    assert len(report)==15 and sum(t['ccx'] for t in report)==proof['ccx_per_pass']
    floor=sum(t['fixed_cover_floor'] for t in report)
    fixed=r['resources']['heuristic_toffoli']
    targets=[]
    for limit in (251511662,243995920):
        bound=math.ceil((limit/(r['lambda_eff']*r['num_qubits'])-fixed)/2)-1
        targets.append(dict(strictly_below=limit,met=r['score']<limit,required_max_ccx=bound,
            further_cuts=proof['ccx_per_pass']-bound,minimum_cover_or_chemistry_cuts=floor-bound))
    omission=[]
    for d in range(6,11):
        p=load(f'thin{d}.proof.json')
        folder='masks2' if d%2==0 else 'masks_extra'
        rows=[next(v for v in load(f'{folder}/report{k}.json') if v['omitted']==d) for k in range(15)]
        for k,x in enumerate(rows):
            assert x['terminal_closed'] and x['ccx']==p['loaders'][k]['ccx'] and x['retained_rank']==d
            assert x['qubits']==p['loaders'][k]['qubits']
            assert p['loaders'][k]['phase_coefficients_zero'] and not p['loaders'][k]['word_controls']
        omission.append(dict(omitted=d,qubits=p['max_qubits'],ccx=p['ccx_per_pass'],full_xor=len(rows),
             original_ccx=sum(x['original'] for x in rows),orders=sum(x['screened'] for x in rows),
             retained_rank=[x['retained_rank'] for x in rows],trials='profiles per initial partition plus terminal repair'))
    studies={}
    for name in ['planted15','priority','bridge1','bridge15']:
        y=load(name+'.json')
        studies[name]={x:y[x] for x in ('device','extra_relations','changes','metrics','eligible')}
        assert not y['eligible']
    frozen=None
    if Path('fixed.receipt.json').exists():
        receipt=load('fixed.receipt.json')
        assert receipt['sha256']['submission.npz']==load('seed/best.receipt.json')['sha256']['submission.npz']
        assert receipt['zip_sha256']==digest('fixed.zip')
        rows=[load('fixed.'+(s or 'default')+'.json') for s in receipt['salts']]
        assert len(rows)==3 and receipt['total_shots']==234048
        assert all(t['submission_sha256']==receipt['canonical_sha256'] and t['status']=='PASS' and t['verified_shots']==78016 for t in rows)
        with zipfile.ZipFile('fixed.zip') as archive:
            assert len(archive.namelist())==16 and archive.testzip()==None
            for f,h in receipt['sha256'].items():
                assert digest(Path('fixed')/f)==h==hashlib.sha256(archive.read('dfthcsos/'+f)).hexdigest()
        p=load('fixed.proof.json')
        assert len(p['loaders'])==15 and all(t['resources']['angles_toffoli_per_pass']==p['ccx_per_pass'] for t in rows)
        assert all(x['clean_workspace'] and x['phase_coefficients_zero'] and x['word_controls']==x['z_pow']==0 and x['arbitrary_target_bits']==35 and x['qubits']<=128 for x in p['loaders'])
        frozen=dict(status='PASS',identical_numerical_file=True,archive='fixed.zip',ccx=p['ccx_per_pass'],
            score=rows[0]['score'],total_shots=receipt['total_shots'],zip_sha256=receipt['zip_sha256'],
            submission_npz_sha256=receipt['sha256']['submission.npz'])
    if Path('bridge15_compiled/report.json').exists():
        studies['bridge15']['compiler_trials']=load('bridge15_compiled/report.json')
        if Path('excluded_trial.proof.json').exists():
            trial=load('excluded_trial.proof.json')
            assert len(trial['loaders'])==15
            studies['bridge15']['symbolic_ccx_per_pass']=trial['ccx_per_pass']
            studies['bridge15']['admitted']=False
    return dict(status=r['status'],scope='Real FeMoCo76o113e local dfthcsos only',target_met=any(t['met'] for t in targets),
        shape=[9,127,45],batch_size=5,brot=7,ccx_per_pass=proof['ccx_per_pass'],score=r['score'],
        baseline_score=old['score'],baseline_ccx=int(old['resources']['angles_toffoli_per_pass']),
        saved_score=old['score']-r['score'],saved_ccx=sum(x['saved'] for x in report),
        metrics=r['metrics'],qubits=r['num_qubits'],max_loader_qubits=proof['max_qubits'],toffoli_count=r['toffoli_count'],
        operations=r['num_ops'],reaction_depth=r['reaction_depth'],total_shots=rec['total_shots'],salts=results,
        hmr_phase_coefficients=sum(x['measurements'] for x in report),negative_controls=checks,
        targets=targets,fixed_cover_floor=floor,conditional_assumptions='Keep all ten C-4 plans, the same low products, 3|8 output product controls and fan-outs. Charge one creation per independent high direction beyond the eight free bank bits and constant. Not a universal bound.',
        word_changes_from_certified=changes,live_changes=0,decoded_max_change=du,loaders=report,omission=omission,
        fixed_numerical_control=frozen,numerical_trials=studies,engine=dict(status=engine['status'],score=engine['score'],fcidump=info['fcidump'],simulate_s=info['simulate_s'],fcidump_s=info['fcidump_s']),
        hashes=dict(submission=rec['canonical_sha256'],best_zip=rec['zip_sha256'],official_verifier=rec['official_verifier_sha256']),
        kernel_upload=False,seed_source_zip_sha256='6aa4a4333f4fff84645af79ca870c3480340acdad0b41000e87059b88a708bd9')
if __name__=='__main__':
    data=record()
    Path('RESULTS.json').write_text(json.dumps(data,indent=2)+'\n')
    print({k:data[k] for k in ['score','ccx_per_pass','saved_ccx','fixed_cover_floor','targets','omission']})
