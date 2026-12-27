# SPDX-License-Identifier: Apache-2.0
"""Bind a rechecked archive, solver logs, certificates and per-loader hashes."""
from pathlib import Path
import math,json,zipfile,hashlib
import numpy as np
from banks import extract,span,FREE
from chem import decode,step
from synth import deadmask
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(path):return digest(Path(path).read_bytes())
def load(name):return json.loads(Path(name).read_text())
def save(path,data):Path(path).write_bytes((json.dumps(data,indent=2,ensure_ascii=False)+'\n').encode())
def verify():
    receipt=load('best.receipt.json')
    proof=load('best.proof.json')
    audit=load('best.qhdl.json')
    plans=load('plans/plan.json')
    upstream=load('official-inputs.json')
    for f,h in upstream.items():assert sha(Path('../../data/official')/f)==h
    assert receipt['official_verifier_sha256']==upstream['verifiers/dfthcsos/verify.py']
    assert sha('best.zip')==receipt['zip_sha256']
    with zipfile.ZipFile('best.zip') as archive:
        assert len(archive.infolist())==16 and archive.testzip() is None
        for f,h in receipt['sha256'].items():
            assert h==sha(Path('best')/f)==digest(archive.read('dfthcsos/'+f))
    orig=dict(np.load('guarded.npz'))
    sub=dict(np.load('best/submission.npz'))
    assert sha('guarded.npz')==plans['parent_numerical_sha256']
    assert set(orig)==set(sub)
    for k in orig:
        assert np.array_equal(sub[k],np.load('plans/factor.npz')[k])
        if k!='angle_words':assert np.array_equal(sub[k],orig[k])
    a,b=orig['angle_words'],sub['angle_words']
    assert not np.any((a!=b)&~deadmask(a,orig['tree_edges']))
    assert int(np.sum(a!=b))==plans['changed_dead_words']
    assert np.max(abs(decode(a*step,orig['tree_edges'])-decode(b*step,sub['tree_edges'])))<1.e-13
    salts=receipt['salts']
    assert len(set(salts))==3
    runs=[load('best.'+(s or 'default')+'.json') for s in salts]
    z=runs[0]
    for run in runs:
        assert run==z and run['status']=='PASS' and run['verified_shots']==78016
        assert run['submission_sha256']==receipt['canonical_sha256']
    assert sum(r['verified_shots'] for r in runs)==receipt['total_shots']==234048
    assert len(proof['loaders'])==len(audit)==len(plans['plans'])==15
    values=[];overhead=0
    base=[262,260,234,232,235,260,236,262,235,232,232,263,235,232,232]
    for k,(p,m,g) in enumerate(zip(proof['loaders'],audit,plans['plans'])):
        assert p['k']==m['slot']==g['k']==k and g['ccx']==p['ccx']
        assert sha(p['source'])==g['plan_sha256']
        assert receipt['sha256'][f'angle_k_{k}.kmb']==p['sha256']==m['measure_first']['sha256']
        assert p['word_controls']==p['z_pow']==0 and p['qubits']<=128
        assert p['clean_workspace'] and p['phase_coefficients_zero']
        assert p['valid_addresses']==1219 and p['arbitrary_target_bits']==35
        assert m['free_total']==m['measure_out_chosen']==m['measure_first']['toffoli_saving_static']==0
        assert m['recolour']['equivalence']['status']=='EQUIVALENT'
        assert m['recolour']['width_out']==p['qubits'] and m['recolour']['proof']['ccx']==p['ccx']
        if 'planes' in g:
            terms,generated,_=extract(p['source'])
            rank=len(span([*FREE,*[v for _,_,x,y,_ in terms for v in (x,y)]]))-len(span(FREE))
            assert len(generated)==g['creations'] and len(terms)==g['planes']
            info=dict(engine='3|8',low_ands=4,window_creations=g['creations'],output_products=g['planes'],required_bank_rank_modulo_free=rank)
            overhead+=len(generated)-rank
        else:
            assert p['ccx']==79+sum(i['products'] for i in g['groups'])
            info=dict(engine='4|7 C-4',low_ands=11,bank_ands=68,output_products=p['ccx']-79,group_costs=[i['products'] for i in g['groups']])
        values.append(dict(**p,**info,original_ccx=base[k],saved=base[k]-p['ccx']))
    tests=load('best.negative.json')
    assert len(tests)==6 and set(tests.values())=={'rejected'}
    ccx=sum(p['ccx'] for p in values)
    assert proof['ccx_per_pass']==z['resources']['angles_toffoli_per_pass']==ccx
    assert z['toffoli_count']==6422+2*ccx and z['num_qubits']==405
    assert z['score']==z['lambda_eff']*z['toffoli_count']*405
    assert max(z['metrics']['error_1'],z['metrics']['error_2'])<=.02
    assert z['metrics']['lambda_eff']<=46.87
    assert sum(p['ops'] for p in values)==z['num_ops']
    unit=2*z['lambda_eff']*405
    gates=[]
    for threshold in (251510000,243996000,233000000):
        maxcc=math.ceil((threshold/(405*z['lambda_eff'])-6422)/2)-1
        gates.append(dict(strict_score_threshold=threshold,max_ccx=maxcc,additional_savings_needed=ccx-maxcc,met=z['score']<threshold))
    gates.insert(1,dict(strict_score_threshold=243995920.04753435,max_ccx=3216,additional_savings_needed=ccx-3216,met=z['score']<243995920.04753435))
    assert load('regeneration.json')['members']==receipt['sha256']
    report=dict(status='PASS',target_met=gates[0]['met'],submission_scope='local dfthcsos only',shape=list(sub['W'].shape),
        ccx_per_pass=ccx,score=z['score'],metrics=z['metrics'],qubits=z['num_qubits'],toffoli_count=z['toffoli_count'],
        batch_size=z['batch_size'],brot=z['brot'],total_shots=receipt['total_shots'],
        salts=[dict(salt=s,shots=r['verified_shots'],score=r['score'],status=r['status']) for s,r in zip(salts,runs)],
        baseline_ccx=sum(base),baseline_score=260128220.152643,saved_ccx=sum(base)-ccx,saved_score=260128220.152643-z['score'],
        score_per_ccx=unit,thresholds=gates,requested_ccx_cap=3216,
        max_loader_qubits=max(p['qubits'] for p in values),total_hmr=sum(p['measurements'] for p in values),
        hmr_phases_proved=True,word_controls=0,z_pow=0,all_incoming_word_bits=35,contract_addresses=1219,
        changed_dead_words=plans['changed_dead_words'],max_abs_decoded_change=plans['max_abs_decoded_change'],
        conditional_removable_window_overhead=overhead,fixed_cover_rank_floor=ccx-overhead,
        canonical_sha256=receipt['canonical_sha256'],zip_sha256=receipt['zip_sha256'],factor_sha256=sha('best/submission.npz'),
        guarded_sha256=sha('guarded.npz'),official_verifier_sha256=receipt['official_verifier_sha256'],loaders=values)
    save('RESULTS.json',report)
    print(ccx,z['score'],report['total_hmr'],overhead,gates,flush=True)
def bundle():
    names='LICENSE NOTICE README.md guarded.npz provenance.json run.sh replay.sh admit.sh fast_verify.sh build.py chem.py banks.py group.py parity.cc synth.py reduced.py tail.py window.py chain.py assemble.py emit.py qualify.py negative.py qhdl_screen.py gauges.py plant.py screen.py bundle.py gauges.json planted.json RESULTS.json official-inputs.json best.emit.log best.verify.log best.qhdl.log best.negative.json best.default.json best.fe76-source-xor-a.json best.fe76-source-xor-b.json best.receipt.json best.proof.json best.qhdl.json initial38_27.json rebuild-check.log'.split()
    names.extend(['replay_check.py','regeneration.json','regeneration.log','best.negative.log','control.receipt.json','control.proof.json','control.default.json','control.fe76-source-xor-a.json','control.fe76-source-xor-b.json'])
    files=[Path(n) for n in names]
    for dirname in ['plans','initial38_27','vendor']:
        files.extend(p for p in Path(dirname).rglob('*') if p.is_file())
    for name in ['c4a','chain713','optimized9','win27']:files.append(Path(name)/'report.json')
    assert all(f.is_file() and f.suffix not in ('.kmb','.kmx','.dll','.so','.exe','.pyc') for f in files)
    with zipfile.ZipFile('source.zip','w') as archive:
        for f in sorted(files):
            i=zipfile.ZipInfo(f.as_posix(),(2026,12,25,0,0,0));i.compress_type=zipfile.ZIP_DEFLATED
            i.external_attr=0o100644<<16
            archive.writestr(i,f.read_bytes())
    with zipfile.ZipFile('source.zip') as archive:
        assert archive.testzip() is None and len(archive.infolist())==len(files)
        assert all(archive.read(f.as_posix())==f.read_bytes() for f in files)
    important=['best.zip','source.zip','guarded.npz','RESULTS.json','README.md','best.receipt.json','best.proof.json','best.qhdl.json','official-inputs.json','best.default.json','best.fe76-source-xor-a.json','best.fe76-source-xor-b.json','plans/plan.json']
    important+=[p.as_posix() for p in sorted(Path('best').glob('*'))]
    Path('SHA256SUMS.txt').write_bytes(''.join(f'{sha(f)}  {f}\n' for f in important).encode())
    print('ZIP',sha('best.zip'),'source',sha('source.zip'),'results',sha('RESULTS.json'))
if __name__=='__main__':
    import sys
    verify()
    if 'pack' in sys.argv:bundle()
