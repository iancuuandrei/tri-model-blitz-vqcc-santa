# SPDX-License-Identifier: Apache-2.0
"""Check exact deliverables and assemble a source-only reproducibility bundle."""
import json,hashlib,zipfile,io,math,ast
from pathlib import Path
from collections import Counter

def sha(b):return hashlib.sha256(b).hexdigest()
def data(p):return json.loads(Path(p).read_text())
def seal():
    proofs=data('best.proof.json')
    qhdl=data('best.qhdl.json')
    gate=data('best.receipt.json')
    checks=data('checks.json')
    numeric=data('final_screen.json')
    runs=[data('best.'+(s or 'default')+'.json') for s in gate['salts']]
    assert len(set(gate['salts']))==3
    assert len(proofs['loaders'])==len(qhdl)==15
    assert not sum(row['packed_total'] for row in qhdl)
    assert all(r['phase_coefficients_zero'] and r['clean_workspace'] and r['z_pow']==0 and
               r['arbitrary_target_bits']==35 and r['valid_addresses']==1219 for r in proofs['loaders'])
    for row in proofs['loaders']:
        p=Path(row['source'])
        assert p.is_relative_to(Path('.')) and p.suffix=='.plan'
        assert sum(line.startswith('s ') for line in p.read_text().splitlines())==row['ccx']
    assert len(set(r['submission_sha256'] for r in runs))==1
    assert all(r['status']=='PASS' and r['verified_shots']==78016 and r['score']==runs[0]['score'] for r in runs)
    assert all(r['submission_sha256']==gate['canonical_sha256'] for r in runs)
    assert proofs['ccx_per_pass']==sum(r['ccx'] for r in proofs['loaders'])==runs[0]['resources']['angles_toffoli_per_pass']
    assert gate['official_verifier_sha256']==data('official-inputs.json')['verifiers/dfthcsos/verify.py']
    archived=Path('best.zip').read_bytes()
    assert sha(archived)==gate['zip_sha256']
    with zipfile.ZipFile(io.BytesIO(archived)) as z:
        assert len(z.namelist())==16 and z.testzip() is None
        for f,digest in gate['sha256'].items():
            b=z.read('dfthcsos/'+f)
            assert sha(b)==digest and b==Path('best',f).read_bytes()
    for r in numeric['records']:
        assert bool(r['numeric_gate'])==(r['name']=='guarded')
        assert abs(r['metrics']['error_2']-r['packed_check'])<1.e-12
        metric=r['metrics']
        passed=(metric['error_1']<=.02 and metric['error_2']<=.02 and metric['Lambda']>49 and
                3.914898<metric['E_gap']<2*metric['Lambda'] and metric['gap_in_domain'])
        assert bool(passed)==bool(r['numeric_gate'])
    assert set(data('negative.json').values())=={'rejected'}
    vendored=json.loads(Path('provenance.json').read_text(encoding='utf-8'))
    assert sha(Path('public.npz').read_bytes())==vendored['seed_sha256']
    for name,digest in vendored['source_files'].items():
        assert sha(Path(name).read_bytes())==digest
    price=runs[0]['lambda_eff']*runs[0]['num_qubits']
    score=runs[0]['score']
    baseline=runs[0]['resources']['heuristic_toffoli']
    goals={}
    for name,budget in [('full_xor',251511662.46558872),('public',243995920.04753435),('stretch',233000000.)]:
        cutoff=(budget/price-baseline)/2
        goals[name]=dict(budget=budget,delta=score-budget,percent_over=100*(score/budget-1),
          ccx_max=math.ceil(cutoff)-1,drop_needed=proofs['ccx_per_pass']-math.ceil(cutoff)+1)
    summary=dict(official=runs[0],salts=gate['salts'],shots=gate['total_shots'],sha256=gate['zip_sha256'],
        comparisons=goals,shape_measurements=numeric['records'],source_plan_counts=Counter(Path(r['source']).parent.name for r in proofs['loaders']),
        audit=dict(hmr=sum(r['measurements'] for r in proofs['loaders']),tested_loaders=15,addresses=1219,word_variables=35))
    Path('RESULTS.json').write_text(json.dumps(summary,indent=2)+'\n')
    static=[Path(p) for p in ['README.md','NOTICE','LICENSE','public.npz','guarded.npz','official-inputs.json',
        'best.proof.json','best.qhdl.json','best.receipt.json','best.default.json','best.fe76-source-xor-a.json',
        'best.fe76-source-xor-b.json','screen.json','final_screen.json','checks.json','RESULTS.json','provenance.json']]
    static+=list(Path('.').glob('*.py'))+list(Path('.').glob('*.sh'))
    static+=list(Path('.').glob('near*_rotate.npz'))
    static.extend(Path(x) for x in ('negative.json','onebody.json','rotations_guarded.json','best.verify.log','sweep.log','refine.log','primary.log','guard.log'))
    static+=[p for p in Path('vendor').rglob('*') if p.is_file()]
    for base in ('plans','clean38','clean47','short38','alt38'):
        static.extend(Path(base).glob('*.plan'))
        static.append(Path(base+'.json' if base!='plans' else 'first.json'))
    source=io.BytesIO()
    with zipfile.ZipFile(source,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(set(static)):
            assert p.suffix not in {'.kmb','.kmx','.pyc','.so','.exe'}
            b=p.read_bytes()
            if p.suffix=='.py':ast.parse(b,filename=str(p))
            z.writestr(str(p.as_posix()),b)
    with zipfile.ZipFile(io.BytesIO(source.getvalue())) as z:
        assert z.testzip() is None and not any(s.endswith('.kmb') for s in z.namelist())
    Path('source.zip').write_bytes(source.getvalue())
    print('validated',summary['official']['score'],summary['sha256'],summary['comparisons'],summary['audit'])
    print('source.zip',sha(source.getvalue()),len(source.getvalue()))
if __name__=='__main__':seal()
