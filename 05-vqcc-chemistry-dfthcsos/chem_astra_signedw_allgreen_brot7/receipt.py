# SPDX-License-Identifier: Apache-2.0
"""Keep numerical failures distinct from logic proofs and cost projections."""
import sys,json,re,math as m,hashlib,zipfile
from pathlib import Path
from raw import OFF,ref,math
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
def sha(f):
    with open(f,'rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def load(path):return json.loads(Path(path).read_text())
def summarize(name,metrics_file,key):
    root=Path('compiler')
    proof=load(root/(name+'.proof.json'))
    bundle=load(root/(name+'.receipt.json'))
    neg=load(root/(name+'.negative.json'))
    official=load(metrics_file)
    result=official['metrics'][key]
    assert len(proof['loaders'])==15 and neg['mutations_rejected']==240 and len(neg['results'])==15
    for i,rec in enumerate(proof['loaders']):
        assert rec['k']==i and rec['arbitrary_target_bits']==35 and rec['valid_addresses']==1219
        assert rec['phase_coefficients_zero'] and rec['clean_workspace']
        assert rec['word_controls']==0 and rec['z_pow']==0 and rec['qubits']<=128
        assert neg['results'][i]['negative_rejections']==16 and rec['sha256']==bundle['sha256'][f'angle_k_{i}.kmb']
    assert bundle['ccx_pass']==proof['ccx_per_pass']==neg['ccx']==sum(bundle['per_k'])
    assert bundle['max_qubits']==proof['max_qubits']<=128
    assert sha(root/(name+'.zip'))==bundle['zip_sha256']
    with zipfile.ZipFile(root/(name+'.zip')) as z:
        assert len(z.infolist())==16 and z.testzip() is None
        for file,h in bundle['sha256'].items():
            assert h==sha(root/name/file)==hashlib.sha256(z.read('dfthcsos/'+file)).hexdigest()
    assert result['sha256']==bundle['sha256']['submission.npz']
    assert result['shape']==[9,127,45] and result['brot']==7
    model=SpinFreeData_V1(9,127,45,76,10,7)
    a,b=model.outer_state_prep_qubit_cost(),model.inner_state_prep_qubit_cost()
    Q=int(a['persistent']+b['persistent']+35+max(a['temporary'],b['temporary'],proof['max_qubits']-11-35))
    T=int(model.outer_state_prep()+model.inner_state_prep()+model.givens_rotations())
    assert (Q,T)==(405,6422)
    eff=result['lambda_eff']
    estimate=eff*Q*(T+2*bundle['ccx_pass'])
    cap=lambda score:m.ceil((score/eff/Q-T)/2)-1
    salts=[]
    folder=root/'receipts'/name
    for side in ['before','after']:
        assert {line[66:]:line[:64] for line in (folder/(side+'.sha256')).read_text().splitlines()}==bundle['sha256']
        checks=(folder/('inputs.'+side)).read_text().splitlines()
        assert len(checks)==10 and all(l.endswith(': OK') for l in checks)
    for path in sorted(folder.glob('sw7-*.json')):
        cli=load(path)
        peak=int(re.search(r'Maximum resident set size \(kbytes\):\s*(\d+)',path.with_suffix('.resources').read_text())[1])
        assert peak<1258292
        ec=int(path.with_suffix('.exit').read_text())
        if cli['status']=='PASS':
            assert ec==0 and cli['verified_shots']==78016 and cli['num_circuits']==15 and cli['num_qubits']==405
        else:
            assert ec==1 and cli['status']=='FAIL' and 'error_2 = ' in cli['error']
            assert f"{result['error_2']*1e3:.4f} mHa" in cli['error']
        salts.append(dict(salt=path.stem,result=cli,exit_code=ec,peak_RSS_KiB=peak,stdout_sha256=sha(path)))
    assert len(salts)==3 and len(set(d['salt'] for d in salts))==3
    passed=sum(s['result']['status']=='PASS' for s in salts)
    record=dict(official=official['official'],table=result,proof=proof,negative=neg,archive=bundle,salts=salts,
        passed=passed,official_score=salts[0]['result']['score'] if passed==3 else None,
        shots_per_cli_default=1219*64,shots_certified=sum(s['result'].get('verified_shots',0) for s in salts),
        resources=dict(Q=Q,heuristic=T,CCX_per_pass=bundle['ccx_pass'],T_total=T+2*bundle['ccx_pass'],
        projected_cost_if_chemistry_passed=estimate,strict_sub255M_max_CCX=cap(255e6),strict_sub250M_max_CCX=cap(250e6)))
    Path(name+'-evidence.json').write_text(json.dumps(record,indent=2)+'\n')
    print(name,passed,record['resources'],flush=True)
if __name__=='__main__':summarize(*sys.argv[1:])
