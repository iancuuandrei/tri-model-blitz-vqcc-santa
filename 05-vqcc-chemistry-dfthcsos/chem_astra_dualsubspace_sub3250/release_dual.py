# SPDX-License-Identifier: Apache-2.0
"""Tie verified bytes, per-salt resource reports and the compiler archive together."""
import json,zipfile,sys,shutil,subprocess,os,math
from pathlib import Path
from archive import dump,sha,write_zip
def read(n):return json.loads(Path(n).read_text())
def bind():
    w=Path.cwd()
    rec=read('hybrid.receipt.json');base=read('best.receipt.json')
    assert len(rec['salts'])==3 and len(base['salts'])==3
    assert rec['total_shots']==234048 and all(s['peak_KiB']<1.2*1024**2 for s in rec['salts'])
    assert rec['ccx_pass']==3448 and rec['max_qubits']==128
    assert rec['zip_sha256']==sha('hybrid.zip')
    src='source_hybrid.zip'
    inventory=read('hybrid-inventory.json')
    assert sha(src)==inventory['zip_sha256']
    with zipfile.ZipFile(src)as z:
        assert len(z.infolist())==65 and z.testzip() is None
        assert set(z.namelist())==set(inventory['members'])
        for n in z.namelist():
            assert not n.endswith(('.json','.plan','.exe','.dll','.so','.kmb','.pkl','.npy','.zip'))
            assert sha(Path('hybrid_rebuild')/n)==inventory['members'][n]
            assert z.read(n)==(Path('hybrid_rebuild')/n).read_bytes()
    subprocess.run([sys.executable,'-B','compiler.py','compare','..','hybrid'],cwd='hybrid_rebuild',check=True)
    rebuild=read('hybrid_rebuild/hybrid.rebuild.json')
    assert rebuild['matched']==16 and rebuild['archive_match']
    assert read('hybrid_rebuild/hybrid.receipt.json')['sha256']==rec['sha256']
    mem=read('hybrid_rebuild/memory-compiler.json')
    assert 0<mem['peak_process_commit']<=mem['cap']==2**31 and mem['exit']==0
    proofs=read('hybrid.proof.json');negative=read('hybrid.negative.json')
    assert negative==read('hybrid.replayed.json')==read('hybrid_rebuild/hybrid.negative.json')
    assert negative['mutations_rejected']==240 and negative['hmr']==rec['hmr']==3397
    assert [r['k']for r in proofs['loaders']]==list(range(15))
    for k,r in enumerate(proofs['loaders']):
        assert r['word_controls']==r['z_pow']==0 and r['valid_addresses']==1219 and r['arbitrary_target_bits']==35
        assert r['clean_workspace'] and r['phase_coefficients_zero'] and r['ccx']==rec['per_k'][k]
        assert r['sha256']==rec['sha256'][f'angle_k_{k}.kmb']
    clean=read('hybrid_rebuild/hybrid.proof.json')
    for a,b in zip(proofs['loaders'],clean['loaders']):
        assert all(v==b[k]for k,v in a.items()if k!='source')
    assert read('hybrid.audit.json')==read('hybrid_rebuild/hybrid.audit.json')
    rank=read('hybrid.audit.json')
    joint=read('jointcheck.json')
    assert sum(r['unavoidable']for r in joint)==sum(r['products']for r in joint)==1444
    assert all(r['dictionary_rank']==r['products']*2 for r in joint)
    split=read('hybrid56/results.json');assert len(split['rows'])==15
    probe=read('hybridprobe/results.json')
    assert all(r['ccx']>rec['per_k'][i]for i,r in enumerate(split['rows']))
    generic=[0,1,5,7,11];ref=[243,243,227,221,227,243,227,243,226,221,222,243,226,221,221]
    count=rec['per_k'];coded=sum(v for i,v in enumerate(count)if i not in generic)
    assert coded==2234 and sum(count)-coded==1214
    cli=read('receipts/hybrid/'+rec['salts'][0]['salt']+'.json')
    ceiling=math.floor((245e6/(cli['lambda_eff']*cli['num_qubits'])-cli['resources']['heuristic_toffoli'])/2)
    assert ceiling==3243
    for b in ['shape45','fixture_check']:
        x=read(b+'.proof.json')
        assert len(x['loaders'])==15 and all(q['phase_coefficients_zero'] and q['clean_workspace']for q in x['loaders'])
    fixture=read('fixture_check.receipt.json');shape=read('shape45.case.json')
    report=dict(name='hybrid',ccx_pass=sum(count),reference=3454,saved=6,gap_to_3398=50,gap_to_3250=198,ccx_for_245M=ceiling,
        per_k=count,reference_by_k=ref,bank47=coded,bank38=sum(count)-coded,cache47_each=79,mixed47=1444,
        score=rec['score'],score_at_3250=405*cli['lambda_eff']*(6422+2*3250),toffoli=cli['toffoli_count'],
        scored_qubits=cli['num_qubits'],angle_qubits=rec['max_qubits'],peak_native_commit=mem['peak_process_commit'],
        salts=rec['salts'],peak_cli_kib=max(s['peak_KiB']for s in rec['salts']),metrics=rec['metrics'],verified_shots=rec['total_shots'],
        proof_count=15,measurements=rec['hmr'],mutations=negative['mutations_rejected'],mutations_replayed=240,word_controls=0,z_pow=0,
        negative_checker_match=True,archive_equal=True,identical_members=rebuild['matched'],zip_sha256=rec['zip_sha256'],
        source_sha256=sha(src),hash_guarded=sha('guarded.npz'),ancestry='Inherited numerical control. Compiler starts from numerical data only.',
        fixed_dictionary_essential=1444,split56=split['ccx_pass'],split56_per_k=[r['ccx']for r in split['rows']],
        inputs=rank,raw_fixture_ccx=fixture['ccx_pass'],random_shape=shape,preliminary_ccx=base['ccx_pass'],preliminary_score=base['score'],
        uploaded=False,global_optimality=False)
    dump('RESULTS.json',report)
    dest=Path('release');dest.mkdir(exist_ok=True)
    for n,name in [(src,'source.zip'),('hybrid.zip','best.zip'),('hybrid.receipt.json','hybrid.receipt.json'),
                  ('hybrid-inventory.json','source-inventory.json'),('hybrid_rebuild/hybrid.rebuild.json','hybrid.rebuild.json'),
                  ('hybrid_source/README.md','README.md'),('RESULTS.json','RESULTS.json'),('LICENSE','LICENSE'),
                  ('NOTICE','NOTICE'),('NOTICE.upstream','NOTICE.upstream')]:
        shutil.copyfile(n,dest/name)
    def score(n):return 405*cli['lambda_eff']*(6422+2*n)
    salts='\n'.join(f"| {r['salt']} | {r['shots']:,} | {r['peak_KiB']:,} | {r['score']:,.8f} |"for r in rec['salts'])
    ablation='\n'.join(f"| {k} | {'3+8' if k in generic else '4+7'} | {ref[k]} | {count[k]} | {ref[k]-count[k]} | {split['rows'][k]['ccx']} |" for k in range(15))
    doc=Path('method.template').read_text(encoding='utf-8')
    data=dict(verified_score=format(rec['score'],',.8f'),ram=format(mem['peak_process_commit'],','),table=ablation,
              salts=salts,score3250=format(score(3250),',.2f'),score3243=format(score(3243),',.2f'),
              err1=str(cli['metrics']['error_1']),err2=str(cli['metrics']['error_2']),hashzip=sha('hybrid.zip'),
              hashsource=sha(src),shape=str(shape['ccx']),shape_width=str(shape['qubits']),s56=str(split['ccx_pass']),
              probe=', '.join(str(x['best_pairs_d20'])for x in probe))
    for k,v in data.items():doc=doc.replace('@@'+k+'@@',v)
    assert '@@' not in doc
    Path('METHOD.md').write_bytes(doc.encode('utf-8'));shutil.copyfile('METHOD.md',dest/'METHOD.md')
    files='''hybrid.proof.json hybrid.negative.json hybrid.replayed.json hybrid.receipt.json hybrid.audit.json
hybrid-inventory.json hybrid.log hybrid-negative.log hybrid-official.log hybrid-audit.log
hybrid_rebuild/hybrid.rebuild.json hybrid_rebuild/hybrid.audit.json hybrid_rebuild/hybrid.proof.json hybrid_rebuild/hybrid.negative.json
hybrid_rebuild/hybrid.receipt.json hybrid_rebuild/rebuild.log hybrid_rebuild/memory-compiler.json
memory-checkmutations.json memory-replay.json replay.log current47/analysis.json joined/joined.json
current47.log current38.log joined.log pin28.log pinned11/pin.json freeze.log right11.log rightsearch.log
pin286.log pin29.log demo11.log deep11.log realize.log hybrid56/results.json hybrid56.log
hybridprobe/results.json hybridprobe.log jointcheck.py jointcheck.json jointcheck.log
fixture_check.proof.json fixture_check.receipt.json shape45.proof.json shape45.case.json shape_test.py
shape45.receipt.json shape45.log memory-shape_test.json fixture.log official.sha256
best.receipt.json best.proof.json best.negative.json best.audit.json rebuild/best.rebuild.json
rebuild/memory-compiler.json RESULTS.json METHOD.md'''.split()
    files+=sorted(x.as_posix()for x in Path('receipts/hybrid').iterdir()if x.is_file())
    files+=sorted(x.as_posix()for x in Path('receipts/best').iterdir()if x.is_file())
    assert len(files)==len(set(files))
    write_zip(dest/'evidence.zip',[(f,f)for f in files])
    (dest/'SHA256SUMS.txt').write_bytes(''.join(f'{sha(f)}  {f.name}\n'for f in sorted(dest.iterdir())if f.is_file()and f.name!='SHA256SUMS.txt').encode())
    assert sha(dest/'best.zip')==rec['zip_sha256'] and sha(dest/'source.zip')==inventory['zip_sha256']
    if sha('source.zip')!=sha(src):
        if not Path('source_3449.zip').exists():shutil.copyfile('source.zip','source_3449.zip')
        shutil.copyfile(src,'source.zip')
    shutil.copyfile('hybrid.zip','winner.zip')
    print('Bound release',report['ccx_pass'],report['score'],report['peak_cli_kib'],mem['peak_process_commit'],flush=True)
if __name__=='__main__':bind()