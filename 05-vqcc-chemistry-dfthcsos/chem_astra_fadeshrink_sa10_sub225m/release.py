# SPDX-License-Identifier: Apache-2.0
"""Validate actual evidence and package the complete source and results."""
from archive import sha,bundle
from pathlib import Path
import ast,hashlib,json,math,zipfile
def j(file):return json.loads(Path(file).read_text('utf8'))
def save(file,x):Path(file).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
salts=('default','fade-76-a-13fb','fade-76-b-719c')
def validate_family(name):
    proof=j(name+'.proof.json')
    cpp=j(name+'.cpp_prove.json')
    receipt=j(name+'.receipt.json')
    reports=[j(f'{name}.{tag}.json') for tag in salts]
    runs=[j(f'{name}.{tag}.run.json') for tag in salts]
    assert len({str(r['derived_seed']) for r in runs})==3 and runs==receipt['runs']
    assert [r['salt'] for r in runs]==['',*salts[1:]]
    for tag,r in zip(salts,runs):
        assert sha(f'{name}.{tag}.json')==r['receipt_sha256']
        assert r['verify_sha256']==j('official-inputs.json')['verifiers/dfthcsos/verify.py']
        assert 0<r['peak_rss_KiB']<3*1024**2
    assert all(r==reports[0] and r['status']=='PASS' for r in reports)
    report=reports[0]
    assert report['submission_sha256']==receipt['canonical_sha256']
    assert report['verified_shots']*3==receipt['total_shots']==192*cpp['addresses']
    assert report['resources']['angles_toffoli_per_pass']==cpp['ccx_per_pass']==proof['ccx_per_pass']
    assert proof['width']==cpp['width']==report['resources']['angles_qubits']<=128
    assert cpp['word_controls']==cpp['Z_POW']==0
    assert proof['negative_rejections']==240 and cpp['status']=='PASS'
    assert cpp['forward']==cpp['reverse']==report['num_circuits']==len(proof['loaders'])==15
    assert all(v['z_pow']==v['word_controls']==0 and len(v['mutations_rejected'])==16 and
        v['selection_restored'] and v['workspace_clean'] and v['phase_coefficients_zero'] for v in proof['loaders'])
    assert [v['sha256'] for v in proof['loaders']]==cpp['hashes']
    assert [v['ccx'] for v in proof['loaders']]==[v['ccx'] for v in j(name+'.compile.json')['loaders']]
    assert report['metrics']['gap_in_domain'] and max(report['metrics'][k] for k in ('error_1','error_2'))<.01995
    assert report['lambda_eff']<47.5
    assert sha(name+'.zip')==receipt['zip_sha256']
    assert len(receipt['sha256'])==16
    with zipfile.ZipFile(name+'.zip') as z:
        assert len(z.infolist())==16 and z.testzip() is None
        for file,digest in receipt['sha256'].items():
            assert hashlib.sha256(z.read('dfthcsos/'+file)).hexdigest()==digest==sha(Path(name)/file)
    return dict(official=report,runs=runs,verified_shots_total=receipt['total_shots'],zip_sha256=receipt['zip_sha256'],
                ccx_by_loader=[v['ccx'] for v in proof['loaders']],negative_rejections=proof['negative_rejections'],
                avx512={k:v for k,v in cpp.items() if k!='hashes'})
def loadrows(names):return {name:j(name+'.json') for name in names}
def publish():
    for path in ('best.zip','replay/best.zip','replay/trained.json','replay/repeat-zip.json','exploratory.zip'):
        assert Path(path).exists(),path
    best=validate_family('best')
    control=validate_family('exploratory')
    expected=j('expected.json')
    assert expected['training']==j('replay/trained.json')
    for f,d in expected['training'].items():
        assert sha(f)==d==sha(Path('replay')/f),f
    receipt=j('best.receipt.json')
    assert receipt['sha256']==expected['members']==j('replay/repeat-zip.json')['members']
    for f,d in expected['members'].items():assert sha(Path('replay/best')/f)==d
    assert best['zip_sha256']==sha('replay/best.zip')
    assert j('replay/repeat-zip.json')['zip_equal']
    expected['best_zip']=best['zip_sha256']
    save('expected.json',expected)
    target=243995920
    obs=best['official']
    score=obs['score']
    bounds={str(value):math.ceil((value/(obs['lambda_eff']*obs['num_qubits'])-obs['resources']['heuristic_toffoli'])/2)-1 for value in (243995920,240000000,235000000,225000000,205000000)}
    assert bounds['243995920']==2348 and bounds['225000000']==1876
    warm='warm111 warm105 warm127c47 warm127c46 warm127c45 deep122 deep116 deep111 deepmix111 deep105 deepmix105 r8b118c54 r8b111c54 r7b127c62 r10b94c43 r12b79c36 r15b63c26 r15b63c27 r15b63c28 r15b63c29 r15b63c30'.split()
    steps='fresh186 fresh155 fresh139 fresh127 polished polished2'.split()
    tables='warm7 warm8 seed7 seed8 seed9 wide137 wide133'.split()
    low=['lowrank'+str(c) for c in range(45,49)]
    replay=dict(inputs='official FCIDUMP and fixed shifts only',training_matches=len(expected['training']),
                identical_members=len(receipt['sha256']),zip_identical=True,sha256=best['zip_sha256'],
                scope='Same hardware and software, clean source-only extraction. No cross-platform guarantee.')
    rows=dict(task='dfthcsos',system='FeMoCo76o113e',selected_shape=[9,133,48],score=score,
        status=obs['status'],score_target_met=score<target,reference_score=target,target_225M_met=score<225e6,
        ccx_per_pass_ceiling_at_observed_normalization=bounds,upload=False,prize_eligibility='not established',
        selected=best,replay=replay,normalization_lower_bound=46.78617959252637,psd_rank_floor=290,
        official_inputs=j('official-inputs.json'),source_hashes=j('input-sources.json'),
        control=dict(checkpoint_sha256=sha('boost_9_127_48_pos.npz'),raw_checkpoint_exact_replay_verified=False,
                     screen_scope='One-body precision probe with continuous two-body directions. A positive pass_metrics value here is not an integer table pass.',
                     onebody_probes=j('screen.json'),measured=control,wrapper_recheck=Path('warm-recheck.log').read_text('utf8')),
        measurements=dict(units='Energies and errors in Ha. The listed continuous fits have no circuit score.',
                          warm_continuous=loadrows(warm),raw_continuous=loadrows(steps),
                          rounded_before_final_offsets=loadrows(tables),
                          rounded_after_offsets={n:j('gate-'+n+'.json') for n in tables},
                          rank_constrained=loadrows(low),fixed_span=j('fixed-span.json'),two_block=j('partition-bound.json'),resource_only=j('budgets.json')))
    save('RESULTS.json',rows)
    method=Path('METHOD.in.md').read_text('utf8')
    metrics=obs['metrics']
    fill=dict(SCORE=f'{score:,.2f}',E1=f"{1000*metrics['error_1']:.6f}",E2=f"{1000*metrics['error_2']:.6f}",
              GAP=f"{metrics['E_gap']:.6f}",LE=f"{metrics['lambda_eff']:.6f}",RSS=f"{max(r['peak_rss_KiB'] for r in best['runs']):,}",
              STEPS=f"{best['avx512']['address_steps']:,}",
              REPLAY='I rebuilt the numerical input in a second directory that initially contained source only. All eleven intermediate and final hashes matched, including the reference, generated density, four shrink checkpoints, two polished fits, the two integer tables and submission.npz. The second synthesis reproduced all fifteen KMBs. All sixteen files and the complete chemistry ZIP were byte-identical. The ZIP SHA-256 is '+best['zip_sha256']+'.')
    for k,v in fill.items():method=method.replace('@'+k+'@',v)
    assert '@' not in method
    Path('METHOD.md').write_text(method,encoding='utf8')
    files='README.md METHOD.md RESULTS.json NOTICE NOTICE.previous NOTICE.astra LICENSE input-sources.json official-inputs.json expected.json rebuild.ps1 raw.py density.py dual.py angles.py evaluate.py fit.py regular.py qat.py shrink.py scan.py screen.py clean.py rankfit.py initialize.py fresh.py finishfit.py quantize.py extend.py gate.py production.py one.cc onebody.py rank.py rom.py grouped.py smoke.py trygroup.py avxproof.cc avxproof.py prove.py env.sh admit.sh archive.py validate.py repack.py budgets.py fixed_span.py partition_bound.py'.split()
    evidence='raw.log screen2.log shrink.log scan.log fresh.log fine.log qat.log gate.log seed.log rankfit.log cert.log warm-cert.log warm-recheck.log replay.log redo.log exploratory.log trygroup.log smoke.log budgets.json screen.json fixed-span.json partition-bound.json fixed-span.log partition-bound.log'.split()
    for label in ('best','exploratory'):
        evidence.extend(label+'.'+s+'.json' for s in ('compile','proof','cpp_prove','receipt',*salts,*(a+'.run' for a in salts)))
    evidence+=['replay/trained.json','replay/repeat-zip.json','replay/best.compile.json']
    evidence+=[s+'.json' for s in (warm+steps+tables+low+['gate-'+k for k in tables])]
    items=[(name,Path(name)) for name in files]+[('evidence/'+name,Path(name)) for name in evidence]
    assert len({n for n,_ in items})==len(items)
    for name,p in items:
        assert p.is_file(),name
        if p.suffix=='.py':ast.parse(p.read_text('utf8'))
    bundle('source.zip',sorted(items))
    with zipfile.ZipFile('source.zip') as z:
        assert not any(n.lower().endswith(('.npz','.npy','.kmb','.kmx','.dll','.so','.exe','.plan')) for n in z.namelist())
        assert z.read('expected.json')==Path('expected.json').read_bytes()
        assert z.testzip() is None
    out=['best.zip','source.zip','RESULTS.json','METHOD.md','expected.json','best.receipt.json','best.proof.json','best.cpp_prove.json']
    Path('SHA256SUMS.txt').write_text(''.join(f'{sha(f)}  {f}\n' for f in out))
    print('Release',score,len(items),'source and evidence members',replay)
    print(Path('SHA256SUMS.txt').read_text())
if __name__=='__main__':publish()
