# SPDX-License-Identifier: Apache-2.0
"""Independent on-disk readback for the FeMoCo search and its exported submission."""
import guard140
from audit147 import *
import zipfile,math,sys
def verify_release(name):
    p=Path('bank/compiled',name)
    rc=Path('bank/receipts')
    raw,comp,native,official=(read(rc/(name+'.'+s+'.json')) for s in ('raw','compiled','native','official'))
    c=read(p/'compile_manifest.json')
    family=c['family_verify']
    assert comp['family']==family
    assert raw['sha256']==comp['raw_sha']==sha(p/'submission.npz')
    assert official['submission_sha256']==native['submission_sha256']==family['submission_or_family_sha256']
    assert official['status']==native['status']=='PASS' and family['verified'] and raw['chemistry_pass']
    assert family['shots_per_addr_per_dir']==64 and family['n_loaders']==15 and family['max_qubits']<=128
    assert native['native_faults_rejected']==len(native['faults'])==30 and not native['clean_word_errors']
    assert official['verified_shots']==64*1473 and official['num_qubits']==405 and official['resources']['angles_qubits']<=128
    assert all(abs(official['metrics'][k]-v)<1.e-8 for k,v in raw['metrics'].items())
    assert all(family[k]==0 for k in ['word_errors','phase_errors','selection_errors','scratch_errors','z_pow'])
    assert abs(official['score']-405*official['lambda_eff']*(official['resources']['heuristic_toffoli']+2*official['resources']['angles_toffoli_per_pass']))<1e-5
    with np.load(p/'submission.npz') as sub:
        assert np.array_equal(sub['tree_edges'],np.load(p/'tree_edges.npy'))
        assert all(np.array_equal(sub[k],np.load('inputs/H135.npz')[k]) for k in ('angle_words','tree_edges'))
        assert all(np.array_equal(sub[k],np.load('exports/h1_0.npz')[k]) for k in ('angle_words','tree_edges'))
    evidence=[];peak=max(official['peak_rss'],native['resources'],raw['rss_peak'],comp['peak_rss'])
    for k,data in enumerate(c['records']):
        assert data==read(p/f'loader_{k}.json')
        a=data['chosen'];v=data['verify'];m=data['metadata'];n=family['records'][k]
        assert data['src']==raw['sha256'] and v['sha256']==n['sha256']==native['loader_sha256'][data['kmb']]==sha(p/data['kmb'])
        assert n['k']==data['k']==k and v['verified'] and v['shots_per_addr_per_dir']==64 and v['mutations_rejected']>0
        # B0 starts on zero words. The other loaders require both incident states.
        assert (v['official_recover_checked'] and v['mode']=='strict') if k==0 else (v['mode']=='trajectory' and v['direct_pair_one_way'] is not None)
        assert len(family['batches'])==4 and sum(b['repeats'] for b in family['batches'])==64
        assert all(v[f]==0 for f in ['word_errors','phase_errors','selection_errors','scratch_errors','z_pow'])
        assert n['qubits']==v['qubits']<=128 and n['ccx']==m['ccx']==v['ccx'] and n['ccz_if']==m['ccz_if']==v['ccz_if']
        stalls=m['stalls'] if a['engine']=='cache89_143' else m['evictions']
        assert stalls==(a['stalls'] if a['engine']=='cache89_143' else a['evictions'])
        peak=max(peak,data['peak_rss'])
        evidence.append(dict(batch=k,engine=a['engine'],mode=n['symbolic_mode'],ccx=n['ccx'],ccz_if=n['ccz_if'],equivalent=n['expected_one_way'],stalls_or_evictions=stalls,qubits=n['qubits'],mutations_rejected=v['mutations_rejected'],sha256=n['sha256']))
    assert len(evidence)==15 and sum(e['equivalent'] for e in evidence)==family['expected_one_way_pass']
    assert peak<=240000000
    return dict(name=name,official='bank/receipts/'+name+'.official.json',raw='bank/receipts/'+name+'.raw.json',native='bank/receipts/'+name+'.native.json',compile_manifest=(p/'compile_manifest.json').as_posix(),verified=True,score=official['score'],
        observed_ccx_pass=official['resources']['angles_toffoli_per_pass'],expected_ccx_pass=family['expected_one_way_pass'],
        measured_native_ccx_pass=family['observed_mean_one_way_pass'],ccx=sum(e['ccx'] for e in evidence),ccz_if=sum(e['ccz_if'] for e in evidence),
        stalls_or_evictions=sum(e['stalls_or_evictions'] for e in evidence),T_nl=raw['resources']['T_nl'],walk_qubits=official['num_qubits'],shots=official['verified_shots'],max_loader_qubits=family['max_qubits'],e1_mHa=raw['e1_mHa'],e2_mHa=raw['e2_mHa'],lambda_eff=official['lambda_eff'],E_gap=official['metrics']['E_gap'],Lambda=official['metrics']['Lambda'],
        native_shots_per_address_per_direction=64,errors={k:family[k] for k in ['word_errors','phase_errors','selection_errors','scratch_errors','z_pow']},
        symbolic_mutations_rejected=sum(e['mutations_rejected'] for e in evidence),native_mutations_rejected=30,peak_rss=peak,loaders=evidence,submission_npz_sha256=raw['sha256'],family_sha256=official['submission_sha256'])
def release_all():
    verified=[verify_release(p.name.removesuffix('.official.json')) for p in sorted(Path('bank/receipts').glob('*.official.json'))]
    best=min((e for e in verified if e['stalls_or_evictions']==0),key=lambda e:e['score'])
    archive=read('bank/receipts/best.json')
    assert archive['name']==best['name'] and best['score']<255563837.89 and read('official.json')==read(best['official'])
    assert archive['sha256']==sha('best.zip')==sha('bank/best.zip')
    with zipfile.ZipFile('best.zip') as ar:
        assert len(ar.namelist())==19 and set(ar.namelist())==set(archive['members']) and ar.testzip() is None
        for key,pin in archive['members'].items():
            assert hashlib.sha256(ar.read(key)).hexdigest()==pin
            if key not in ('NOTICE','LICENSE'):assert pin==sha(Path('bank/compiled',best['name'],key))
    return verified,best,archive
def validate_all():
    auditall()
    results=read('receipts/audit147.json')
    assert not results['missing'],results['missing']
    pins=receipt('base35')['inputs']
    paths=sorted(Path('inputs').glob('*.npz'))+sorted(Path('exports').glob('*.npz'))
    rows=results['rows']; assert len(paths)==len(rows)
    for p,item in zip(paths,rows):
        r=receipt(item['tag']);assert r['inputs']==pins
        with np.load(p,allow_pickle=False) as z:
            assert r['ranks']==audit(z['angle_words'])['M16']
            assert int(z['brot'])==7
            for k in ('H1_I','Hsym_lower'):assert np.array_equal(z[k],np.load('inputs/base35.npz')[k])
        if item['method']=='bank':
            cfg=read(Path(item['source']).parent/'config.json')
            assert cfg['source']==sha('exports/order'+str(item['shape'][2])+'.npz')
            assert cfg['initial']==sha(item['source'])
        if item['method']=='reorder':
            for key in ('e1_mHa','e2_mHa'):assert abs(item[key]-receipt('base'+str(item['shape'][2]))[key])<1e-7
        if item['method']=='regrow':
            old=receipt(Path(item['source']).stem)
            assert all(item['ranks'][i]==rank for i,rank in enumerate(old['ranks']) if rank<30)
    assert guard140.peak_rss_bytes()<=240000000
    print('Independent chemistry, angle, gauge, rank and frozen-column checks passed.',len(rows),guard140.peak_rss_bytes(),flush=True)
    return rows
if __name__=='__main__':
    if 'exports' in sys.argv:validate_all()
    if 'family' in sys.argv:
        vs,b,archive=release_all()
        print('Best verified zero-stall family',b['name'],b['score'],archive['sha256'],flush=True)

