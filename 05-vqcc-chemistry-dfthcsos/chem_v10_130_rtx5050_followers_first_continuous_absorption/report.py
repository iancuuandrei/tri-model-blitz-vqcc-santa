# SPDX-License-Identifier: Apache-2.0
"""Build a provenance-checked summary. Re-price only full decoded circuit families."""
from common import *
import shutil
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def out(name):return ROOT/name
def prove():
    raw=read('receipts/raw_waves.json')
    assert set(raw['checks'])==set(p.stem for p in Path('waves').glob('*.npz') if not p.stem.startswith('R5'))
    waves={}
    for key,rr in raw['checks'].items():
        rec=read(f'waves/{key}.json')
        assert rr['sha256']==rec['sha256']==sha(f'waves/{key}.npz')
        waves[key]=rec
    assert len(waves)==42
    variants=['C1','C2','C3','C4','C5a','C5b','C6a','C6b','N1','N4']
    curves={k:[waves[k+'_k'+str(j)] for j in range(14) if k+'_k'+str(j) in waves] for k in variants}
    for key,curve in curves.items():
        assert curve[-1]['e_c']>21 and all(z['e_c']<=21 for z in curve[:-1])
        for k,r in enumerate(curve):
            assert k==len(r['spec'])
            if k:assert r['attempts']==32 and r['cg']==128
    f=read('receipts/raw_final.json')
    assert all(f['pins'][k]==raw['pins'][k] for k in ['FCIDUMP','reference','fixed_shifts','verify'])
    assert f['pins']['dfthc_math']==raw['pins']['math']
    families={}
    for row in f['checks']:
        key=Path(row['name']).stem
        if key.endswith('_pre'):continue
        folder=Path('compiled')/key
        audit=read(folder/'audit.json')
        mutations=read(f'receipts/mutations_{key}.json')
        assert len(mutations['rejected'])==15 and mutations['family']==audit['identity']
        assert len(audit['records'])==15 and audit['shots_per_address_per_direction']==64
        assert not any(audit[x] for x in ('word_errors','phase_errors','selection_errors','scratch_errors','z_pow'))
        assert row['sha256']==sha(folder/'submission.npz')==sha(f'exports/{key}.npz')
        assert row['sha256']==read(f'receipts/{key}_snap.json')['sha256']
        with np.load(folder/'submission.npz') as z,np.load(f'waves/{key}.npz') as original:
            q=z['angle_words'].astype('u1')
            assert np.array_equal(q[:,45:],(original['x'][:,45:].astype(int)%128).astype('u1'))
            assert np.array_equal(original['edges'],z['tree_edges'])
            assert np.array_equal(q>>6,(q>>5)&1)
        assert audit['word_sha256_u8']==hashlib.sha256(q.tobytes()).hexdigest()
        for j,(rec,info) in enumerate(zip(audit['records'],audit['details'],strict=True)):
            assert rec['sha256']==sha(folder/f'angle_k_{j}.kmb')
            assert rec['ccx']==min(info['prices'].values())==info['ccx']
            assert rec['qubits']<=128 and rec['strict_xor'] and len(rec['mutations_rejected'])>=9
        ccx=sum(rec['ccx'] for rec in audit['records'])
        assert ccx==audit['static_expectation_pass']==audit['observed_mean_pass']
        r=raw['checks'][key]['resources']
        projected=row['lambda_eff']*r['Q']*(2*ccx+r['T_nl'])
        ok=bool(row['passes_accuracy'] and row['e1_mHa']<=20 and row['e2_mHa']<=20 and row['E_gap']>=3.914912)
        assert not ok
        before=next(v for v in f['checks'] if v['name']==key+'_pre.npz')
        limits={str(t):math.ceil((t/(row['lambda_eff']*r['Q'])-r['T_nl'])/2)-1 for t in (259195847.32982,244000000,230000000,215000000,200000000)}
        families[key]=dict(raw=row,before=before,resources=r,chemistry_pass=ok,ccx=ccx,score_if_chemistry_passed=projected,strict_max_ccx=limits,
            ccx_by_batch=[z['ccx'] for z in audit['records']],gates=audit,native_faults=mutations)
    assert set(families)=={'C5a_k3','C5b_k3'}
    best=min(families,key=lambda x:families[x]['score_if_chemistry_passed'])
    dest=Path('compiled_best')
    dest.mkdir(exist_ok=True)
    for p in (Path('compiled')/best).iterdir():
        if p.is_file():shutil.copyfile(p,dest/p.name)
    (dest/'README.md').write_text('# Diagnostic only\n\n'+best+' has the lowest projected arithmetic of the two failed controls. The 15 loaders recover the words. Chemistry failed. Do not submit.\n')
    assert not Path('best.zip').exists()
    releases=[read(p) for p in Path('receipts').glob('device_*.json')]+[read('smoke_run/device.json')]
    assert all(z['allocated']==z['reserved']==0 and z['max_reserved']<=2200*1048576 for z in releases)
    peaks=[raw['peak_rss'],f['peak_rss_bytes'],peak()]
    for z in families.values():
        peaks.extend([z['gates']['peak'],z['native_faults']['peak_rss']])
        peaks.extend(v['peak'] for v in z['gates']['details'])
    peaks.extend(max(z.get('rss',0),z.get('rss_peak',0)) for z in releases)
    assert max(peaks)<280000000
    resources=dict(device=releases,max_observed_rss_bytes=max(peaks),max_reserved_mib=max(z['max_reserved'] for z in releases)/2**20,max_allocated_mib=max(z['max_allocated'] for z in releases)/2**20)
    pins={str(p):sha(p) for p in Path('inputs').iterdir() if p.is_file()}
    pins.update({'#106/M.npy':read('inputs.json')['packed_sha256'],'context.npz':sha('context.npz'),'A100':sha('job_04_followers_first_a100.py')})
    result=dict(certified=None,verified_score=None,benchmark=259195847.32982,qualified=[],best_diagnostic=best,inputs=pins,curves=curves,
                waves=waves,raw=raw,final_replay=f,families=families,telemetry=resources)
    if Path('receipts/raw_rephase.json').exists():
        extra=read('receipts/raw_rephase.json')
        assert extra['pins']==raw['pins']
        assert set(extra['checks'])==set(p.stem for p in Path('waves').glob('R5*.npz'))
        assert extra['peak_rss']<280000000
        for key,row in extra['checks'].items():
            assert row['sha256']==sha(f'waves/{key}.npz')
            waves[key]=read(f'waves/{key}.json')
        result['rephased']=extra
        result['telemetry']['max_observed_rss_bytes']=max(result['telemetry']['max_observed_rss_bytes'],extra['peak_rss'])
    save('results.json',result)
    return result
if __name__=='__main__':prove()

