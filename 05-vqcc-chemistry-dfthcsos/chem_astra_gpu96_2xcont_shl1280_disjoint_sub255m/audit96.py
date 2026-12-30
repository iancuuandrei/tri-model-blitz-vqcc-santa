# SPDX-License-Identifier: Apache-2.0
"""Read-only final audit. Read back state provenance, checks, physical constraints and rankings."""
from receipt92 import *
from project96 import verify_partition
from orientation import pure
import data96,hashlib,ast
checkenv()
for f in HERE.glob('*.py'):ast.parse(f.read_text(encoding='utf-8-sig'))
r=data96.read('RESULTS.json')
assert digest(HERE/r['vector_check']['receipt'])==r['vector_check']['sha256']
vectors=data96.read('raw_vectors96.json')
assert vectors['all_metrics_identical'] and vectors['inputs']==PINS
expected={i['endpoint']:i['official'] for i in vectors['endpoints']}
assert len(expected)==r['vector_check']['endpoints']
src,refdata,stage1,stage2=data96.series()
assert r['inputs']==src and r['stage1']==stage1
assert all(r['stage2'][k]==v for k,v in stage2.items())
for k in ('start77','depth/k92','depth/k107','depth/k122','depth/k127','depth/k137','depth/k137reset','depth/k137flat','depth/k147flat'):
    path=HERE/'runs'/k
    z=states.read(path)
    c=data96.read(path/'cpu.json')
    assert expected.pop(k)==c['official']
    assert c['inputs']==PINS and digest(path/'state.json')==c['state_sha256']
    assert z['w'].shape==(11,127,37) and digest(path/'corrected.npz')==c['corrected_sha256']
    assert np.array_equal(z['tie'].ravel(),np.arange(1397))
    assert abs(c['official']['error_2']*1000-c['e_c_mHa'])<1.e-7 and c['process']['CUDA_VISIBLE_DEVICES']=='-1'
for name in ['SHL320_deep','SHL1280_early','relock2','focus',*stage1['probe']['errors']]:
    path=HERE/'runs'/name
    m=data96.read(path/'report.json')
    cpu=data96.read(path/'cpu.json')
    assert cpu['report']==digest(path/'report.json')
    assert m['accepted']==m['ledger'][-1]['steps']
    assert sum(row['it'] for row in m['ledger'])<=m['accepted']
    for rec in cpu['rows']:
        assert expected.pop(name+'/'+rec['state'])==rec['vectors']
        sub=path/rec['state']
        assert digest(sub/'state.json')==m['hashes'][rec['state']]==rec['sha256']
        a=states.read(sub);mask=a['locked']
        assert mask.sum()==rec['locked'] and rec['process']['CUDA_VISIBLE_DEVICES']=='-1'
        d=a['theta'][mask]*64/np.pi
        assert np.max(abs(d-np.rint(d)))<1.e-9
    assert mask.all() and cpu['rows'][-1]['grid_sha256']==digest(path/'grid.npz')
assert not expected
assert r['stage3']==data96.collect_arms()
assert r['continuations']==data96.collect_continuations()
for rec in r['continuations']:
    assert exact_pass(rec['official'])==rec['passes']
    if rec['passes']:assert any(row['arm']==rec['arm'] and row['passes'] for row in r['stage3'])
assert r['verdicts']==data96.read('colab_ready_v8.json')
for row in r['stage3']:
    p=HERE/row['cohort']/row['arm']
    c=data96.read(p/'config.json')
    assert c['fb']==0 and row['fb']==0
    assert c['source']==digest(HERE/'runs'/c['source_run']/'base.npz')
    spec=data96.read(p/'selected_partition.json')
    qs=np.load(HERE/row['table'],allow_pickle=False)
    assert np.array_equal(qs['tree_edges'],np.load(HERE/'runs/start77/edges.npy')[c['edge_order']])
    pure(qs['angle_words'])
    verify_partition(qs['angle_words'],spec)
    assert all(2<=s['stop']-s['start']<=3 for s in spec)
    assert all(s['stop']<=t['start'] for s,t in zip(spec,spec[1:]))
    assert {str(i):s['mode'] for s in spec for i in range(s['start']+1,s['stop'])}==row['batches']
    assert exact_pass(row['official'])==row['passes']
    if row['passes']:
        assert row['pass_ccx']==sum(row['measured_schedule'])
        assert row['projected_score']==(2*row['pass_ccx']+6439)*405*row['official']['lambda_eff']
        assert row['loader_checks']['checked']==44190 and row['loader_checks']['rejected']==90
    else:assert row['projected_score'] is None
best=data96.read('independent_best.json')
p=data96.read('proof_best.json')
assert best==r['best'] and best['passes'] and best['metrics_equal_exactly'] and best['reference_reparsed']
assert best['sha256']==p['source_sha256']==digest(HERE/'best_submission.npz')
assert best['proof_sha256']==digest(HERE/'proof_best.json')
fdir=HERE/best['cohort']/best['arm']
before=HERE/data96.read(fdir/'report.json')['parent']
for path in (before,fdir/'result.npz'):
    with np.load(path,allow_pickle=False) as z,np.load(HERE/'best_submission.npz',allow_pickle=False) as w:
        assert all(np.array_equal(z[k],w[k]) for k in ('angle_words','tree_edges'))
assert digest(before)==r['winner_continuation']['pre_scaling']['sha256']
assert digest(fdir/'result.npz')==r['winner_continuation']['selected_scaling']['sha256']
for trial in r['winner_continuation']['terminal_trials']:
    assert trial['best']==p['rows'][trial['k']]['ccx']
assert {t['k'] for t in r['winner_continuation']['terminal_trials']}=={1,2,3,6,9,11,13}
assert r['winner_continuation']['terminal_savings']==3677-p['ccx']
assert best['projected_score']==min(row['projected_score'] for row in r['stage3'] if row['passes'])
assert hashlib.sha256(np.load(HERE/'best_submission.npz')['angle_words'].tobytes()).hexdigest()==p['word_sha256']
assert p['hmr_residual']==p['z_pow']==0 and p['max_nq']<=128 and p['checked']==44190 and p['killed']==90
assert len(r['telemetry']['gpu_jobs'])==9
assert r['telemetry']['peak_sampled_GPU_MiB']<=1500 and r['telemetry']['peak_reported_host_MiB']<=1038
assert r['telemetry']['gpu_exit_row'][2].strip()=='0 MiB'
assert data96.read('discovery.json')['evidence'][0]['sha256']==digest(HERE/'RESULTS.json')
assert not list(HERE.rglob('*.bin'))
print('Verified',len(r['stage3']),'arms and controls,',sum(a['passes'] for a in r['stage3']),'physical passes;',best['arm'],best['projected_score'],cpu_info()['peak_host_bytes'])

