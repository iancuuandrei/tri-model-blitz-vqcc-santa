# SPDX-License-Identifier: Apache-2.0
"""Verify digest bindings and assemble the tested bundles without modifying either circuit."""
import json,hashlib,zipfile,math
from pathlib import Path
from pack import savezip,sha,folders,compare
N=3133452
def get(path):return json.loads(Path(path).read_bytes())
def put(path,obj):Path(path).write_bytes((json.dumps(obj,indent=2,allow_nan=False)+'\n').encode())
def check(f):
    folder=Path(f)
    d,v,a,b,h,r,l=[get(folder/(s+'.json')) for s in ('build','vqk','alloutcome','domain','measurement_proof','affine_proof','stages')]
    kmx=sha(folder/'invsqrt.kmx');kmb=sha(folder/'invsqrt.kmb')
    assert kmb==v['circuit_sha256']==d['kmb_sha256']==l['kmb_sha256']
    assert kmx==d['kmx_sha256']==b['kmx_sha256']==h['kmx_sha256']==r['kmx_sha256']
    assert v['status']=='PASS' and v['failed_shots']==0 and v['run']['threads']==2
    assert v['verified_shots']==b['rows']==a['n_rows']==h['domain']==r['rows']==N
    assert b['clean_scratch'] and b['input_restored'] and h['input_restored'] and h['scratch_clean']
    assert b['phase_mismatches']==b['mask_mismatches']==h['residual_signs']==0
    assert h['all_intervals_rejoin'] and h['measurements']==h['external_measurements']+h['local_measurements']
    assert a['child']==kmx[:12] and a['parent']==sha(folder/'parent.kmx')[:12]
    assert a['verdict']=='EQUIVALENT_ON_ACTIVATING_SAMPLES' and not a['uncovered_targets'] and a['targets_skipped']==0
    end=0
    for p in a['batches']:
        assert p['first_x']==end+1 and p['last_x']==end+p['n_rows'] and p['verdict']==a['verdict']
        end=p['last_x']
    assert end==N and a['peak_rss_kib']<2**21
    fit=get(f'tmp/calibrationB{d["variant"]}.json')
    assert b['margin']==v['min_margin_units']==fit['fits']['33']['margin']>0
    assert fit['choice']=='33' and fit['fits']['32']['margin']<=0
    assert v['rotation_count']==33 and v['t_count']==4
    assert abs(v['score']-v['num_qubits']*(v['toffoli_count']+l['rotation_equivalents']+v['t_count']/4))<1e-6
    stages={}
    for name,pref in [('NORM',('NORM',)),('ROOT',('ROOT',)),('CENTRE',('CENTRE',)),('DIV1',('DIV1',)),('DIV2',('DIV2',)),('HO',('HO','LIFT','REC')),('MAIN',('BM',)),('END',('END','FOLD'))]:
        stages[name]={j:sum(r[j] for r in l['stages'] if r['stage'].startswith(pref)) for j in ('forward','reverse','expected')}
    assert sum(x['expected'] for x in stages.values())==l['expected_toffolis']
    assert fit['design']==get('evidence/rounding.json')[f]['design']
    put(folder/'calibration.json',fit)
    return dict(folder=f,parameters=fit['design'],qubits=v['num_qubits'],kmx_sha256=kmx,kmb_sha256=kmb,
          vqk=dict(status='PASS',score=v['score'],shots=N,failed_shots=0,threads=2,shots_per_input=1,
                   toffoli_mean=v['toffoli_count'],phase_margin=b['margin'],max_error_ratio=b['max_ratio']),
          qhdl_alloutcome=dict(verdict=a['verdict'],rows=N,uncovered_targets=0,skipped=0,peak_rss_kib=a['peak_rss_kib']),
          hmr=dict(result=h['result'],measurements=h['measurements'],residual_signs=0,rows=N,assignments=h['assignments_checked'],
                   clean_scratch=True,input_restored=True),post_rewrite_toffoli=stages,
          analytic_toffoli=l['expected_toffolis'],expected_score=l['expected_score'],arbitrary_rotations=33,direct_t=4,
          rotation_cost=l['rotation_equivalents'],rotation_lanes=l['arbitrary_phase_wires'],affine_equalities=r['verified_affine_equalities'],
          quadratic_savings=r['quadratic']['products_saved'],isolated_rebuild='byte_identical')
def finalize():
    compare('rebuild')
    builds={f:check(f) for f in folders}
    best=min(builds,key=lambda k:builds[k]['vqk']['score'])
    assert best=='output'
    cost=builds[best]['vqk']['score']
    assert cost>=62965.17
    t=get('evidence/tool_hashes.json')
    assert t[0]['sha256']=='ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a'
    info=dict(result='LOCAL_PASS_TARGET_MISSED',winner=best,measured_score=cost,inputs=N,
        invsqrt_kmb_sha256=builds[best]['kmb_sha256'],invsqrt_kmx_sha256=builds[best]['kmx_sha256'],
        source_zip_sha256=sha('source.zip'),source_license='Apache-2.0',competitor_circuit_or_table_inputs=False,
        regenerated_from_empty_extraction=True,exact_dossier_pair_models='numeric only',
        emitted_correction='signed midpoint parity polynomial with successive carry lifts',
        comparisons=[dict(threshold=x,met=cost<x,gap=cost-x) for x in (62965.17,58597.44,55500)],
        official=dict(status='NOT_TRIGGERED',reason='No verified vqk score below 62965.17',salt_runs=0,verified_shots=0,verifier_sha256=t[0]['sha256']),
        uploaded=False,tools=t,builds=builds)
    put('verification.json',info)
    fs=[Path(i) for i in ['METHOD.md','verification.json','rounding_audit.py','LICENSE','NOTICE']]
    fs.extend(p for p in Path('evidence').iterdir() if p.is_file())
    for f in folders:fs.extend(p for p in Path(f).iterdir() if p.is_file())
    savezip('evidence.zip',fs)
    paths=sorted(str(p.as_posix()) for p in fs+[Path('source.zip'),Path('evidence.zip'),Path('README.md')])
    Path('SHA256SUMS.txt').write_bytes(''.join(f'{sha(s)}  {s}\n' for s in paths).encode())
    for file in ('source.zip','evidence.zip'):
        with zipfile.ZipFile(file) as z:
            assert z.testzip() is None
            for member in z.namelist():
                assert z.read(member)==Path(member).read_bytes(),member
    for s in Path('SHA256SUMS.txt').read_text().splitlines():
        h,p=s.split('  ',1);assert sha(p)==h
    print('Checksums verified',len(paths))
    for f,z in builds.items():print(f,z['vqk']['score'],z['kmb_sha256'])
if __name__=='__main__':finalize()
