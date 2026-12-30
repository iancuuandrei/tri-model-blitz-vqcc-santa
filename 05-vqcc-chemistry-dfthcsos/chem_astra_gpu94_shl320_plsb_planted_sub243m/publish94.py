# SPDX-License-Identifier: Apache-2.0
"""Generate the evidence index from isolated CPU receipts, not from GPU loss logs."""
from export94 import *
import csv,math
from verify94 import receipt_inventory
def metric(a):
    assert not a['process']['torch_imported'] and a['process']['CUDA_VISIBLE_DEVICES']=='-1'
    v=a['official']
    return dict(e1_mHa=1000*v['error_1'],e2_mHa=1000*v['error_2'],lambda_eff=v['lambda_eff'],Lambda=v['Lambda'],gap=v['E_gap'],gap_in_domain=v['gap_in_domain'])
def cost(z):return z['lambda_eff']*405*(6439+2*z['ccx'])
def summarize():
    receipts=receipt_inventory()
    hist=read('inputs94.json')['certified_reference']
    a=read('independent_best.json')
    proof=read('proof_best.json')
    winner=dict(**metric(a),sha256=a['sha256'],archive=a['path'],receipt='independent_best.json',source=proof['source'],lineage=proof['word_lineage'],pass_all=a['passes'],ccx=proof['ccx'],projected_score=proof['projected_score'],word_sha256=proof['word_sha256'])
    assert winner['pass_all'] and winner['projected_score']==cost(winner)
    raw=read('cold.json')
    trials=[];ladder=[];proofs={}
    order=['A1_12','A2_12','A1R_12','B1_12','B1_14','A2R_12','B2_12','B2_14','M1_14','A1C_10','A2R_14']
    assert set(order)==set(p.parent.name for p in (D/'runs').glob('*/report.json'))
    all_pids=set();gpu=[];cpu=[a['process']['peak_host_bytes']];waves=[]
    for name in order:
        folder=D/'runs'/name
        m=read(folder/'report.json')
        ev=[json.loads(t) for t in (folder/'events.jsonl').read_text().splitlines()]
        assert ev[0]['tag']=='start' and ev[0]['sources']['device92.py']==sha('device92.py') and 'assert mem()==0' in Path('device92.py').read_text() and ev[-1]['tag']=='clear'
        assert ev[0]['pid'] not in all_pids
        all_pids.add(ev[0]['pid'])
        assert m['accepted']==37720 and m['waves']==320
        assert ev[0]['cache']==next(v for k,v in read('inputs94.json')['inputs'].items() if k.endswith('femoco_ref_cache.npz'))
        assert m['source']==raw['probe/refined']['sha256']
        gpu.append(dict(run=name,pid=ev[0]['pid'],preflight_MiB=0,preflight_evidence='device92 guard',sampled_peak_MiB=m['sampled_peak_MiB'],allocator_peak_MiB=m['allocator_peak_MiB'],peak_host_bytes=m['peak_host_bytes'],elapsed_s=m['wall_s'],common_prefix=m.get('common',{}).get('wave',0),steps_including_prefix=m['accepted']))
        ctl=read(folder/'controls.json')
        cpu.append(ctl['peak_host_bytes'])
        assert len(ctl['rounds'][-1]['controls'])==m['nf']
        reps=[dict(k=t['k'],m=t['m'],ccx=t['ccx'],nq=t['nq'],checks=t['checked'],trace=t['trace']) for t in ctl['representatives']]
        info=dict(name=name,nf=m['nf'],planted=bool(m['plant']),widths=m['widths'],seed=m['seed'],representatives=reps,
                  variant='cell' if m.get('cell_lookahead') else ('circular' if m.get('circular_wall') else m.get('variant','direct')),shared_prefix=m.get('common',{}).get('wave',0),
                  clips=m['clips'],nonnearest=m['forced'],waves=m['waves'],locked=104775,accepted=m['accepted'],elapsed_s=m['wall_s'],grid_sha256=m['grid_sha256'])
        if (folder/'diagnostic.json').exists():
            d=read(folder/'diagnostic.json')
            info['before_offsets_e2_mHa']={str(v['wave']):metric(v)['e2_mHa'] for v in d}
            cpu.extend(v['process']['peak_host_bytes'] for v in d)
            for item in d:
                w=item['wave']
                assert sha(folder/f'wave{w}.npz')==item['sha256']
                waves.append(dict(run=name,wave=w,e2_mHa=metric(item)['e2_mHa'],source=f'runs/{name}/diagnostic.json',sha256=item['sha256'],cpu_pid=item['process']['pid'],stage='pre-recovery vectors'))
            assert d[-1]['wave']==320
        rec=read(folder/'recovery.json')
        info['optimizer_stops']=[t['stop'] for t in rec['fit']]
        if (folder/'proof/proof.json').exists():
            pf=read(folder/'proof/proof.json')
            proofs[name]=dict(ccx=pf['ccx'],nq=pf['max_nq'],checked=pf['checked'],mutations=pf['killed'],z_pow=pf['z_pow'],hmr_residual=pf['hmr_residual'],proof=f'runs/{name}/proof/proof.json',ccx_by_batch=[z['ccx'] for z in pf['rows']])
        for stage in ['initial','table']:
            rec=read(folder/(stage+'.cpu.json'))
            row=dict(run=name,stage=stage,planted=m['plant'],followers=m['nf'],r=m['r'],**metric(rec),passes=rec['passes'],ccx=proofs[name]['ccx'] if name in proofs and stage=='table' else None,projected_score=None,
                proof=proofs[name]['proof'] if name in proofs and stage=='table' else None,
                sha256=rec['sha256'],archive=rec['path'],receipt=f'runs/{name}/{stage}.cpu.json',raw_replayed=(folder/(stage+'.raw.json')).exists(),cpu_pid=rec['process']['pid'],peak_cpu_bytes=rec['process']['peak_host_bytes'])
            if row['passes'] and row['ccx'] is not None:row.update(projected_score=cost(row))
            trials.append(row);info[stage]=row
        ladder.append(info)
    fixed_grid=[]
    for trial in read('diagnostics/weights/diagnostics.json')['rows']:
        p=D/'diagnostics/weights'/trial['file']
        rec=read(p.with_suffix('.cpu.json'));name=trial['name']
        src=D/'runs'/name/(trial['stage']+'.npz')
        assert trial['source']==sha(src) and trial['sha256']==rec['sha256']==sha(p)
        assert np.array_equal(np.load(p)['angle_words'],np.load(src)['angle_words'])
        detail=next(t for t in ladder if t['name']==name)
        row=dict(detail[trial['stage']],stage='weights_only_'+trial['stage'],**metric(rec))
        row.update(sha256=rec['sha256'],archive=rec['path'],receipt=p.with_suffix('.cpu.json').relative_to(D).as_posix(),passes=rec['passes'],cpu_pid=rec['process']['pid'],peak_cpu_bytes=rec['process']['peak_host_bytes'])
        assert not row['passes']
        fixed_grid.append(row);trials.append(row)
    ctrl=read('control/proof/proof.json')
    passes=[]
    for rec in [raw['reference']]+[r for r in receipts if r['path'].startswith('control/')]:
        path=D/rec['path']
        stage='reference' if rec==raw['reference'] else path.parent.name
        rf='cold.json' if stage=='reference' else path.with_suffix('.cpu.json').relative_to(D).as_posix()
        row=dict(run='control',stage=stage,planted=None,followers=8,r='inherited',**metric(rec),passes=rec['passes'],ccx=ctrl['ccx'],projected_score=None,proof='control/proof/proof.json',sha256=rec['sha256'],
                 archive=rec['path'],receipt=rf,raw_replayed=path.with_suffix('.raw.json').exists(),cpu_pid=rec['process']['pid'],peak_cpu_bytes=rec['process']['peak_host_bytes'])
        assert hashlib.sha256(np.load(path)['angle_words'].tobytes()).hexdigest()==ctrl['word_sha256']
        if row['passes']:
            row.update(projected_score=cost(row));passes.append(row)
            if stage!='reference':assert row['raw_replayed']
        trials.append(row)
    export=dict(run='export',stage='selected',planted=None,followers=8,r='inherited',**metric(a),passes=a['passes'],ccx=winner['ccx'],projected_score=winner['projected_score'],proof='proof_best.json',sha256=a['sha256'],archive=a['path'],receipt='independent_best.json',raw_replayed=True,cpu_pid=a['process']['pid'],peak_cpu_bytes=a['process']['peak_host_bytes'])
    trials.append(export)
    cpu.extend(t['peak_cpu_bytes'] for t in trials)
    stopped=D/'diagnostics/B2_14_unwrapped'
    if stopped.exists():
        dr=read(stopped/'diagnostic.json')
        ev=[json.loads(t) for t in (stopped/'events.jsonl').read_text().splitlines()]
        summary=dict(reason='Physical interval penalty did not respect periodicity. Replaced with a periodic distance and restarted from the cold state.',last_measured_wave=dr[-1]['wave'],e2_mHa=metric(dr[-1])['e2_mHa'],path='diagnostics/B2_14_unwrapped/diagnostic.json',pid=ev[0]['pid'],sampled_peak_MiB=max(t.get('smi_MiB',0) for t in ev),peak_host_bytes=max(t['peak_host_bytes'] for t in ev))
        assert summary['pid'] not in all_pids
    else:summary=None
    assert max(cpu)<1.2*2**30 and max(t['peak_host_bytes'] for t in gpu)<1.2*2**30
    for name,rows in [('trials.csv',trials),('gpu_jobs.csv',gpu),('waves.csv',waves)]:
        with (D/name).open('w',newline='',encoding='utf-8') as out:
            wr=csv.DictWriter(out,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)
    with (D/'gpu_final.csv').open() as f:
        final=list(csv.reader(f))
    assert final[1][2].strip()=='0 MiB'
    b=[t for t in ladder if t['name'].startswith('B')]
    near=min(v[k]['e2_mHa'] for v in b for k in ('initial','table'))
    assert near>20.3
    assert not any(v[k]['passes'] for v in ladder for k in ('initial','table'))
    syn=read('stage1.json')['rows']
    opt=read('bank_optima.json')['rows']
    hist.update(note='Existing Astra 89 B receipts only. No official assessment of any new table.',receipt='See inputs94.json for the pinned upstream summary')
    stage1=[{k:t[k] for k in ('m','planted','split','W','hi','low','ccx','nq','checked','killed','hmr_residual','z_pow','trace')} for t in syn]
    zproof=read('synthetic/complete16/proof.json')
    synthetic=dict(instance='synthetic only',m=16,followers=14,ccx=zproof['ccx'],maximum_qubits=zproof['max_nq'],directed=zproof['checked'],rejected=zproof['killed'],per_loader=[v['ccx'] for v in zproof['rows']],proof='synthetic/complete16/proof.json',chemical_score=None)
    report=dict(discovery_id='D-CHEM-0030',status_tag='VERIFIED',parent_experiment_passed=False,
        CERTIFIED=dict(new_runs=0,reference=hist),
        VERIFIED=dict(best_submission=winner,cold_inputs={k:metric(raw[k]) for k in ['continuous/gap_corrected','probe/refined']},
            shape=a['resources'],stage1=stage1,curvature_optima=opt,synthetic_B0=read('zero_synthetic.json')['rows'],synthetic_chain=synthetic,stage2=ladder,stage2_full_proofs=proofs,weight_only_diagnostics=fixed_grid,stage3=proof,
            gate_C=dict(rule='Arm B passes or reaches <=20.3 mHa in two-body error',best_B_mHa=near,triggered=False,uniform_m16_runs=0),
            control_passes=passes,hardware=dict(jobs=gpu,max_sampled_gpu_MiB=max(row['sampled_peak_MiB'] for row in gpu),
                max_reserved_MiB=max(row['allocator_peak_MiB'] for row in gpu),max_gpu_host_bytes=max(row['peak_host_bytes'] for row in gpu),max_cpu_receipt_bytes=max(cpu),gpu_final=final[1],thread_caps=1),
            stopped_pilot=summary,all_green_native=0,official_new_shots=0,uploads=0),
        PROJECTED=dict(score=winner['projected_score'],difference_vs_89=winner['projected_score']-hist['score'],formula='lambda_eff * 405 * (6439 + 2 * pass_ccx)',target_reached=False,conditional_m16_arithmetic=dict(hypothetical_lambda=46.935,score_if_chemistry_passed=405*46.935*(6439+2*synthetic['ccx']),valid_chemistry=False),
            colab_recipe=['Replicate the pinned continuous checkpoint and tensor cache hashes on one assigned GPU.','Port the Windows memory guard, mutex and DLL loading to the Linux runtime and build the C++ kernels locally.','Keep the FP64 anchors and fixed CPU readbacks. Compare seeds, late-wave schedules and a permuted row assignment using the same gates.','Retain full physical proofs and a separate raw-FCIDUMP replay per promotion. No cloud job was run.']))
    dump('RESULTS.json',report)
    return report
if __name__=='__main__':summarize()


