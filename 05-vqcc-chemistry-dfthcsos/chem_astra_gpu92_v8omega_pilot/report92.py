# SPDX-License-Identifier: Apache-2.0
"""Build reporting data directly from verified archive manifests. No training imports."""
import csv,math,json,sys,hashlib,os
from pathlib import Path
from working_set import limit_rss,peak_rss
limit_rss(1040)
W=Path(__file__).parent.resolve()
S=W.parent
def read(p):return json.loads((W/p).read_text(encoding='utf-8-sig'))
def save(p,v):(W/p).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
def sha(p):
    with open(W/p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(v):
    a=v['official']
    return dict(e1_mHa=a['error_1']*1000,e2_mHa=a['error_2']*1000,lambda_eff=a['lambda_eff'],Lambda=a['Lambda'],gap_Ha=a['E_gap'])
def grade(v):
    return bool(v['gap_in_domain'] and 3.914898<v['E_gap']<=2*v['Lambda'] and v['Lambda']>49 and
        max(v['error_1'],v['error_2'])<=.020 and v['lambda_eff']<=46.935)
def path(p):return p.relative_to(W).as_posix()
def csvfile(filename,rows):
    cols=list(dict.fromkeys(k for row in rows for k in row))
    with open(W/filename,'w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=cols)
        writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})
def measured(v,role,receipt):
    assert grade(v['official'])==v['passes']
    return dict(role=role,status='VERIFIED',shape='/'.join(map(str,v['shape'])),passed=v['passes'],**get(v),
        receipt=receipt,archive=v['path'],sha256=v['sha256'],CPU_pid=v['process']['pid'],CPU_peak_bytes=v['process']['peak_host_bytes'])
def lines(p):return [json.loads(z) for z in (W/p).read_text().splitlines() if z]
def collect():
    root=S/'chem_astra89_certify_v7apex_267m_allgreen'
    f=root/'verify_logs/summary.json'
    c=read(f)
    assert c['official_passes']==3 and c['status']=='PASS' and c['ccx_per_pass']==3817
    assert c['sha256']['submission_npz']==sha(root/'release/submission.npz')
    champion=dict(status='CERTIFIED',origin='inherited #89, not rerun',sha256=c['sha256']['submission_npz'],
        receipt_sha256=sha(f),score=c['score'],salts=c['official_passes'],shots=c['verified_shots_total'],
        ccx_per_pass=c['ccx_per_pass'],official=c['official_metrics'],resources=c['official_resources'])
    bases={};ledger=[];host=[];gpu=[];a1=[];p2=[];extra=[];trajectories=[]
    for count in (37,42,24):
        name=f'baseline_{count}.json'
        row=read(name)
        bases[str(count)]=row
        a=row['continuous']
        ledger.append(dict(role='continuous warm start',status='VERIFIED',shape='/'.join(map(str,a['shape'])),receipt=name,**get(a),sha256=a['sha256']))
        ledger.append(measured(row['table'],'imported base',name))
        host.append(row['table']['process']['peak_host_bytes'])
    ctrl=read('control26.json')
    for m,n in ((256,12000),(128,10000)):
        folder=W/'runs'/f'A1_{m}_{n}'
        exp=read(folder/'report.json')
        snaps=[z for z in lines(folder/'events.jsonl') if z['tag']=='snapshot']
        assert exp['steps']==n and len(snaps)==n//500+1
        for z in snaps:
            rel=path(folder/f"s{z['step']:05d}"/'state.json')
            assert sha(rel)==z['state_sha256']
            trajectories.append(dict(M=m,step=z['step'],raw_packed_mHa=z['raw_mHa'],accepted_sign_changes=z['flips'],
                time_s=z['elapsed_s'],state=rel,sha256=z['state_sha256']))
        for suffix,stage in [(0,'gradient + discrete signs'),(1,'12 exact conditional PSD sweeps')]:
            receipt=path(folder/f's{n+suffix:05d}'/'cpu.json')
            v=read(receipt)
            assert sha((W/receipt).parent/'corrected.npz')==v['corrected_sha256']
            row=dict(role='1A continuous',status='VERIFIED',shape='11/127/37',M=m,stage=stage,steps=n,flips=exp['flips'],
                pre_mHa=v['pre_mHa'],**get(v),fixed_span_mHa=v.get('fixed_span_mHa'),receipt=receipt,
                sha256=v['corrected_sha256'],CPU_pid=v['process']['pid'],CPU_peak_bytes=v['process']['peak_host_bytes'])
            ledger.append(row);a1.append(row);host.append(row['CPU_peak_bytes'])
    ext=read('control85/cpu.json')
    control=measured(ext,'imported #85 V9','control85/cpu.json')
    control.update(locks=2,ccx=[q['ccx'] for q in ext['proof']],width=max(q['nq'] for q in ext['proof']))
    ledger.append(control)
    for folder in sorted((W/'runs').iterdir()):
        if not (folder/'report.json').exists():continue
        run=read(folder/'report.json')
        host.append(run['peak_host_bytes'])
        gpu.append(dict(name=folder.name,peak_host_bytes=run['peak_host_bytes'],sampled_MiB=run['sampled_peak_MiB'],
                    peak_reserved_MiB=run['allocator_peak_MiB'],wall_s=run['wall_s']))
        if folder.name.startswith('A1_'):continue
        m=read('prep/'+folder.name+'/meta.json')
        events=lines(folder/'events.jsonl')
        ed=[z['changes'] for z in events if z['tag']=='ste']
        variant='frozen B14' if 'paired_with' in m else 'repriced swaps' if folder.name.endswith('_swap') else 'joint'
        for rp in sorted(folder.glob('*/recovery.json')):
            info=read(rp)
            receipt=path(rp.parent/'table.cpu.json')
            v=read(receipt)
            assert v['sha256']==info['table_sha256']==sha(W/v['path'])
            host.extend([v['process']['peak_host_bytes'],info['process']['peak_host_bytes']])
            row=measured(v,'2A' if m['kind']=='local' and m['c']!=24 else '2B' if m['kind']=='local' else '2C',receipt)
            row.update(trial=folder.name,stage=rp.parent.name,c=m['c'],variant=variant,kind=m['kind'],d_or_r_or_m=m['d'],
                L16=m['L'],locks=m['depth'],B=[p['k'] for p in info['proof']],ccx=[p['ccx'] for p in info['proof']],
                width=max(p['nq'] for p in info['proof']),patch=0,steps=run['accepted'],ste_edits=ed,
                warm_mHa=run['warm_mHa'],grid_before_recovery_mHa=run['closed_mHa'],
                seed=m['seed_sha256'],proof=path(rp),Q=v['resources']['Q'],T_nl=v['resources']['T_nl'])
            if (rp.parent/'full/proof.json').exists():
                circuit=read(rp.parent/'full/proof.json')
                assert circuit['archive_sha256']==row['sha256'] and len(circuit['rows'])==15
                row.update(full_ccx=circuit['ccx'],all_loaders=[r['ccx'] for r in circuit['rows']],max_q=circuit['max_width'],
                    full_proof=path(rp.parent/'full/proof.json'),projected_score=v['official']['lambda_eff']*row['Q']*(row['T_nl']+2*circuit['ccx']))
            p2.append(row);ledger.append(row)
    mx=read('mixed/recovery.json')
    v=read('mixed/table.cpu.json')
    assert mx['table_sha256']==v['sha256']==sha(W/v['path'])
    mrow=measured(v,'mixed CPU extension','mixed/table.cpu.json')
    mrow.update(trial='local_42_d80_then_omega',stage='CPU extension',kind='mixed',variant=mx['variant'],locks=2,
                B=[13,14],ccx=[p['ccx'] for p in mx['proof']],width=mx['replay']['width'],patch=0,proof='mixed/recovery.json',
                span_mHa=mx['span_mHa'])
    ledger.append(mrow)
    host.extend([mx['process']['peak_host_bytes'],v['process']['peak_host_bytes']])
    result=read('independent_best.json')
    assert result['metrics_equal_exactly'] and result['reference_reparsed'] and result['passes']
    chosen=next(r for r in p2 if r['sha256']==result['sha256'] and r['stage'].endswith('_gauge'))
    assert chosen['full_ccx']==4056 and chosen['max_q']<=128
    assert all(r['e2_mHa']>15 for r in a1)
    assert not any(r['passed'] and r['locks']==2 and max(r['e1_mHa'],r['e2_mHa'])<19.6 for r in p2+[control])
    for r in [control,result]:host.append(r.get('CPU_peak_bytes',r.get('process',{}).get('peak_host_bytes',0)))
    failed=W/'runs/interrupted_before_grid/events.jsonl'
    if failed.exists():host+=[v['peak_host_bytes'] for v in lines(failed)]
    for p in ['control26.json','control85/cpu.json','raw_replays.json','audit.json','span.json']:
        if (W/p).exists():host.append(read(p)['process']['peak_host_bytes'])
    assert max(host)<1.1*(1024**3) and max(r['sampled_MiB'] for r in gpu)<=2048
    gpu_last=(W/'gpu_final.csv').read_text(encoding='utf-8-sig').splitlines()[-1]
    assert gpu_last.split(',')[2].strip()=='0 MiB'
    totals=dict(gpu_final=gpu_last,peak_process_bytes=max(host),peak_gpu_sample_MiB=max(r['sampled_MiB'] for r in gpu),
        peak_cuda_reserved_MiB=max(r['peak_reserved_MiB'] for r in gpu),completed_gpu_jobs=len(gpu),
        device='RTX 5050 Laptop',cpu_threads_per_math_library=1,driver_telemetry='boundary samples plus CUDA allocator high-water marks')
    proj=[]
    for cnt,b0 in [(37,287),(42,287),(24,ctrl['leader28']['ccx'])]:
        b=bases[str(cnt)]['table'];resource=b['resources']
        for target in [243730000,243000000,230000000,200000000,195000000]:
            cap=math.ceil((target/(46.935*resource['Q'])-resource['T_nl'])/2)-1
            proj.append(dict(status='PROJECTED',c=cnt,Q=resource['Q'],T_nl=resource['T_nl'],lambda_eff=46.935,target=target,
                cap=cap,B0=b0,max_flat_14=(cap-b0)//14,max_flat_12=(cap-b0-2*276)//12,B0_if_247=cap-14*247))
    rates=[]
    for cnt,baseline,unit in [(37,287,80),(37,287,132),(37,287,183),(37,287,212),(42,287,183),(42,286,132),(24,562,181),(24,562,247),(24,247,247)]:
        row=next(z for z in proj if z['c']==cnt)
        rates.append(dict(c=cnt,status='PROJECTED',B0=baseline,follower=unit,ccx=baseline+14*unit,
            score=46.935*row['Q']*(row['T_nl']+2*(baseline+14*unit))))
    csvfile('trials.csv',ledger);csvfile('trajectory.csv',trajectories);csvfile('gpu_jobs.csv',gpu)
    csvfile('budgets.csv',proj)
    data=dict(certified_reference=champion,baseline=bases,pilot1=a1,pilot1_hardware_control=ctrl,
        mixed_extension=mrow,mixed_projection=dict(status='PROJECTED',Q=407,T_nl=6935,B0=286,
            local_count=6,omega_count=8,ccx=2542,score=46.935*407*(6935+2*2542)),
        pilot1_decision='Stop this search. No global exclusion and no affine trial.',
        pilot2=p2,imported_two_lock_control=control,independent_best=chosen,hardware=totals,
        projected_budget=proj,projected_scores=rates,
        gate=dict(e1_max_mHa=20,e2_max_mHa=20,lambda_eff_max=46.935,lambda_min_exclusive=49,gap_min_exclusive=3.914898,
            scale_both_below_mHa=19.6),promotion=False)
    return data
if __name__=='__main__':
    data=collect()
    save('RESULTS.json',data)
    print(len(data['pilot2']),data['hardware'])
