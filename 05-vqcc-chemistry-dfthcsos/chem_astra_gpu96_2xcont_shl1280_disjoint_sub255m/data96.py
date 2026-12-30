# SPDX-License-Identifier: Apache-2.0
"""Evidence and decisions derived from individual run and verifier receipts."""
from working_set import limit_rss,peak_rss
limit_rss(1038)
import hashlib,json,math,sys,re,csv,os
from pathlib import Path
D=Path(__file__).parent.resolve()
read=lambda p:json.loads((D/p).read_text(encoding='utf-8-sig'))
def save(p,z):(D/p).write_text(json.dumps(z,indent=2,allow_nan=False,ensure_ascii=False)+'\n',encoding='utf-8')
def sha(p):
    with open(D/p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def series():
    src=read('inputs96.json')
    ref=read('references96.json')
    start=read('runs/start77/cpu.json')
    def item(a,step):
        return dict(steps=step,folder=a['folder'] if step!=77000 else 'start77',status='VERIFIED',
            state=a['state_sha256'],gamma=a['gamma'],beta=a['beta'],e_c_mHa=a['e_c_mHa'],official=a['official'])
    curve=[item(start,77000)]
    for k in (92,107,122,137):
        p=f'runs/depth/k{k}/cpu.json'
        a=read(p)
        assert a['steps']==k*1000 and a['gamma']==0 and a['source']==src['state']
        curve.append(item(a,k*1000))
    probes=read('probe_selection.json')
    branches=[]
    for s in ('k127','k137','k137reset','k137flat','k147flat'):
        a=read(f'runs/depth/{s}/cpu.json')
        b=item(a,a['steps'])
        b.update(source=a['source'],probe64_mHa=probes['errors'].get('probe_'+s))
        branches.append(b)
    e=[a['e_c_mHa'] for a in curve]
    # Describe the observed increments only. An asymptote is poorly identified by five points.
    tail=[e[j-1]-e[j] for j in range(1,len(e))]
    winner=read('runs/'+probes['source']+'/cpu.json')
    a=winner['e_c_mHa']
    s1=dict(continuous=curve,branches=branches,probe=probes,reduction_per_15k=tail,drop_mHa=e[0]-e[-1],recovered_mHa2=e[0]**2-e[-1]**2,
        ratio_successive_drops=[y/x for x,y in zip(tail,tail[1:])],gate_122k_below_12=e[-2]<12,
        projections_mHa=ref['council']['predicted_e_c_mHa'],delta137k_vs_projection=[e[-1]-t for t in ref['council']['predicted_e_c_mHa']],
        note='The 2x predictions refer to 124k. The 122k and 127k receipts bracket that step count. The 137k comparison uses 13000 more steps.')
    b=read('runs/SHL320_deep/cpu.json');alt=read('runs/SHL1280_early/cpu.json')
    assert b['source_state']==alt['source_state']==winner['state_sha256']
    points=[332,1072,3462,11182,25008,104775]
    assert [v['locked'] for v in b['rows']]==[v['locked'] for v in alt['rows']]==points
    before=b['rows'][-1]['e2_mHa'];after=alt['rows'][-1]['e2_mHa']
    gain=before**2-after**2
    stage2=dict(SHL320_deep=b['rows'],SHL1280_early=alt['rows'],selection=read('free_selection.json'),
        matched_runtime_seconds={n:read(f'runs/{n}/report.json')['wall_s'] for n in ('SHL320_deep','SHL1280_early')},
        matched_step_ratio=alt['rows'][-1]['steps']/b['rows'][-1]['steps'],
        prefix_step_ratio=alt['rows'][3]['steps']/b['rows'][3]['steps'],
        continuous_source_sha256=b['source_state'],source_e_c_mHa=a,headroom_gain_mHa2=gain,
        extra_quant_before_mHa2=before**2-a*a,extra_quant_after_mHa2=after**2-a*a,
        extra_quant_fraction=(after**2-a*a)/(before**2-a*a),observed_e2_decrease_mHa=before-after,
        headroom_gain_320_vs_83_first_mHa2=ref['reference83']['rounds']['SHL320']**2-before**2,
        reference83_headroom_final=400-(1000*ref['reference83']['endgame']['error_2'])**2,
        gate_11182_fit_mHa=alt['rows'][3]['fit_mHa'],passes_11182=alt['rows'][3]['fit_mHa']<17.6,
        base_also_passes_11182=b['rows'][3]['fit_mHa']<17.6,
        reference83_lock_ledger=ref['reference83']['lock_ledger'],
        metric_note='fit_mHa is the dual-shifted target in the historical ledger. e2_mHa comes from evaluate_dfthc_vectors on unshifted integrals, with the remaining coordinates continuous until the final lock. Exact one-body eigenvectors are used only for intermediate vector receipts.')
    return src,ref,s1,stage2
def collect_arms():
    rows=[]
    for scope in ('arms','development'):
        for meta in sorted((D/scope).glob('*/report.json')):
            p=meta.parent
            cfg=read(p/'config.json')
            rc=read(p/'result.cpu.json')
            state=read(meta)
            assert sha(p/'result.npz')==rc['sha256']
            if rc['passes']:
                rc=read(p/'raw.json')
                assert rc['reference_reparsed'] and rc['metrics_equal_exactly'] and rc['passes']
                assert sha(rc['path'])==rc['sha256'] and sha(Path(rc['path']).parent/'proof.json')==rc['proof_sha256']
            v=rc['official']
            row=dict(arm=p.name,cohort=scope,base=cfg.get('source_run'),status='VERIFIED',batches=cfg['batches'],fb=cfg['fb'],
                passes=rc['passes'],official=v,e1_mHa=1000*v['error_1'],e2_mHa=1000*v['error_2'],sha256=rc['sha256'],table=rc['path'],
                selection=state['selected'],config_sha256=sha(p/'config.json'),config=str(p.relative_to(D).as_posix())+'/config.json',
                recipe_ccx=cfg['projected_ccx'],recipe_status='PROJECTED',pass_ccx=None,projected_score=None,
                loader_checks=None,measured_schedule=None,seed=cfg['seed'],screen=cfg.get('screen',False),ordered=cfg.get('waterfill',False))
            row['joint_origin']=cfg.get('joint_origin')
            row['continued_from']=state.get('parent')
            ap=p/'anchor.json'
            if not ap.exists() and row['joint_origin']:
                ap=(D/row['joint_origin']).parent/'anchor.json'
            row['coefficient_anchor']=read(ap) if ap.exists() else None
            if rc['passes']:
                pr=read(Path(rc['path']).parent/'proof.json')
                row.update(pass_ccx=pr['ccx'],projected_score=rc['projected_score'],score_status='PROJECTED',
                    loader_checks=rc['symbolic'],measured_schedule=[x['ccx'] for x in pr['rows']],proof_sha256=rc['proof_sha256'],
                    raw_receipt=(p.relative_to(D)/'raw.json').as_posix())
            rows.append(row)
    asked=re.findall("'([A-Za-z0-9]+)/[0-9]+/[0-9]+/[0-9]+/(?:full|short)'",(D/'arms96.ps1').read_text())
    assert set(asked)<={t['arm'] for t in rows if t['cohort']=='arms'}
    return rows
def collect_continuations():
    rows=[]
    for path in sorted((D/'extensions').glob('*/best.json')):
        c=read(path.parent/'config.json')
        rc=read(path)
        assert sha(rc['path'])==rc['sha256'] and (D/c['joint_origin']).exists()
        if c.get('parent_candidate'):assert sha(c['joint_origin'])==c['parent_candidate']
        o=rc['official']
        rows.append(dict(arm=path.parent.name,origin=c['joint_origin'],origin_sha256=sha(c['joint_origin']),
            best_receipt=path.relative_to(D).as_posix(),table=rc['path'],sha256=rc['sha256'],batches=c['batches'],
            recipe_ccx=c['projected_ccx'],recipe_status='PROJECTED',passes=rc['passes'],official=o,
            e1_mHa=1000*o['error_1'],e2_mHa=1000*o['error_2'],status='VERIFIED'))
    return rows
def telemetry():
    samples=[];rss=0
    for p in (D/'runs').glob('*/events.jsonl'):
        a=read(p.parent/'report.json')
        log=[json.loads(line) for line in p.read_text().splitlines()]
        assert log[-1]['tag']=='clear' and log[0]['tag']=='start'
        samples.append(dict(run=p.parent.name,process=log[0]['pid'],host_peak_bytes=a['peak_host_bytes'],
           sample_peak_MiB=a['sampled_peak_MiB'],allocator_peak_MiB=a['allocator_peak_MiB'],wall_s=a['wall_s'],
           steps=a.get('accepted',90000),waves=a.get('waves',0),nvidia_samples=sum('smi_MiB' in k for k in log)))
    for p in D.rglob('*.log'):
        t=p.read_text(encoding='utf-8-sig',errors='replace')
        for v in re.findall(r'(?:peak_host_bytes[\x22\x27]?: | peak )([0-9]{6,12})',t):rss=max(rss,int(v))
    for p in D.rglob('*.json'):
        if p.name in ('RESULTS.json','discovery.json'):continue
        for v in re.findall(r'(?:peak_host_bytes|host_peak_bytes)\x22:\s*([0-9]{6,12})',p.read_text(encoding='utf-8-sig',errors='replace')):rss=max(rss,int(v))
    with open(D/'gpu_final.csv',encoding='utf-8-sig') as f:gpu=list(csv.reader(f))
    assert len(gpu)==2 and gpu[1][2].strip()=='0 MiB'
    peaks=max(z['sample_peak_MiB'] for z in samples)
    assert peaks<=1500 and rss<=1038*1024**2
    return dict(gpu_jobs=sorted(samples,key=lambda z:z['run']),peak_reported_host_MiB=rss/2**20,peak_sampled_GPU_MiB=peaks,
        gpu_exit_row=gpu[1],cpu_CUDA_VISIBLE_DEVICES='-1',threads_per_BLAS=1,driver_monitoring='Sampled at stage and wave boundaries. Torch allocator high-water counters cover intervals.')
def main():
    src,ref,s1,s2=series()
    a=read('runs/endgame/base.cpu.json')
    assert a['passes']
    s2.update(post=read('end_selection.json'),endgame=a,base_name=read('runs/endgame/report.json')['winner'],
              endgame_e2_mHa=a['official']['error_2']*1000,headroom_final_mHa2=400-(1000*a['official']['error_2'])**2)
    s2['headroom_gain_vs83_final_mHa2']=s2['headroom_final_mHa2']-s2['reference83_headroom_final']
    s2['coefficient_restart']=read('runs/endgame/joint0_0.cpu.json')
    rows=collect_arms()
    best=read('independent_best.json')
    assert min(t['projected_score'] for t in rows if t['passes'])==best['projected_score']
    assert sha('best_submission.npz')==best['sha256'] and sha('proof_best.json')==best['proof_sha256']
    official=ref['reference89']['records'][0]['score']
    diff=official-best['projected_score']
    active=D/best['cohort']/best['arm']
    trial=read(active/'report.json')
    trajectory=dict(pre_scaling=trial['measurements']['unscaled'],selected_scaling=trial['measurements'][trial['selected']],
        final_fixed_words=best['official'],scaling_receipt=(active/'report.json').relative_to(D).as_posix(),
        same_words=True,normalization_target_met=46.916<=best['official']['lambda_eff']<=46.921)
    trajectory['terminal_trials']=[read(x) for x in sorted((active/'terminal96').glob('trial_*.json'))]
    trajectory['terminal_savings']=sum(z['prior']-z['best'] for z in trajectory['terminal_trials'])
    wsl=best['projected_score']<265000000 and best['passes'] and best['reference_reparsed'] and best['symbolic']['rejected']==90
    colab=s1['gate_122k_below_12'] and s2['passes_11182'] and s2['headroom_gain_mHa2']>0 and s2['endgame_e2_mHa']<=17.8
    limits={str(t):math.ceil((t*1e6/(405*best['official']['lambda_eff'])-6439)/2)-1 for t in (265,260,253)}
    decision=dict(status='PROJECTED',wsl_certification='GO' if wsl else 'NO-GO',colab_scaling='GO' if colab else 'NO-GO',
        max_integer_ccx_for_strict_target_millions_at_fixed_lambda=limits,lambda_eff=best['official']['lambda_eff'],
        official_runs_launched=0,cloud_runs_launched=0,uploads=0,
        submission_sha256=best['sha256'],local_pass_ccx=best['symbolic']['ccx'],projected_score=best['projected_score'],cohort=best['cohort'],arm=best['arm'],
        wsl_gate='Unmodified chemistry and two symbolic decoders passed with projected score below 265M. Official assessment is a later action.',
        colab_scope='Package a matched multi-seed A100/H100 scaling test at 250k and 500k with SHL2560. No automatic full-scale allocation or throughput claim.',
        colab_gates=dict(depth_122k=s1['continuous'][3]['e_c_mHa'],depth_limit=12,early_fit=s2['gate_11182_fit_mHa'],early_limit=17.6,
          full_incremental_headroom_gain_mHa2=s2['headroom_gain_mHa2'],projected_incremental_gain=[20,47],incremental_forecast_met=20<=s2['headroom_gain_mHa2']<=47,
          combined_postfit=s2['endgame_e2_mHa'],combined_max=17.8),
        limitation='The depth and combined gates passed. The dense schedule improved headroom by less than forecast. One trajectory does not establish a transferable exponent.',
        controls=['Reuse the cold-state hashes and refined tree. Keep signed weights, beta=1e-5 and gamma=0 in both arms.',
          'Cross depth with the baseline, 984+160 schedule and SHL2560 on shared seeds. Recheck at 11182 and on the complete unshifted grid.',
          'Report postfit headroom, both chemistry errors and realized compiler counts. Stop scaling wave density if paired final headroom stops improving.'])
    save('colab_ready_v8.json',decision)
    vectors=read('raw_vectors96.json')
    assert vectors['all_metrics_identical'] and vectors['inputs']==src['input']
    raw_check=dict(receipt='raw_vectors96.json',sha256=sha('raw_vectors96.json'),endpoints=len(vectors['endpoints']),status='VERIFIED')
    record=dict(experiment=D.name,license='Apache-2.0',status_tag='VERIFIED',score_tag='PROJECTED',certified_here=False,inputs=src,vector_check=raw_check,
        historical89=ref['reference89'],historical83=ref['reference83'],stage1=s1,stage2=s2,stage3=rows,continuations=collect_continuations(),
        best=best,winner_continuation=trajectory,improvement_vs_89=diff,improvement_pct=100*diff/official,verdicts=decision,telemetry=telemetry())
    save('RESULTS.json',record)
    print(best['arm'],best['projected_score'],s2['endgame_e2_mHa'],decision['wsl_certification'],decision['colab_scaling'])
if __name__=='__main__':main()

