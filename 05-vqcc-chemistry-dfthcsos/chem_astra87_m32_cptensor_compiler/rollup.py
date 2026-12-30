# SPDX-License-Identifier: Apache-2.0
"""Aggregate chemistry, wire and provenance receipts. No score inferred from errors."""
from lab import *
import csv,statistics
from cp_solver import VARIANTS,BUDGETS
LOCKS=(1,2,4,8,14)
def do_csv():
    rows=[]
    for c in BASE:
        for n in LOCKS:
            for budget in BUDGETS:
                for method in VARIANTS:
                    tag=f'{c}_{n}_{method}_{budget}'
                    r=read(f'rows/{tag}.json')
                    p=read(f'proofs/{tag}.json')
                    v=r['official']
                    pr=p['rows']
                    actual=[z['ccx'] for z in pr]
                    rows.append(dict(id=tag,copies=c,locks=n,budget=budget,method=method,M=r['M'],domain_bits=5*r['s'],
                        basis_estimate=r['basis'],terms=' '.join(map(str,r['ranks'])),emitted_ccx=' '.join(map(str,actual)),
                        ccx_min=min(actual),ccx_max=max(actual),locked_sum=sum(actual),within_budget=max(actual)<=budget,
                        max_Q=max(z['qubits'] for z in pr),max_id=max(z['max_wire_bit_id'] for z in pr),
                        checked=sum(z['checked'] for z in pr),HMR=sum(z['hmr'] for z in pr),heuristic_proxy=r['H'],
                        error1_mHa=1000*v['error_1'],error2_mHa=1000*v['error_2'],worst_mHa=1000*max(v['error_1'],v['error_2']),
                        Lambda=v['Lambda'],E_gap=v['E_gap'],gap_in_domain=v['gap_in_domain'],lambda_eff=v['lambda_eff'],
                        passes_chemistry=v['passes'],lambda_at_most_46_94=v['lambda_eff']<=46.94,regime='frozen',
                        table_sha256=r['table_sha256'],plan_sha256=r['plan_sha256'],W_sha256=r['fitted_W'],offset_sha256=r['offset'],
                        solver_seconds=r['solve_seconds'],evaluator_seconds=r['eval_seconds'],peak_bytes=r['peak_bytes']))
    with open('equal_ccx_showdown.csv','w',encoding='utf-8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
    return rows
def projection():
    actual=read('extras/lossless_86.json')['official']
    main=actual['lambda_eff']
    record=model(11,37,3996,main)
    assert record['Q']==405 and record['T_nl']==6439 and abs(record['score']-274279553.9219718)<1.e-4
    chains=read('chain_proofs.json')['chains']
    assert len(chains)==24
    candidates=[]
    fixed=[]
    for r,c in [(11,37),(10,43),(9,45)]:
        A=76+127*r
        H=(A+31)//32
        basis=H-7+26
        for b in BUDGETS:
            tests=[run for run in chains if run['A']==A and run['budget']==b]
            assert {t['s'] for t in tests}=={64,128}
            for run in tests:
                assert len(run['receipts'])==15 and sum(t['ccx'] for t in run['receipts'])==15*b
                assert all(t['qubits']<=128 and t['checked']==A*2 and t['z_pow']==0 and not any(t['errors'].values()) for t in run['receipts'])
            val=model(r,c,15*b,main if r==11 else 46.94)
            candidates.append(dict(**val,ccx=b,score_multiplier=val['T']*val['Q'],budgeted_first_R=b-basis,controlled_R=b-basis+5,
                projected=True,chemistry='untrained',proof='synthetic connected chain, full 35 or sign invariant'))
        for rank in [70,90,110]:
            load=basis+rank+14*(basis-5+rank)
            v=model(r,c,load,main if r==11 else 46.94)
            fixed.append(dict(**v,score_multiplier=v['T']*v['Q'],rank=rank,leader=basis+rank,follower=basis-5+rank,
                              projected=True,proof='formula from basis, uniform rank only'))
    return dict(reference=record,synthetic=candidates,fixed_rank=fixed)
def main():
    checks=read('validation.json')
    stats=checks['checks']
    assert stats['loaders']==1624
    rows=do_csv()
    independent=[read(f) for f in Path('extras').glob('control_*.json')]
    joint=[read(f) for f in sorted(Path('extras').glob('joint_*.json'))]
    gauge=[read(f'extras/gauge_{c}.json') for c in BASE]
    lossless=read('lossless.json')
    for item in lossless['tables']:
        assert item['input']['angle_sha256']==read(f"extras/lossless_{item['case']}.json")['digest']
    assert len(independent)==6 and len(joint)==10 and len(lossless['tables'])==11
    proofs=read('compiler_proofs.json')
    mutations=sum(v['killed'] for v in proofs['mutations'])
    assert mutations==360 and len(proofs['dual'])==42 and len(proofs['depth'])==3 and len(proofs['hybrid'])==12
    wins={}
    medians=[]
    for c in BASE:
        for n in LOCKS:
            for b in BUDGETS:
                match=[r for r in rows if r['copies']==c and r['locks']==n and r['budget']==b and r['within_budget']]
                leader=min(match,key=lambda z:z['worst_mHa'])
                key=leader['method'];wins[key]=wins.get(key,0)+1
                medians.append(dict(c=c,n=n,ccx=b,lowest_worst_error_id=leader['id'],worst_mHa=leader['worst_mHa']))
    sources=[Path(n) for n in ('provenance.json','bases.json','validation.json','train_test.json','operator_checks.json','compiler_proofs.json','chain_proofs.json','lossless.json','sweep_done.json')]
    sources+=[*Path('proofs').glob('*.json'),*Path('rows').glob('*.json'),*Path('extras').glob('*.json'),*Path('charts').glob('*.json'),*Path('joint').glob('*.json')]
    peaks={}
    for file in sources:
        o=read(file)
        if 'peak_bytes' in o:peaks[str(o['pid'])]=max(peaks.get(str(o['pid']),0),o['peak_bytes'])
    assert not list(Path('.').rglob('*.kmb'))
    passed=sum(r['passes_chemistry'] for r in rows)
    # Check previously recorded workers by PID without touching any other task.
    active=[]
    for pid in peaks:
        h=kernel.OpenProcess(0x1000,False,int(pid))
        if h:
            buf=ct.create_unicode_buffer(4096);size=ct.c_uint32(4096)
            if kernel.QueryFullProcessImageNameW(h,0,buf,ct.byref(size)) and buf.value.lower().endswith('python.exe'):
                active.append(pid)
            kernel.CloseHandle(h)
    assert not active,active
    peak=max(rss(),max(peaks.values()))
    limits=dict(cuda_visible_devices='',gpu_executions=0,wsl_executions=0,uploads=0,peak_worker_RSS_bytes=peak,
            numerical_worker_limits_bytes=[306000000,32000000],worker_process_peak_bytes=peaks,
            maximum_simultaneous_workers=2,math_threads_per_worker=1,
            summed_primary_secondary_peak_upper_bound= max(v for v in peaks.values() if v>35000000)+max(v for v in peaks.values() if v<=35000000),
            historical_worker_PIDs_still_running=active,remaining_kmb=0,verifier_salts=0,native_kickmix_simulator=False)
    assert limits['summed_primary_secondary_peak_upper_bound']<=350000000
    summary=dict(license='Apache-2.0',decision='NO-GO for production. Offline research only.',inputs=read('provenance.json'),bases=read('bases.json'),
        validation=checks,proofs=dict(file='compiler_proofs.json',mutations_rejected=mutations,mutations_total=360,connected_trials=24,synthetic_chains_file='chain_proofs.json'),
        frozen=dict(file='equal_ccx_showdown.csv',count=len(rows),passes=passed,misses=len(rows)-passed,
            rank_by='lowest maximum of the two error metrics among rows at or below ceiling',wins=wins,groups=medians,
            best=min(rows,key=lambda x:x['worst_mHa'])),controls=independent,joint_refit=joint,gauges=gauge,
        lossless=lossless,projections=projection(),trainer=read('train_test.json'),operator=read('operator_checks.json'),resources=limits,
        limitations=['Frozen comparisons use a new restricted M16 product code at the reference costs. #85 trained traces are evaluated separately.',
                     'Five free signs require identical checks on adjacent words. Only the ungauged version is an unrestricted XOR oracle.',
                     'All synthetic scores require unmeasured chemistry at the displayed lambda. All CP counts are construction upper bounds.',
                     'The discarded first fit used unstable offset normalization. Pilot results are excluded from all main rows.'])
    save('RESULTS.json',summary)
    print(summary['frozen']['best'],wins,checks['checks'],limits)
    print('RSS',rss())
if __name__=='__main__':main()

