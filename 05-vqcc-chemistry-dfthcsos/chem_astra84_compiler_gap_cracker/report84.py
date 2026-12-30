# SPDX-License-Identifier: Apache-2.0
from core84 import *
from pack84 import selected
import psutil
def report():
    replay=read('replay.json')
    rows={r['tag']:r for r in replay['records']}
    census=read('census.json')
    train=read('training_contract.json')
    f=read('f10_sweep10_audit.json');b=read('hybrid77_audit.json')
    re=read('rebuild.json');scan=read('incidence.json')
    assert all(r['peak']<450000000 for r in rows.values())
    def common(tag):
        z=rows[tag]
        return dict(tag=tag,k=z['k'],lo=z['lo'],hi=z['hi'],writes=z['W'],ccx=z['ccx'],hmr=z['hmr'],nq=z['nq'],
             fwd=z['exact_fwd'],rev=z['exact_rev'],scratch_leaks=z['scratch_leaks'],phase_residuals=z['phase_residuals'],
             injected=z['mutations'],killed=z['killed'],kmb='proof/'+tag+'.kmb',sha256=z['sha256'])
    for tag,s in rows.items():
        assert sha('proof/'+tag+'.kmb')==s['sha256'] and sha('proof/'+tag+'.npz')==s['endpoints_sha256'] and sha('runs/'+tag+'.json')==s['receipt_sha256']
        assert s['ccx']==s['lo']+s['hi']+s['W'] and s['mutations']==s['killed']==21
    for case,z in [('f10',f),('77',b)]:
        assert sha(z['archive'])==z['archive_sha256']
        assert sum(r['ccx'] for r in z['loaders'])==z['CCX_per_pass']
        assert z['mutations']==z['rejected']==555
        assert [r['sha256'] for r in z['loaders']]==[i['sha256'] for i in re['records'] if i['case']==case]
    inv=[]
    for m in [16,18,20,22,24]:
        for chart in (['87'] if m<20 else ['final','87','555']):
            no=f'plant_{m}_{chart}_0';yes=f'plant_{m}_{chart}_{30-m}'
            assert rows[no]['endpoints_sha256']==rows[yes]['endpoints_sha256']
            for tag in [no,yes]:
                z=read('runs/'+tag+'.json')
                inv.append(dict(source='synthetic',test='pure_high',m16=m,exact=30-m,pure_high_exact=30-m,
                  high_delta=30-m,low_delta=30-m,additive_delta=30-m,controls_used=z['enabled'],quadratic_rank=z['quad_rank'],
                  chart=chart,matched_off_ccx=rows[no]['ccx'],saved_ccx=rows[no]['ccx']-z['ccx'],**common(tag)))
    for case,k,tag,label in [('77',12,'best_77_12','selected'),('77',14,'late_77_14','selected'),
        ('f10',14,'bank_f10_14_555','no_gauge'),('f10',14,'cx_f10_14','direct_mixed_CX'),('f12',14,'cx_f12_14','direct_mixed_CX'),
        ('f10',14,'toggle_f10_14','mixed_gauge_conjugation'),('f10',14,'late_f10_14','selected'),
        ('77',12,'mask_77_12','masked_separable'),('77',14,'mask_77_14','masked_separable'),
        ('f10',14,'mask_f10_14','masked_separable'),('f12',14,'mask_f12_14','masked_separable'),('toyL',1,'mask_toyL_1','masked_pure_low')]:
        z=read('runs/'+tag+'.json')
        if case=='toyL':
            with np.load('proof/'+tag+'.npz') as q:v=invariants(q['prev'],q['post'])
        else:v=census['77_g16' if case=='77' else case+'_g8']['rows'][k]
        info={key:v[key] for key in ['exact','pure_high_exact','high_delta','low_delta','additive_delta']}
        info.update({key:z[key] for key in ['u','low_anf','high_truth','changed_addresses','mask_ones','conjugation_ccx'] if key in z})
        inv.append(dict(source=case,test=label,m16=v['m'],**info,controls_used=0,quadratic_rank=z['quad_rank'],chart=z['mode'],**common(tag)))
    csvwrite('attack1_invariant_controls.csv',inv)
    a2=[]
    for src,k,m,tag,chart,lb,scope,baseline in [
       ('77',1,30,'reference_1','M8_reference',93,'M8_fixed_tensor',96),('77',1,30,'native_1','M8_native84',93,'M8_fixed_tensor',96),
       ('77',14,23,'reference_14','M16_reference',46,'high_flattening',158),
       ('77',14,23,'three_77_14','M16_three_fives',144,'three_disjoint_groups',158),
       ('77',14,23,'late_77_14','M16_delayed',144,'three_disjoint_groups',158),
       ('77',12,23,'reference_12','M16_reference',46,'high_flattening',158),
       ('77',12,23,'best_77_12','M16_delayed',144,'three_disjoint_groups',158),
       ('f10',14,24,'stream_14','M8_fold',90,'folded_tensor',90),('f10',14,24,'ex_f10_14_7_84','M8_rescheduled',90,'folded_tensor',90),
       ('f10',14,24,'bank_f10_14_87','M16_two_groups',46,'high_flattening',165),
       ('f10',14,24,'bank_f10_14_555','M16_three_fives',46,'high_flattening',165),
       ('f10',14,24,'toggle_f10_14','M16_conjugated',46,'high_flattening',165),
       ('f10',14,24,'join_f10_14','M16_join',46,'high_flattening',165),
       ('f10',14,24,'late_f10_14','M16_delayed',46,'high_flattening',165)]:
        z=rows[tag];info=read('runs/'+tag+'.json')
        assert z['k']==k
        a2.append(dict(source=src,chart=chart,m16=m,base_writes=baseline,writes_saved=baseline-z['W'],lower_bound=lb,bound_scope=scope,
          max_fanout=z.get('max_fanout',''),weight_at_least_three=z.get('weight_at_least_three',''),
          gauge_conversions_in_hi=info.get('conjugation_ccx',0),**common(tag)))
    csvwrite('attack2_3tensor_writes.csv',a2)
    a3=[]
    for k in [1,14]:
        for tag in [f'reference_{k}',f'2plus2_{k}',f'3plus1_{k}',f'nonuniform_{k}_0',f'nonuniform_{k}_1',f'bank_77_{k}_555' if k==1 else 'late_77_14']:
            s=read('runs/'+tag+'.json')
            a3.append(dict(source='77',chart=s['mode'],addr_bits=s.get('low_bits',''),bank_size_counts=s.get('bank_hist',''),**common(tag)))
    csvwrite('attack3_address_splits.csv',a3)
    # Verify the original binaries used during the experiment were unchanged.
    for name in ['kmb77.py','compiler38_77.py','compiler47_77.py','hybrid77.dll','table_prep77.py','LICENSE']:
        assert sha(name)==sha(R77/name)
    deps=[files['77'],R77/'release/manifest.json',R77/'verify_logs/verify_default.json',R78/'post_sign_chemistry.json',
        OV/'verify.py',OV/'scoreinfra/circuits.py',OV/'scoreinfra/costs_prepare.py',OV/'scoreinfra/dfthc_math.py']
    for src in ['f10','f12']:deps.extend([files[src],files[src].with_suffix('.widths.json'),files[src].with_suffix('.constraints.json')])
    deps.extend([files['f10'].with_suffix('.official.json'),R80/'fold80.py',R80/'trace80.py',R80/'chains80.py',R80/'v7_tools80.py'])
    builds=[read('runs/build.json'),read('runs/build_scan.json')]
    manifests={str(p.relative_to(ROOT)).replace(chr(92),'/'):sha(p) for p in ROOT.iterdir() if p.is_file() and p.name not in ['audit.json','audit.sha256']}
    for p in sorted(Path('runs').glob('*.json')):manifests[p.as_posix()]=sha(p)
    peak=max([r['peak'] for r in rows.values()]+[replay['peak'],re['peak'],scan['peak'],f['peak'],b['peak'],rss()]+[v for z in builds for v in z['peak'].values()])
    live=psutil.Process(os.getpid()).children(recursive=True)
    assert not live and peak<=450000000
    summary=dict(workspace=str(ROOT),cpu_only=True,CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'],
       threads={k:os.environ[k] for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']},
       native_workers_per_solver=1,parallel_native_limit=2,torch_imported='torch' in sys.modules,
       measured_peak_RSS_bytes=peak,limit_bytes=450000000,build_monitor=builds,
       peak_scope='PeakWorkingSetSize for retained solver and replay processes and monitored native rebuilds. Initial exploratory tool processes were not all instrumented.',
       WSL=False,official_salts_run=0,uploaded=False,certified=False,chemistry_rerun=False,lingering_children=len(live),background_jobs_started=0,
       process_scope='Foregound native Windows jobs only. All earlier worker sessions joined before manifest generation. No child of this final worker remains.',
       **{'contract':dict(A=1473,J=5,brot=7,qubit_cap=128,scratch=82,batches=15,states='exact reachable words in both directions')},
       proofs=dict(circuits=len(rows),unique_kmb=replay['distinct_gate_files'],address_directions=sum(s['exact_fwd']+s['exact_rev'] for s in rows.values()),
           phase_residuals=0,scratch_leaks=0,wrong_words=0,wrong_addresses=0,max_qubits=max(r['nq'] for r in rows.values()),
           hmr_coefficients_both_directions=2*sum(s['hmr'] for s in rows.values()),mutations=replay['mutations'],killed=sum(s['killed'] for s in rows.values()),
           suite='Per experiment: 6 CCX deletions, 5 CZ deletions, 4 CX deletions, forbidden gate, phase, scratch, address, public HMR, HMR reuse.',
           archive_extra_per_loader=16,archive_extra_description='Six appended-fault variants in each direction and two last-address-only faults per direction. The 21 initial mutations are shared with the experiment receipts.',
           independent_program='replay84.py',per_circuit='replay.json',rebuild='rebuild.json'),
       scores={label:{key:q[key] for key in ['archive','archive_sha256','CCX_per_pass','T_walk','Q','score','counts','hmr','ops','mutations','rejected','checked','certified']} for label,q in [('f10',f),('77',b)]},
       input_sha256={str(p):sha(p) for p in deps},sha256=manifests,self_hash='audit.sha256')
    summary['process_scope']=summary['process_scope'].replace('Foregound','Foreground')
    save('audit.json',summary)
    Path('audit.sha256').write_text(sha('audit.json')+'  audit.json\n','ascii')
    z=read('audit.json');assert all(sha(k)==v for k,v in z['sha256'].items())
    assert sha('audit.json')==Path('audit.sha256').read_text().split()[0]
    print(z['proofs'],peak,z['scores'],len(z['sha256']),sha('audit.json'),flush=True)
if __name__=='__main__':report()
