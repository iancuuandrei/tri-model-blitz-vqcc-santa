# SPDX-License-Identifier: Apache-2.0
"""Offline replay of emitted gate proofs, bindings and scored-table receipts."""
from emit85 import *
from score82 import passed,rawref
from cost80 import budget,csvwrite
import omega_cotrain85 as om
from collections import defaultdict

def read(f):return json.loads(Path(f).read_text(encoding='utf8'))
def receipt(name):
    p='receipts/'+name+'.json'
    z=read(p)
    assert sha(z['archive'])==z['sha256']
    assert z['evaluator'].endswith('dfthc_math.evaluate_dfthc_angle_words')
    assert passed(z['official'])==z['passed']
    return z

def check_receipt(name,allow_partial=False):
    rec=receipt(name);o=rec['official']
    path=rec['archive'];q=np.load(path)['angle_words'];c=np.load(path)['W'].shape[2]
    n,m,L=spec(name)
    assert rec['angle_sha256']==hasharr(q)
    assert np.array_equal((q>>6)^((q>>5)&1),GA[:,np.arange(75)%5])
    meta={} if name in REF else read('results/'+name+'.json')
    P=om.bank.output_basis(m,meta.get('rankseed',82))
    suffix=q[:,5*(14-n):].reshape(len(q),n+1,5)
    om.validate_chain(suffix,P,L)
    assert all(modes(a,b)==(m,L) for a,b in zip(suffix.transpose(1,0,2),suffix.transpose(1,0,2)[1:]))
    info={}
    for policy in ('full','suffix','beam','leader16','strong'):
        f='results/'+name+'_'+policy+'.json'
        if not Path(f).exists():continue
        z=read(f)
        assert z['archive_sha256']==rec['sha256']
        assert z['name']==name and z['n']==n and z['m']==m and z['L']==L
        assert [r['k'] for r in z['rows']]==list(range(0 if z['full_pass'] else 15-n,15))
        for r in z['rows']:evidence(q,r)
        assert sum(r['ccx'] for r in z['rows'])==z['ccx']
        assert 6*len(z['rows'])==z['killed']
        info[policy]=dict(file=f,sha256=sha(f),ccx=z['ccx'],full=z['full_pass'],rows=z['rows'],peak=z['peak'])
    if not allow_partial:assert info,name
    rr={}
    for z in info.values():
        for r in z['rows']:
            k=r['k']
            if k not in rr or r['ccx']<rr[k]['ccx']:rr[k]=r
    if not allow_partial and rec['passed'] and name not in REF:
        assert len(rr)==15,name
    resource=costs((11,127,c),j=5,lam=o['lambda_eff'])
    Q,T=resource['Q'],resource['T_nl']
    ccx=sum(r['ccx'] for r in rr.values()) if len(rr)==15 else None
    projection=(2*ccx+T)*Q*o['lambda_eff'] if ccx is not None and rec['passed'] else None
    mode=meta.get('mode','ref')
    method={'A':'joint order / joint code','B':'joint order / zero word parity at projection',
            'C':'soft / first schedule','CG':'soft / first schedule + grid','CT':'soft / trust region',
            'G':'grid cuts without soft penalty','CP':'soft / trust region + P search + delta updates',
            'RA':'joint order / extra recovery','T':'soft / reordered terminal edges',
            'RCT':'soft / trust region + extra recovery','ERCT':'soft / trust region + two additional recovery runs',
            'X':'soft / terminal triples + P search + delta updates','RX':'terminal triples / second recovery',
            'ERX':'terminal triples / third recovery','ZRX':'terminal triples / third recovery with delta updates',
            'V':'terminal triples / closing W solve','V2':'terminal triples / closing W solve 2',
            'V3':'terminal triples / delta refresh and W solve','V4':'terminal triples / continue V2',
            'V5':'terminal triples / continue V3','V6':'terminal triples / reopen V4',
            'V7':'terminal triples / reopen V5','V8':'terminal triples / weight recovery',
            'V9':'terminal triples / final fit','VO':'fixed two-body table / one-body and offset recovery',
            'F':'frozen D14 / local replay of 82 method',
            'ref':'82 archive / frozen D14' if n==2 else '82 archive / one lock'}.get(mode,mode)
    if mode=='T' and n>1:method='joint order / reordered terminal edges / short recovery'
    row=dict(id=name,method=method,C=c,locks=n,m=m,L=L,e1_mHa=1000*o['error_1'],e2_mHa=1000*o['error_2'],
          lambda_eff=o['lambda_eff'],Lambda=o['Lambda'],E_gap=o['E_gap'],gap_in_domain=o['gap_in_domain'],
          passed=rec['passed'],H_before=meta.get('H_before'),H_after=meta.get('H_after'),
          H_two=meta.get('H_two'),H_one=meta.get('H_one'),P_seed=meta.get('rankseed',82),
          trials=meta.get('trials'),fit_stop=meta.get('fit',{}).get('stop'),last_recovery_rounds=len(meta.get('trace',[])) if meta else None,
          locked_ccx=' '.join(str(rr[k]['ccx']) for k in range(15-n,15) if k in rr),
          full_ccx=ccx,verified_loaders=len(rr),max_loader_Q=max((r['nq'] for r in rr.values()),default=None),
          mutations_killed=sum(r['killed'] for r in rr.values()),system_Q=Q,T_nonloader=T,
          projected_score=projection,archive_sha256=rec['sha256'],table=path.replace('\\','/'),receipt='receipts/'+name+'.json',
          proof_indexes=' '.join(z['file'] for z in info.values()))
    evidence_set=dict(chemistry=rec,receipt_sha256=sha(row['receipt']),P=P.tolist(),replay_peak=rss(),
          traces={k:{a:v for a,v in r.items() if a!='rows'} for k,r in info.items()},
          selected=[{k:r[k] for k in ('k','ccx','nq','checked','hmr','killed','trace','trace_sha256','prev','post','solver')}
                   for r in (rr[j] for j in sorted(rr))],peak_solver=meta.get('peak'),row=row)
    if meta:evidence_set['meta_sha256']=sha('results/'+name+'.json')
    return row,evidence_set

def report(partial=False):
    pins=read('cache/prep.json')
    for p,d in {**pins['inputs'],**pins['cache']}.items():assert sha(p)==d
    data={};rows=[];scaling=[]
    names=list(REF)+sorted(p.stem for p in Path('tables').glob('*.npz') if len(p.stem.split('_'))==5 and p.stem[0].isupper())
    if partial:names=[k for k in names if Path('receipts/'+k+'.json').exists()]
    # Each child uses the same native working-set cap. The coordinator is
    # idle during gate replay. Only use parallel replay after training exits.
    if '--pair' in sys.argv:
        from concurrent.futures import ProcessPoolExecutor
        from itertools import repeat
        with ProcessPoolExecutor(max_workers=2) as pool:
            verified=list(pool.map(check_receipt,names,repeat(partial),chunksize=1))
    else:
        verified=(check_receipt(name,partial) for name in names)
    for name,(row,cert) in zip(names,verified):
        print(name,row['passed'],row['full_ccx'],row['projected_score'],flush=True)
        data[name]=cert;rows.append(row)
    for n in (1,2,4,6,8,11):
        name='ref_j24_12' if n==1 else f'A_42_{n}_24_12'
        z=data[name];r=z['row']
        full=z['traces'].get('full',{})
        H0,H1=r['H_before'],r['H_after']
        if n==1:
            H0=H1=None
        scaling.append(dict(locks=n,id=name,e1_mHa=r['e1_mHa'],e2_mHa=r['e2_mHa'],lambda_eff=r['lambda_eff'],
             Lambda=r['Lambda'],E_gap=r['E_gap'],passed=r['passed'],H_initial=H0,H_final=H1,
             H_drop_pct=100*(1-H1/H0) if H0 else None,fixed_compiler_ccx=full.get('ccx'),
             proof=full.get('file'),receipt=r['receipt']))
    for n in (1,2,4,6,8,11):
        name=f'T_42_{n}_30_6'
        if name not in data:continue
        z=data[name];r=z['row']
        full=z['traces'].get('full',{})
        H0,H1=r['H_before'],r['H_after']
        scaling.append(dict(locks=n,id=name,e1_mHa=r['e1_mHa'],e2_mHa=r['e2_mHa'],lambda_eff=r['lambda_eff'],
             Lambda=r['Lambda'],E_gap=r['E_gap'],passed=r['passed'],H_initial=H0,H_final=H1,
             H_drop_pct=100*(1-H1/H0) if H0 else None,fixed_compiler_ccx=full.get('ccx'),
             proof=full.get('file'),receipt=r['receipt']))
    if partial:return
    assert all(row['fixed_compiler_ccx'] for row in scaling)
    baselines={(24,12):'ref_low24_02',(16,12):'ref_low16_02',(22,12):'F_42_2_22_12',(18,12):'F_42_2_18_12',
               (30,6):'ref_j30_6',(22,6):'ref_j22_6'}
    assert all(k in data for k in baselines.values())
    for row in rows:
        key=(row['m'],row['L'])
        baseline=baselines.get(key)
        if row['C']!=42 or (row['L']==12 and row['locks']!=2):baseline=None
        row['control']=baseline
        row['e2_minus_control_mHa']=row['e2_mHa']-data[baseline]['row']['e2_mHa'] if baseline else None
    rows.sort(key=lambda r:(-r['C'],-r['L'],r['locks'],-r['m'],0 if r['control']==r['id'] else 1,r['id']))
    csvwrite('coupled_2lock_showdown.csv',rows)
    csvwrite('lock_scaling.csv',scaling)
    valid=[r for r in rows if r['passed'] and r['projected_score'] and not r['id'].startswith('ref_')]
    best=min(valid,key=lambda r:r['projected_score'])
    shutil.copyfile(best['table'],'best_omega_cpu_table.npz')
    assert sha('best_omega_cpu_table.npz')==best['archive_sha256']
    save('best_omega_proof.json',data[best['id']])
    checks={}
    for name in ['submission_base_11_127_37','submission_base_11_127_42','symmetry_37','symmetry_42',
                 'order_42_2_12_85_3','order_42_1_6_85_3']:
        checks[name]=receipt(name)
    for c in (42,37):
        a,b=[checks[k]['official'] for k in (f'submission_base_11_127_{c}',f'symmetry_{c}')]
        for v in a:assert abs(float(a[v])-float(b[v]))<1.e-10
    for p in Path('receipts').glob('order_*.json'):
        z=receipt(p.stem)
        c=p.stem.split('_')[1]
        base=checks['submission_base_11_127_'+c]['official']
        assert all(abs(float(z['official'][k])-float(v))<1e-10 for k,v in base.items())
        checks[p.stem]=z
    tests={p:read('results/'+p+'.json') for p in ('tests85','torch85','bridge85','build85','build85_initial','kernel85')}
    assert tests['kernel85']['binary']==sha('omega_perm85.dll')==tests['build85']['sha256']
    assert len(scaling)==12 and len(names)==len(data)
    assert max(r['max_abs'] for r in tests['tests85']['gradient'])<1.e-7
    peaks=[pins['peak'],rss(),*tests['build85']['sampled_peaks'].values(),*tests['build85_initial']['sampled_peaks'].values()]
    peaks.extend(read(f)['peak'] for f in Path('receipts').glob('*.json'))
    peaks.extend(v.get('peak',0) for v in tests.values())
    peaks.extend(r['peak'] for r in tests['bridge85']['smoke'])
    for z in data.values():
        peaks.append(z['replay_peak'])
        peaks.append(z['peak_solver'] or 0)
        peaks.extend(a['peak'] for a in z['traces'].values())
    assert max(peaks)<450000000
    artifacts=['coupled_2lock_showdown.csv','lock_scaling.csv','best_omega_cpu_table.npz','best_omega_proof.json',
               'submission_base_11_127_37.npz','tree_max_followers.npy','bank_solver82.zip']
    sources=sorted([p for p in Path('.').iterdir() if p.suffix in ('.py','.cpp','.dll')])
    sources+=sorted(Path('results').glob('order_*.json'))+[Path('results/omega_perm85_initial.cpp')]
    sources+=[Path('tables/ref_pair_'+str(m)+'_12.npz') for m in (22,18)]
    sources+=[Path('results/ref_pair_'+str(m)+'_12.json') for m in (22,18)]
    audit=dict(task='OMEGA 85',official_source=pins,controls=checks,tests=tests,results=data,scaling=scaling,best=best,
         resources=dict(max_observed_peak_RSS_bytes=max(peaks),limit_bytes=450000000,windows_hard_limit_bytes=392<<20,
                        scope='OS peak working set of numerical workers, evaluator and proof processes. Compiler sampled by build85.py.',
                        environment={k:os.environ[k] for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS',
                                                                  'MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']},
                        max_active_workers=2,native_threads_per_solver=1,platform=sys.platform),
         sha256={str(p):sha(p) for p in artifacts+sources},
         verification=dict(official_angle_evaluator=True,fixed_shifts=True,raw_fcidump_checked=True,
                            official_salts=0,uploads=0,WSL=False,GPU=False,legal_addresses=1473,wire_limit=128,
                            replay='All indexed traces independently reloaded, hash checked, prev/post bound, FWD+REV, HMR phase, scratch, six mutations'),
         scores='Projection only for passing full circuits. No salted certification or upload.',
         process_exit='Pending final shell check')
    audit['resources']['max_observed_peak_RSS_bytes']=max(rss(),max(peaks))
    assert audit['resources']['max_observed_peak_RSS_bytes']<450000000
    save('audit.json',audit)
    print('best',best['id'],best['projected_score'],best['archive_sha256'],check(),flush=True)
if __name__=='__main__':report('--partial' in sys.argv)
