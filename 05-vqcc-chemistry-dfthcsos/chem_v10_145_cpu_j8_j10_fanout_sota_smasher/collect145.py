# SPDX-License-Identifier: Apache-2.0
"""Reconcile evidence receipts and arithmetic and write the hand-off."""
from cut145 import *
import zipfile,shutil
import kickmix
from dfthcsos.scoreinfra import circuits,dfthc_math,costs_prepare
from collections import Counter
import compile_table,verify136,native,t_hyperplane

def get(p):return json.loads(Path(p).read_text(encoding='utf8'))
def rel(p):return str(p.relative_to(W)).replace('\\','/')
def check(p):
    z=get(p)
    v=z['verify']
    c=z['compiler']
    assert v['verified'] and v['qubits']<=128 and v['z_pow']==0 and v['ccz_if']==0
    assert v['mutations_rejected']>=10 and v['shots_per_addr_per_dir']==64
    assert not any(v[k+'_errors'] for k in ('selection','scratch','word','phase'))
    assert sha(p.with_suffix('.kmb'))==v['sha256']
    assert v['ccx']==sum(c['components'].values())
    if 'stages' in c:
        assert all(g['product_checked'] for g in c['stages'])
    return dict(receipt=rel(p),k=z['k'],sha256=v['sha256'],Q=v['qubits'],mutations=v['mutations_rejected'],
        ccx=v['ccx'],peak_bytes=z['peak_bytes'],compiler=c)
def read_family(p):
    smoke=p.name.startswith('smoke')
    g=get(p/'gauge.json')
    J=g['J']
    data,_=regauge(g['base'],J,g['kind'])
    with np.load(p/'submission.npz') as z:
        assert all(np.array_equal(z[k],v) for k,v in data.items())
    assert np.array_equal(data['tree_edges'],np.load(p/'tree_edges.npy'))
    r=get(p/'official.json')
    A=len(data['angle_words'])
    assert r['status']=='PASS' and r['batch_size']==J and r['brot']==7 and r['verified_shots']==64*A
    assert r['num_circuits']==math.ceil(75/J)==len(list(p.glob('angle_k_*.kmb')))
    recs=[]
    tot=Counter()
    for k,x,y in batches(data['angle_words'],J):
        path=p/f'angle_k_{k}.json'
        row=check(path)
        v=get(path)['verify']
        assert v['delta_sha256']==guard.sha256_bytes((x^y).tobytes())
        if not smoke:assert v['submission_sha256']==r['submission_sha256']
        recs.append(row)
        tot.update(row['compiler']['components'])
    assert sum(tot.values())==r['resources']['angles_toffoli_per_pass']
    assert math.isclose(r['score'],r['lambda_eff']*r['num_qubits']*r['toffoli_count'],abs_tol=1e-5)
    assert r['resources']['angles_qubits']==max(y['Q'] for y in recs)
    return dict(name=p.name,label='VERIFIED',J=J,A=A,K=len(recs),gauge=g,components=dict(tot),ccx=sum(tot.values()),
        Q=r['num_qubits'],loader_q=r['resources']['angles_qubits'],tmp=r['resources']['angles_temporary_qubits'],
        score=r['score'],official=r,peak_bytes=get(p/'timing.json')['peak_bytes'],loaders=recs)
def price(fams,receipts):
    out=[]
    for f in fams:
        if f['gauge']['base']!=main:continue
        J=f['J']
        K=f['K']
        for R,B,C in [(12,111,35),(12,111,33),(13,95,33),(14,95,29)]:
            A=76+R*B
            h=official.heuristic_costs(76,R,B,C,7)
            Q=h['persistent_qubits']+7*J+max(117-7*J,h['temporary_qubits'])
            source=f['loaders'][0] if A==1408 else receipts.get(f'leaders/A{A}_J{J}/angle_k_0.json')
            if not source:continue
            lam=f['official']['lambda_eff'] if (R,B,C)==(12,111,35) else 46.94
            for L in (12,13,15):
                follower=receipts.get(f'followers/A{A}_J{J}_L{L}/angle_k_0.json')
                if not follower:continue
                ccx=source['ccx']+(K-1)*follower['ccx']
                T=h['toffoli']+2*ccx
                score=lam*Q*T
                budget=math.floor((200e6/(lam*Q)-h['toffoli'])/2)
                out.append(dict(label='PROJECTED',shape=f'{R}/{B}/{C}',A=A,J=J,K=K,Q=Q,L=L,m=follower['compiler']['stages'][0]['m'],
                    leader=source['receipt'],follower=follower['receipt'],B0=source['ccx'],unit=follower['ccx'],pass_cost=ccx,
                    fixed=h['toffoli'],T=T,lambda_eff_assumption=lam,score=score,at_most_200M=score<=200e6,
                    interior_ccx=(K-2)*follower['ccx'],interior_excess_ccx=(K-2)*follower['ccx']-budget,
                    max_lambda=200e6/(Q*T),budget=budget,max_follower=(budget-source['ccx'])//(K-1),
                    with_dense_tail_if_A1408=lam*Q*(h['toffoli']+2*(ccx-follower['ccx']+f['loaders'][-1]['ccx'])) if A==1408 and 75%J else None))
    return out

def export(best):
    if best['score']>=259119820.10:
        assert not (W/'best.zip').exists()
        return
    folder=W/best['name']
    names=['submission.npz','tree_edges.npy','LICENSE','NOTICE']+[f'angle_k_{i}.kmb' for i in range(best['K'])]
    with zipfile.ZipFile(W/'best.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in names:
            src=(W if name in ['LICENSE','NOTICE'] else folder)/name
            z.writestr(zipfile.ZipInfo(name,(1980,1,1,0,0,0)),src.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(W/'best.zip') as z:
        assert z.testzip() is None and z.namelist()==names
        for name in names:
            src=(W if name in ['LICENSE','NOTICE'] else folder)/name
            assert sha(src)==guard.sha256_bytes(z.read(name))

def collect():
    fs=[read_family(p.parent) for p in sorted(W.glob('*_J*_random/official.json'))]
    fs.sort(key=lambda f:(f['gauge']['base']!=main,f['A'],f['gauge']['base'],f['J']))
    smoke=[read_family(W/f'smoke{j}') for j in (8,10)]
    best=min(fs,key=lambda f:f['score'])
    wide=min((f for f in fs if f['J']>=6),key=lambda f:f['score'],default=best)
    receipts={}
    for f in fs+smoke:
        for a in f['loaders']:receipts[a['receipt']]=a
    for pattern in ['bench_*/angle_k_*.json','lock_*/angle_k_*.json','followers/*/angle_k_*.json','leaders/*/angle_k_*.json']:
        for p in sorted(W.glob(pattern)):receipts[rel(p)]=check(p)
    prices=price(fs,receipts)
    for f in fs:
        folder=W/f['name']
        if f['gauge']['base']==main:
            f['ordered_cuts']=[cut(folder,i) for i in range(f['K'])]
            f['cut']=f['ordered_cuts'][1]
            f['ordered_high_floor']=sum(c['partition_cost_floor'] for c in f['ordered_cuts'])
            f['ordered_ccx_floor']=f['ordered_high_floor']+f['components']['low']+f['components']['writes']
            f['max_ccx_at_public_target']=math.floor((243730000/(f['Q']*f['official']['lambda_eff'])-f['official']['resources']['heuristic_toffoli'])/2)
    sourcefiles=[Path(m.__file__) for m in (official,circuits,dfthc_math,costs_prepare,kickmix,
        verify136,compile_table,t_hyperplane,native)]
    sourcefiles+=[compile_table.DLL_PATH,*sources.values()]
    before={str(p):sha(p) for p in sourcefiles}
    obj=dict(labels=dict(VERIFIED='64 shots/address in each direction plus symbolic mutation checks. Full families passed Windows dfthcsos.verify.',
             PROJECTED='Unit-price arithmetic only. No fitted follower table or score receipt.',
             CERTIFIED='No new three-salt certifications.'),
             families=fs,smoke=smoke,best=best['name'],best_new_J=wide['name'],prices=prices,
             receipts=receipts,inputs=before,external_references=dict(previous=259119820.10,public_user_supplied=243730000),
             python=sys.version,numpy=np.__version__,verification_count=len(receipts),mutations=sum(r['mutations'] for r in receipts.values()),
             peak_bytes=max([f['peak_bytes'] for f in fs+smoke]+[r['peak_bytes'] for r in receipts.values()]+[peak()]))
    assert obj['peak_bytes']<=240000000
    dump(W/'results.json',obj)
    dump(W/'official.json',dict(best=best['name'],best_new_J=wide['name'],windows={f['name']:f['official'] for f in fs},
                                  smoke={f['name']:f['official'] for f in smoke}))
    export(best)
    return obj
if __name__=='__main__':
    obj=collect()
    for f in obj['families']:print(f['name'],f['ccx'],f['score'],f.get('cut',{}).get('excess'))
    print('prices',len(obj['prices']),'peak',obj['peak_bytes'])



