# SPDX-License-Identifier: Apache-2.0
"""Build a resource and provenance ledger from the local receipts."""
from pathlib import Path
import math,csv,hashlib,json,re
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ledger(n):
    receipt=read(n+'.receipt.json')
    proof=read(n+'.proof.json')
    measured=[read(n+'.'+(s or 'default')+'.json') for s in receipt['salts']]
    assert len(set(receipt['salts']))==3
    assert receipt['total_shots']==sum(x['verified_shots'] for x in measured)==234048
    assert all(x==measured[0] and x['status']=='PASS' for x in measured)
    assert receipt['official_verifier_sha256']==read('official-inputs.json')['verifiers/dfthcsos/verify.py']
    assert len(proof['loaders'])==15
    for i,r in enumerate(proof['loaders']):
        assert r['k']==i and r['word_controls']==r['z_pow']==0 and r['arbitrary_target_bits']==35 and r['qubits']<=128
        assert r['valid_addresses']==1219 and r['clean_workspace'] and r['phase_coefficients_zero']
        assert receipt['sha256'][f'angle_k_{i}.kmb']==r['sha256']
    count=sum(x['ccx'] for x in proof['loaders'])
    engine=Path(n+'.engine.log').read_text().splitlines()
    info=json.loads(engine[0])['engine_info'];control=json.loads('\n'.join(engine[1:]))
    assert control['status']=='PASS'
    r=measured[0];assert control['submission_sha256']==r['submission_sha256']==receipt['canonical_sha256']
    assert r['score']==control['score']==r['lambda_eff']*(2*count+6422)*405
    assert count==r['resources']['angles_toffoli_per_pass']==proof['ccx_per_pass']
    assert r['num_ops']==sum(x['ops'] for x in proof['loaders'])
    if Path(n+'.zip').exists():assert sha(n+'.zip')==receipt['zip_sha256']
    out=dict(official=r,ccx=count,hmr=sum(x['measurements'] for x in proof['loaders']),
             speedup=3355599588.3155365/r['score'],salts=receipt['salts'],shots=receipt['total_shots'],
             engine=dict(cache=info['fcidump'],sim=info['simulate_s'],fcidump=info['fcidump_s'],digest_and_score_match=True),
             sha256=receipt['zip_sha256'])
    return out,proof['loaders']
def report():
    topo=read('audit.json');r=topo['loaders']
    a,A=ledger('winner');b,B=ledger('strict')
    primary=read('numeric/plans/stats.json')
    sweep={}
    for log in ('numeric/sweepa.log','numeric/sweepb.log'):
        for line in Path(log).read_text().splitlines():
            c=line.split();sweep[int(c[0])]=dict(trials=int(c[6]),shuffles=int(c[4]),best=int(c[2]))
    assert len(sweep)==10 and min(x['trials'] for x in sweep.values())>=5000
    for k,item in enumerate(r):
        item['strict']=B[k]['ccx'];item['winner']=A[k]['ccx']
        item['split']='4|7' if 'groups' in item else '3|8'
        item['change_vs_f229']=item['winner']-item['f229']
        item['HMR']=A[k]['measurements']
    totals={key:[sum(x[key] for x in r if x['split']==split) for split in ['3|8','4|7']]+[sum(x[key] for x in r)] for key in ['astra','f226','f227','f228','f229','strict','winner']}
    assert totals['winner']==[1217,2181,3398] and totals['strict']==[1217,2250,3467]
    T=topo['metrics']['229']['score'];scale=a['official']['lambda_eff']*405
    def lim(x):return math.ceil((x/scale-6422)/2)-1
    neg=read('exhaustive-negative.json')
    for s,u in zip(['winner','strict'],[a,b],strict=True):
        info=next(x for x in neg if x['name']==s)
        assert info['ccx']==u['ccx'] and info['hmr']==u['hmr'] and info['mutations_rejected']==120
    data=dict(winner=a,strict=b,source_qualified='strict excludes every external netlist-derived subspace. Winner uses two public numerical spaces and one bank projection per 4|7 loader.',
        verified_reference_records=55,ref_score=T,reference_only_no_local_rerun=True,score_delta=T-a['official']['score'],
        ccx_limit_f229=lim(T),ccx_limit_243996M=lim(243996000),gap_243996M=a['ccx']-lim(243996000),
        totals_order=['3|8','4|7','all'],totals=totals,loaders=r,winner_47_schedule=primary,
        screening=sweep,gauge=read('gauge.json')['dead_word_candidates'],
        rebuild_winner=read('replay/rebuilt.rebuild.json'),rebuild_strict=read('replay-strict/rebuilt-strict.rebuild.json'))
    assert data['rebuild_winner']['match'] and data['rebuild_strict']['match']
    Path('RESULTS.json').write_text(json.dumps(data,indent=2)+'\n')
    names='loader split astra f226 f227 f228 f229 saved strict winner change_vs_f229 HMR basis_mask groups transitions keep trial basis_cx'.split()
    with Path('anatomy.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=names,extrasaction='ignore')
        writer.writeheader();writer.writerows(r)
    print(totals,'score difference',data['score_delta'],'target',lim(243996000))
if __name__=='__main__':report()
