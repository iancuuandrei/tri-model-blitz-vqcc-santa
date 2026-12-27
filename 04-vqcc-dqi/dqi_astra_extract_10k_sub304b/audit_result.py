# SPDX-License-Identifier: Apache-2.0
"""Final artifact checks and per-draw attribution. No mutation of generator outputs or receipts."""
from bundle import D,W,sha,savezip
from pathlib import Path
import math,shutil,json,statistics,csv,hashlib,zipfile,sys
R=D/'receipts'
STAGES=('extract','terminal','terminal_return','extract_return')
SALTS=['','fusion-proof-A','fusion-proof-B']
def read(p):return json.loads(Path(p).read_text())
def csvout(path,rows):
    with path.open('w',newline='')as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
def receipts(label):
    src=R/label
    logs=[read(src/f'official-{i}.json') for i in range(3)]
    run=read(src/'verifier-run-0-1-2.json')
    k=logs[0]['circuit_sha256']
    assert [r['salt']for r in run['draws']]==SALTS and run['workers']<=3
    assert k==run['circuit_sha256']
    assert run['verifier_sha256']=='f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'
    assert run['kickmix_sha256']=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
    stages=[read(R/(label+'_counts')/f'charged-{i}.json') for i in range(3)]
    reports=[]
    for i,(r,z)in enumerate(zip(logs,stages)):
        assert r['circuit_sha256']==k==z['digest'] and z['salt']==SALTS[i]
        assert r['status']=='PASS' and r['verified_shots']==102400 and r['value_errors']==r['phase_errors']==0
        assert r['num_qubits']==889 and (r['m'],r['n'],r['degree'],r['r'])==(4095,70,12,2016)
        assert r['toffoli_count']==z['total']
        assert math.isclose(r['score'],r['toffoli_count']*889**2*r['repetition_factor'],rel_tol=1e-14)
        if label=='candidate':
            eng=read(src/f'engine-{i}.json')
            assert eng['salt']==SALTS[i]
            for f in ('verified_shots','max_toffoli_count','value_errors','phase_errors','num_qubits','toffoli_count','score','circuit_sha256'):
                assert eng[f]==r[f],(i,f)
        reports.append(dict(circuit=label,draw=i,salt=SALTS[i],shots=r['verified_shots'],value_errors=r['value_errors'],
                            phase_errors=r['phase_errors'],Q=r['num_qubits'],static_T=r['max_toffoli_count'],
                            mean_T=r['toffoli_count'],score=r['score'],sha256=k))
    return reports,stages
def summarize():
    f=D/'stack/local/first.kmb'
    g=W/'rebuild/dqi.kmb'
    hs=[sha(x) for x in (f,g)]
    assert len(set(hs))==1
    with f.open('rb') as a,g.open('rb') as b:
        while True:
            x=a.read(4<<20);y=b.read(4<<20)
            assert x==y
            if not x:break
    with zipfile.ZipFile(W/'source.zip') as archive:
        for name in archive.namelist():
            assert archive.read(name)==(W/'rebuild'/name).read_bytes(),name
    data=[receipts(label)for label in ['reference','candidate']]
    assert data[1][0][0]['sha256']==hs[0]
    assert data[0][0][0]['sha256']==sha(D/'control/local/first.kmb')=='52a43ab6a02f3be98ebf64aa7da2988f72f0447f548f63f841d414cada44e750'
    assert all(r['static_T']==332149 for r in data[1][0])
    rows=[]
    for j,(bef,aft) in enumerate(zip(data[0][1][0]['table'],data[1][1][0]['table'],strict=True)):
        name=bef['stage'];assert aft['stage']==name
        v=[[s['table'][j]['charged']for s in group[1]]for group in data]
        a,b=map(statistics.mean,v)
        rows.append(dict(stage=name,parent_static_T=bef['static'],candidate_static_T=aft['static'],static_saved=bef['static']-aft['static'],
             parent_mean_T=a,candidate_mean_T=b,mean_saved=a-b,
             parent_default=v[0][0],candidate_default=v[1][0],parent_A=v[0][1],candidate_A=v[1][1],parent_B=v[0][2],candidate_B=v[1][2]))
    total={k:(sum(r[k]for r in rows) if k!='stage' else 'total')for k in rows[0]}
    assert total['static_saved']==264
    for i,label in enumerate(['parent','candidate']):
        assert abs(total[label+'_mean_T']-statistics.mean(x['mean_T']for x in data[i][0]))<1e-7
    csvout(W/'stage_diff.csv',rows+[total])
    csvout(W/'draws.csv',data[0][0]+data[1][0])
    scores=[statistics.mean(r['score']for r in a)for a,b in data]
    assert scores[1]<scores[0]<312345000000
    targets=[304510000000,304000000000,300000000000]
    price=read(R/'candidate/official-0.json')['repetition_factor']*889**2
    new=dict(parent_score=scores[0],candidate_score=scores[1],score_saved=scores[0]-scores[1],totals=total,
        group_parent=sum(r['parent_mean_T']for r in rows if r['stage']in STAGES),
        group_candidate=sum(r['candidate_mean_T']for r in rows if r['stage']in STAGES),
        zero_failure_unit=price,targets=[dict(target=k,strict_threshold=k/price,T_still_required=total['candidate_mean_T']-k/price) for k in targets],
        bytes=f.stat().st_size,circuit_sha256=hs[0],rebuild_sha256=hs[1],full_binary_comparison=True,source_sha256=sha(W/'source.zip'),
        independent_salts=SALTS,official_shots=307200,value_errors=0,phase_errors=0)
    (W/'results.json').write_text(json.dumps(new,indent=2))
    if not (W/'dqi.kmb').exists():shutil.copyfile(f,W/'dqi.kmb')
    assert sha(W/'dqi.kmb')==hs[0]
    print(json.dumps(new,indent=2))
if __name__=='__main__':summarize()
