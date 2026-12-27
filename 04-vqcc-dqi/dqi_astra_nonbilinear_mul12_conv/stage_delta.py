# SPDX-License-Identifier: Apache-2.0
"""Exact charged stages by classical guard replay and the official total charge."""
from collections import Counter
import csv,json,os,subprocess
from pathlib import Path
import numpy as np
from gen_inputs import load_official
from validate import SALTS,sha,ROOT
import account
def read(p):return json.loads(Path(p).read_text())
def stages(src,ref,salt,folder,dest):
    model=read(folder/'model.json')
    assert model['digest']==src['sha256']
    rec=read(ref)
    assert rec['circuit_sha256']==src['sha256']
    assert rec.get('salt',salt)==salt
    n=rec['verified_shots'];assert n==102400
    seed=load_official()._initial_seed(rec['circuit_sha256'],salt)
    seeds=np.random.SeedSequence(seed,pool_size=8).generate_state(8*(n//256),dtype=np.uint64).reshape(-1,2,4)
    seedfile=ROOT/'tmp/seeds.bin';seedfile.write_bytes(seeds[:,1,:].tobytes())
    cmd=[str(ROOT/'tmp/guard_replay.exe'),str(seedfile)]+[str(folder/(r['stage']+'.kmx')) for r in src['stages']]
    detail=folder/'charges.json'
    values=subprocess.check_output(cmd,text=True,env={**os.environ,'DQI_STAGE_EVENTS':str(detail)}).splitlines()
    hits=read(detail)
    charges={};keys=['CCX','CCZ','CSWAP']
    events={}
    for s,line,occ in zip(src['stages'],values,hits,strict=True):
        stage=s['stage']
        totals=Counter({k:int(t)*n for k,t in model['model'][stage]['fixed'].items()})
        totals.update(dict(zip(keys,map(int,line.split()),strict=True)))
        if stage!='chien':
            assert len(occ)==s['conditional_T']
            assert sum(occ)==sum(map(int,line.split()))
            assert all(0<=u<=n for u in occ)
            assert sum(totals.values())==s['unconditional_T']*n+sum(occ)
        if stage in ('converter','converter_return'):events[stage]=occ
        charges[stage]=totals
    rest=Counter({k:rec['shot_operation_counts'][k] for k in keys})
    for v in charges.values():rest.subtract(v)
    assert rest['CSWAP']==0 and rest['CCX']==10*rest['CCZ'] and 0<rest['CCZ']<=n*4026,rest
    charges['chien']=rest
    table={}
    for s in src['stages']:
        stage=s['stage'];t=sum(charges[stage].values())/n
        assert s['unconditional_T']<=t<=s['static_T']
        table[stage]=dict(static=s['static_T'],gate_shots=dict(charges[stage]),mean=t)
    total=sum(sum(z['gate_shots'].values()) for z in table.values())/n
    assert total==rec['toffoli_count']
    data=dict(sha256=src['sha256'],shots=n,salt=salt,table=table,total=total,receipt_sha=sha(ref),receipt=Path(ref).as_posix(),converter_condition_counts=events)
    print(dest,total,flush=True)
    Path(dest).write_text(json.dumps(data,indent=2))
    return data

def expand(mode,draws):
    """Reconcile the independent guard stream with the physical Toffoli ledger."""
    cursors=Counter()
    costs=[Counter() for _ in draws]
    with Path(f'ops{mode}.csv').open(newline='') as src, Path(f'charges{mode}.csv').open('w',newline='') as dst:
        rows=csv.DictReader(src)
        fields=rows.fieldnames+[f'T_gate_shots_{j}' for j in range(len(draws))]+['mean_T']
        out=csv.DictWriter(dst,fieldnames=fields)
        out.writeheader()
        for row in rows:
            st=row['stage']; k=int(row['conditional_T']); a=cursors[st];z=a+k
            cursors[st]=z
            total=0
            for j,d in enumerate(draws):
                counts=d['converter_condition_counts'][st][a:z]
                assert len(counts)==k
                bill=(int(row['static_T'])-k)*d['shots']+sum(counts)
                costs[j][st]+=bill
                row[f'T_gate_shots_{j}']=bill
                total+=bill
            row['mean_T']=total/sum(d['shots'] for d in draws)
            out.writerow(row)
    for d,cost in zip(draws,costs,strict=True):
        for st,occ in d['converter_condition_counts'].items():
            assert cursors[st]==len(occ)
            assert cost[st]==sum(d['table'][st]['gate_shots'].values())

def main():
    before=read('basis/out.resources.json')
    after=read('dqi.resources.json')
    left=ROOT/'tmp/control-reference'
    right=ROOT/'tmp/control'
    for circuit,folder,ledger in [('stack/local/out.kmb',left,before),('dqi.kmb',right,after)]:
        if not (folder/'model.json').exists():account.compile_counts(circuit,folder)
        assert read(folder/'model.json')['digest']==ledger['sha256']
    streams={}
    for s,b in zip(after['stages'],before['stages'],strict=True):
        assert s['stage']==b['stage'] and s['conditional_T']==b['conditional_T'] and s['hmr']==b['hmr']
        fn=s['stage']+'.kmx'
        assert sha(left/fn)==sha(right/fn)
        streams[s['stage']]=sha(left/fn)
    Path('receipts/control-streams.json').write_text(json.dumps(streams,indent=2))
    vals=[];original=[];candidate=[]
    for i,salt in enumerate(SALTS):
        bd=stages(before,Path('basis')/f'engine-{i}.json',salt,left,f'receipts/stages-before-{i}.json')
        ref=Path('receipts')/f'official-{i}.json'
        if not ref.is_file():ref=Path('receipts')/f'engine-{i}.json'
        ad=stages(after,ref,salt,right,f'receipts/stages-after-{i}.json')
        original.append(bd);candidate.append(ad)
        b,a=bd['table'],ad['table']
        vals.append((b,a))
    expand(70,original)
    expand(67,candidate)
    with Path('stage-delta.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['stage','before_static','after_static','delta_static','before_mean','after_mean','delta_mean']+[f'{w}_{i}' for i in range(3) for w in ('before','after')])
        for stage in a:
            x,y=[sum(pair[k][stage]['mean'] for pair in vals)/3 for k in range(2)]
            sc=[b[stage]['static'],a[stage]['static']]
            writer.writerow([stage,*sc,sc[1]-sc[0],x,y,y-x]+[v[stage]['mean'] for pair in vals for v in pair])
if __name__=='__main__':main()
