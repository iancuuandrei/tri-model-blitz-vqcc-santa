# SPDX-License-Identifier: Apache-2.0
"""Attribute actual receipt totals. Count conditional charges with the native
Kickmix simulator and use the exact residual for Chien after shape checks.
No quantum correctness claim is made by this projection.
"""
from pathlib import Path
import csv, gc, json, hashlib, sys, shutil
import numpy as np
from collections import Counter
w=Path(__file__).resolve().parents[1]
src=w/'src';e=w/'evidence'
sys.path[:0]=[str(w/'tmp/local_builder'),str(src),str(src/'vendor/scripts')]
import kickmix as km
import account as acc
from post import digest,K
names=['','fusion-proof-A','fusion-proof-B']
counts=['CCX','CCZ','CSWAP']
def js(path):return json.loads(Path(path).read_bytes())
def emit(path,obj):
    with path.open('x') as out:json.dump(obj,out,indent=2)
def attribute(meta,cert,model,root):
    h=cert['circuit_sha256'];shots=cert['verified_shots'];salt=cert['salt']
    assert meta['sha256']==h==model['digest'] and shots==102400
    assert cert['max_toffoli_count']==meta['static_T']
    base=int(hashlib.sha256((h+salt).encode()).hexdigest() if salt else h,16)
    seeds=np.random.SeedSequence(base,pool_size=8).generate_state(8*(shots//256),dtype=np.uint64).reshape(-1,2,4)
    routines={s:km.Circuit((root/(s+'.kmx')).read_text().replace('PUSH_CONDITION b','PUSH_CONDITION if b')) for s,d in model['model'].items() if d['operations']}
    paid={s:Counter({k:v*shots for k,v in item['fixed'].items()}) for s,item in model['model'].items()}
    assert model['model']['chien']['operations']==model['model']['chien']['draws']
    for rs in seeds:
        sim=km.Simulator(batch_size=256,counting_operations=True,seed=int.from_bytes(rs[1],'little'))
        for st in meta['stages']:
            s=st['stage']
            if s not in routines:continue
            sim.clear_operation_statistics()
            sim.do(routines[s])
            stats=dict(sim.operation_statistics())
            paid[s].update({k:stats.get(k,0) for k in counts})
    residual=Counter({k:cert['shot_operation_counts'][k] for k in counts})
    for vals in paid.values():residual.subtract(vals)
    assert residual['CCX']==10*residual['CCZ'] and residual['CSWAP']==0,residual
    assert 0<residual['CCZ']<=shots*4026
    paid['chien']=residual
    total=Counter()
    for st in meta['stages']:
        s=st['stage'];value=sum(paid[s].values())
        assert st['unconditional_T']*shots<=value<=st['static_T']*shots
        total.update(paid[s])
    assert all(total[k]==cert['shot_operation_counts'][k] for k in counts)
    assert sum(total.values())/shots==cert['toffoli_count']
    return dict(circuit_sha256=h,shots=shots,salt=salt,stage_gate_shots=paid,mean_T=cert['toffoli_count'],chien='receipt residual after exact type and ratio checks')
def process(label,path,refs):
    path=path.resolve()
    folder=w/'tmp'/('receipt-'+label)
    meta=js(path.with_suffix('.resources.json'))
    assert meta['sha256']==digest(path)
    c=K.read(str(path))
    scan=next(a for a in meta['stages'] if a['stage']=='chien')
    ops=c.op_types[scan['start']:scan['stop']]
    assert bytes(ops[(ops&48)==48]&127)==bytes([49]*10+[48])*4026
    del ops,c
    gc.collect()
    def source(n):
        assert n==label
        return path,meta,None
    acc.inputs=source
    if not (folder/'model.json').exists():acc.compile_counts(label,folder)
    model=js(folder/'model.json')
    result=[]
    for i,ref in enumerate(refs):
        v=js(ref)
        assert v.get('salt',names[i])==names[i]
        v['salt']=names[i]
        dest=e/f'counts-{label}-{i}.json'
        if not dest.exists():
            val=attribute(meta,v,model,folder)
            val['receipt_sha256']=digest(ref)
            emit(dest,val)
        row=js(dest)
        assert row['circuit_sha256']==v['circuit_sha256'] and row['salt']==names[i] and row['receipt_sha256']==digest(ref)
        result.append(row)
        print('Reconciled',label,i,row['mean_T'],flush=True)
    return result
def main():
    before=w.parent/'dqi_neon_elliptic_sub300b'
    refs=[]
    for i in range(3):
        file=before/'receipts/wave3_v2'/f'engine-{i}.json'
        ref=e/f'baseline-engine-{i}.json'
        if not ref.exists():shutil.copyfile(file,ref)
        assert digest(file)==digest(ref)
        refs.append(ref)
    old=process('baseline',before/'stack/local/out.kmb',refs)
    a=js(e/'official.json');assert len(a['salts'])==3
    new=process('integrated',src/'stack/local/merged.kmb',[e/t['file'] for t in a['salts']])
    def col(data,s):
        return [sum(row['stage_gate_shots'][s].values()) for row in data] if s!='total' else [sum(sum(g.values()) for g in row['stage_gate_shots'].values()) for row in data]
    def create(out,stage):
        x,y=col(old,stage),col(new,stage)
        out.writerow([stage,*[v/102400 for v in x],sum(x)/307200,*[v/102400 for v in y],sum(y)/307200,
                       sum(y)-sum(x),(sum(y)-sum(x))/307200])
    assert sum(col(old,'total'))/307200==js(e/'parent.json')['mean_T']
    with (e/'stage_comparison_3draws.csv').open('x',newline='') as f:
        out=csv.writer(f)
        out.writerow('stage archived_engine_default archived_engine_A archived_engine_B old_mean google_default google_A google_B new_mean delta_gate_shots delta_mean'.split())
        for s in old[0]['stage_gate_shots']:create(out,s)
        create(out,'total')
if __name__=='__main__':main()

