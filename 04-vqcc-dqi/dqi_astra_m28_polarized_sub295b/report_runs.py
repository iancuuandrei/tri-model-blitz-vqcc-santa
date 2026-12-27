# SPDX-License-Identifier: Apache-2.0
"""Reconcile per-draw reports. Matching salts and file bytes imply identical inputs."""
import hashlib, json, statistics, math
from pathlib import Path
from validate import SALTS
ROOT=Path(__file__).resolve().parent
def load(file):return json.loads((ROOT/file).read_text())
def summarize():
    build=load('stack/lowering.json')
    p=ROOT/build['selected']
    ledger=load(p.with_suffix('.resources.json'))
    with p.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    assert build['sha256']==sha==ledger['sha256'] and ledger['Q']==889
    out=dict(file=build['selected'],sha256=sha,qubits=ledger['Q'],static_T=ledger['static_T'],runs={})
    keys=['verified_shots','num_qubits','value_errors','phase_errors','toffoli_count','score','circuit_sha256','max_toffoli_count']
    data={}
    for name,n in [('official',3),('engine',5)]:
        rows=[]
        for i in range(n):
            item=load(f'receipts/full/{name}-{i}.json')
            assert item['circuit_sha256']==sha and item['verified_shots']==102400 and item['num_qubits']==889
            assert math.isclose(item['score'],item['toffoli_count']*889**2*item['repetition_factor'],rel_tol=1e-14)
            if name=='engine':assert item['salt']==SALTS[i]
            rows.append(dict(salt=SALTS[i],status=item['status'],**{k:item[k] for k in keys}))
        data[name]=rows
        out['runs'][name]=dict(rows=rows,shots=sum(r['verified_shots'] for r in rows),
            errors={k:sum(r[k] for r in rows) for k in ['value_errors','phase_errors']},
            mean_T=statistics.mean(r['toffoli_count'] for r in rows),
            mean_score=statistics.mean(r['score'] for r in rows))
    for a,b in zip(data['official'],data['engine'][:3],strict=True):
        assert a==b,(a,b)
    out['unique_shots']=512000
    out['official_under_every_draw']={str(c):all(x['score']<c*1e9 for x in data['official']) for c in [310.47,304.332,295]}
    out['group_static_T']={k:sum(r['static_T'] for r in ledger['stages'] if r['stage'].removesuffix('_return') in v) for k,v in dict(S1={'extract','terminal'},S2={'synthesis'},S3={'converter'},S4={'chien'}).items()}
    assert sum(out['group_static_T'].values())==ledger['static_T']
    return out
if __name__=='__main__':
    data=summarize()
    (ROOT/'results.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(data,indent=2))

