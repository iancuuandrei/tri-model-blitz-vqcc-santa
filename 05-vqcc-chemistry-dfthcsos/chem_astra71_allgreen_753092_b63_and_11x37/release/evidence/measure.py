from tables import *
from pathlib import Path
import io,zipfile,hashlib
import json
def source(k):return Path("inputs")/k
records={}
for profile,p,L in [('v3','release',7),('rank426','b63',9)]:
    with zipfile.ZipFile(Path(p)/'best.zip') as z:
        sub=load(io.BytesIO(z.read('submission.npz')))
    q=sub['angle_words']
    summary=[]
    for k in range(15):
        columns,fans=select(grid(q,k,L))
        r=len(span(columns));base=9+5*(profile=='v3' and k>0)
        summary.append(dict(loader=k,rank=r,active=len(fans),high_free_upper=base,ccx_floor=r-base+(r+1)//2))
    records[profile]=dict(by_loader=summary,ccx_floor=sum(v["ccx_floor"] for v in summary))
Path("logs/selected_ranks.json").write_text(json.dumps(records,indent=2))
for k,v in records.items():print(k,v['ccx_floor'],[x['rank'] for x in v['by_loader']])
z=json.load(open("logs/bench.json"));chem=json.load(open('logs/chemistry.json'))
rows={}
for key,f in z.items():
    name=key[:key.index('.npz')+4]
    i=chem[name]
    h=i['heuristic'];q=i['layouts']['5']['Q']
    assert len(f)==15
    ccx=sum(x['ccx'] for x in f)
    est=i["metrics"]["lambda_eff"]*(2*ccx+h["toffoli"])*q
    print(key,ccx,est)
    rows[key]=dict(table_sha256=i['sha256'],ccx=ccx,qubits=q,arithmetical_score=est,
                   status='serialized and symbolically checked, no official salt',loaders=f)
Path("logs/comparison.json").write_text(json.dumps(rows,indent=2))
raw='submission_28_63_24_j5_rank426.npz'
q=load(source(raw))['angle_words']
ledger=rows[raw+'-raw']
for k,entry in enumerate(ledger['loaders']):
    endpoint=lambda n:(q[:,5*n:5*n+5] if n>=0 else np.zeros((len(q),5),dtype=np.uint8))
    entry.update(from_words_sha256=hashlib.sha256(endpoint(k-1).tobytes()).hexdigest(),
                 to_words_sha256=hashlib.sha256(endpoint(k).tobytes()).hexdigest())
ledger.update(word_sha256=hashlib.sha256(q.tobytes()).hexdigest(),order=list(range(75)),
   note='SHA-256 of C-order uint8 word tables. Rebuild any original-order loader with b63.py --raw --out raw --loader K. Each circuit checks only the matching forward and reverse endpoints.')
Path('release/loader_costs_B63_raw.json').write_bytes((json.dumps(ledger,indent=2)+'\n').encode())
