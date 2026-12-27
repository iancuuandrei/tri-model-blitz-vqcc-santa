# SPDX-License-Identifier: Apache-2.0
"""Read-only check on the native reference signatures, without building any variant from that artifact."""
import sys,json
from pathlib import Path
from collections import Counter
w=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(w/'src'))
from widths import read_json,K,D,bind,select
from bridges import bridge
p=Path(sys.argv[1])
meta=read_json(p.with_suffix('.resources.json'))
assert meta['sha256']=='40d85f50b6e698d89e53ce8e4f9f5f16c10e8b88fa5b1d75995bdf4c0d31ad47'
k=K.read(str(p))
tests=read_json(D/'tests.json')|read_json(D/'inverses.json')
for width,row in read_json(D/'hold.json').items():tests['keep'+width]=row
models={t:K.read(str(D/(t+'.kmb'))) for t in tests}
rows=bind(k,models,meta)
print(Counter((s,n) for a,b,q,m,n,s in rows),flush=True)
cases={}
for tag in ('c6','c6f','c6w','n11','n12','n18','n24','n27'):
    rows1=select(k,models,tests,rows,tag)
    cases[tag]=dict(blocks=dict(Counter(t[5] for t in rows1)),Q=max(int(t[2].max()) for t in rows1)+1)
for h,t,dense in ((23,'n18',False),(24,'n24',False),(23,'n27',True),(24,'n27',True)):
    m=bridge(k,meta,models,tests,rows,t,h,dense)
    cases[t+'+'+str(h)]=dict(blocks=dict(Counter(t[5] for t in m)),Q=max(int(t[2].max()) for t in m)+1)
print(json.dumps(cases,indent=2))
(w/'evidence/template_check.json').write_text(json.dumps(cases,indent=2)+'\n')
