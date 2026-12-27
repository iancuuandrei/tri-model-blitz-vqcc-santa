# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Forecast conditional charges outside the Chien scan. No value or phase simulation."""
import json,csv,hashlib,subprocess
from pathlib import Path
import numpy as np
from validate import SALTS
from collections import Counter
folder=Path('receipts/counts')
selected=Path(json.loads(Path('stack/lowering.json').read_text())['selected'])
if Path('dqi.resources.json').is_file():selected=Path('dqi.kmb')
r=json.loads(selected.with_suffix('.resources.json').read_text())
model=json.loads((folder/'model.json').read_text())
sha=r['sha256']
assert sha==model['digest']
out=[]
for idx,salt in enumerate(SALTS):
    seed=int(hashlib.sha256((sha+salt).encode()).hexdigest() if salt else sha,16)
    seeds=np.random.SeedSequence(seed,pool_size=8).generate_state(8*400,dtype=np.uint64).reshape(-1,2,4)
    seedfile=Path('tmp/projection_seed.bin')
    seedfile.write_bytes(seeds[:,1,:].tobytes())
    args=[str(Path('tmp/guard_replay.exe').resolve()),str(seedfile)]+[str(folder/(s['stage']+'.kmx')) for s in r['stages']]
    values=subprocess.check_output(args,text=True).splitlines()
    charges={}
    for s,line in zip(r['stages'],values,strict=True):
        stage=s['stage']
        if stage=='chien':continue
        cost=sum(model['model'][stage]['fixed'].values())+sum(map(int,line.split()))/102400
        assert s['unconditional_T']<=cost<=s['static_T']
        charges[stage]=cost
    charges['outside_scan']=sum(charges.values())
    charges['return_difference']=sum(charges[s+'_return']-charges[s] for s in ('extract','terminal','synthesis','converter'))
    print(idx,charges,flush=True)
    out.append(charges)
with Path('receipts/projected_guards.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['stage',*[s or 'default' for s in SALTS]])
    for s in out[0]:w.writerow([s,*[d[s] for d in out]])
