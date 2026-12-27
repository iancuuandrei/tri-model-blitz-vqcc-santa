# SPDX-License-Identifier: Apache-2.0
"""Join consecutive XOR batches, asserting exact source provenance and delta equality."""
import json,sys,hashlib
import numpy as np
from pathlib import Path
from synth import deadmask
from chem import decode,step
def cost(p):return sum(l.startswith('s ') for l in p.read_text().splitlines())
def select(dest,*extra):
    dest=Path(dest);dest.mkdir(exist_ok=True)
    seed=Path('seed/plans')
    d=dict(np.load(seed/'factor.npz'))
    words=d['angle_words'].copy()
    # Join the adjacent pairs before comparing alternative generic plans.
    for k,src in [(3,'paired3'),(13,'paired13'),(14,'joined14')]:
        sl=slice(5*k,5*k+5)
        words[:,sl]=np.load(Path(src)/'factor.npz')['angle_words'][:,sl]
    dm=deadmask(d['angle_words'],d['tree_edges'])
    assert not np.any((words!=d['angle_words'])&~dm)
    deviation=np.max(np.abs(decode(step*words,d['tree_edges'])-decode(step*d['angle_words'],d['tree_edges'])))
    assert deviation<2.e-15
    d['angle_words']=words
    np.savez(dest/'factor.npz',**d)
    record=[]
    def delta(w,k):return w[:,5*k:5*k+5]^(w[:,5*k-5:k*5] if k else 0)
    for k in range(15):
        name=f'angle_k_{k}.plan';offers=[]
        for folder in [seed,'run27','run28','row10','paired3','paired4','paired13','joined14',*extra]:
            folder=Path(folder);path=folder/name
            if not path.exists():continue
            base=folder/'factor.npz'
            if folder.name=='row10':base=seed/'factor.npz'
            source=np.load(base if base.exists() else 'guarded.npz')['angle_words']
            if not np.array_equal(delta(words,k),delta(source,k)):continue
            offers.append((cost(path),path))
        n,path=min(offers)
        (dest/name).write_bytes(path.read_bytes())
        record.append(dict(k=k,base=cost(seed/name),cost=n,source=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    rec=dict(plans=record,ccx=sum(r['cost'] for r in record),dead_changes=int(np.count_nonzero(words!=np.load(seed/'factor.npz')['angle_words'])),max_delta=float(deviation))
    print(rec,flush=True)
    (dest/'plan.json').write_text(json.dumps(rec,indent=2)+'\n')
if __name__=='__main__':select(*sys.argv[1:])
