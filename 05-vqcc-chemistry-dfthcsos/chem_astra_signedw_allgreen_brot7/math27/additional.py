# SPDX-License-Identifier: Apache-2.0
"""Re-evaluate the independent copy-count screens on the unmodified reference."""
from refine import process
from pathlib import Path
from audit import measure
import json,re,os,gc
def main():
    if Path('middle.log').exists():
        table={}
        for tag,score in re.findall(r'EXACT GRID (trial\d+\w+) ([\d\.e\-\+]+)',Path('middle.log').read_text()):
            table[tag]=float(score)
        assert len(table)==4
        chosen=[min((key for key in table if key.startswith('trial'+str(c))),key=table.get) for c in (46,47)]
        if Path('strongedit.npz').exists():chosen.append('strongedit')
        for tag in chosen:process(tag,price=.12 if tag=='strongedit' else .09)
        if 'strongedit' in chosen:
            import numpy as np
            from bound import lower_bound
            with np.load('strongedit-measured.npz') as data:
                U=data['U'];U/=np.linalg.norm(U,axis=-1,keepdims=True)
                result=lower_bound(U,data['W'],np.load('reference.npz')['v'])
                Path('strong-bound.json').write_text(json.dumps(result,indent=2)+'\n')
                print('BOUND strongedit',result,flush=True)
        Path('middle.json').write_text(json.dumps(dict(pre_offset_mHa=table,selected=chosen),indent=2)+'\n')
    else:chosen=[]
    extra=Path('clean') if Path('clean/pos45-measured.npz').exists() else Path('.')
    if extra==Path('.') and Path('pos45.npz').is_file():
        process('pos45',price=.1)
        process('pos48',price=.1)
        process('edit48',price=.20,alias='mid48')
    other=[str(extra/k) for k in ('pos45','pos48','mid48') if (extra/(k+'-measured.npz')).exists()]
    gc.collect()
    measure('extra-official',chosen+other)
if __name__=='__main__':main()
