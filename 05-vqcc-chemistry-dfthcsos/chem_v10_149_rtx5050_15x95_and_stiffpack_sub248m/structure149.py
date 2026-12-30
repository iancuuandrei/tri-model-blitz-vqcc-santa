# SPDX-License-Identifier: Apache-2.0
"""Compute the actual #143 ANF supports, including all pure-low terms."""
import guard143 as g
g.setup_apache_paths()
from pathlib import Path
import numpy as np
from v10_mega_compile_v143 import inspect_batch_structure
paths=sorted(Path('exports').glob('strict[0-9]*.npz'))+sorted(Path('exports').glob('a*.npz'))+[Path('exports/B8scale.npz')]
items=[]
for path in paths:
    if path.stem=='anchor':continue
    q=np.load(path)['angle_words'];L=[]
    for k in range(15):
        y=q[:,5*k:5*k+5]
        x=np.zeros_like(y) if k==0 else q[:,5*k-5:5*k]
        f=inspect_batch_structure(x,y)
        L.append(dict(k=k,m=f['m'],L=f['L'],active=f['active_masks']))
    if path.stem.startswith('strict'):
        idx=path.stem.split('_')
        for k in idx[3:idx.index(idx[-1][1:])+1]:
            v=L[int(k)]
            assert v['m']==int(idx[0][6:]) and v['L']==int(idx[1]),(path,k,v)
    changed={k:(L[k]['m'],L[k]['L']) for k in [4,5,7,8]}
    items.append(dict(name=path.stem,sha256=g.sha256_file(path),actual=changed,loaders=L,peak_rss=g.peak_rss_bytes()))
    print(path.stem,changed,flush=True)
g.safe_dump_json('receipts/structure.json',items)


