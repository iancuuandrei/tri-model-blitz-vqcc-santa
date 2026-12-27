# SPDX-License-Identifier: Apache-2.0
"""Compare same-host training checkpoints using member data as well as file hashes."""
from pathlib import Path
import hashlib,json
def sha(f):
    with open(f,'rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
summary={}
for name in 'reference r3 sparse3 sparse3b sparse3c l3c_10 disc10c disc10c-b10 disc10c-b10-s disc10c-b10-s-gauge clean'.split():
    f=Path(name+'.npz');g=Path('replay')/f
    if not g.is_file():break
    z={'original':sha(f),'regenerated':sha(g)}
    z['identical']=z['original']==z['regenerated']
    if not z['identical']:
        import numpy as np
        with np.load(f) as a,np.load(g) as b:
            assert set(a.files)==set(b.files)
            z['mismatch']={k:dict(n=int(np.count_nonzero(a[k]!=b[k])),max_abs=float(np.max(abs(a[k].astype(float)-b[k])))) for k in a.files if not np.array_equal(a[k],b[k])}
    print(name,z)
    summary[name]=z
Path('training-replay.json').write_text(json.dumps(summary,indent=2)+'\n')
