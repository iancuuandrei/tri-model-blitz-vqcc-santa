# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Store non-table solver state as individually hash-checked NPY arrays."""
import hashlib,json,numpy as np
from pathlib import Path
def digest(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def save(folder,**arrays):
    folder=Path(folder)
    folder.mkdir()
    manifest={}
    for k,v in arrays.items():
        path=folder/(k+'.npy')
        np.save(path,v,allow_pickle=False)
        manifest[k]=digest(path)
    path=folder/'state.json'
    path.write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n')
    return digest(path)
def read(folder):
    folder=Path(folder)
    out={}
    for k,h in json.loads((folder/'state.json').read_text()).items():
        path=folder/(k+'.npy')
        if digest(path)!=h: raise ValueError(str(path))
        out[k]=np.load(path,allow_pickle=False)
    return out
