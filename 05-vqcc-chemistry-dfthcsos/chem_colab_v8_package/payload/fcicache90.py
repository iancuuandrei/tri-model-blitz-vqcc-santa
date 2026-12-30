# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Exact, local array cache of the official loader's result. Check source and array hashes on every use."""
from pathlib import Path
import numpy as np, hashlib, json
def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def reference(ref):
    folder=Path(__file__).resolve().parent/'fci_cache'
    folder.mkdir(exist_ok=True)
    raw=ref.check_fcidump()
    pin=dict(loader=sha(ref.__file__),source=sha(raw))
    js=folder/'receipt.json'
    if not js.exists():
        a=ref.load_reference(raw)
        files={}
        for key,x in a.items():
            f=folder/(key+'.npy')
            np.save(f,x,allow_pickle=False)
            files[key]=sha(f)
        js.write_text(json.dumps(dict(**pin,arrays=files),indent=2)+'\n')
        return a
    z=json.loads(js.read_text())
    assert all(z[k]==v for k,v in pin.items())
    a={}
    for key,h in z['arrays'].items():
        f=folder/(key+'.npy')
        assert sha(f)==h
        x=np.load(f,allow_pickle=False,mmap_mode='r')
        a[key]=x if x.ndim else x.item()
    return a

