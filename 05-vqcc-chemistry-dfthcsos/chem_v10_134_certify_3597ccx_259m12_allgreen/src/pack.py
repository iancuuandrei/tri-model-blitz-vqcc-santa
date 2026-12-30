# SPDX-License-Identifier: Apache-2.0
"""Deterministic serialization from Astra 89, factored out for Astra 97."""
import json,io,zipfile
def serial(d):
    return (json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()

def bundle(items,compressed=True):
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w") as z:
        for name,data in items:
            info=zipfile.ZipInfo(name,(2026,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED
            info.create_system=0
            z.writestr(info,data)
    return buf.getvalue()

def npz(arrays):
    import numpy as np
    members=[]
    for name in sorted(arrays):
        buf=io.BytesIO()
        a=np.asarray(arrays[name])
        a=np.asarray(a,dtype=a.dtype.newbyteorder("<"),order="C")
        assert not a.dtype.hasobject and (a.dtype.kind!="f" or np.isfinite(a).all())
        np.save(buf,a,allow_pickle=False)
        members.append((name+".npy",buf.getvalue()))
    return bundle(members,False)

