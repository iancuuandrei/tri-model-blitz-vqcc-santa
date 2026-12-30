# SPDX-License-Identifier: Apache-2.0
"""Validate the packed tensor against the unmodified raw loader. Optional Colab fallback."""
import os
if os.name=='nt':
    from working_set import limit_rss
    limit_rss(202)
from common import *
def prepare():
    pins=json.loads((ROOT/'inputs.json').read_text())
    path=ROOT/'M.npy'
    if path.exists() and sha(path)==pins['packed_sha256'] and '--compare' not in sys.argv:return
    assert sha(ref.check_fcidump())==pins['cache']['source']
    raw=ref.load_reference(ref.check_fcidump())
    f,s,_=fixed()
    eye=(I==J).astype(float)
    cols=s[I,J]
    if path.exists():
        a=np.load(path,mmap_mode='r')
    else:
        a=np.lib.format.open_memmap(ROOT/'M.tmp.npy',dtype=np.float64,mode='w+',shape=(D,D))
    val=0.
    for i in range(0,D,32):
        sl=slice(i,i+32)
        z=raw['tei'][I[sl,None],J[sl,None],I[None,:],J[None,:]].astype(float)
        z+=.5*(cols[sl,None]*eye[None,:]+eye[sl,None]*cols[None,:])
        z=z*SCALE[sl,None]*SCALE[None,:]
        if path.exists():val=max(val,float(abs(z-a[sl]).max()))
        else:a[sl]=z
    del a
    if path.exists():
        print('full matrix difference',val, 'rss_peak',peak())
        assert val<2e-13
    else:
        (ROOT/'M.tmp.npy').replace(path)
        # Rebuilt with the official input. Record the platform-local .npy header/order hash.
        pins['packed_sha256']=sha(path)
        save(ROOT/'inputs.json',pins)
if __name__=='__main__':prepare()
