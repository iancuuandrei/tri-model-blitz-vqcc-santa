# SPDX-License-Identifier: Apache-2.0
"""Create an independent compiler fixture from FeMoCo's raw integrals.
This spectral truncation tests the table interface, not chemical accuracy.
"""
import numpy as np
from pathlib import Path
import sys, importlib.util, hashlib, json
def run(root):
    p=Path(root)/'scoreinfra/reference.py'
    spec=importlib.util.spec_from_file_location('reference',p)
    ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
    t=ref.load_reference(ref.check_fcidump())
    N=ref.ORBITALS
    assert (N,t['electrons'])==(76,113)
    # First 76 rows use the one-body eigenvectors. Subsequent directions
    # are principal axes of 1,143 distinct pair-index slices of the TEI.
    e,u=np.linalg.eigh(t['h1_thc'])
    i,j=np.tril_indices(N)
    rows=[u.T]
    for a in range(9):
        b=slice(a*127,(a+1)*127)
        vals,vec=np.linalg.eigh(t['tei'][i[b],j[b]])
        rows.append(vec[np.arange(127),:,np.argmax(abs(vals),axis=1)])
    vectors=np.concatenate(rows)
    edges=np.array([(a,a+s) for s in (1,2,4,8,16,32,64) for a in range(min(s,N-s))],np.int64)
    t=np.zeros((1219,75),np.int64)
    for k in range(74,-1,-1):
        a,b=edges[k]
        x,y=vectors[:,a],vectors[:,b]
        w=np.rint(np.arctan2(y,x)*(64/np.pi)).astype(np.int64)
        # Canonical signed chart, retaining the orientation of the radius.
        w=(w%64)^(((w>>5)&1)<<6)
        vectors[:,a]=x*np.cos(w*np.pi/64)+y*np.sin(w*np.pi/64)
        t[:,k]=w
    np.savez('fresh.npz',angle_words=t,tree_edges=edges)
    Path('fresh.json').write_text(json.dumps(dict(system=ref.SYSTEM,fcidump_sha256=ref.FCIDUMP_SHA256,
        table_sha256=hashlib.sha256(t.tobytes()).hexdigest(),shape=t.shape,unique=int(len(np.unique(t,axis=0))),
        role='independent compiler test only, no W or H2_I fit'),indent=2))
if __name__=='__main__':run(sys.argv[1])
