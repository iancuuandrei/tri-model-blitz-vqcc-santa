# SPDX-License-Identifier: Apache-2.0
"""Non-scoring test of arbitrary angle words for the exact target shape."""
from pathlib import Path
import numpy as np
from archive import dump,sha
from compiler import compile_table
if __name__=='__main__':
    d=dict(np.load('guarded.npz'))
    assert d['W'].shape==(9,127,45)
    w=np.random.default_rng(20261226).integers(0,128,(1219,75),dtype=np.int64)
    d['angle_words']=w
    np.savez('shape45.npz',**d)
    r=compile_table('shape45.npz','shape45',False)
    o=dict(np.load('shape45/submission.npz'))
    assert d.keys()==o.keys() and all(v.dtype==o[k].dtype and np.array_equal(v,o[k])for k,v in d.items())
    meta=dict(label='random angles for compiler testing only',W=list(d['W'].shape),seed=20261226,hash=sha('shape45.npz'),
             all_arrays_preserved=True,ccx=r['ccx_pass'],qubits=r['max_qubits'],shots=0)
    dump('shape45.case.json',meta)
    print(meta)