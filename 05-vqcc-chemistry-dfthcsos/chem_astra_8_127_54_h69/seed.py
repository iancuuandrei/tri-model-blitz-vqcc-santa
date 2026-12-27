# SPDX-License-Identifier: Apache-2.0
"""Set up the two control tables without reading a single external circuit."""
from pathlib import Path
import numpy as np,hashlib
from chem import N,step,decode,pack,make_reference
from finish import signed,guard
from recode import make
import os

def main():
    src=Path(os.environ['PREV'])/'public.npz'
    assert hashlib.sha256(src.read_bytes()).hexdigest()=='ac97465f1d42cd5301387d7b5345e9bd3146bc2c69321536fecd3b73b460f8ba'
    if not Path('reference.npz').exists():make_reference()
    # Use the original local guarded numerical point for bit-for-bit reproducibility.
    inp=src.with_name('guarded.npz')
    if not inp.exists():
        guard(str(src),'guarded.npz')
        inp=Path('guarded.npz')
    else:
        assert hashlib.sha256(inp.read_bytes()).hexdigest()=='aac2070bd30288ac54a3cf58b810ee65688bd2719b4e0ac326f73382622968c8'
    make(inp,'exact_gauge')
    d=dict(np.load(inp))
    e=d['tree_edges'];a=decode(step*d['angle_words'],e)
    d['angle_words']=signed(a,e)
    v=decode(step*d['angle_words'],e)
    d['U']=v[N:].reshape(d['U'].shape)
    assert np.max(abs(pack(v)-pack(a)))<1.e-12
    np.savez('control.npz',**d)
    np.save('control.npy',np.ascontiguousarray(d['angle_words'],np.int64))
if __name__=='__main__':main()
