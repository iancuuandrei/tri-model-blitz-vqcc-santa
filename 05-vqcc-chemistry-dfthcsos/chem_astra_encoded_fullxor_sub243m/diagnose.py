# SPDX-License-Identifier: Apache-2.0
"""Read-only diagnostic adapter for the eight-bit qrom-plan info command."""
from pathlib import Path
import numpy as np
import subprocess,sys,json
w=np.load('guarded.npz')['angle_words']
assert np.all((0<=w)&(w<128))
lift=w^((w&64)<<1)
assert np.array_equal(lift&127,w) and np.array_equal(lift>>7,(lift>>6)&1)
np.save('lifted.npy',np.ascontiguousarray(lift,np.int64))
for k in range(15):
    result=subprocess.check_output([sys.argv[1],'info','lifted.npy',str(k)])
    js=json.loads(result)
    assert js['k']==k and js['rows']==1219
    Path(f'qrom{k}.json').write_bytes(result)
