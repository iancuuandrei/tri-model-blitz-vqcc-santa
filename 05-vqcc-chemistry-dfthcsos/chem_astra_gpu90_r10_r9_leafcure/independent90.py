# SPDX-License-Identifier: Apache-2.0
"""Final independent best-table check. Parse the official FCIDUMP again without the cache."""
import os,sys,json
from cpu_slot90 import acquire
acquire()
from headroom90 import wait
wait(700,1500)
from readback import np,ref,dm,digest,HERE,PINS,check,encode
from fcicache90 import reference
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
assert PINS==dict(FCIDUMP=digest(ref.PACKAGED_FCIDUMP),shifts=digest(ref.PACKAGED_FIXED_SHIFTS),checker=digest(dm.__file__),reference=digest(ref.__file__))
original=ref.load_reference(ref.check_fcidump())
cached=reference(ref)
assert set(original)==set(cached)
for key in original:
    a,b=np.asarray(original[key]),np.asarray(cached[key])
    assert a.dtype==b.dtype and np.array_equal(a,b)
del cached
best=json.loads((HERE/'RESULTS.json').read_text())['best_r10']
prev=json.loads((HERE/best['receipt']).read_text())
rec=check((original,ref.load_fixed_shifts()),HERE/best['source'])
assert rec['archive_sha256']==best['sha256']
assert rec['official']==prev['official'] and rec['post_sign']==prev['post_sign']
assert rec['mixed_at_M16']==[0]*5 and 'torch' not in sys.modules
rec.update(reference_reparsed=True,reference_equal_to_cache=True,script=digest(__file__),source=best['source'])
(HERE/'independent_best.json').write_text(encode(rec)+'\n')
print(rec['official'],rec['archive_sha256'])

