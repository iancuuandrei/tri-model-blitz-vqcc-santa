# SPDX-License-Identifier: Apache-2.0
# Shape 14_95_31 in the queue has A=1406, distinct from A=1408.
from emit import *
for L,m in CASES:
    k=f'A1406_L{L}_m{m}'
    if not Path(f'proofs/{k}.json').exists():
        _,meta=emit(k,*fixture(1406,L,m),dict(A=1406,L=L,m=m))
        assert meta['n_planted_high']==35-m

