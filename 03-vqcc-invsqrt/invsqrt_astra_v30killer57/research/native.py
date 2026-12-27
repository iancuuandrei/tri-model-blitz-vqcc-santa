# SPDX-License-Identifier: Apache-2.0
"""Native phase and value cross-check of the two-clean DD6 increment."""
import hashlib, json
from pathlib import Path
import numpy as np
import kickmix as km
from carry import Add, proof, OUT
def main():
    a=Add().build()
    ref=proof(a)
    x=np.arange(2048,dtype=np.int64)
    desired=(x&~511)|((x+(x>>9))&511)
    circuits=[km.Circuit('\n'.join(part)) for part in (a.text()[:a.cut],a.text()[a.cut:])]
    s=km.Simulator(batch_size=len(x),seed=57,counting_operations=True)
    s.clear_for_shot()
    for i in range(13):s.write_across_shots(km.q(i),((x>>i)&1).astype(bool))
    for c,goal in zip(circuits,[desired,x]):
        s.do(c)
        for i in range(13):
            assert np.array_equal(s.read_across_shots(km.q(i)),(goal>>i)&1)
    assert s.read_phase_flipped_across_shots(out=int)==0
    d=dict(symbolic=ref,native_assignments=len(x),draw_mean=s.operation_statistics().num_toffoli_like/len(x),
           dirty_or_incorrect_shots=0,engine_sha256=hashlib.sha256(Path(km.__file__).read_bytes()).hexdigest())
    print(d)
    (OUT/'adder_native.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
