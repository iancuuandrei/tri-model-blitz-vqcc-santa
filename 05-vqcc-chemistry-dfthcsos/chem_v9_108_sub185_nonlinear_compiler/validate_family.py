# SPDX-License-Identifier: Apache-2.0
"""Independent integrated replay using the unmodified official circuit API."""
from native import *
import json,gc
def replay(A):
    costs=[json.loads(line) for line in Path(f'family_{A}.jsonl').read_text().splitlines()]
    assert len(costs)==15
    family=[official.read_circuit(ROOT/'circuits'/f'family_{A}_B{i:02d}.kmb') for i in range(15)]
    target=np.load(ROOT/f'family_{A}.npy')
    totals=[]
    for seed in range(108,124):
        actual,layout,total=official.recover_words_from_circuits(family,num_vectors=A,num_angles=75,shots_per_address=4,seed=seed)
        assert np.array_equal(actual,target)
        assert 2*sum(x['ccx'] for x in costs)==total
        totals.append(total)
        assert PEAK()<300000000
    return dict(A=A,shots_per_address=64,chunk=4,seeds=list(range(108,124)),bidirectional_cost=totals[0],
           pass_cost=totals[0]/2,errors=0,table_sha256=sha((ROOT/f'family_{A}.npy').read_bytes()),
           peak_rss_bytes=PEAK())
if __name__=='__main__':
    for A in [1588,1501]:
        info=replay(A)
        print(info,flush=True)
        Path(f'replay_{A}.json').write_text(json.dumps(info,indent=2))
        gc.collect()

