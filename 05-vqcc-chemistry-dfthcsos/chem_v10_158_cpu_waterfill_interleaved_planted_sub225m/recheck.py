# SPDX-License-Identifier: Apache-2.0
"""Independent full-size 64 shot batch on saved files with a fresh seed and readback of cap."""
from common150 import *
from dfthcsos.scoreinfra import circuits as official
import gc
def one(path):
    output=Path('rechecks')/path.name
    if output.exists():return
    st=time.monotonic();cap=g.assert_cap()
    info=json.loads(path.read_text())
    circs=[]; words=[];sha=[]
    for row in info['details']:
        k=row['key'];file=Path('kmb')/(k+'.kmb')
        assert g.sha256_file(file)==row['sha256']
        sha.append(row['sha256'])
        circ=official.read_circuit(file,format='kmb')
        assert circ.num_qubits<=128 and len(row['mutations'])>=11
        circs.append(circ)
        with np.load(Path('fixtures')/(k+'.npz')) as z:
            assert np.array_equal(z['prev'],words[-1] if words else np.zeros_like(z['nxt']))
            words.append(z['nxt'])
    table=np.hstack(words)
    assert g.sha256_bytes(table.tobytes())==info['official']['words_sha256']
    seed=official.initial_seed(info['official']['submission_or_family_sha256'],'158-direct-check')
    got,layout,both=official.recover_words_from_circuits(circs,num_vectors=len(table),num_angles=table.shape[1],shots_per_address=64,seed=seed)
    assert np.array_equal(got,table) and layout.brot==7 and layout.batch_size==5
    assert both==info['official']['expected_one_way_pass']*2 and g.assert_cap()==cap
    g.safe_dump_json(output,dict(circuits=sha,cap=cap,seed=str(seed),observed=both/2,peak=g.peak_rss_bytes(),shots=64,seconds=time.monotonic()-st))
    print(path,round(time.monotonic()-st,2),g.peak_rss_bytes(),flush=True)
if __name__=='__main__':
    for p in sorted(Path('proofs').glob('*.json')):
        if len(sys.argv)>1 and not any(p.name.startswith(pre) for pre in sys.argv[1:]):continue
        one(p);gc.collect()

