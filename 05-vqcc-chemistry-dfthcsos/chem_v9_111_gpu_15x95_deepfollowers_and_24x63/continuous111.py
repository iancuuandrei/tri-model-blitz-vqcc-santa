# SPDX-License-Identifier: Apache-2.0
"""Separate CPU-only check of the six continuous 24/63/24 checkpoints."""
from common import *
import gc
def verify(file,raw,m):
    assert sha(file)==m['sha']
    f,s,beta=fixed()
    with np.load(file,allow_pickle=False) as z:
        assert all(np.array_equal(z[k].ravel(),f[k].ravel()) for k in ('H1_I','Hsym_lower'))
        u,w,o=z['U'],z['W'],z['H2_I']
    assert w.shape==(24,63,24) and u.shape==(24,63,76) and o.shape==(24,24)
    assert np.abs(np.linalg.norm(u,axis=2)-1).max()<2e-12
    x=dm.reconstruct_x(u,w)
    x=np.tril(x)+np.swapaxes(np.tril(x,-1),-1,-2)
    h=dm.build_h1_prime(raw['h1_thc'],s,beta,raw['electrons'],o,x)
    v=np.linalg.eigh(h)[1].T
    del x
    z=dm.evaluate_dfthc_vectors(np.vstack([v,u.reshape(-1,N)]),w,o,s,beta,raw,energy_upper=ref.UPPER_ENERGY)
    err=z['error_2']*1000
    assert z['gap_in_domain'] and z['E_gap']>3.914898 and z['error_1']<1e-10
    assert abs(err-m['e_c_mHa'])<2e-8 and abs(z['lambda_eff']-m['lambda_eff'])<1e-8
    return dict(file=str(file.relative_to(ROOT)),sha256=m['sha'],official=z,e_c_mHa=err,
        angle_lock_trigger=bool(err<=12.7 and z['lambda_eff']<=46.97),difference_mHa=err-m['e_c_mHa'])
def main():
    assert 'torch' not in sys.modules and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    limit(706)
    pinned=json.loads(Path('raw_replay.json').read_text())['inputs']
    assert pinned['FCIDUMP']==sha(ref.PACKAGED_FCIDUMP) and pinned['checker']==sha(dm.__file__) and pinned['parser']==sha(ref.__file__)
    raw=ref.load_reference(ref.check_fcidump())
    for item in raw.values():
        if isinstance(item,np.ndarray):item.flags.writeable=False
    records=[json.loads(line) for line in Path('events.jsonl').read_text().splitlines()]
    checks=[]
    for r in records:
        if r['kind']!='phase24':continue
        row=verify(ROOT/'runs'/r['file'],raw,r);checks.append(row)
        print(row['file'],row['e_c_mHa'],row['official']['lambda_eff'])
        gc.collect()
        assert peak()<850000000
    save('continuous_replay.json',dict(inputs=pinned,checker='dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_vectors',checks=checks,
        reference='Separate CPU process with a fresh shared read-only FCIDUMP parse for the continuous checkpoints.',peak_bytes=peak()))
if __name__=='__main__':main()
