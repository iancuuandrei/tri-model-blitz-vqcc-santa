# Modified #133 for 200 and 240 stages.
# SPDX-License-Identifier: Apache-2.0
"""Independent raw replay and physical word invariants for a completed prefix."""
from guard126 import ROOT,sha256_file as sha,save_json,peak_rss_bytes,dm,ref
from verify_raw_fcidump import verify_files
from replay_ab import read,circuit_constraints,columns
import numpy as np,json,sys
def verify(key):
    path=ROOT/'exports'/f'{key}.npz'
    wave=ROOT/'waves'/f'{key}.npz'
    traj=ROOT/'receipts'/f'{key}_trajectory.json'
    lock=ROOT/'runs'/f'{key}_lock.npz'
    pre=ROOT/'runs'/f'{key}_pre.npz'
    dst=ROOT/'receipts'/f'raw_{key}.json'
    x,e,w,o,L,spec,rec=read(wave)
    trajectory=json.loads(traj.read_text())
    assert len(trajectory)==(200 if w.shape[0]==15 else 240) and all(i==r['stage'] for i,r in enumerate(trajectory,1))
    assert all(r['locked']>s['locked'] for s,r in zip(trajectory,trajectory[1:]))
    with np.load(lock) as z:
        assert not z['active'].any() and z['source'].item()==sha(wave)
        assert json.loads(z['history'].item())==trajectory
        assert np.array_equal(np.rint(z['th'][:,columns(L)]*64/np.pi),x[76:,columns(L)])
    with np.load(path) as a,np.load(pre) as b:
        q=a['angle_words']
        assert np.array_equal(e,a['tree_edges'])
        assert np.array_equal(a['W'],b['W'])
        assert np.array_equal(q[76:],b['angle_words'][76:])
        for arr in [q,b['angle_words']]:
            assert np.array_equal(arr[:,columns(L)],x[:,columns(L)].astype(int)%128)
            signed=(arr.astype(int)+64)%128-64
            assert np.all((signed>=-32)&(signed<32))
            detail=circuit_constraints(signed,L,spec,rec)
    verify_files([pre,path],dst)
    receipts=json.loads(dst.read_text())
    a,b=receipts['checks']
    assert abs(a['e2_mHa']-b['e2_mHa'])<1e-8
    for v in [a,b]:
        v['strict_pass']=v['e1_mHa']<=20 and v['e2_mHa']<=20 and v['E_gap']>=3.914912 and v['passes_accuracy']
    snap=json.loads((ROOT/'receipts'/f'{key}_snap.json').read_text())
    assert snap['sha256']==b['sha256'] and abs(b['e1_mHa']-snap['e1'])<2e-7 and abs(b['e2_mHa']-snap['e2'])<2e-7
    receipts.update(locked_entries=int(len(q)*columns(L).sum()),follower_checks=detail,stage_sha256=sha(traj),wave_sha256=sha(wave),peak_rss_bytes=peak_rss_bytes())
    save_json(dst,receipts)
if __name__=='__main__':
    for name in sys.argv[1:]:verify(name)


