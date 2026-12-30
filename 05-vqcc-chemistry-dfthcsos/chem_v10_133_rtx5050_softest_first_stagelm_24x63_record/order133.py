# SPDX-License-Identifier: Apache-2.0
"""Fixed-state order control. Compute Schur costs independently using NumPy."""
from chemistry import *
from gauge import rephase
from schur_fast import derivatives,schur_numpy
from coupled import decode
def run():
    old=ROOT.parent/'chem_v10_132_rtx5050_rephased_tapered_stagelm_sub244m'
    kit=ROOT.parent/'chem_v9_113_brot6_jointgroup_and_colab'/'colab_v9_sub200m'
    seed=ROOT/'waves/B1_k3.npz'
    pins={}
    for name in ['stage_lm.py','fine4.py','shared_residue.py','schur_fast.py']:
        assert sha(name)==sha(kit/name)
    for name in ['stage_lm.py','fine4.py','shared_residue.py','schur_fast.py','v9_lock.py','turbo.py','campaign113.py']:
        pins['113/'+name]=sha(kit/name)
    for name in ['waves/B1_k3.npz','waves/P1_k2.npz','snap132.py','prefix132.py','pair132.py','backup132.py','gauge.py','receipts/B1_k3_trajectory.json','receipts/raw_B1_k3.json','exports/B1_k3.npz']:
        pins['132/'+name]=sha(old/name)
        if (ROOT/name).is_file() and not name.startswith(('receipts/','exports/')):assert sha(ROOT/name)==sha(old/name)
    for name in ['push24_4.npz','tree24_0.tree.json']:
        pins['130/'+name]=sha(ROOT.parent/'chem_v10_130_rtx5050_followers_first_continuous_absorption'/'inputs'/name)
        assert sha(ROOT/'inputs'/name)==pins['130/'+name]
    assert json.loads(Path('baseline/raw_B1_k3.json').read_text())['checks'][-1]['sha256']==pins['132/exports/B1_k3.npz']
    matrix=ROOT.parent/'chem_v9_106_gpu_v9_locking_strike'/'M.npy'
    pins['106/M.npy']=sha(matrix)
    assert pins['106/M.npy']==json.loads(Path('inputs.json').read_text())['packed_sha256']
    save('receipts/source_pins.json',pins)
    M=np.load(matrix,mmap_mode='r')
    assert not M.flags.writeable
    with np.load(seed) as z:
        a,e,w,L=z['x'][N:],z['edges'],z['W'],z['locked']
    stop=5*min(L)
    x,ck=rephase(a,e,stop)
    def err(z):
        u=decode(z,e).reshape(*w.shape[:2],N)
        y=tensor(u,w)
        return float(np.sqrt(sum(np.square(y[:,i:i+128].T@y-M[i:i+128]).sum() for i in range(0,D,128)))*1000)
    initial=err(x)
    assert abs(initial-16.90968310227)<1e-8
    u=decode(x,e).reshape(*w.shape[:2],N)
    s=np.empty_like(x)
    for i in range(len(w)):
        d,du=derivatives(u[i],e)
        s[i*w.shape[1]:(i+1)*w.shape[1]]=schur_numpy(d,w[i],du).clip(min=0)
    active=np.broadcast_to(np.arange(75)<stop,x.shape)
    delta=abs(x-np.rint(x))
    priority=s*(1.015-2*delta)**.68
    q=np.clip(np.rint(x),-32,31)
    damage=s*(q-x)**2
    ix=np.flatnonzero(active)
    order_old=ix[np.argsort(-priority.ravel()[ix])]
    order_new=ix[np.argsort(damage.ravel()[ix]*np.random.default_rng([133,0]).uniform(.94,1.06,len(ix)))]
    rows=[]
    for n in [12,236,321,648,1778,4880,13396,36770,60919,64125]:
        assert n<=len(ix)
        for label,order,grid in [('132',order_old,np.rint(x)),('133',order_new,q),('132_same_clip',order_old,q)]:
            indices=order[:n]
            y=x.copy();y.flat[indices]=grid.flat[indices]
            y,ck=rephase(y,e,stop)
            assert np.array_equal(y[:,stop:],x[:,stop:])
            rows.append(dict(method=label,count=n,e2=err(y),median_stiffness=float(np.median(s.flat[indices])),endpoints=int((grid.flat[indices]==32).sum()),gauge=ck['projector_sign_error']))
        print(n,rows[-3]['e2'],rows[-2]['e2'],rows[-1]['e2'],flush=True)
    save('receipts/order_control.json',dict(before=initial,rows=rows,peak=peak(),sha256=sha(seed),note='One batch at original B1_k3. Fixed W, no warm-up, no relaxation. #132 rounds past the boundary with gauge transport. #133 uses fine4 clipping. The same_clip control changes only order at common endpoints.'))
if __name__=='__main__':run()

