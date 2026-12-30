# SPDX-License-Identifier: Apache-2.0
"""Build a second k3 backup with the same exact follower words."""
from common import *
import coupled as co,ranks
from chemistry import tensor,Chemistry
from gauge import grid,rephase
from shutil import copyfile
raw=Chemistry()
for k in range(4):
    src=ROOT/'waves'/f'P1_k{k}.npz'
    dst=src.with_name(f'B1_k{k}.npz')
    with np.load(src) as z:data=dict(z.items())
    rec=json.loads(data['record'].item())
    rec.update(name=dst.stem,shared_anchor=src.stem)
    if k==3:
        if dst.exists():continue
        with np.load('runs/P1_k3_joint0.npz') as z:
            l=z['locked'];e=z['edges']
            mask=np.repeat(np.isin(np.arange(15),l),5)
            assert np.array_equal(e,data['edges']) and np.array_equal(z['x'][:,mask],data['x'][:,mask])
            assert np.array_equal(l,data['locked'])
            x,s=rephase(z['x'],e,int(min(l))*5)
            w=z['W'];o=z['H2_I']
            u=co.decode(x[N:],e).reshape(*w.shape[:2],N)
            Y=tensor(u,w)
            m,H=co.summary(raw,Y,w,o,co.decode(x[:N],e))
            M=np.load(ROOT.parent/'chem_v9_106_gpu_v9_locking_strike'/'M.npy',mmap_mode='r')
            e2=float(np.linalg.norm(Y.T@Y-M)*1000)
            q=np.zeros_like(x,'u1');q[:,mask]=grid(x[:,mask])
            rr=ranks.audit(q)['M16']
            assert all(rec['ranks'][str(i)]==rr[i] for i in l)
            assert m['e1_mHa']<=18.5 and e2<=17.8
            rec.update(e_c=e2,e1_partial=m.pop('e1_mHa'),**m,backup_joint=sha('runs/P1_k3_joint0.npz'),gauge=s)
            data.update(x=x,W=w,H2_I=o)
    data['record']=json.dumps(rec)
    np.savez(dst,**data)
    rec['sha256']=sha(dst);save(dst.with_suffix('.json'),rec)
    print(dst.name,rec['e1_partial'],rec['e_c'],peak(),flush=True)

