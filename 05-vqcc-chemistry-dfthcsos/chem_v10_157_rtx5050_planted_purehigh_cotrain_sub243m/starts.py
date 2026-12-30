# SPDX-License-Identifier: Apache-2.0
import guard157 as guard
guard.pin()
from chemistry import *
from shared_residue import validate,chart
M=np.load('M.npy',mmap_mode='r')
C=Chemistry()
report={}
for p in sorted(Path('inputs/continuous').glob('*.npz'))+[Path('inputs/CPU15.npz')]:
    with np.load(p) as z:u,w,o=z['U'],z['W'],z['H2_I']
    e={11:'tree_stiffpack'+('' if w.shape[-1]==35 else '_37'),12:'tree12'}.get(len(w))
    e=np.load('inputs/'+e+'.npy') if e else np.load(p)['tree_edges']
    x,_,_=chart(u.reshape(-1,76),validate(e))
    v=dm.reconstruct_u_vectors(x/64,e)
    err=np.max(abs(abs((u.reshape(-1,76)*v).sum(1))-1))
    assert err<1e-12
    y=tensor(u,w)
    e2=1000*np.linalg.norm(y.T@y-M)
    eig=np.linalg.eigvalsh(C.base-full(o.ravel()@y))
    gap=C.g0-2*np.minimum(eig,0).sum()+.5*np.sum(o*o)
    lam=abs(eig).sum()+lambda_h2(w,o)
    report[p.stem]=dict(path=p.as_posix(),sha=sha(p),e2=e2,lambda_eff=np.sqrt(gap*(2*lam-gap)),gap=gap,max_err=err)
    print(p.stem,e2,report[p.stem]['lambda_eff'],gap,peak(),flush=True)
save('inputs/starts.json',report)
