import numpy as np, torch, time, sys
from nf.core import *
from nf.fit import *
from nf.lm import LMSolver
K=Kernels()
B_new=int(sys.argv[1]); C_new=int(sys.argv[2]); tag=sys.argv[3]
d=np.load('runs/eig_lm_143_44.npz'); th=d['theta']; w=d['w']; te=d['edges']
t0=time.time()
S=LMSolver(K,th,w,te); th,w=S.run(steps=120,cg_iters=25,log_every=20,tag='pre143')
np.savez('runs/eig_lm2_143_44.npz',theta=th,w=w,edges=te)
print('pre exact', exact_error2(K,th,w,te), time.time()-t0, flush=True)
u=torch.tensor(decode_np(th,te),device='cuda',dtype=torch.float64)
wt=torch.tensor(w,device='cuda',dtype=torch.float64)
u2,w2,keep=prune_to(K,u,wt,B_new,C_new)
keep=np.array(keep)
th2=np.stack([th[r][keep[r]] for r in range(th.shape[0])])
print('pruned exact', exact_error2(K,th2,w2.cpu().numpy(),te), time.time()-t0, flush=True)
np.savez(f'runs/{tag}_pruned.npz',theta=th2,w=w2.cpu().numpy(),edges=te,keep=keep)
S=LMSolver(K,th2,w2.cpu().numpy(),te)
for rnd in range(6):
    th3,w3=S.run(steps=60,cg_iters=30,log_every=20,tag=f'{tag}-r{rnd}')
    e=exact_error2(K,th3,w3,te)
    print(f'round {rnd} exact {e:.6f}  t={time.time()-t0:.0f}s', flush=True)
    np.savez(f'runs/{tag}_cont.npz',theta=th3,w=w3,edges=te,err=e)
