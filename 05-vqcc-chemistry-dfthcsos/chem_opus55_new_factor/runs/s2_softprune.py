import numpy as np, torch, time, sys
from nf.core import *
from nf.fit import *
from nf.lm import LMSolver
K=Kernels()
B_new=int(sys.argv[1]); C_new=int(sys.argv[2]); tag=sys.argv[3]; src=sys.argv[4] if len(sys.argv)>4 else 'runs/eig_lm2_143_44.npz'
d=np.load(src); th=d['theta']; w=d['w']; te=d['edges']
R,B,_=w.shape
t0=time.time()
u=torch.tensor(decode_np(th,te),device='cuda',dtype=torch.float64)
wt=torch.tensor(w,device='cuda',dtype=torch.float64)
w50=group_refit(K,u,wt,C=C_new,sweeps=2)
print('refit C', C_new, K.error2(u,w50,exact=True).item(), flush=True)
# choose removal set per group by single-removal cost (others fixed)
drop=[]
for r in range(R):
    c=removal_costs(K,u,w50,r,C_new).cpu().numpy()
    drop.append(np.argsort(c)[:B-B_new])
    print(' group',r,'cheapest costs',np.sort(c)[:4], flush=True)
mask=np.zeros((R,B)); 
for r in range(R): mask[r,drop[r]]=1
S=LMSolver(K,th,w50.cpu().numpy(),te)
print('start', S.error2(), flush=True)
Dw_mean=float(S.Dw.mean())
m=torch.tensor(mask,device='cuda',dtype=torch.float32)[...,None].expand_as(S.w).contiguous()
lam=1e-3*Dw_mean
for rnd in range(14):
    S.pen_w=m*lam
    S.tgt_w=torch.zeros_like(S.w)
    S.run(steps=25,cg_iters=30,log_every=0)
    wd=float((S.w*m).abs().max())
    print(f'soft round {rnd}: lam={lam:.2e} error_2={S.error2():.6f} max|w_drop|={wd:.2e} t={time.time()-t0:.0f}s', flush=True)
    lam*=3.0
th2,w2=S.numpy()
keep=np.array([np.setdiff1d(np.arange(B),drop[r]) for r in range(R)])
th3=np.stack([th2[r][keep[r]] for r in range(R)]); w3=np.stack([w2[r][keep[r]] for r in range(R)])
print('dropped exact', exact_error2(K,th3,w3,te), flush=True)
np.savez(f'runs/{tag}_dropped.npz',theta=th3,w=w3,edges=te)
S=LMSolver(K,th3,w3,te)
for rnd in range(40):
    th4,w4=S.run(steps=25,cg_iters=30,log_every=0)
    e=exact_error2(K,th4,w4,te)
    print(f'cont round {rnd}: exact {e:.6f} mu={S.mu:.1e} t={time.time()-t0:.0f}s', flush=True)
    np.savez(f'runs/{tag}_cont.npz',theta=th4,w=w4,edges=te,err=e)
