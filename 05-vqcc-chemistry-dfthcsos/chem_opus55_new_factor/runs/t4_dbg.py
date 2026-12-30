import numpy as np, torch
from nf.core import *
from nf.fit import *
K=Kernels()
d=np.load('runs/eig_lm2_143_44.npz'); th=d['theta']; w=d['w']; te=d['edges']
u=torch.tensor(decode_np(th,te),device='cuda',dtype=torch.float64)
wt=torch.tensor(w,device='cuda',dtype=torch.float64)
print('start', K.error2(u,wt,exact=True).item())
w50=group_refit(K,u,wt,C=50,sweeps=1)
print('refit50', K.error2(u,w50,exact=True).item())
w44=group_refit(K,u,wt,C=44,sweeps=1)
print('refit44', K.error2(u,w44,exact=True).item())
Pk=K.pack(u)
for r in range(2):
    Q,Rm=torch.linalg.qr(Pk[r].T)
    sv=torch.linalg.svdvals(Pk[r].T)
    print('group',r,'cond',(sv[0]/sv[-1]).item(), 'min sv', sv[-1].item())
    c=removal_costs(K,u,w50,r,50)
    j=int(torch.argmin(c)); print(' min cost',c.min().item(),'at',j,' sorted', torch.sort(c)[0][:5].tolist())
    idx=[i for i in range(u.shape[1]) if i!=j]
    # actual: remove j from group r only -> need ragged; emulate by zeroing weights row j and refitting group r with B-1 vectors
    u2=u.clone(); w2=w50.clone(); w2[r,j]=0
    # refit group r using only idx: build temp tensors for group r
    G=K.g64(); S=sum((Pk[s].T@w50[s])@(Pk[s].T@w50[s]).T for s in range(u.shape[0]) if s!=r)
    T=G-S; Q2,R2=torch.linalg.qr(Pk[r][idx].T); A=Q2.T@T@Q2
    lam,vec=best_psd_rank(A,50)
    resid=torch.linalg.norm(T - Q2@(vec*lam)@vec.T@Q2.T).item()
    print(' actual error after removal (group refit only)', resid)
    A0=Q.T@T@Q; lam0,_=best_psd_rank(A0,50)
    print(' base error', torch.linalg.norm(T - Q@(_*lam0)@_.T@Q.T).item())
