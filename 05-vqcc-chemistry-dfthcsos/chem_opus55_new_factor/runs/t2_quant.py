import numpy as np, torch, time, sys
from nf.core import *
from nf.fit import *
K=Kernels()
d=np.load('runs/eig_cont_143_44.npz'); th=d['theta']; w=d['w']; te=d['edges']
R,B,C=w.shape
u=torch.tensor(decode_np(th,te),device='cuda',dtype=torch.float64)
wt=torch.tensor(w,device='cuda',dtype=torch.float64)
print('cont', K.error2(u,wt,exact=True).item())
for Cc in [44,50,60,80,143]:
    w2=group_refit(K,u,wt,C=Cc,sweeps=4)
    print('span refit C=%d'%Cc, K.error2(u,w2,exact=True).item(), flush=True)
for brot in [8,7]:
    for gauge in ['canon']:
        q=theta_from_words(words_from_theta(encode_np(decode_np(th,te),te),brot),brot)
        uq=torch.tensor(decode_np(q,te),device='cuda',dtype=torch.float64)
        e0=K.error2(uq,wt,exact=True).item()
        w2=group_refit(K,uq,wt,C=44,sweeps=4)
        e1=K.error2(uq,w2,exact=True).item()
        w3=group_refit(K,uq,wt,C=50,sweeps=4)
        e3=K.error2(uq,w3,exact=True).item()
        # vector error stats
        cs=np.abs(np.einsum('rbn,rbn->rb',decode_np(q,te),decode_np(th,te)))
        print('brot',brot,'naive',e0,'refit44',e1,'refit50',e3,' mean vec err',np.sqrt(2*(1-cs)).mean(), flush=True)
