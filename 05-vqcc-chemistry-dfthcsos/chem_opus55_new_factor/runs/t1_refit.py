import numpy as np, torch, time, sys
from nf.core import *
from nf.fit import *
f=np.load('ref/data/eigenos_dfthcsos_submission.npz')
words=f['angle_words']; te=f['tree_edges']; brot=int(f['brot']); w=f['W']
th=theta_from_words(words,brot); R,B,C=w.shape
K=Kernels()
u=torch.tensor(decode_np(th[76:].reshape(R,B,75),te),device='cuda',dtype=torch.float64)
wt=torch.tensor(w,device='cuda',dtype=torch.float64)
print('start', K.error2(u,wt,exact=True).item())
t=time.time(); w2=group_refit(K,u,wt,C=44,sweeps=3,verbose=True); print('refit C44 time',time.time()-t)
w3=group_refit(K,u,wt,C=50,sweeps=3,verbose=True)
# continuous joint from eigenos (B=143,C=44)
th2=th[76:].reshape(R,B,75)
t=time.time()
th_c,w_c=lbfgs_joint(K,th2,w2.cpu().numpy(),te,iters=600,log_every=100,tag='cont143x44')
print('cont 143x44 exact', exact_error2(K,th_c,w_c,te), time.time()-t)
np.savez('runs/eig_cont_143_44.npz',theta=th_c,w=w_c,edges=te)
