import numpy as np, torch, time, sys, math
from nf.core import *
from nf.fit import exact_error2
from nf.qat import progressive_freeze, polish
K=Kernels()
d=np.load('runs/eig_lm2_143_44.npz'); th=d['theta']; w=d['w']; te=d['edges']
print('start', exact_error2(K,th,w,te), flush=True)
t0=time.time()
words,w2=progressive_freeze(K,th,w,te,brot=7,lm_steps=20,cg_iters=25,log=lambda s: print(s,flush=True), final_lm=30)
e=exact_error2(K,theta_from_words(words,7),w2,te); print('after QAT exact', e, time.time()-t0, flush=True)
np.savez('runs/eig_qat7.npz',words=words,w=w2,edges=te)
words2,w3=polish(K,words,w2,te,brot=7,rounds=8,log=lambda s: print(s,flush=True))
e=exact_error2(K,theta_from_words(words2,7),w3,te); print('after polish exact', e, time.time()-t0, flush=True)
np.savez('runs/eig_qat7_pol.npz',words=words2,w=w3,edges=te)
