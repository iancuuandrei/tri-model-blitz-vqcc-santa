import numpy as np, torch, time, sys, math
from nf.core import *
from nf.fit import exact_error2
from nf.qat import progressive_freeze, polish
K=Kernels()
src=sys.argv[1]; out=sys.argv[2]
d=np.load(src); th=d['theta']; w=d['w']; te=d['edges']
print('start', exact_error2(K,th,w,te), w.shape, flush=True)
t0=time.time()
sched=(0.02,0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,1.0)
words,w2=progressive_freeze(K,th,w,te,brot=7,schedule=sched,lm_steps=20,cg_iters=25,log=lambda s: print(s,flush=True), final_lm=30)
e=exact_error2(K,theta_from_words(words,7),w2,te); print('after QAT exact', e, time.time()-t0, flush=True)
np.savez(out,words=words,w=w2,edges=te,err=e)
