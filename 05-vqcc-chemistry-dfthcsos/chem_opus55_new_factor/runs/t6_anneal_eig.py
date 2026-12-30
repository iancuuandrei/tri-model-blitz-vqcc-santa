import numpy as np, torch, time, sys, math
from nf.core import *
from nf.fit import exact_error2
from nf.qat import annealed_quantize
K=Kernels()
src=sys.argv[1]; out=sys.argv[2]
d=np.load(src); th=d['theta']; w=d['w']; te=d['edges']
print('start', exact_error2(K,th,w,te), flush=True)
words,w2=annealed_quantize(K,th,w,te,brot=7,lam0=float(sys.argv[3]) if len(sys.argv)>3 else 1e-2,growth=1.6,rounds=30,steps_per_round=8,log=lambda s: print(s,flush=True))
e=exact_error2(K,theta_from_words(words,7),w2,te); print('final exact', e, flush=True)
np.savez(out,words=words,w=w2,edges=te,err=e)
