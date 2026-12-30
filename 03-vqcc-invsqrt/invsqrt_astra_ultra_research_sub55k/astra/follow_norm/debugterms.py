from env_local import *
root=use_src(sys.argv[1])
from core import K,Tape,norm_root
import numpy as np
x=np.asarray(sorted(set(range(1,257))|{i*4**k+j for k in range(2,10)for i in range(1,4)for j in range(1,16)}|set(np.random.default_rng(42).integers(1,N+1,size=8000))),np.int64)
c=Tape(36);c.tag('NORM');X=list(range(22));F=norm_root.st_norm(c,X)
rev=c.rev(c.ops)
print(c.nbits,c.toffolis_exp(rev))
class One:
    idx=-1
    def __init__(self,b):self.target=b
    def integers(self,a,b,n):
        self.idx+=1
        return np.full(n,int(self.idx==self.target),dtype=np.int64)
k=sum((x<4**i).astype(np.int64) for i in range(2,11));k[x<=3]=9
for i in range(c.nbits-1):
    s=K.Sim(len(x),36);s.set_word(X,x)
    s.run(c.ops);s.bits[c.fold_e_phase]=np.zeros(len(x),bool);start=s.sign.copy()
    s.rng=One(i)
    s.run(rev)
    mismatch=s.sign^start
    print(i+1,int(mismatch.sum()),x[mismatch][:9],np.unique(k[mismatch],return_counts=True))
