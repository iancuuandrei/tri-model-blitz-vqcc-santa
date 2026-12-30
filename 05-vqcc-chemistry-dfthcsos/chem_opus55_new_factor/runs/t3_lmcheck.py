import numpy as np, torch, time
from nf.core import *
from nf.lm import *
K=Kernels()
d=np.load('runs/eig_cont_143_44.npz'); th=d['theta']; w=d['w']; te=d['edges']
S=LMSolver(K,th,w,te)
print('start', S.error2())
g=torch.Generator(device='cuda').manual_seed(0)
dth=torch.randn(S.th.shape,device='cuda',generator=g)*1e-3
dw=torch.randn(S.w.shape,device='cuda',generator=g)*1e-3
dV=S.JV(dth,dw)
# finite difference
def Vof(th_,w_):
    u=K.decode(th_,S.edges); Pk=K.pack(u); return torch.einsum('rbp,rbc->prc',Pk,w_).reshape(Pk.shape[-1],-1)
eps=1.0
fd=(Vof(S.th+eps*dth,S.w+eps*dw)-Vof(S.th-eps*dth,S.w-eps*dw))/(2*eps)
print('JV vs FD rel err', (torch.linalg.norm(dV-fd)/torch.linalg.norm(fd)).item())
Y=torch.randn(dV.shape,device='cuda',generator=g)
gt,gw=S.JVt(Y)
lhs=(dV*Y).sum().item(); rhs=((gt*dth).sum()+(gw*dw).sum()).item()
print('adjoint', lhs, rhs, abs(lhs-rhs)/abs(lhs))
t=time.time()
S.run(steps=30,cg_iters=20,log_every=3,tag='lm')
print('time',time.time()-t)
th2,w2=S.numpy()
from nf.fit import exact_error2
print('exact', exact_error2(K,th2,w2,te))
np.savez('runs/eig_lm_143_44.npz',theta=th2,w=w2,edges=te)
