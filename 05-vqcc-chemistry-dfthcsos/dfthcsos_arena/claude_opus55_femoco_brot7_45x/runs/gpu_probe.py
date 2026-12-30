import time, numpy as np, torch, sys
sys.path.insert(0, '.')
from gpu_fit import Target, DEV
tgt = Target()
d = np.load('/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/sample_submission/dfthcsos/submission.npz')
U = torch.tensor(d['U'].astype(np.float64), device=DEV); U = U/U.norm(dim=-1, keepdim=True)
w = torch.tensor(d['W'].astype(np.float64), device=DEV)
t=time.time(); e=tgt.exact_error2(U, w); torch.cuda.synchronize(); print('exact f64 baseline error_2 = %.4f mHa (%.2fs)'%(1e3*e, time.time()-t))
Uf=U.float().requires_grad_(True); wf=w.float().requires_grad_(True)
for i in range(3):
    t=time.time(); L=tgt.loss(Uf/Uf.norm(dim=-1,keepdim=True), wf); L.backward(); torch.cuda.synchronize(); print('f32 loss+grad RC=3900: %.4fs  sqrt(L)=%.4f mHa'%(time.time()-t, 1e3*float(L.sqrt())))
print(torch.cuda.memory_allocated()/1e6, 'MB')
