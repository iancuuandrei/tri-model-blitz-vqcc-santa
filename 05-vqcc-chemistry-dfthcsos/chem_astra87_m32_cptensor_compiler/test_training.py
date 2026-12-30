# SPDX-License-Identifier: Apache-2.0
"""Independent CPU autograd checks, never probe CUDA."""
import os,sys,ctypes as ct,json
from pathlib import Path
assert sys.platform=='win32' and os.environ['CUDA_VISIBLE_DEVICES']==''
assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
assert ct.windll.kernel32.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(4194304),ct.c_size_t(300000000),4)
from v8_cp_plugin import nearest_numpy,train_step
import numpy as np
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
rng=np.random.default_rng(87)
rows=[]
for s in (64,128):
    for k in (1,2,4,8,14):
        t=rng.uniform(-31.99,31.99,(19,k+1,5)) if s==64 else rng.uniform(-60,160,(19,k+1,5))
        h=rng.uniform(.001,1,t.shape)
        d=rng.integers(0,s,(19,k,5),dtype='u1')
        bins,loss=nearest_numpy(t,h,d,s=s)
        theta=torch.tensor(t,device='cpu',requires_grad=True)
        a,b=train_step(theta,torch.tensor(h,device='cpu'),torch.tensor(d,device='cpu'),s=s)
        assert np.array_equal(a.detach().numpy(),bins)
        diff=t-bins if s==64 else (t-bins+64)%128-64
        (b+a.sum()).backward()
        err=np.max(abs(theta.grad.numpy()-(2*h*diff+1)))
        assert err<1.e-10 and abs(b.detach().item()-loss)<1.e-8
        rows.append(dict(s=s,locks=k,gradient_error=float(err),loss_error=abs(b.detach().item()-loss)))
mem=(ct.c_size_t*11)()
assert ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1),ct.byref(mem),ct.sizeof(mem))
assert mem[1]<350000000
data=dict(tests=rows,device='cpu',torch=torch.__version__,peak_bytes=mem[1],pid=os.getpid())
Path('train_test.json').write_text(json.dumps(data,indent=2))
print(data)
