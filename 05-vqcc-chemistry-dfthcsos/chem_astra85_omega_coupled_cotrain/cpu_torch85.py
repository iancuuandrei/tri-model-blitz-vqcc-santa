# SPDX-License-Identifier: Apache-2.0
"""Isolated optional PyTorch CPU autograd test; no CUDA device APIs."""
from common import np, os, rss, save
assert os.environ['CUDA_VISIBLE_DEVICES']==''
before=os.getcwd()
import torch
import omega_cotrain85 as om
assert before==os.getcwd() and os.environ['CUDA_VISIBLE_DEVICES']==''
rng=np.random.default_rng(850); tests=[]
for L,loss in [(12,om.parity_loss_l12),(6,om.parity_loss_l6)]:
    for m in (16,18,22,24,30):
        P=om.bank.output_basis(m,82)
        a=rng.integers(-31,32,(33,3,5))+rng.uniform(-.17,.17,(33,3,5))
        v,g=loss(a,P,return_grad=True)
        theta=torch.tensor(a,dtype=torch.float64,device='cpu',requires_grad=True)
        out=loss(theta,P)
        out.backward()
        assert str(out.device)=='cpu' and theta.grad is not None
        err=np.max(abs(g-theta.grad.detach().numpy()))
        assert abs(float(out.detach())-v)<1e-11 and err<1e-10
        tests.append(dict(L=L,m=m,grad_diff=err))
        del out,theta
assert rss()<450000000
data=dict(tests=tests,peak=rss(),device='cpu',dtype='float64',version=str(torch.__version__),pid=os.getpid())
save('results/torch85.json',data)
print(data)
