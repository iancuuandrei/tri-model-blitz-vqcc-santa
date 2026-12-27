# SPDX-License-Identifier: Apache-2.0
"""Gauss-Newton row leverage pruning with mixed continuous/discrete refits."""
from rescue import *
def prune(src,name,B=145,free=32,steps=2800):
    data=np.load(src+'.npz')
    b=int(data['bits'])
    a=data['angle_words']
    w=gpu(data['w'])
    R,B0,C=w.shape
    u=gpu(from_words(a,b))
    F=Fit(np.load('reference.npz')['v'],w.shape)
    z,y=F.forward(u,w)
    yy=y.view(R,C,-1)
    gram=yy@yy.mT
    # Greedy exact least-squares redistribution of the removed row.
    idx=t.arange(B0,device=device).expand(R,B0)
    for k in range(B0-B):
        P=t.linalg.inv(z@z.mT+1e-5*t.eye(B0-k,device=device))
        score=((w@gram*w).sum(-1)+.0001*w.square().sum(-1))/P.diagonal(dim1=1,dim2=2)
        order=score.argsort(1,descending=True)
        def reorder(m):return m[t.arange(R,device=device)[:,None],order]
        P=reorder(P).gather(2,order[:,None,:].expand_as(P))
        w=reorder(w)
        w=w[:,:-1]-P[:,:-1,-1:]*w[:,-1:]/P[:,-1:,-1:]
        idx=reorder(idx)[:,:-1]
        z=reorder(z)[:,:-1]
    aa=a[np.arange(R)[:,None],cpu(idx)]
    np.savez(name+'_init.npz',w=cpu(w),angle_words=aa,bits=b)
    local(name+'_init',name,first=B-free,steps=steps,switches=16)
if __name__=='__main__':
    prune('r8','trim145',145,42)
    prune('r8','trim143',143,28)
