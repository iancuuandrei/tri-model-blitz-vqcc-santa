# SPDX-License-Identifier: Apache-2.0
"""All numerical starts use the eigenpairs derived by raw.py."""
from fit import *
t.backends.cuda.matmul.allow_tf32=False
def initialize(f,r,b,c,rngseed):
    # Seed with a balanced assignment of diagonal orbitals, then add
    # local perturbations and solve a ridge problem against the spectral roots.
    if b>=n:
        return seed(f,r,b,c,rngseed)
    rng=np.random.default_rng(rngseed)
    p,d=f['p'][:,:r*c],f['d'][:r*c]
    g=f['v']
    strength=np.maximum(unpack(g.diagonal()),0)**.5
    np.fill_diagonal(strength,0)
    ix=rng.permutation(n)[np.arange(b*r)%n].reshape(r,b)
    u=np.eye(n)[ix]
    u+=rng.normal(size=u.shape)*(.48*(u@strength)+.0001)
    u/=np.linalg.norm(u,axis=-1,keepdims=True)
    z=u[:,:,i]*u[:,:,j]*fac
    Y=(p*np.sqrt(d)).T.reshape(c,r,-1).transpose(1,2,0)
    w=np.linalg.solve(z@z.transpose(0,2,1)+.003*np.eye(b),z@Y)
    return u,w
def run(r,b,c,steps,s,tag='',start=None):
    f=np.load('reference.npz')
    out=tag+f'r{r}b{b}c{c}'
    print('training',out,s,steps,flush=True)
    if start is None:u,w=initialize(f,r,b,c,s)
    else:
        z=np.load(start+'.npz');u,w=z['u'],z['w']
    F=Fit(f['v'],w.shape)
    x=asvec(gpu(u),gpu(w))
    x=train(F,x,steps=steps,hist=10,eps=.001,report=1000,callback=lambda v,k:save(F,v,out))
    u,w=F.split(x)
    u=cpu(norm(u)).astype(float);w=cpu(w).astype(float)
    Y=(w.transpose(0,2,1)@(u[:,:,i]*u[:,:,j]*fac)).reshape(r*c,-1)
    print(out,'FP64',np.linalg.norm(Y.T@Y-f['v']),'GPU peak',t.cuda.max_memory_allocated(),flush=True)
if __name__=='__main__':
    print(t.__version__,t.cuda.get_device_name(),flush=True)
    for r,b,c in [(15,63,26),(10,94,38),(12,79,32),(30,31,13),(16,59,24)]:
        run(r,b,c,4000,999+r)

