# SPDX-License-Identifier: Apache-2.0
"""Condition the five-word cell on the entire current affine system, then
enumerate feasible triples in that cell. Commit just the one selected angle."""
import numpy as np
from functools import lru_cache
import itertools
from locks94 import STEP,Lock
@lru_cache(maxsize=384)
def basis_image(basis):
    # The affine image of the information bits, excluding the intercept.
    a=np.zeros(1<<len(basis),dtype='u2')
    for i,mask in enumerate(basis):
        a[1<<i:2<<i]=a[:1<<i]^mask
    return ((a[:,None]>>np.array([0,3,6,9,12],dtype='u2'))&7).astype('i2')
def affine(lock,a,node):
    T=lock.bank[a>>4];f=lock.forms[a&15][node*5:node*5+5]
    new={};off=0;basis=[]
    for j,z in enumerate(itertools.chain(*f)):
        combination=0
        while z>1:
            b=z.bit_length()
            if b in T:z^=T[b];continue
            if b in new:
                col,code=new[b];z^=col;combination^=code
                continue
            code=1<<len(basis);new[b]=(z,code)
            basis.append(0);combination^=code
            z=0
            break
        off|=z<<j
        while combination:
            i=combination.bit_length()-1;combination^=1<<i;basis[i]|=1<<j
    return off,tuple(basis)
def choose(lock,a,k,theta,h):
    idx=k//5
    if not max(lock.widths[idx:idx+2]):return lock.add(a,k,theta[k]/STEP)
    sl=slice(5*idx,5*idx+5);base=lock.g[a,sl]
    y=theta[sl]/STEP-base
    nearest=np.rint(y).clip(-32,31).astype(int)
    off,basis=affine(lock,a,idx)
    # Test if the five nearest representatives are simultaneously admissible.
    rem=off^sum(int(nearest[j]&7)<<(3*j) for j in range(5))
    for v in basis:
        if rem&(v&-v):rem^=v
    if rem==0:return lock.add(a,k,theta[k]/STEP)
    bins=basis_image(basis)^np.array([(off>>(3*j))&7 for j in range(5)],dtype='i2')
    q=bins+8*np.rint((y-bins)/8).clip(-4,3)
    i=k%5
    # Current diagonal loss on the legal chart. Soft positions retain some
    # latitude as the next solve can move them before the next hard lock.
    cur=h[sl].copy();cur[i]*=1.35
    cost=((q-y)**2)@cur
    t=int(q[cost.argmin(),i])+base[i]
    if t!=nearest[i]+base[i]:lock.nonnearest+=1
    if round(y[i])!=nearest[i]:lock.clips+=1
    return lock.add(a,k,int(t),exact=True)
if __name__=='__main__':
    from locks94 import edgespec
    rng=np.random.default_rng(945)
    for r,seed in [(10,2041),(12,2145),('mix',2145)]:
        f=Lock(edgespec(10,r),False,seed)
        z=(f.g[:16]+rng.uniform(-32.5,31.5,(16,75)))*STEP
        h=rng.uniform(size=z.shape)**3
        for t in rng.permutation(z.size):
            a,k=divmod(int(t),75)
            z[a,k]=STEP*choose(f,a,k,z[a],h[a])
        q=(np.rint(z/STEP).astype(int)%128).astype('u1')
        f.check(q);print(r,f.nonnearest,basis_image.cache_info())

