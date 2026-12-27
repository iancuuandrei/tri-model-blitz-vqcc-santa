# SPDX-License-Identifier: Apache-2.0
"""Within each group, permute rows and copy weights together. Target LSBs become
parities of the physical address, payable with CNOTs. The independent chemistry
audit always evaluates the resulting physical rows and weights.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
N=76
STEP=np.pi/64
def curvature(u,w,tree):
    gram=(u@u.transpose(0,2,1))**2
    mass=(w*(w@(w.transpose(0,2,1)@gram@w))).sum(2).reshape(-1,1)
    a=np.eye(N)
    sub=np.empty((N-1,N))
    for k in range(N-2,-1,-1):
        i,j=tree[k]; a[i]+=a[j]; sub[k]=a[i]
    return np.maximum(mass*(u.reshape(-1,N)**2@sub.T),0.)
def target(start,n,masks):
    z=np.arange(start,start+n,dtype=np.uint32)[:,None]&np.asarray(masks,np.uint32)
    return (np.bitwise_count(z)&1).astype(np.int8)
def solve_blocks(q,prices,columns,masks,length,base=N):
    n=len(q)
    x=(q[:,columns]&1).astype(np.int8)
    y=target(base,n,masks)
    c=prices[:,columns]
    cost=(c*x).sum(1)
    slope=(1.-2.*x)*c
    A=(cost.reshape(-1,length,1)+slope.reshape(-1,length,len(columns))@y.reshape(-1,length,len(columns)).transpose(0,2,1))
    take=np.empty(n,dtype=int)
    for i,block in enumerate(A):
        _,rev=linear_sum_assignment(block.T)
        take[i*length:(i+1)*length]=i*length+rev
    d=(x[take]!=y)
    return take,d,float((c[take]*d).sum())
def sequence(h):
    tail=np.sort(h,axis=0)[::-1]
    strength=tail[450:].sum(0)+.1*tail[100:].sum(0)
    return np.argsort(strength)
def experiment(path):
    from gauge import gauge
    with np.load(path,allow_pickle=False) as z:
        u,w,tree=z['U'],z['W'],z['tree_edges']
        q=gauge(z['angle_words'],tree)[0][N:]
    h=curvature(u,w,tree)
    order=sequence(h)
    rng=np.random.default_rng(6004)
    for k in (3,5,6,7,8,9,10,12,14,16,18,20,22,24,28,30,32,36):
        options=[]
        for t in range(10):
            m=rng.choice(np.arange(1,min(128,1<<(w.shape[1].bit_length()))),size=k,replace=False)
            perm,d,bill=solve_blocks(q,h,order[:k],m,w.shape[1])
            options.append((bill,d.sum()))
        a=min(options)
        print(k,float(a[0]),int(a[1]),'e2 predicted from 19',float(np.sqrt(19**2+4.e6*a[0]*STEP**2)))
    print('order',order)
if __name__=="__main__":
    import sys
    experiment(sys.argv[1])
