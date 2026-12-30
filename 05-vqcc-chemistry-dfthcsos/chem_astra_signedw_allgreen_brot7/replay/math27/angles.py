# SPDX-License-Identifier: Apache-2.0
"""A complete balanced 76-leaf Givens tree, in breadth-first order."""
from raw import *
def tree():
    # 64 subtrees at level 6. Twelve have two leaves, the others one.
    ids=[0,2,4,6,8,10,12,14,16,18,20,22]
    order=ids+[k for k in range(64) if k not in ids]
    starts=np.cumsum([0]+[1+int(k in ids) for k in range(64)])
    edges=[]
    for depth in range(6):
        stride=64>>depth
        for k in range(0,64,stride):
            edges.append([starts[k],starts[k+stride//2]])
    for k in ids:edges.append([starts[k],starts[k]+1])
    leaves=[starts[k]+j for k in order for j in range(1+int(k in ids))]
    return np.array(edges),np.argsort(leaves),np.asarray(order)
edges,leaves,perm=tree()
def encode(u):
    v=u.astype(float).copy()
    a=np.empty((*u.shape[:-1],n-1))
    for k,(p,q) in reversed(list(enumerate(edges))):
        x,y=v[...,p],v[...,q]
        a[...,k]=np.arctan2(y,x)
        v[...,p]=np.hypot(x,y)
    return a
def decode(a):
    return math.reconstruct_u_vectors(a.reshape(-1,n-1)/np.pi,edges).reshape(*a.shape[:-1],n)
def words(a,b):
    return np.rint(a*(2**(b-1)/np.pi)).astype(np.int64)%(2**b)
def from_words(z,b):
    return math.reconstruct_u_vectors(z.reshape(-1,n-1)/2**(b-1),edges).reshape(*z.shape[:-1],n)
