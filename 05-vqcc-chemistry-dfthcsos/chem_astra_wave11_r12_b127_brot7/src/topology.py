# SPDX-License-Identifier: Apache-2.0
# Modified for the cold ADMM study. See NOTICE.wave10.
"""Build a common ordered binary chart for all 1,219 rows, from the fitted directions alone."""
from raw import *
from dual import makeY
from evaluate import assignment
import heapq, json
from scipy.linalg import qr
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist

def as_edges(t):
    # Each internal vertex is represented by one of its leaf labels.
    # Choose the representative of the root to be zero.
    def place(node):
        if isinstance(node,(int,np.integer)):
            return int(node),[]
        x,a=place(node[0]);y,b=place(node[1])
        if y==0:x,y,a,b=y,x,b,a
        return x,[(0,x,y)]+[(d+1,i,j) for d,i,j in a+b]
    p,L=place(t)
    assert p==0 and len(L)==n-1
    return np.array([(i,j) for d,i,j in sorted(L,key=lambda row:row[0])],np.int64)

def encode_on(U,E):
    V=U.astype(float).copy()
    a=np.empty(U.shape[:-1]+(n-1,))
    for k in reversed(range(n-1)):
        p,q=E[k]
        x=V[...,p];y=V[...,q]
        a[...,k]=np.arctan2(y,x)
        V[...,p]=np.hypot(x,y)
    return a
def decode_on(q,E,b=7):
    return math.reconstruct_u_vectors(q.reshape(-1,n-1)/(1<<(b-1)),E).reshape(q.shape[:-1]+(n,))
def discrete(U,E,b=7):
    return np.rint(encode_on(U,E)*((1<<(b-1))/np.pi)).astype(np.int64)%(1<<b)

def balanced(ids):
    if len(ids)==1:return ids[0]
    h=len(ids)//2
    return balanced(ids[:h]),balanced(ids[h:])
def comb(ids):
    t=ids[0]
    for v in ids[1:]:t=(t,v)
    return t
def huffman(weights):
    pool=[(v,k,k) for k,v in enumerate(weights)]
    heapq.heapify(pool)
    for k in range(n,2*n-1):
        a,_,i=heapq.heappop(pool)
        b,_,j=heapq.heappop(pool)
        heapq.heappush(pool,(a+b,k,(i,j)))
    return pool[0][2]
def group(U):
    z=list(range(n))
    for x,y,*_ in linkage(pdist(U.T,'euclidean'),'average'):
        z.append((z[int(x)],z[int(y)]))
    return z[-1]
def greedy(U,weight,style,bits=7):
    # Cost of merging two partial branches uses their actual distances
    # to the 7-bit grid. Child norm is exact regardless of the rounded split.
    V=np.abs(U.T.copy())
    wt=weight/weight.sum()
    P=[i for i in range(n)]
    depth=np.zeros(n)
    costs=np.full((n,n),np.inf)
    def fill(i,other):
        if not len(other):return
        x=V[i];y=V[other]
        mass=x**2+y**2
        a=np.arctan2(y,x)*((1<<(bits-1))/np.pi)
        err=((a-np.rint(a))**2*mass)@wt
        mean=mass@wt
        score=err+.015*mean
        if style=='relative':
            score/=np.maximum(mean,.00001)**.72
        if style=='gain':
            score=err-mean/12+.006*mean*(depth[i]+depth[other])
        if style=='anticor':
            score+=.16*(np.minimum(x,y)**2@wt)
        costs[i,other]=score
        costs[other,i]=score
    for i in range(n-1):fill(i,np.arange(i+1,n))
    for k in range(n-1):
        i,j=np.unravel_index(costs.argmin(),costs.shape)
        P[i]=(P[i],P[j]);P[j]=None
        V[i]=np.hypot(V[i],V[j])
        depth[i]=1+max(depth[i],depth[j])
        costs[:,j]=costs[j,:]=np.inf
        fill(i,np.array([j for j in range(n) if P[j]!=None and j!=i],int))
    return P[i]


