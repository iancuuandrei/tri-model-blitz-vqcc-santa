# Astra 101. Adapted for variable shape and physical tail banks. See NOTICE.
# SPDX-License-Identifier: Apache-2.0
"""Make the same #83 refined tree on a new continuous state with one CPU worker only."""
import os,sys,json,heapq
from working_set import limit_rss
limit_rss(1038)
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
from physics import np,HERE,unit,tensor,N,layout,digest,savejson
from geometry import skew_tree
from trees import improved
import states

def carrier(u,w,tie):
    y=tensor(u,w,tie)
    a=np.zeros((len(u),y.shape[1]))
    for idx,ww,yy in zip(tie,w,y.reshape(len(w),-1,y.shape[1])):
        a[idx]+=ww@yy
    return a

def hierarchy(u,w,tie):
    """Huffman minimizes summed path length under measured orbital response.
    Balanced cuts use normalized co-occurrence of orbital amplitudes.
    """
    a = carrier(u,w,tie)
    response = np.einsum("ij,ij->i",a,a)
    weight = response@(u*u)
    pool = [(weight[i],i,i) for i in range(N)]
    heapq.heapify(pool)
    for k in range(N,2*N-1):
        m,_,i = heapq.heappop(pool)
        n,_,j = heapq.heappop(pool)
        heapq.heappush(pool,(m+n,k,(i,j)))
    profile = unit((u**2*np.sqrt(response[:,None])).T)
    affinity = profile@profile.T
    def cut(ids):
        if len(ids)==1:
            return int(ids[0])
        mat = affinity[np.ix_(ids,ids)]
        eigen = np.linalg.eigh(np.diag(mat.sum(1))-mat)[1][:,1]
        ids = ids[np.argsort(eigen,kind="stable")]
        middle = len(ids)//2
        return cut(ids[:middle]),cut(ids[middle:])
    def edges(node):
        pairs = []
        def place(x,depth):
            if isinstance(x,int):
                return x
            i,j = sorted([place(y,depth+1) for y in x])
            pairs.append((depth,i,j))
            return i
        assert place(node,0)==0
        return np.asarray([p[1:] for p in sorted(pairs)],dtype="<i8")
    return edges(pool[0][2]),edges(cut(np.arange(N)))



