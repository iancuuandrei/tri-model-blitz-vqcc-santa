"""Necessary skew realignment rank of a DFTHC fit, measured independently from raw data."""
from raw import *
from scipy.linalg import eigvalsh
M,A,g0=raw()
print('b <= 2 witness M[21,21]',M[1,1])
# K_{pr,qs} = M_{pq,rs} on normalized antisymmetric pairs p>r, q>s.
p,r=np.tril_indices(n,-1)
m=len(p)
idx=np.zeros((n,n),int)
idx[i,j]=idx[j,i]=np.arange(len(i))
K=np.empty((m,m),order='F')
M/=mult[:,None]; M/=mult[None,:]
for t in range(0,m,48):
    u=p[t:t+48,None];v=r[t:t+48,None]
    K[t:t+48]=M[idx[u,p],idx[v,r]]-M[idx[u,r],idx[v,p]]
del M
s=eigvalsh(K,overwrite_a=True,check_finite=False)
a=np.sort(abs(s))[::-1]
tail=np.sqrt(np.cumsum(a[::-1]**2)[::-1])
rank=np.count_nonzero(tail>.02)
print('eig_min max |min|, rank, tail around boundary',s.min(),s.max(),a[-1],rank,tail[rank-1:rank+1])
peak()
