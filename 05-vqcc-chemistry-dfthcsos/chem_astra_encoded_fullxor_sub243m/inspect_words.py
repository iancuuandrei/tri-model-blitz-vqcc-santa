# SPDX-License-Identifier: Apache-2.0
from gauges import *
z=dict(np.load('guarded.npz'))
w=z['angle_words'];e=z['tree_edges'];d=deadmask(w,e)
print(w.shape,w.dtype,list(z),w.min(),w.max(),e.T)
np.save('signed.npy',np.ascontiguousarray(sign(w,e),np.int64))
for k in range(15):
 t=w[:,5*k:5*k+5]^(w[:,5*k-5:k*5] if k else 0)
 T=wordcols(t)
 def sh(a):return ' '.join(''.join(f'{(v>>(7*j))&127:02x}' for j in range(5)) for v in a)
 raw=[sum(y<<(15*h) for h,y in enumerate(mixed(x)[:75])) for x in T]
 print(k,len(span(T)),len(span(raw)),d[:,k*5:k*5+5].sum(0),sh(kernel(raw)))
 for i in [3,4,5,6,7,8]:
  n=A//(1<<i);X=t[:n<<i].reshape(n,1<<i,5); X=X^X[:,:1]^X[:1]^X[:1,:1]
  R=wordcols(X[1:,1:].reshape(-1,5))
  r=len(span(R))
  print((i,r),end=' ')
 print()
