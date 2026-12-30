# SPDX-License-Identifier: Apache-2.0
import guard135,ctypes as ct
assert guard135.k.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(2<<20),ct.c_size_t(180000000),4)
from base135 import *
from snapfix135 import monotone
name='24_63_22'
src='exports/'+name+'_presnap.npz'
with np.load(src) as z:
    q,e,u,w=z['angle_words'],z['tree_edges'],z['U'],z['W']
    o=z['H2_I']-w.sum(1)
raw=Chemistry()
q1,o1,hist=monotone(raw,q,e,u,w,o,np.zeros(75,bool))
assert np.array_equal(q1[N:],q[N:]) and not parity(q1).any()
m,_=co.summary(raw,tensor(u,w),w,o1,decode(q1[:N],e))
dest=export(name+'_bestbase',q1,e,w,o1,'exports')
save('receipts/'+name+'_bestbase.fit.json',dict(source=src,sha256=sha(dest),snaps=hist,metrics=m))
log('resnap',name=name,**m)

