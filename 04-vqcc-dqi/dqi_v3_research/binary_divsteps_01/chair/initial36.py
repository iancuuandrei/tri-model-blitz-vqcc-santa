# SPDX-License-Identifier: Apache-2.0
from transpose36 import *
a=np.load(LAB/'free_width_arch_06/tmp/tape.npy',mmap_mode='r',allow_pickle=False)
print('SHAPE',a.shape)
S=a[102414:,:70].T.astype(np.int32)
fail,*_=modified()(S,first_test=1)
for j,name in enumerate(fail):
    if name:print('DIAGNOSE',j,name,np.count_nonzero(S[:,j]), S[:6,j].tolist())
print('all zero',np.flatnonzero(~S.any(axis=0)))
print('flag positions',P.build_76_tables()['order'])
