# SPDX-License-Identifier: Apache-2.0
from screen import *
def lattice(c,r,shift=7):
    spec=C.CDLL(str(TEMP/'intervals.dll'))
    spec.intervals.argtypes=[C.c_int]+[C.c_void_p]*7+[C.c_int]*3+[C.c_void_p]
    m=524288>>shift
    grid=np.arange(m)*(1<<shift)-262144+(1<<(shift-1))
    reg=np.array(ideal(grid)-1,dtype=np.int32)
    dd=np.array(r['delta'],dtype=np.int64)
    assert len(dd)==33 and r['bias']==0
    table=np.zeros((3,2048),np.int64)
    for i in range(11):table[:,1<<i:2<<i]=table[:,:1<<i]+dd[i::11,None]
    scores=np.full((m,15),1<<60,np.int64)
    spec.intervals(c.n,*arr(c.k,c.q,c.p,c.tar,c.tol,table,reg),shift,r['mode'],33-r['rotations'],scores.ctypes.data)
    return reg,scores

def analyze(c,r,shift):
    mid,s=lattice(c,r,shift)
    t=np.arange(len(mid))
    cand=mid[:,None]+np.arange(-7,8)
    a=np.where(((t[:,None]^cand)&1)==0,s,-(1<<60))
    for target in [0,20_000_000,60_000_000,87_000_000]:
        print('shift',shift,'target',target,'no parity conflicts',np.sum(s.max(axis=1)<target),'with parity conflicts',np.sum(a.max(axis=1)<target),'fixed',np.sum(np.sum(a>=target,axis=1)==1))
    np.savez(TEMP/f'limits{shift}_{r["mode"]}.npz',mid=mid,s=s)
    return mid,s
