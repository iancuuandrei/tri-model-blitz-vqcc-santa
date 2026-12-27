# SPDX-License-Identifier: Apache-2.0
"""Independent full-domain arithmetic ablations and HiGHS separation."""
from screen import *
from numeric import M
from folded import correction
from router import observable
from angles import WITNESS
dll=C.CDLL(str(TEMP/'explore.dll'))
dll.variant.argtypes=[C.c_int]+[C.c_void_p]*7+[C.c_int,C.c_void_p]
def init():
    t=Chart('root')
    path=TEMP/'res11.npy'
    if not path.exists():
        rem=np.empty(N,np.int16)
        for i in range(0,N,65536):
            x=np.arange(i+1,min(i+65536,N)+1,dtype=np.int64)
            k,n,q,dr=M.norm_root(x)
            s,r=M.div1(q,dr)
            D=M.div2_dividend(s,k*0)
            z,V=M.div2(q,D,11)
            rem[i:i+len(x)]=V+(z[11]^(q&1))
        np.save(path,rem)
    t.rem=np.load(path)
    t.rawp=t.p.copy()
    t.mode=4
    t.prepare(correction(),(0,1,3,2),4)
    for i in range(0,1048576,65536):
        ix=slice(i,i+65536)
        t.w[ix]=observable(t.w[ix]>>t.k[ix],t.k[ix])
    old=t.w.copy()
    setword(t)
    assert np.array_equal(old,t.w),np.c_[old,t.w][old!=t.w][:8]
    return t
def setword(t,opts=None,h=None,codes=(0,1,3,2),mode=0):
    opts=np.array(opts if opts is not None else [0]*14,np.int32)
    h=np.ascontiguousarray(h if h is not None else correction(),dtype=np.int32)
    c=np.array(codes,dtype=np.int32)
    t.codes=tuple(map(int,codes))
    t.wrap=dll.variant(t.n,*arr(t.k,t.q,t.rawp,t.rem,h,opts,c),mode,t.w.ctypes.data)
    t.error=((t.w.astype(np.uint64)<<28)-t.tar).view(np.int64)
def test(t,opts=None,**kwargs):
    setword(t,opts,**kwargs)
    if t.wrap:return dict(rejected=True,wrap=t.wrap)
    r,ix=t.lp(seed=np.array(WITNESS)-1)
    if not r['rejected']:
        f,ix=t.lp(mask=0,seed=ix)
        if not f['rejected']:r=f
    return brief(r)
if __name__=='__main__':
    t=init()
    print('base',test(t),flush=True)
    for i in [6,5,4,3,2,1,0,11,10,9,13,12]:
        for code in ([3,5,1,2,9,4,6,7,8,10,11,13,15,12,14,16] if i<7 else [3,5,1,2,9,4,6,7,8,10,11,13,15,12,14,16,17,18,19,21,23,25,27,29,31]):
            o=[0]*14;o[i]=code
            r=test(t,o)
            print('change',i,code,json.dumps(r),flush=True)

