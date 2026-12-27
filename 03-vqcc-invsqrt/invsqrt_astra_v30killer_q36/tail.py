# SPDX-License-Identifier: Apache-2.0
from screen import *
from router import observable
from survey import exact
ext=C.CDLL(str(TEMP/'tail.dll'))
ext.prepare.argtypes=[C.c_int]+[C.c_void_p]*3
ext.divs.argtypes=[C.c_int]+[C.c_void_p]*4+[C.c_int]*3
def test():
    t=Chart('root');p0=t.p.copy()
    a=np.empty_like(t.p);D=np.empty_like(t.p)
    ext.prepare(t.n,*arr(t.k,t.q,a))
    def go(m1,m2,nf):
        ext.divs(t.n,*arr(a,t.q,t.p,D),m1,m2,nf)
    go(0,0,0)
    bad=np.flatnonzero(p0!=t.p)
    print('model mismatch',len(bad),[(int(i+1),int(p0[i]),int(t.p[i])) for i in bad[:12]],flush=True)
    assert not len(bad)
    end=1<<20
    for H in [exact(5,-2,14),exact(4,-4,13)]:
        def score(m1,m2,nf):
            go(m1,m2,nf)
            t.raw=t.p[:255].copy()
            t.prepare(H,(0,1,3,2),4)
            if t.wrap:return -999999999
            t.w[:end]=observable(t.w[:end]>>t.k[:end],t.k[:end])
            t.error=((t.w.astype(np.uint64)<<28)-t.tar).view(np.int64)
            try:
                res,ix=t.lp()
                print('trial',m1,m2,nf,int(res['bound']),flush=True)
                return int(res['bound'])
            except (RuntimeError,AssertionError):return -999999999
        score(0,0,0)
        for mask in [127,0,31,96]:
            score(-1,mask,1)
        m1=m2=0
        for bit in (9,8,7,6,5,4,0,1,2,3):
            new=m1+(1<<bit)
            if score(new,m2,0)>12000000:m1=new
        go(m1,0,0)
        for bit in (6,5,4,3,2,0,1):
            new=m2+(1<<bit)
            if score(-1,new,0)>12000000:m2=new
        print('picked',m1,m2,flush=True)
if __name__=='__main__':test()

