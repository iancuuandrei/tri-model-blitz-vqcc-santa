from design import *
import subprocess,ctypes as ct
from functools import lru_cache
@lru_cache(None)
def kernel():
    dd=HERE/'digits.dll'
    src=HERE/'digits.cpp'
    if not dd.exists() or dd.stat().st_mtime<src.stat().st_mtime:
        subprocess.run(['g++','-O3','-march=native','-std=c++17','-static-libgcc','-static-libstdc++','-shared',str(src),'-o',str(dd)],check=True)
    lib=ct.CDLL(str(dd));fn=lib.go;fn.argtypes=[ct.c_int]+[ct.c_void_p]*5;fn.restype=None
    return fn
def generate(f=5,b=4,q=2,inject=0,extra=1,mode='edge',track=False,code=(1,3),xs=None,detail=False,bit=0,freeze=-20,digits=6,local=False):
    params=np.array([f,b,q,inject,extra,['edge','step','joint'].index(mode),int(track),*code,bit,freeze,digits,int(local)],np.int32)
    n=N if xs is None else len(xs)
    x=None if xs is None else np.ascontiguousarray(xs,dtype=np.int32)
    w=np.empty(n,np.int64);out=np.empty((n,9),np.int32) if detail else None
    wrap=np.zeros(18,np.int32)
    kernel()(n,None if x is None else x.ctypes.data,params.ctypes.data,w.ctypes.data,None if out is None else out.ctypes.data,wrap.ctypes.data)
    return w,wrap,out
@lru_cache(None)
def refs():
    if (HERE/'reference.npy').exists():return np.load(HERE/'reference.npy',mmap_mode='r').view(np.uint64)[0],np.load(HERE/'reference.npy',mmap_mode='r')[1]
    t=np.empty(N,np.uint64);tm=np.empty(N,np.int64)
    for i in range(0,N,65536):
        x=np.arange(i+1,min(i+65536,N)+1,dtype=np.int64)
        tg,to=reference(x)
        t[i:i+len(x)]=tg-(offset(x).astype(np.uint64)<<61)
        tm[i:i+len(x)]=to
    np.save(HERE/'reference.npy',np.stack([t.view(np.int64),tm]))
    return t,tm
def score(w,fast=True):
    t,tm=refs()
    z=((w.astype(np.uint64)<<28)-t).view(np.int64)
    if fast:
        # Find violators of the uncalibrated phase with a small buffer.
        # A negative LP on this subset is only a screen.
        src=(np.abs(z)>tm*0.68)
        src[:255]=True
        ix=np.flatnonzero(src)
        if len(ix)<3300:ix=np.unique(np.r_[ix,np.arange(3300)])
        r=ft.fit(w[ix],z[ix],tm[ix])
        return r
    return ft.fit(w,z,tm)
def test(kw,name=None):
    w,wrap,_=generate(**kw)
    sol=score(w)
    if sol['min_slack']>0:sol=score(w,False)
    print(kw,int(wrap.sum()),sol['plain_failed'],sol['min_slack'],sol['charge'],flush=True)
    ans=dict(kw=kw,wrap=wrap.tolist(),sol=sol,full=sol['min_slack']>0)
    if name:(HERE/(name+'.json')).write_text(json.dumps(ans,indent=2)+'\n')
    return ans
def compare():
    x=np.arange(1,65537,dtype=np.int64)
    x[256:]=np.random.default_rng(42).integers(257,N+1,len(x)-256)
    for kw in [dict(extra=1),dict(extra=1,mode='joint'),dict(extra=1,track=True,inject=-1,b=5,q=3,f=6),dict(extra=0,mode='step')]:
        k,q,D,p,U,y,r,t=run_point(x,kw,code=(0,1,3),parity=2)
        w,wrap,out=generate(xs=x,detail=True,**kw)
        for v,z in zip([k,q,D,U,y,r],out[:,[0,1,2,4,5,6]].T):
            assert np.array_equal(v,z),np.flatnonzero(v!=z)[:4]
        assert np.array_equal(observable(y,k),w)
        assert np.array_equal(wrap,[int(((t>>j)&1).sum()) for j in range(18)])
    print('kernel crosscheck OK',flush=True)
if __name__=='__main__':
    compare()
    out=[]
    for f in (5,6):
        for b,q,inj,tr in [(4,2,0,False),(5,3,-1,True),(4,2,-1,True),(5,2,-1,True),(5,3,0,False)]:
            v=test(dict(f=f,b=b,q=q,inject=inj,track=tr))
            out.append(v);(HERE/'fast.json').write_text(json.dumps(out,indent=2)+'\n')

