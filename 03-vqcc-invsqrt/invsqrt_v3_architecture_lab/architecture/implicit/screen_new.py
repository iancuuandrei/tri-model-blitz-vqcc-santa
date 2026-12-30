from model import *
import ctypes as ct
@lru_cache(None)
def kernel():
    dd=ROOT/'speed.dll'
    src=ROOT/'speed.cpp'
    if not dd.exists() or dd.stat().st_mtime<max(src.stat().st_mtime,(BASE/'digits.cpp').stat().st_mtime):
        subprocess.run(['g++','-O3','-march=native','-std=c++17','-static-libgcc','-static-libstdc++','-shared',str(src),'-o',str(dd)],check=True)
    lib=ct.CDLL(str(dd))
    fn=lib.shifted
    fn.argtypes=[ct.c_int,ct.c_void_p]+[ct.c_int]*5+[ct.c_void_p]*3
    fn.restype=None
    return fn
def generate(l=11,bits=0,qbits=8,fn=0,f=6,xs=None):
    n=N if xs is None else len(xs)
    x=None if xs is None else np.ascontiguousarray(xs,dtype=np.int32)
    w=np.empty(n,np.int64);out=np.empty((n,6),np.int32) if xs is not None else None
    stats=np.zeros(2,np.int32)
    kernel()(n,None if x is None else x.ctypes.data,l,bits,qbits,fn,f,w.ctypes.data,None if out is None else out.ctypes.data,stats.ctypes.data)
    return w,stats,out
def screen(kw):
    x=np.arange(1,16385,dtype=np.int64)
    x[256:]=np.random.default_rng(42).integers(257,N+1,len(x)-256)
    k,n,q,d,g=inputx(x)
    w,stats,y=generate(**kw,xs=x)
    rows=rec(g,d,**kw,trace=True)
    for i,z in enumerate(rows[:6]):
        assert np.array_equal(z,y[:,i]),(i,x[z!=y[:,i]][:5])
    assert np.array_equal(w,finish(x,rows[0],strict=False))
    w,stats,_=generate(**kw)
    sol=fit(w)
    print(kw,stats.tolist(),sol['plain_failed'],sol['min_slack'],sol['charge'],flush=True)
    return dict(kw=kw,outside_envelope=int(stats[0]),invalid=int(stats[1]),sol=sol)
if __name__=='__main__':
    cases=[dict(l=i) for i in [9,10,11,12]]
    cases+=[dict(l=i,bits=b,qbits=q,fn=1) for i in (11,12) for b,q in [(4,2),(5,3),(6,3)]]
    rows=[screen(kw) for kw in cases]
    (ROOT/'screen.json').write_text(json.dumps(rows,indent=2)+'\n')

