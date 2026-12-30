"""Calibrate the entire integer map. Numeric stages only until gates are emitted."""
from lattice import *
from front_cache import catalogue
sys.path.insert(0,str(A/'paircost'))
import pairroute

def route(p,k,q,lsb=1):
    u=(2*p+lsb)^np.array([0,1,3],np.int64)[np.maximum(0,k-7)]
    y,r=main(q,u)
    code=(r^(y>>7)^(y>>6)^(q>>5)^(q>>1)^(((y>>6)^(y>>5))&(q^(q>>1))))&1
    assert np.array_equal(code,u&1)
    return u,y,r,pairroute.observable(y,k)

def phase(fn,cache=True):
    db=catalogue()
    w=np.empty(N,np.int64);err=np.empty(N,np.int64);tol=np.empty(N,np.int64)
    failures=0;worst=0;maxu=0
    for x in batches():
        ix=slice(int(x[0]-1),int(x[-1]))
        k,q,d,g=normalized(x)
        p=fn(x,k,q,d,g)
        u,y,r,word=route(p,k,q)
        failures+=int(np.sum((y<1<<25)|(y>=1<<26)|(u<-(1<<19))|(u>=1<<19)))
        maxu=max(maxu,int(np.abs(u).max()))
        w[ix]=word
        err[ix]=((word.astype(np.uint64)<<28)-db['target'][ix]).view(np.int64)
        tol[ix]=db['tol'][ix]
    z=fit(w,err,tol)
    z.update(inputs=N,range_errors=failures,max_abs_U=maxu,observables_sha256=hashlib.sha256(w.astype('<i8').tobytes()).hexdigest())
    print({k:v for k,v in z.items() if k!='delta'},flush=True)
    return z

if __name__=='__main__':
    for m in (3,4):
        print('method',m,flush=True)
        s=phase(lambda x,k,q,d,g:grid_direct(g,d,m))
        save('phase'+str(m)+'.json',s)

