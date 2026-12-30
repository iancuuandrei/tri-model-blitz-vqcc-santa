from v3_model import *
import v3_model as model, ctypes as ct
lib=ct.CDLL(str(ROOT/'v3fast.dll')) if (ROOT/'v3fast.dll').exists() else None
if lib is not None:
    lib.route.restype=None; lib.front.restype=None
def ptr(*xs):return [ct.c_void_p(a.ctypes.data) for a in xs]
def quick_front(F=4):
    if lib is None: return load(F)
    arr=[np.empty(NX,d) for d in ('i1','i4','i4','i4')]
    lib.front(NX,F,*ptr(*arr))
    return arr
def fastwords(k,q,U,save_y=False):
    if lib is None: return words(k,q,U,save_y)
    a=[np.ascontiguousarray(t,dtype=d) for t,d in zip((k,q,U),('i1','i4','i4'))]
    W=np.empty(len(q),'i8');Y=np.empty(len(q),'i4')
    lib.route(len(q),*ptr(*a,W,Y))
    return (W,Y) if save_y else W
def check():
    k,q,D,P=quick_front(4)
    for x,y in zip((k,q,D,P),load(4)):
        ix=np.flatnonzero(x!=y)
        print('front diff',len(ix),ix[:10],x[ix[:10]],y[ix[:10]])
        assert not len(ix)
    j=np.unique(np.r_[np.arange(4096),np.arange(0,NX,301)])
    U=2*P[j]+table(4,5)[P[j]+2**18]-3
    for x,y in zip(words(k[j],q[j],U,True),fastwords(k[j],q[j],U,True)):
        ix=np.flatnonzero(x!=y)
        print('main diff',len(ix),ix[:10],x[ix[:10]],y[ix[:10]])
        assert not len(ix)
    k,q,D,P=quick_front(5)
    np.savez('native5.npz',k=k,q=q,D=D,P=P)
if __name__=='__main__':check()
