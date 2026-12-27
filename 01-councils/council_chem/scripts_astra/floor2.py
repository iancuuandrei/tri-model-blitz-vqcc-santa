"""How much of the distortion can any choice of coefficients possibly fix? #48 full real data."""
from stream2 import *
def floor(q,baseq,w,e,M):
    u=decode(q[76:],e)
    Y=build(decode(baseq[76:],e),w).reshape(13,32,-1)
    groups=u.reshape(13,127,76)
    wf=np.empty_like(w)
    for g,v in enumerate(groups):
        P=rows(v)
        wf[g]=np.linalg.solve(P@P.T+1e-10*np.eye(127),P@Y[g].T)
    print('full, ridge Y-fit, unconstrained span',loss(build(u,w),M),loss(build(u,wf),M),span(u,M),flush=True)
    peak()
if __name__=='__main__':
    q,e,w,h=get();M,_,_=raw()
    for ep in (.02,.1):
        D=np.vstack([np.zeros((76,75),int),alloc(h,ep)])
        out,c=mux(1727,5,q,e,D,11,False)
        print('stream',ep,c);floor(out,q,w,e,M)
    z,_=measure(len(q),5,11,q,np.vstack([np.full((76,75),1e5),h]),D,e,'actual',13,False)
    print('piggy .1');floor(z,q,w,e,M)
    z=((q+((np.minimum(1<<D,64))//2))&~(np.minimum(1<<D,64)-1))%128
    print('nearest .1');floor(z,q,w,e,M)
