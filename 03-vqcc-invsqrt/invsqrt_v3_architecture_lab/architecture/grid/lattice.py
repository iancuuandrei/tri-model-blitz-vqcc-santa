"""One quotient directly on the integer input grid. Thresholds are at
output digit boundaries. No reconstructed root or fixed multiplier of x.
"""
from model import *
def normalized(x):
    k=(21-(np.frexp(x)[1].astype(np.int64)-1))>>1
    n=x<<(2*k)
    for i,v in enumerate((4194301,1527887,1600561)):
        k[x==i+1]=8;n[x==i+1]=v
    q=np.sqrt(n).astype(np.int64)>>3
    assert np.all((8*q)**2<=n) and np.all(n<(8*q+8)**2)
    d=q*2+1
    return k,q,d,n-16*d*d
def oracle(g,d):
    # Test every comparison through n*(B+p)^2 vs c^2*B^2.
    # Always exact. Python's unbounded integer path is for witnesses.
    from math import isqrt
    return np.array([min(262143,isqrt((16*int(y)*int(y)*(1<<52))//(int(a)+16*int(y)*int(y)))-B)
                     for a,y in zip(g,d)],dtype=np.int64)
def threshold(p,d,method=3,cut=0):
    # Keep a bounded signed numerator (numerically 32 fractional bits).
    # P = B*(c/sqrt(n)-1), c=4d. n <= c^2/(1+P/B)^2.
    # Use a signed residual measured in integer n units.
    h=p*d*d
    value=-(h<<11)
    if method>=2:value+=(3*h*p)>>16
    if method>=3:value-=((h*p>>18)*p)>>22
    if method>=4:
        # Exact correction of the last binary ulp for the rational law.
        # Let u be the degree-3 floor. Compare u against the exact
        # product via terms divided into high and low halves.
        u=value>>32
        cross=p*(2*B+p)
        nh=16*d*d+u
        # (nh*cross)>>52 via signed 26-bit halves.
        hi=nh*(cross>>26)
        lo=nh*(cross&((1<<26)-1))
        z=(u<<26)+hi+(lo>>26)
        eq=(lo&((1<<26)-1))==0
        high=(z>0)|((z==0)&~eq)
        v=((B+p)**2)>>26
        low=((B+p)**2)&((1<<26)-1)
        lowz=z+v+(((lo&((1<<26)-1))+low)>>26)
        loweq=(((lo&((1<<26)-1))+low)&((1<<26)-1))==0
        small=(lowz<0)|((lowz==0)&loweq)
        return u-high.astype(np.int64)+small.astype(np.int64)
    return (value+(cut<<24))>>32

def grid_direct(g,d,method=3,cut=0,trace=False,drop=0):
    p=np.zeros_like(g);t=np.zeros_like(g);r=-g
    history=[]
    for j in range(17,drop-1,-1):
        a=np.where(r>=0,1,-1)
        pn=p+(a<<j)
        tn=threshold(pn,d,method,cut)
        rn=r+tn-t
        if trace:history.append((a,pn,tn,rn,tn-t))
        p,t,r=pn,tn,rn
    P=(p>>drop)-(r<0)
    if trace:return P,r,history
    return P
def downstream(k,q,p,lsb=1,code=(0,1,3),tune=False):
    u=(2*p+lsb)^np.array(code,dtype=np.int64)[np.maximum(0,k-7)]
    if tune:y,v=idle.adjusted(q,u,k)
    else:y,v=main(q,u)
    return u,y,v,observable(y,k)
def sample():
    x=np.arange(1,65537,dtype=np.int64)
    x[512:]=np.random.default_rng(42).integers(513,N+1,len(x)-512)
    k,q,d,g=normalized(x)
    truth=oracle(g,d)
    print('range',truth.min(),truth.max(),truth[:6])
    for m in [2,3,4]:
        P,r,rows=grid_direct(g,d,m,trace=True)
        print(m,np.sum(P!=truth),np.max(abs(P-truth)),r.min(),r.max(),flush=True)
        print('bits',[int(np.maximum(v,-v-1).max()).bit_length()+1 for a,p,t,v,dif in rows])
        target,tol=reference(x)
        u,y,rr,w=downstream(k,q,P)
        err=((w.astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)-target).view(np.int64)
        print('bad',np.sum(np.abs(err)>tol),x[np.abs(err)>tol][:12].tolist(),u.min(),u.max(),y.min(),y.max())
if __name__=='__main__':sample()

