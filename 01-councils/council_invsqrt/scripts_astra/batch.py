from root3 import *
def optimality(kw,vs):
    M=len(vs);S=np.zeros((M,6));S[:,1]=1e20
    counts=Counter()
    for x in chunks():
        k,d,z,p,U,y=run(x,counts=counts,**kw)
        n=x<<(2*k)
        m=kw.get('m',6);L=kw.get('L',25);c=kw.get('c',3)
        sh3=36-(9-m)-L-(c-1).bit_length()
        exact=(2**(L+9-m+sh3))*c/np.sqrt(n.astype(float))
        tol=exact/2**24
        for i,(cut,mode,bias,r3,f3) in enumerate(vs):
            u=2*p+center(p,c,L,bias,cut,mode)
            a,r=div(d,m,(c<<L)+u,25-sh3,sh3,f3,r3)
            diff=np.abs(a-exact)
            lag=(tol-diff)*(1<<30)/c*(1<<k)
            S[i,0]+=np.sum(lag<0)
            if np.min(lag)<S[i,1]:S[i,1:3]=lag.min(),x[lag.argmin()]
            if np.max(diff/tol)>S[i,3]:S[i,3:5]=np.max(diff/tol),x[(diff/tol).argmax()]
    print(kw,counts,flush=True)
    for v,z in zip(vs,S):print(v, int(z[0]),round(z[1]), int(z[2]),round(z[3],7),int(z[4]),flush=True)
if __name__=='__main__':
    vs=[(10,3,2,0,0),(11,3,2,0,0),(10,3,2,4,1),(11,3,2,4,1),(0,0,2,0,0)]
    for kw in [dict(f=4,r2=0),dict(f=4,r2=1),dict(m=7,f=4,r2=0)]:
        optimality(kw,vs)