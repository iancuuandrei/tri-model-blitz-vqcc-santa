"""Independent small-matrix checks of the ranked block update, tied derivatives, and anchored FP32."""
from engine import *
def block(U,w,g):
    z,y,e=model(U,w)
    h=y[g].T@y[g]-e
    Q,T=np.linalg.qr(z[g].T)
    H=Q.T@h@Q; d,b=np.linalg.eigh(H);c=w.shape[2]
    W=np.linalg.solve(T,b[:,-c:]*np.sqrt(np.maximum(0,d[-c:])))
    return W,np.sort(d)
def arrow(U,w,g,b,new):
    Z,Y,E=model(U,w)
    H=Y[g].T@Y[g]-E
    ix=np.r_[np.delete(np.arange(B),b),b];Z=Z[g,ix]
    Q=np.linalg.qr(Z[:-1].T)[0]
    D,V=np.linalg.eigh(Q.T@H@Q); A=Q@V
    def form(p):
        r=p-Q@(Q.T@p);v=r/np.linalg.norm(r)
        a=A.T@(H@v);f=np.diag(np.r_[D,v@H@v])
        f[-1,:-1]=a;f[:-1,-1]=a
        return f,np.column_stack([A,v])
    old,_=form(Z[-1]);Z[-1]=new;T,basis=form(new)
    rank=np.linalg.matrix_rank(T-old,tol=1.e-12)
    d,vecs=np.linalg.eigh(T);c=w.shape[2]
    opt=np.linalg.solve(basis.T@Z.T,vecs[:,-c:]*np.sqrt(np.maximum(d[-c:],0)))
    return opt[np.argsort(ix)],d,rank
def outside(Z):
    H=np.linalg.solve(Z@Z.T,Z);pi=Z.T@H
    grad=-4*(H@M@pi@M)@(np.eye(P)-pi)
    return dot(M,M)-dot(M@pi,pi@M),grad
def run():
    data=np.load(HERE/'flat42.npz');u=data['u'];w=data['w']
    T=Tree(u,w);a=T.encode(u);rng=np.random.default_rng(5507)
    Z=pack(u);v=unit(rng.normal(size=(1,Z.size))).reshape(Z.shape)
    f,g=outside(Z);eps=1.e-5
    fd=(outside(Z+eps*v)[0]-outside(Z-eps*v)[0])/(2*eps)
    check=dict(outside=np.sqrt(f)*1000,fd=fd,analytic=dot(v,g),absolute_error=abs(fd-dot(v,g)))
    assert check['absolute_error']<1.e-8 and abs(check['outside']-floor(u))<1.e-6
    mx=spec=0.; ranks=[]
    for row in rng.integers(D,size=12):
        b=a.copy();b[row,0]+=step
        new=T.decode(b)[0]
        for group,idx in zip(order[row]//B,order[row]%B):
            # Other occurrences of the ID must use the proposed row in the common residual.
            ub=u.copy();ww=w.copy()
            z0,y0,e0=model(new,w)
            z0[group,idx]=Z[row]; y0[group]=w[group].T@z0[group]
            # Conditional target for this block can be computed using all-new U.
            A,d,r=arrow(new,ww,group,idx,Z[row])
            # Compare a one-block rollback against direct QR on the same conditional target.
            y=y0.copy();y[group]=0;h=M-y.reshape(-1,P).T@y.reshape(-1,P)
            Q,R0=np.linalg.qr(z0[group].T)
            vals,V=np.linalg.eigh(Q.T@h@Q)
            B0=np.linalg.solve(R0,V[:,-C:]*np.sqrt(np.maximum(vals[-C:],0)))
            mx=max(mx,np.linalg.norm(A@A.T-B0@B0.T));spec=max(spec,np.max(abs(vals-d)));ranks.append(r)
    assert max(ranks)<=2 and mx<1.e-8 and spec<1.e-12
    _,y,e=model(u,w);y=y.reshape(-1,P)
    drift=[]
    for scale0 in (0.,1.e-6,1.e-4,1.e-3):
        dy=scale0*rng.normal(size=y.shape);t=y+dy
        r=t.T@t-M
        y32=t.astype(np.float32)
        direct=y32.T@y32-M.astype(np.float32)
        d=dy.astype(np.float32);x=d.T@(y+.5*dy).astype(np.float32)
        anchored=e.astype(np.float32)+(x+x.T)
        drift.append(dict(sigma=scale0,full_mHa=1000*np.linalg.norm(r),
                          direct_defect_mHa=1000*np.linalg.norm(r-direct),anchored_defect_mHa=1000*np.linalg.norm(r-anchored)))
    out=dict(gradient=check,rank=ranks,max_core=mx,max_spectrum=spec,fp32=drift,peak=peak())
    print(out);save('algebra.json',out)
if __name__=='__main__':run()
