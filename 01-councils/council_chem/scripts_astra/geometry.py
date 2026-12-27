"""Independent measurements on historical end points. No learning, transfer, or output files.
Optional paths after flags add individual reference tables to compare, one at a time."""
from raw import *
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from scipy.linalg import solve_triangular, cholesky
from scipy.optimize import linear_sum_assignment
s=base/'sota_strike'
w10=s/'chem_astra_wave10_cold_brot7_admm/work'
w12=s/'chem_astra_wave12_allgreen_b7_sub220m/work'
b7=s/'chem_astra_wave10_doublecliff_wf_j6'
def decode(q,e,b=7):
    u=reconstruct_u_vectors(q.reshape(-1,75)/(1<<(b-1)),e)
    return u/np.linalg.norm(u,axis=1)[:,None]
def encode(u,e):
    v=u.copy()
    ang=np.empty((len(v),75))
    for k in reversed(range(75)):
        x,y=e[k]
        ang[:,k]=np.arctan2(v[:,y],v[:,x])
        v[:,x]=np.hypot(v[:,x],v[:,y])
    return ang
def rows(v):
    return v[:,i]*v[:,j]*mult
def build(u,w):
    r,b,c=w.shape
    return np.concatenate([wr.T@rows(v) for wr,v in zip(w,u.reshape(r,b,n))])
def loss(Y,M):
    tot=0.
    for a in range(0,len(i),128):
        b=a+128
        r=Y[:,a:b].T@Y-M[a:b]
        tot+=np.sum(r*r)
    return np.sqrt(tot)*1000
def span(u,M):
    # All cross-group coefficients allowed. Orthogonal projection onto span(P)^2.
    G=(u@u.T)**2
    L=cholesky(G,lower=True)
    del G
    P=np.empty((len(u),len(i)))
    for a in range(0,len(u),80):
        P[a:a+80]=rows(u[a:a+80])
    Q=solve_triangular(L,P,lower=True,check_finite=False)
    del P,L
    err=np.einsum('ij,ij->',M,M)
    for a in range(0,len(u),96):
        z=Q[a:a+96]@M@Q.T
        err-=np.sum(z*z)
    return np.sqrt(max(err,0))*1000
def stats(u,w,y,e):
    r,b,c=w.shape
    v=u.copy()
    theta=encode(u,e); av=np.empty_like(u); mu=np.empty(len(u))
    for g in range(r):
        sl=slice(g*b,(g+1)*b)
        a=w[g]@y[g*c:(g+1)*c]
        mu[sl]=np.linalg.norm(a,axis=1)
        av[sl]=np.einsum('kij,kj->ki',unpack(a),v[sl])
    stiff=np.empty_like(theta)
    mass=np.empty_like(theta)
    dep=np.zeros(n,int)
    for p,q in e: dep[q]=dep[p]+1
    for k in reversed(range(75)):
        p,q=e[k];x=v[:,p];z=v[:,q]
        # dP has norm sqrt(2)*incoming. <a,dP>=2*(a u).du
        mass[:,k]=np.hypot(x,z)
        da=2*(x*av[:,q]-z*av[:,p])
        stiff[:,k]=4*(mu*mass[:,k])**2+2*da**2
        av[:,p]=np.cos(theta[:,k])*av[:,p]+np.sin(theta[:,k])*av[:,q]
        v[:,p]=mass[:,k]
    ev=np.linalg.eigvalsh(w.transpose(0,2,1)@w)
    ipr=1/(u**4).sum(axis=1)
    dyn=(np.sum(stiff,axis=1)**2).sum()
    print('depth mean/max leaves',dep.mean(),dep.max(),n-len(set(e[:,0])))
    print('IPR mean,median; W_F; median cond(W); neg slack; mu2',ipr.mean(),np.median(ipr),np.linalg.norm(w),
          np.median((ev[:,-1]/ev[:,0])**.5),.5*np.sum(np.abs(w).sum(1)**2-w.sum(1)**2),mu@mu)
    print('D_mu linearRMS7_mHa ESS_rows exactzero% small% inactive_mass%',(mu**2)@np.sum(mass**2,axis=1)/(mu@mu),
          np.sqrt(stiff.sum()/12)*np.pi/64*1000,stiff.sum()**2/dyn,100*(abs(u)<1e-12).mean(),100*(abs(u)<.01).mean(),100*(mass<1e-12).mean())
    print('stiffness quantiles',np.quantile(np.sqrt(stiff),[.25,.5,.75,.9,.99]))
    return stiff
def evaluate(path,M,A,g0,tree=None,do_span=True):
    print('\n',path.name,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
    with np.load(path) as a:
        w=a['W']; r,b,c=w.shape
        if 'angle_words' in a:
            z=a['H2_I']; e=a['tree_edges'].astype(int);q=a['angle_words']
            assert np.array_equal(q,q.astype(int)) and q.min()>=0 and q.max()<128
            v=decode(q,e)
            u=v[n:]
        else:
            u=a['V'].reshape(-1,n)
            u=u/np.linalg.norm(u,axis=1)[:,None]; z=None
            e=np.load(tree)['tree_edges'].astype(int)
    Y=build(u,w)
    err=loss(Y,M)
    print('shape/e2 mHa',w.shape,err)
    if z is not None:
        s=w.sum(1); o=z-s; ell=np.abs(w).sum(1)
        H=A-unpack(o.ravel()@Y)
        lam,U=np.linalg.eigh(H); L=np.abs(lam).sum()+.25*np.sum((ell+np.abs(z))**2)
        g=g0+np.abs(lam).sum()-lam.sum()+.5*np.sum(o*o)
        rr,cc=linear_sum_assignment(-np.abs(v[:n]@U))
        e1=1000*np.linalg.norm((v[rr].T*lam[cc])@v[rr]-H)
        print('e1 Lambda gap eff',e1,L,g,np.sqrt(g*(2*L-g)))
        print('2Lambda-gap+g0, H+, mix, z',2*L-g+g0,2*np.maximum(lam,0).sum(),.5*np.sum(ell**2-s**2),np.sum(ell*abs(z)+z*s))
    st=stats(u,w,Y,e)
    del Y
    if do_span:
        free=span(u,M)
        print('free projection mHa, in-span rest mHa',free,np.sqrt(max(err*err-free*free,0)))
    if z is None:
        theta=encode(u,e)
        for bits in (7,6):
            unit=np.pi/(1<<(bits-1));qr=np.rint(theta/unit)
            approx=np.sqrt(np.sum((theta-qr*unit)**2*st))*1000
            print('bits,nearest GN, actual',bits,approx,loss(build(decode(qr,e,bits),w),M))
    peak()
if __name__=='__main__':
    data=raw()
    if '--only' not in sys.argv:
        for folder,a,t in [(b7,'b7seed','q7tight-measured'),(w10,'loc2','clean160-best'),(w12,'s13_127_33d1','d13c32joint'),(w12,'s9_127_45d1','')]:
            tree=folder/(t+'.npz') if t else b7/'q7tight-measured.npz'
            evaluate(folder/(a+'.npz'),*data,tree,do_span='--quick' not in sys.argv)
        for p in (b7/'q7tight-measured.npz',w10/'fin45-joint.npz',w10/'clean160-best.npz',w12/'d13c32joint.npz',w12/'best/submission.npz'):
            evaluate(p,*data,do_span='--quick' not in sys.argv)
    for arg in sys.argv[1:]:
        if not arg.startswith('--'): evaluate(Path(arg),*data,do_span='--quick' not in sys.argv)
