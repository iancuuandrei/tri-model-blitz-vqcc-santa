"""Full-FeMoCo mask 1856 ablation. Cold-derived starts only. Cost-law audit with held-out B."""
from geometry import *
from quot2 import chart
def beam(v,e):
    # On a strictly binary split with unconstrained integer phase, each subtree can
    # maximize absolute dot independently. Retain the winning adjacent grid phase.
    x=v.copy()
    th=np.zeros((len(v),75),int)
    for k in reversed(range(75)):
        a,b=e[k]
        phase=np.rint(np.arctan2(x[:,b],x[:,a])*64/np.pi)
        t=phase*np.pi/64
        x[:,a]=x[:,a]*np.cos(t)+x[:,b]*np.sin(t)
        th[:,k]=phase.astype(int)%128
    return th
def law(M):
    rows1=[]
    for p in sorted(w12.glob('s*_*d1.npz')):
        a=np.load(p)
        if 'V' not in a:continue
        w=a['W'];R,B,C=w.shape
        u=a['V'].reshape(-1,n);u/=np.linalg.norm(u,axis=1)[:,None]
        e=loss(build(u,w),M)
        print(p.name,e,abs(e-float(a['err2'])*1000),flush=True)
        if R*C>=400 and (R,B)!=(15,127):rows1.append([R,B,C,e])
        if (R,B)==(15,127):holdout=e
    r,b,c,y=np.array(rows1).T
    X=np.log(r*b*b);Y=np.log(y);h,d=np.polyfit(X,Y,1);mean=np.mean(X+Y)
    rms=lambda a:float(np.mean(a*a)**.5)
    print('law',len(y),np.exp(mean),h,d,rms(X+Y-mean),rms(h*X+d-Y))
    print('15x127x28 out of fit actual, simple and free-exponent predictions',holdout,np.exp(mean)/(15*127**2),np.exp(d+h*np.log(15*127**2)))
    for group in (b,r):
        pred=np.zeros_like(Y)
        for t in np.unique(group):
            ii=group!=t
            a,z=np.polyfit(X[ii],Y[ii],1)
            pred[~ii]=a*X[~ii]+z
        print('holdout log rms maxrel',rms(pred-Y),abs(np.exp(pred-Y)-1).max())
    for r1,b1 in [(36,31),(10,127),(13,127),(26,127),(8,127),(7,111),(9,95),(7,135)]:
        print('predict',r1,b1,np.exp(mean)/(r1*b1**2),np.exp(d+h*np.log(r1*b1**2)))
def tied(M):
    # Match the 703 pairs within their prescribed group intersections. Keep all private rows.
    q=chart(13,(1856,))[76:].reshape(13,127)-76
    z=np.load(w12/'s13_127_33d1.npz');V=z['V'];W=z['W']
    V=V/np.linalg.norm(V,axis=-1,keepdims=True)
    e=np.load(w12/'d13beam.npz')['tree_edges'].astype(int)
    # Truncate copies at fixed continuous directions by SVD of Y_r, native 32-copy model.
    w=np.stack([a@np.linalg.eigh((a.T@rows(v))@(rows(v).T@a))[1][:,1:] for a,v in zip(W,V)])
    y=build(V,w).reshape(13,32,-1)
    print('unshared 13/32 trimmed',loss(y.reshape(-1,len(i)),M))
    mu=np.linalg.norm(w@y,axis=-1)**2
    perm=np.full_like(q,-1)
    pairs=[]
    for g in range(13):
        for h in range(g):
            keys,ig,ih=np.intersect1d(q[g],q[h],return_indices=True)
            if len(keys):pairs.append((len(keys),g,h,ig,ih))
    corr=[]
    for count,g,h,ig,ih in sorted(pairs,key=lambda x:x[0],reverse=True):
        a,b=(np.setdiff1d(np.arange(127),perm[j]) for j in (g,h))
        s=V[g,a]@V[h,b].T
        m=mu[g,a,None];p=mu[h,b][None,:]
        cost=(1-s*s)*m*p/(m+p)
        # Exact cardinality assignment via dummy vertices.
        C=np.zeros((len(a)+len(b)-count,)*2)
        C[:len(a),:len(b)]=cost;C[len(a):,len(b):]=1e6
        I,J=linear_sum_assignment(C)
        keep=(I<len(a))&(J<len(b))
        assert keep.sum()==count
        perm[g,ig]=a[I[keep]];perm[h,ih]=b[J[keep]]
        corr.extend(np.abs(s[I[keep],J[keep]]).tolist())
    for g in range(13):
        perm[g,perm[g]<0]=np.setdiff1d(np.arange(127),perm[g])
    assert np.all(np.sort(perm,axis=1)==np.arange(127))
    print('prescribed pairs',len(corr),'median overlap',np.median(corr))
    ix=np.arange(13)[:,None],perm
    V=V[ix];w=w[ix];mu=mu[ix]
    U=np.zeros((948,n))
    for g in range(13):
        v=V[g];j0=q[g]
        mark=np.sum(U[j0]*v,axis=1)<0
        U[j0]+=mu[g,:,None]*np.where(mark[:,None],-v,v)
    U/=np.linalg.norm(U,axis=1)[:,None]
    def reweight(X):
        return np.stack([np.linalg.solve(P@P.T+1e-8*np.eye(127),P@Y.T) for P,Y in zip(map(rows,X[q]),y)])
    nearest=np.rint(encode(U,e)*64/np.pi).astype(int)%128
    qbeam=beam(U,e)
    T=decode(qbeam,e);Z=decode(nearest,e)
    assert np.min(np.sum(U*(T-Z),axis=1))>-1e-12
    print('words changed',np.sum(nearest!=qbeam),'mean 1-dot near and beam',np.mean(1-np.sum(U*Z,axis=1)),np.mean(1-np.sum(U*T,axis=1)))
    for mode,X in [('continuous',U),('nearest',Z),('beam',T)]:
        weight=reweight(X)
        Y=build(X[q],weight).reshape(13,32,-1)
        print(mode,'full e2 frozen/refit, out',loss(build(X[q],w),M),loss(Y.reshape(-1,len(i)),M),span(X,M),flush=True)
        if mode=='continuous':
            # shared Hessian trace including cross terms
            total=np.zeros((948,len(i)));solo=np.zeros(948)
            for g in range(13):
                a=weight[g]@Y[g]
                total[q[g]]+=a;solo[q[g]]+=np.sum(a*a,axis=-1)
            double=np.bincount(q.ravel())==2
            ratio=(np.sum(total**2,axis=1)/solo)[double]
            print('cross sensitivity ratio',np.quantile(ratio,[0,.1,.5,.9,1]))
            del total
    peak()
if __name__=='__main__':
    M,A,g0=raw()
    law(M);tied(M)
