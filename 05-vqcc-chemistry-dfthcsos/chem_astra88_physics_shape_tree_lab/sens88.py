# SPDX-License-Identifier: Apache-2.0
"""Differentiate the scalar Frobenius error as well as the tensor Jacobian.
Validate selected entries by independent central differences of rank-two
updates with exact correlations, without allocating a dense Hessian."""
from two88 import *
def checkcase(c):
    u,w,o,e,Z,h,v=trialset(c)
    M=target()
    y=tensor(u,w)
    res=y.T@y
    res-=M
    norm=np.linalg.norm(res)
    del M
    G=2*w@(y@res).reshape(11,c,D)
    gu=np.empty_like(u)
    for i,chunk in enumerate(G):
        g=np.empty((127,N,N))
        g[:,ii,jj]=g[:,jj,ii]=chunk/fac
        sl=slice(127*i,127*(i+1))
        gu[sl]=2*(g@u[sl,:,None])[:,:,0]/norm
    del g,G
    samples=[];scalars=[]
    rng=np.random.default_rng(2026)
    for path in sorted(Path('trees').glob('*.npy')):
        name=path.stem;t=np.load(path)
        fr=One(np.eye(76),t,7)
        th=chart(u,t)
        x,amp,co,si=fr.fw(th)
        grad=fr.reverse(gu.copy(),amp,co,si)
        assert np.max(abs(x-u))<1e-14
        J=price(u,w,t)
        assert np.max(abs(np.load(f'trees/{name}_{c}_sens.npz')['S2']**2-J))<1.e-10
        assert np.all(grad**2<=J+1.e-10)
        for k in range(75):
            scalars.append(dict(C=c,chart=name,edge=k,scalar_gradient_l2=np.linalg.norm(grad[:,k]),scalar_shared_derivative=grad[:,k].sum(),tensor_jacobian_norm=np.sqrt(J[:,k].sum())))
        if name not in [read('winners.json')['stiff'],read('winners.json')['low'],'tree79']:continue
        for k in (0,12,22,44,70):
            j=np.argsort(J[:,k])[-int(rng.integers(1,12))]
            a,b=divmod(j,127)
            carrier=w[a,b]@y[a*c:(a+1)*c]
            coeff=w[a,b]@w[a,b]
            d0=pack(u[j:j+1])[0]
            dr=np.zeros((2,75));eps=1.e-6;dr[:,k]=[-eps,eps]
            pair=pack(dm.reconstruct_u_vectors((th[j]+dr)/np.pi,t))-d0
            deltap=pair[1]-pair[0];mid=carrier+coeff*.5*(pair[0]+pair[1])
            jac=np.sqrt(2*(np.dot(mid,mid)*np.dot(deltap,deltap)+np.dot(mid,deltap)**2))/(2*eps)
            p=pair@res
            val=np.sqrt(norm**2+4*(p@carrier)+2*coeff*(p*pair).sum(1)+2*((pair**2).sum(1)*np.sum((carrier+.5*coeff*pair)**2,axis=1)+np.sum(pair*(carrier+.5*coeff*pair),axis=1)**2))
            scalar=(val[1]-val[0])/(2*eps)
            samples.append(dict(c=c,tree=name,edge=k,row=int(j),analytic=np.sqrt(J[j,k]),numeric=jac,scalar=grad[j,k],scalar_fd=scalar))
    print(c,'scalar',max(abs(d['scalar']-d['scalar_fd']) for d in samples),'tensor',max(abs(d['analytic']-d['numeric']) for d in samples),flush=True)
    return samples,scalars
if __name__=='__main__':
    a,b=checkcase(42);c,d=checkcase(37)
    rows('gradient_checks.csv',a+c);rows('scalar_edge_sensitivity.csv',b+d)
    assert max(abs(p['analytic']-p['numeric']) for p in a+c)<1e-8
    assert max(abs(p['scalar']-p['scalar_fd']) for p in a+c)<1e-8
