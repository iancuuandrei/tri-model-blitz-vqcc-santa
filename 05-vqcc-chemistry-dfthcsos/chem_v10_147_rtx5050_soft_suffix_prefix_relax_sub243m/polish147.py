# SPDX-License-Identifier: Apache-2.0
"""Exact change of basis inside each copy space. Penalize the smoothed column 1-norm."""
import guard140
from common import *
from scipy.optimize import minimize
from table import audit
import recover as re
import coupled as co
def polish(w,o,n=160):
    X=np.concatenate([w,(w.sum(1)+o)[:,None]],axis=1)
    orig=X.copy()
    eye=np.eye(w.shape[-1])
    tr=lambda y:y.swapaxes(1,2)
    for eps in [3e-5,4e-6,5e-7,5e-8,5e-9,1e-10]:
        def fg(a,output=False):
            A=a.reshape(len(X),len(eye),len(eye));S=A-tr(A)
            B=np.linalg.inv(eye-S)
            Q=2*B-eye
            Z=X@Q
            if output:return Z
            absz=np.hypot(Z,eps); L=absz.sum(1,keepdims=True)
            grad=tr(B)@(tr(X)@(L*Z/absz))@tr(B)
            return .25*(L**2).sum(),(grad-tr(grad)).ravel()
        sol=minimize(fg,np.zeros(len(X)*eye.size),method='L-BFGS-B',jac=True,options=dict(ftol=5e-16,gtol=1.e-11,maxiter=n,maxcor=14,maxls=40))
        Y=fg(sol.x,True)
        take=(abs(Y).sum(1)**2).sum(1)<(abs(X).sum(1)**2).sum(1)
        X[take]=Y[take]
        print('basis',eps,sol.nit,.25*(abs(X).sum(1)**2).sum(),flush=True)
    assert np.abs(X@tr(X)-orig@tr(orig)).max()<1.e-11
    return X[:,:-1],X[:,-1]-X[:,:-1].sum(1)
def go(src,name):
    z=dict(np.load(src));w=z['W'];o=z['H2_I']-w.sum(1);q=z['angle_words'];e=z['tree_edges'];r=audit(q)
    def write(k,w,o):
        dst=ROOT/'exports'/(name+'_'+str(k)+'.npz')
        np.savez(dst,**dict(z,W=w,H2_I=o+w.sum(1)))
        assert np.array_equal(np.load(dst)['angle_words'],q) and audit(q)==r
        print(dst.name,re.screen(re.rawmodel(e),q,e,w,o),guard140.peak_rss_bytes(),flush=True)
    w,o=polish(w,o)
    write('basis',w,o)
    raw=re.rawmodel(e)
    for i,eta in enumerate((5.e-6,2.e-6,9.e-7,3.e-7,1.e-7)):
        w,o,st=co.fit(raw,q,w,o,135,12.,eta,.019955)
        write(i,w,o)
        if i==2 or i==4:write(str(i)+'rot',*polish(w,o,100))
if __name__=='__main__':go(*sys.argv[1:])
