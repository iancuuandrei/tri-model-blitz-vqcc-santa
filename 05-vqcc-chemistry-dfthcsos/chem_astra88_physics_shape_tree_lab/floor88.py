# SPDX-License-Identifier: Apache-2.0
"""Dual lower bounds for the physical normalization with unrestricted offsets."""
from two88 import *
from atlas88 import FLOOR
def pos(H):return float(np.linalg.eigvalsh(H).clip(0).sum())
def bound(x):return np.sqrt(FLOOR*(-g0+2*x))
def dual(H,radius):
    ev=np.linalg.eigvalsh(H)
    def score(y):
        norm=np.sqrt(.5*(N*y@y+y.sum()**2))
        return -(ev@y-radius*norm),-ev+radius*(N*y+y.sum())/(2*max(norm,1e-22))
    if radius==0:return pos(H),np.array(ev>0,dtype=float)
    y=minimize(score,np.array(ev>0,dtype=float),method='L-BFGS-B',bounds=[(0.,1.)]*N,jac=True,options=dict(ftol=1.e-15,gtol=1.e-12,maxiter=300)).x
    y=np.clip(y,0.,1.)
    return max(0.,-score(y)[0]),y
def main():
    eye=(ii==jj)*1.
    H=h0()+unpack(target()@eye)
    z=dict(g0=g0,bare=bound(0),H_eig=np.linalg.eigvalsh(H),at_radius={},fixed={})
    for r in [.0,.010,.015,.018,.019,.02]:
        v,y=dual(H,r)
        z['at_radius'][str(r)]=dict(pos_lower=v,lambda_lower=bound(v),certificate=y)
    for path in [base(37),base(42),f10()]:
        t,q,w,o=from_archive(path);x=decode(q[N:],t)
        Y=tensor(x,w)
        s=w.sum(1)
        H=h0()+unpack(s.ravel()@Y)
        p=pos(H)
        tax=.25*(np.sum(np.sum(abs(w),axis=1)**2)-np.sum(s*s))
        h=h0()-unpack(o.ravel()@Y)
        ev=np.linalg.eigvalsh(h);g=g0+np.sum(abs(ev)-ev)+.5*np.vdot(o,o)
        L=abs(ev).sum()+dm.lambda_h2(w,o)
        lam=np.sqrt(g*(2*L-g))
        floor=bound(p)
        wfloor=bound(p+tax)
        assert lam+1e-9>=wfloor and wfloor>=floor-1e-9
        z['fixed'][path.name]=dict(measured=lam,positive_at_minus_trace=p,weight_tax=tax,gram_floor=floor,weight_floor=wfloor,gram_room=lam-floor,weight_room=lam-wfloor)
    dump('normalization_bounds.json',z)
    print('lambda lower',z['at_radius']['0.02']['lambda_lower'],'fixed',z['fixed'],flush=True)
if __name__=='__main__':main()
