# SPDX-License-Identifier: Apache-2.0
"""Shift the gap with a factored rescaling and compensate the one-body Hamiltonian.
No tolerance or special-value modifications. The reference stays fixed.
"""
from metrics import *
from scipy.optimize import minimize
def run(path,bro):
    z=dict(np.load(path+'.npz'))
    report=diagnose(z,bro)
    v,u=unpack_words(z,bro)
    w=z['W'];o=z['H2_I']-w.sum(1)
    r,b,c=w.shape
    f=np.load('reference.npz')
    V=f['v']
    X=buildX(u,w);F=X.T@X-V
    E=report['E_gap']
    # Select a vector of nonnegative increments to group Gram tensors.
    # Add a second basis per group for the Gram direction coupled to o.
    x=X.reshape(r,c,-1)
    p=o/np.linalg.norm(o,axis=1,keepdims=True)
    t=(p[:,None]@x)
    matrices=[x[i] for i in range(r)]+[t[i] for i in range(r)]
    M=np.array([[np.linalg.norm(a@b.T)**2 for b in matrices] for a in matrices])
    L=np.array([np.sum((a@F)*a) for a in matrices])
    w2=np.sum(o*o,axis=1)
    def gap(z):
        scale=1+z[:r]+z[r:]
        return E+.5*w2@(1/scale-1)
    def gj(z):
        y=-.5*w2/(1+z[:r]+z[r:])**2
        return np.r_[y,y]
    def cost2(z):return 1.e6*(np.sum(F*F)+2*z@L+z@M@z)
    normF2=np.sum(F*F)
    def val(z):return 1.e6*(normF2+2*z@L+z@M@z)
    def grad(z):return 2.e6*(L+M@z)
    gen=minimize(lambda z:gap(z),np.zeros(r*2),method='SLSQP',jac=gj,bounds=[(-.008,.008)]*(r*2),
                 constraints=[dict(type='ineq',fun=lambda z:19.975**2-val(z),jac=lambda z:-grad(z)),
                              dict(type='ineq',fun=lambda z:gap(z)-3.914935,jac=gj)],
                 options={'maxiter':110,'ftol':1.e-11})
    print('solve',gen.message,gap(gen.x),val(gen.x),flush=True)
    diff=gen.x
    lo,hi=0.,1.
    for _ in range(40):
        mid=.5*(lo+hi);d=mid*diff
        if gap(d)>3.91493 and val(d)<19.976**2:lo=mid
        else:hi=mid
    a=np.sqrt(1+lo*diff[:r]);s=np.sqrt(1+lo*(diff[:r]+diff[r:]))
    nw=w*a[:,None,None]+(w@p[...,None])@p[:,None,:]*(s-a)[:,None,None]
    no=o/s[:,None]
    assert np.max(abs((w@o[...,None])-(nw@no[...,None])))<1.e-11
    z.update(W=nw,H2_I=no+nw.sum(1))
    out=diagnose(z,bro)
    assert out['passed_screen'] and abs(out['error_1']-report['error_1'])<1.e-9
    out['initial']=report
    out['increments']=(lo*diff).tolist()
    print(path,out,flush=True)
    np.savez(path+'-s.npz',**z)
    write(path+'-s.json',out)
if __name__=='__main__':
    for s in sys.argv[1:]:
        path,bro=s.split(':')
        run(path,int(bro))
