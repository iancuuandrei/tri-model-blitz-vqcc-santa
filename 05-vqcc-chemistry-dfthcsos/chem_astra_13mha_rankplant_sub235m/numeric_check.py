# SPDX-License-Identifier: Apache-2.0
"""Check the reduced quartic on real projectors and independently test the offset gauge."""
from measure import *
def check():
    v,a,g0=load()
    with np.load('stepped/submission.npz') as z:
        w=z['W']
        u=from_words(z['angle_words'][76:],7).reshape(w.shape[0],w.shape[1],76)
        o=z['H2_I']-w.sum(1)
    r,b,c=w.shape
    p=u[:,:,i]*u[:,:,j]*fac
    p0=p.reshape(r*b,-1)
    y=makeY(u,w)
    E=y.T@y-v
    PEP=(p0@E).reshape(r,b,-1)@p.transpose(0,2,1)
    S=w@w.transpose(0,2,1)
    G=(p0@p0.T).reshape(r,b,r,b).transpose(0,2,1,3)
    rng=np.random.default_rng(413)
    D=rng.normal(size=w.shape)
    D/=np.linalg.norm(D)
    analytic=float(np.sum((PEP@w)*D))
    def reduced(h):
        q=w+h*D
        d=q@q.transpose(0,2,1)-S
        kernel=((G@d[None])@G.transpose(0,1,3,2)).sum(1)
        return float(np.sum(d*(2*PEP+kernel))*.25)
    h=.00001
    central=(reduced(h)-reduced(-h))/(2*h)
    assert abs(central-analytic)<1.e-10
    q=w+.015*D
    test=makeY(u,q)
    expanded=(np.linalg.norm(test.T@test-v)**2-np.linalg.norm(E)**2)*.25
    assert abs(reduced(.015)-expanded)<1.e-12
    s=rng.uniform(.98,1.02,r)
    q=o/np.linalg.norm(o,axis=1,keepdims=True)
    wt=w+((w@q[:,:,None])*q[:,None,:])*(s-1)[:,None,None]
    ot=o/s[:,None]
    drift=np.linalg.norm(ot.ravel()@makeY(u,wt)-o.ravel()@y)
    assert drift<1.e-10
    out=dict(gradient_analytic=analytic,gradient_central=central,loss_difference_mismatch=float(abs(reduced(.015)-expanded)),scaling_drift_Ha=float(drift))
    print(out)
    Path('numeric_check.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':check()
