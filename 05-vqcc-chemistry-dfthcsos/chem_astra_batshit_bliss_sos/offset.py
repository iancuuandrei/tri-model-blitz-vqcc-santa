# SPDX-License-Identifier: Apache-2.0
"""Adjust identity offsets while holding both angular tables and the two-body factors fixed."""
from metrics import *
from scipy.optimize import minimize
def run():
    z=dict(np.load('margin.npz'))
    f=np.load('reference.npz')
    h=f['a'];g0=float(f['g0'])
    v,u=unpack_words(z,7)
    w=z['W'];x=buildX(u,w);off=z['H2_I']-w.sum(1)
    start=off.ravel()
    goal=.019945
    def eval1(o,mu=0.):
        hp=h-unpack(o@x)
        d,Q=assign(v,hp)
        gap=g0+np.sum(abs(d)-d)+.5*o@o
        diff=(v.T*d)@v-hp
        e1=np.linalg.norm(diff)
        gh1=((Q*np.sum((v@diff)*v,axis=1))@Q.T-diff)/e1
        g=-x@pack(gh1)
        dg=o+x@pack((Q*(1-np.sign(d)))@Q.T)
        epen=min(0.,gap-3.914904)
        return e1+mu*gap+200.*epen**2,g+(mu+400*epen)*dg
    o=start
    for mu in (.002,0.):
        ans=minimize(eval1,o,args=(mu,),method='L-BFGS-B',jac=True,options=dict(ftol=1.e-14,maxiter=125,maxcor=24,gtol=1.e-10))
        o=ans.x
        c=cost(h,x,w,o.reshape(off.shape),g0,v)
        print(c,flush=True)
        if c['error_1']<goal and c['E_gap']>3.914898:
            lo,hi=0.,1.
            for _ in range(25):
                mid=.5*(lo+hi);t=(1-mid)*start+mid*o
                p=cost(h,x,w,t.reshape(off.shape),g0,v)
                if p['error_1']<goal and p['E_gap']>3.914899:hi=mid
                else:lo=mid
            o=(1-hi)*start+hi*o
            break
    z.update(H2_I=o.reshape(off.shape)+w.sum(1))
    out=diagnose(z)
    print(out)
    np.savez('interior.npz',**z)
    write('interior.json',out)
if __name__=='__main__':run()
