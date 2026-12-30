# SPDX-License-Identifier: Apache-2.0
"""Exact two-error least squares on fixed rows. Preserve the measured gap instead of reprojecting to its floor."""
from snap import *
from repair160 import BlockTarget
from scipy.optimize import minimize
def solve(z,goal,n):
    W,o,S,beta,base=basis(z);o=o.reshape(11,-1)
    model=types.SimpleNamespace(e=z['tree_edges'],base=base,g0=float(ref.UPPER_ENERGY-raw['core']+113*beta),M=BlockTarget())
    j=co.Coupled(model,z);f=j.f
    alpha=2.
    j.metric(alpha,.00015)
    def fg(x):
        W,O=j.decode(x)
        delta=W@W.transpose(0,2,1)-f.g0
        cov=(f.k@delta[None]@f.k.transpose(0,1,3,2)).sum(1)
        e2=f.e02+np.sum((2*f.lin+cov)*delta)
        gw=(f.lin+cov)@W
        h=base-co.unpack((W@O[:,:,None]).ravel()@j.vs)
        err,ev,V,vals,perm=co.matched(h,j.one)
        e1=np.linalg.norm(err)
        excess=max(e1-goal,0.)
        scale=alpha*excess/max(e1,1e-14)
        adj=np.empty_like(ev);adj[perm]=j.p1@co.pack(err)
        dv=scale*(j.vs@co.pack(err-(V*adj)@V.T)).reshape(W.shape[:2])
        gw+=dv[:,:,None]*O[:,None,:]
        go=(W.transpose(0,2,1)@dv[:,:,None])
        gx=(j.L.transpose(0,2,1)@gw@j.R)*j.scale
        gz=j.O.transpose(0,2,1)@go
        return float(.25*e2+.5*alpha*excess**2)*1e6,np.r_[gx.ravel(),gz.ravel()]*1e6
    res=minimize(fg,j.x0,jac=True,method='L-BFGS-B',options=dict(maxiter=n,maxls=36,maxcor=10,ftol=1.e-14,gtol=1e-10))
    W,o=j.decode(res.x)
    W,o=co.rotate(W,o,iters=100)
    z=update(z,W=W,H2_I=o+W.sum(1))
    return z,dict(iterations=res.nit,nfev=res.nfev,goal=goal)
if __name__=='__main__':
    for name in sys.argv[1:]:
        z=dict(np.load('chem/'+name+'.npz'))
        orig=z['angle_words'].copy()
        for r in range(2):
            z,info=solve(z,.0168 if r==0 else .018,230)
            W,o,S,beta,base=basis(z);q=z['angle_words'];e=z['tree_edges']
            y=xy(decode156(q,e),W)
            q[:76],rows,err=co.polish_one(base-mat(o@y),q[:76],e,rounds=5,protected=np.zeros(75,bool))
            o=co.absorb_one(types.SimpleNamespace(base=base,g0=float(ref.UPPER_ENERGY-raw['core']+113*beta)),y,W,o.reshape(11,-1),rows,cut=.0183)
            z=update(z,angle_words=q,H2_I=o+W.sum(1))
            assert np.array_equal(q[76:],orig[76:])
            post=evaluate(z)
            tag='chem/opt_'+name+'_'+str(r)
            np.savez(tag+'.npz',**z)
            g.safe_dump_json(tag+'.json',dict(post=post,fit=info,peak=cap()))
            print(tag,post,cap(),flush=True)
            del y;gc.collect()


