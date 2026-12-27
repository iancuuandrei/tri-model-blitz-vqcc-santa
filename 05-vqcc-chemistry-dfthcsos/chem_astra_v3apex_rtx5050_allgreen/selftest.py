# SPDX-License-Identifier: Apache-2.0
"""Small, deterministic CPU checks on synthetic rows, independent of all trained factors."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]=""
import endgame, relock
from apex import np, dm, STEP, t, stiffness, decode
from gauge import test,gauge
from prune import chart_gradient,prefix,rank_changes

def main():
    test()
    for n in (1397,1270,1512,1386):
        for turn in (1,2,3):
            assert relock.batches(n*75,turn)[-1]==n*75
    rng=np.random.default_rng(59)
    for r,b,c in [(2,127,37),(3,63,33)]:
        w=rng.standard_normal((r,b,c))
        tie=np.arange(r*b).reshape(r,b)
        edges=np.array([((i-1)//2,i) for i in range(1,76)])
        q=gauge(rng.integers(128,size=(r*b,75)),edges)[0]
        u=decode(q,edges)
        ks=stiffness(u,w,tie,edges)
        testcost=relock.angular_costs(q*STEP,w,edges,relock.splitmass(edges))
        rel=float(np.linalg.norm(ks-testcost)/np.linalg.norm(ks))
        assert rel<1.e-12
        gu=rng.standard_normal(u.shape)
        g,a=chart_gradient(q,edges,gu)
        d=rng.standard_normal(q.shape)
        d/=np.linalg.norm(d)
        h=1.e-5
        num=np.sum((dm.reconstruct_u_vectors(q/64.+h*d/np.pi,edges)-dm.reconstruct_u_vectors(q/64.-h*d/np.pi,edges))*gu)/(2*h)
        err=float(abs((g*d).sum()-num))
        assert err<1.e-8
        print("B",b,"curvature relative error",rel,"angle derivative absolute error",err)
        for k in range(5):
            ix,vals=rank_changes(q,k,g,ks)
            assert np.all(vals%(2<<k)==0) and np.all(q.ravel()[ix]%(2<<k)==1<<k)
            for lim in [0,1,55,len(vals)//2,len(vals)]:
                count,z=prefix(q,ix,vals,lambda cand:cand if (q!=cand).sum()<=lim else None,87)
                assert count==min(lim,len(vals))
                if count:
                    assert np.all(z>>6==((z>>5)&1))
    assert not t.cuda.is_initialized()
    print("PASS")
if __name__=="__main__":
    main()
