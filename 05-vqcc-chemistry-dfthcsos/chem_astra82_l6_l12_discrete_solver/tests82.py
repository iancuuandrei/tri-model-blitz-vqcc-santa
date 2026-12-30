# SPDX-License-Identifier: Apache-2.0
"""Unit, derivative, structural, solver optimality and portability checks."""
from score82 import *
import itertools
from one80 import matched
def tests():
    cwd=os.getcwd();env=os.environ.copy()
    import bank_solver82 as b
    assert os.environ==env and os.getcwd()==cwd and 'torch' not in sys.modules
    z=np.load('tables/gauge.npz')
    q=z['angle_words'];e=z['tree_edges'];w=z['W'];o=z['H2_I']-w.sum(1)
    u=decode(q,e)
    ev=matched(h1(u[N:],w,o),u[:N])[3]
    H=b.curvature(q,e,w,ev)
    err=0.;ncheck=0
    # Finite difference of actual projected components, with W, branch and
    # offsets held fixed. No synthetic data are used as chemistry evidence.
    X=dm.reconstruct_x(u[N:].reshape(11,127,N),w)
    for i in [0,5,39,75,76,108,284,500,700,1100,1472]:
        for k in (0,10,28,44,55,66,70,71,72,73,74):
            p=np.repeat(q[i:i+1].astype(float),2,axis=0);eps=2.e-4
            p[0,k]+=eps;p[1,k]-=eps
            v=decode(p,e);D=(np.outer(v[0],v[0])-np.outer(v[1],v[1]))/(2*eps)
            if i<N:value=np.vdot(D,D)*ev[i]**2
            else:
                r,j=divmod(i-N,127);B=np.einsum('c,cij->ij',w[r,j],X[r])
                value=2*(np.vdot(D,D)*np.vdot(B,B)+np.vdot(D,B)**2)
            err=max(err,float(abs(value-H[i,k])/max(H[i,k],1.e-11)))
            ncheck+=1
    assert err<1.e-5,err
    rng=np.random.default_rng(82)
    start=time.time();count=0
    for m in range(14,31):
        P=b.output_basis(m)
        for L in [6,8,10,12,15]:
            F=b.features(L)
            assert F.shape==(16,L) and len(b.null(F))==0 and not F[0].any()
            n=16+(m-14)%16
            prev=q[:n,65:70];post=q[:n,70:]
            h=H[:n,70:]
            rec=b.fit_costs(prev,b.angle_costs(b.signed(post),h),P,L,steps=6)
            a=rec['order'];V=rec['V'];c=rec['c']
            d=(c[:,None]^((F@V@P)&1)).reshape(-1,30)[:n]
            assert np.array_equal(d@(1<<np.arange(30)),b.pack5(prev[a]^rec['words']))
            assert rec['loss']<=rec['before']+1e-14
            assert np.array_equal((rec['words']>>6)^((rec['words']>>5)&1),GA[:n])
            count+=1
    grid_time=time.time()-start
    # Independent reference recurrence for every output syndrome.
    P=b.output_basis(22)
    costs=rng.random((3,5,64));v,words=b.prices(costs,P)
    lut=b._lookup(P)
    for i in range(3):
        dp=np.full(256,np.inf);dp[0]=0
        for j in range(5):dp=(dp[np.arange(256)[:,None]^lut[j]]+costs[i,j]).min(1)
        assert np.allclose(dp,v[i],atol=1.e-13,rtol=0.)
        x=b.unpack5(words[i]);assert np.array_equal(b.syndrome(x,P),np.arange(256))
        assert np.allclose(costs[i,np.arange(5),x].sum(1),v[i],atol=1.e-13,rtol=0.)
    # Full L15 bank costs against an independently enumerated bank intercept.
    rec=b.fit_full(q[:32,65:70],q[:32,70:],H[:32,70:],P)
    a,_=b.prices(b.angle_costs(b.signed(q[:32,70:]),H[:32,70:]),P)
    price=a[np.arange(32)[:,None],b.syndrome(q[:32,65:70],P)[:,None]^np.arange(256)]
    assert np.isclose(rec['loss'],price.reshape(2,16,256).sum(1).min(1).sum(),atol=1.e-15)
    p=b.output_basis(24)
    replay=b.fit_full(q[:,65:70],q[:,70:],H[:,70:],p,rounds=8,invariant_payload=True)
    z=json.loads(Path('results/k_24_15.json').read_text())
    assert np.array_equal(replay['order'],z['perm'])
    assert np.array_equal(replay['words'],np.load('tables/k_24_15.npz')['angle_words'][:,70:])
    # Two endpoints, exact whole-word paired prices and brute force hidden
    # row-syndrome checks on a three-node, eight-syndrome chain.
    pair=b.fit_pair(q[:105,65:70],q[:105,70:],H[:105,65:70],H[:105,70:],steps=15)
    p=pair['order'];actual=(H[p,65:]*(b.signed(np.hstack([pair['prev'],pair['words']]))-b.signed(q[p,65:]))**2).sum()
    assert np.isclose(actual,pair['loss'],atol=1e-14,rtol=1.e-12)
    z=rng.random((3,35,8));lab,syn,v=b.joint(z)
    for i in range(35):
        bill=np.array([sum(z[j,i,u^lab[i//16,j]] for j in range(3)) for u in range(8)])
        assert np.isclose(bill.min(),v[i]) and np.isclose(bill[syn[i]],v[i])
    save('results/tests.json',dict(curvature_points=ncheck,max_relative_error_floor_1e11=err,
          bank_cases=count,bank_test_s=grid_time,trellis_values=768,full_replay='identical',
          pair_pass=True,hidden_syndromes=35,side_effect_check=True,peak=check()))
if __name__=='__main__':tests()
