# SPDX-License-Identifier: Apache-2.0
"""Numerical, low-rank and permutation checks on CPU."""
from run85 import *
from v7_tools80 import gf_rank


def gradients():
    rng=np.random.default_rng(8145)
    bins=np.arange(-128.,128.)
    s,g=om.soft_bits(bins,derivative=True)
    truth=1-2*((bins.astype(int)[:,None]>>np.arange(6))&1)
    exact=float(np.max(abs(s-truth)))
    assert exact<1.e-12 and np.max(abs(g))<1.e-12
    data=[]
    for L,fun in [(12,om.parity_loss_l12),(6,om.parity_loss_l6)]:
        check=om.low_checks(L)
        assert not (check@bank.features(L)%2).any() and gf_rank(check)==15-L
        for m in (24,22,18,16,30):
            P=bank.output_basis(m,82)
            theta=rng.integers(-31,32,(17,3,5))+rng.uniform(-.135,.135,(17,3,5))
            val,grad=fun(theta,P,return_grad=True)
            assert not grad[-1].any()
            # Independent directional and component probes including rank-only adjoints.
            eps=2.e-5;errors=[];norms=[]
            for _ in range(5):
                direction=rng.normal(size=theta.shape)
                direction/=np.linalg.norm(direction)
                diff=(fun(theta+eps*direction,P)-fun(theta-eps*direction,P))/(2*eps)
                errors.append(abs(np.vdot(grad,direction)-diff))
                norms.append(abs(diff))
            for ix in [np.unravel_index(abs(grad).argmax(),grad.shape),(0,0,1),(15,2,4)]:
                t=theta.copy();t[ix]+=eps;a=fun(t,P);t[ix]-=2*eps
                errors.append(abs((a-fun(t,P))/(2*eps)-grad[ix]))
            assert max(errors)<1.e-7 and max(norms)>1.e-9
            q=(np.rint(theta).astype(int)%128).astype('u1')
            r=om.project_chain(q,np.ones_like(theta),P,L,trials=1)
            assert abs(fun(bank.signed(r['words']),P))<1.e-12
            zero=om.project_chain(q,np.ones_like(theta),P,L,trials=1,zero=True)
            assert abs(fun(bank.signed(zero['words']),P,zero=True))<1.e-12
            data.append(dict(m=m,L=L,max_abs=max(errors),norm=float(np.linalg.norm(grad)),probes=len(errors)))
    return dict(max_cardinal_error=exact,gradient=data)


def symmetry():
    stats=[]
    for c in (42,37):
        x=load(c)
        idx=np.r_[np.arange(N)[::-1],N+np.arange(A-N).reshape(11,127)[:,::-1].ravel()]
        q,w=om.carry(x.q,x.e,x.w,GA,idx)
        u=decode(q,x.e);v=x.u[idx]
        dist=np.max(abs(u-v*np.sign(np.sum(u*v,1))[:,None]))
        gram=np.max(abs(tensor(u[N:],w)-tensor(x.u[N:],x.w)))
        assert dist<1.e-13 and gram<1.e-13
        key=f'symmetry_{c}'
        store_table('tables/'+key+'.npz',q,x.e,w,x.o)
        stats.append(dict(c=c,dist=dist,gram=gram,key=key))
        mixed=(q>>6)^((q>>5)&1)
        assert np.array_equal(mixed,GA[:,np.arange(75)%5])
    return stats


if __name__=='__main__':
    data=gradients()
    data.update(symmetry=symmetry(),peak=check())
    print(data,flush=True)
    save('results/tests85.json',data)
    readback(['tables/symmetry_42.npz','tables/symmetry_37.npz','tables/order_42_2_12_85_3.npz','tables/order_42_1_6_85_3.npz'])
