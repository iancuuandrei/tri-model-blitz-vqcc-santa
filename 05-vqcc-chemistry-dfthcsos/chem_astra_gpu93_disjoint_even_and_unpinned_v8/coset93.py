# SPDX-License-Identifier: Apache-2.0
"""Bounded search over common bank syndromes with independent disjoint quads."""
from prep93 import *
def combos(v):
    x=np.array([0],'u4')
    for s in v:x=np.r_[x,x^np.uint32(s)]
    return np.ascontiguousarray(x,'u4')
def search(base,prev,h,P,count=10,width=56):
    lib=ct.CDLL(str(HERE/'coset93.dll'))
    lib.coset93.restype=ct.c_double
    codes=combos(P.astype('u4')@(np.uint32(1)<<np.arange(30,dtype='u4')))
    H=bank.null(P)
    pp=[np.flatnonzero(row & (H.sum(0)==1))[0] for row in H]
    leader=combos(1<<np.array(pp))
    assert np.array_equal(bank.syndrome(bank.unpack5(leader),P),np.arange(len(leader)))
    assert not bank.syndrome(bank.unpack5(codes),P).any()
    assert len(base)==1473
    costs=conditional(base,h)
    ans=prev.copy()
    init=bank.syndrome(prev[:,0]^prev[:,1],P)
    tot=0.;wins=0
    for i in range(0,1472,16):
        sl=slice(i,i+16)
        cost=np.ascontiguousarray(costs[sl])
        mat=bank.prices(cost,P,False)[0]
        labels=np.argsort(mat.sum(0))[:count]
        tot+=mat.sum(0)[labels[0]]
        options=np.ascontiguousarray(leader[np.unique(np.r_[labels,init[i]])])
        out=np.zeros(16,'u4')
        z=lib.coset93(len(options),width,ptr(cost),ptr(codes),ptr(options),ptr(out))
        d=bank.unpack5(out).astype('i4')
        y=bank.signed(base[sl])
        u=local_finish(y,h[sl],d)
        a=(h[sl]*(bank.signed(u)-y)**2).sum()
        assert abs(z-a)<abs(a)*2.e-6+1e-14,(i,a,z)
        if a<(h[sl]*(bank.signed(prev[sl])-y)**2).sum():
            ans[sl]=bank.physical(u,base[sl]);wins+=1
    om.validate_chain(ans,P,12)
    return ans,dict(relaxed_cost=tot,wins=wins,cost=(h*(bank.signed(ans)-bank.signed(base))**2).sum())
def improve(name):
    old=HERE/'prep'/name
    m=json.loads((old/'meta.json').read_text())
    new=name+'c'
    root=HERE/'prep'/new
    root.mkdir()
    assert digest(old/'seed.npz')==m['seed_sha256']
    z=dict(np.load(old/'seed.npz'))
    n=m['depth']
    details=[]
    for k in m['locks']:
        sl=slice(5*k-5,5*k+5)
        base=z['baseq'][:,sl].reshape(-1,2,5)
        bef=z['q'][:,sl].reshape(-1,2,5)
        h=z['H'][:,sl].reshape(-1,2,5)
        result,one=search(base,bef,h,np.asarray(m['code']['P'],'u1'))
        details.append(one)
        print(new,k,one,peak_rss(),flush=True)
        z['q'][:,sl]=result.reshape(len(base),10)
    np.savez(root/'seed.npz',**z)
    m.update(name=new,source=name,prior_sha256=m['seed_sha256'],coset=details,seed_sha256=digest(root/'seed.npz'),process=cpu_info())
    savejson(root/'meta.json',m)
if __name__=='__main__':
    for name in sys.argv[1:]:improve(name)
