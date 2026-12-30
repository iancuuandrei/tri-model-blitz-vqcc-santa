# SPDX-License-Identifier: Apache-2.0
from measure import *
def assess(name,relaxed):
    f,car,x,mid,h,order,sha=prepare(name,relaxed)
    key=name+('_continuous' if relaxed else '_7bit')
    scale=STEP156**2*1e6
    # h1 rows do not enter the two-body Schur complement. Keep global bank indexing.
    h[:76]=0
    base=h.sum()*scale/12
    raw7=np.sum(h*(x-choices(x,1,0))**2)*scale
    result=dict(source_sha=sha,order=order,B7=base,actual7=raw7,layouts={})
    if relaxed:result.update(e2_mHa=float(np.load('chem/relax_'+name+'.npz')['ec']))
    np.savez('chem/diag_'+key+'.npz',x=x,h=h,mid=mid,ed=f['tree_edges'])
    for title,ms in list(LAYOUTS.items())[:3]:
        vals={}
        for shared in (False,True):
            p=widths(ms,shared)
            d=1<<p
            H,ticks=optimal(x,h,p,shared)
            fixed=(h*d**2).sum()*scale/12
            zero=choices(x,d,0)
            a=p>0
            suffix=lambda q: float((h[:,a]*(x[:,a]-q[:,a])**2).sum()*scale)
            act=suffix(ticks)
            assert act<=suffix(zero)+1e-10
            full=h[:,~a].sum()*scale/12
            cost=act+full
            q=((ticks+mid)%128).astype('u1')
            proof=check_planes(q,car,p,shared)
            if not shared:
                # Independent brute force all 64 legal ticks per bank per lane, with no rounding shortcut.
                exact=0.
                for k in np.flatnonzero(p):
                    table=np.arange(-32,32).reshape(-1,d[k])
                    e=(x[:,k,None,None]-table)**2
                    z=np.add.reduceat(e.min(1)*h[:,k,None],np.arange(0,len(x),16),axis=0)
                    assert np.allclose(z.min(1),z[np.arange(len(z)),H[:,k]],atol=1e-13,rtol=1e-13)
                    exact+=z.min(1).sum()*scale
                assert abs(exact-act)<1e-8
            tag='shared' if shared else 'independent'
            np.savez(f'chem/{key}_{title}_{tag}.npz',H=H,p=p,angle_words=q)
            unpermuted=h[:,np.argsort(order)]
            vals[tag]=dict(fixed_B=fixed,fixed_ratio=fixed/base,unpacked_fixed_B=(unpermuted*d**2).sum()*scale/12,
                           full_prefix_B=full,zero_suffix=suffix(zero),opt_suffix=act,hybrid_B=cost,
                           hybrid_ratio=cost/base,actual=np.sum(h*(x-ticks)**2)*scale,
                           suffix_benefit_pct=100*(1-act/suffix(zero)),proof=proof)
        result['layouts'][title]=vals
        print(key,title,round(base,3),*[round(vals[t][k],4) for t in vals for k in ('fixed_ratio','hybrid_ratio','suffix_benefit_pct')],flush=True)
    g.safe_dump_json(f'chem/stats_{key}.json',result)
if __name__=='__main__':
    for name in ['11_127_37','11_127_35','12_111_35']:
        for relaxed in (False,True):assess(name,relaxed)

