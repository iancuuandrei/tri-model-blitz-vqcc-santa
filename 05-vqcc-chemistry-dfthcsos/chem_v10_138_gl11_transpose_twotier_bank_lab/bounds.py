# SPDX-License-Identifier: Apache-2.0
"""Group injectivity certificates and optimistic per-batch lower bounds."""
from lab138 import *
def mass(K,weights):
    x=np.sort(weights,axis=0)[::-1]
    return np.cumsum(x,axis=0)[np.minimum(np.asarray(K),len(x))-1]
def oracle(M,groups,targets):
    n=np.arange(1,129)
    total=M.sum(0)
    # A hypothetical optimizer can give each batch its own permutation.
    # It could use at most k addresses in each group and 12*k overall.
    group=sum(mass(n,M[g]) for g in groups)
    upper=np.minimum(group,mass(12*n,M))/total
    unrestricted=mass(16*n,M)/total
    def ks(u):return ((u[:,:,None]<np.array(targets)).sum(0)+1)
    return dict(injective_K_floor=ks(upper),any_GL_K_floor=ks(unrestricted),upper=upper)
def compute(r):
    info=json.loads(Path(f'analysis{r}.json').read_text())
    z=np.load(f'rows{r}.npz');M=z['M'];p=z['perm']
    a=len(M)
    b=(a-76)//r
    g=[np.arange(76)]+[76+i*b+np.arange(b) for i in range(r)]
    witnesses={}
    low_kernel={}
    for group in g[1:]:
        assert np.array_equal(np.sort(p[group]),group)
        for x,y in zip(group[:-1],group[1:]):
            low_kernel.setdefault(int(x^y),[int(x),int(y)])
        for x in group:
            for y in group:
                if x!=y and x^y<128:witnesses.setdefault(int(x^y),[int(x),int(y)])
    assert set(witnesses)==set(range(1,128))
    assert set(low_kernel)=={(1<<i)-1 for i in range(1,12)}
    # Permuting the groups cannot alter these witnesses in address space.
    Mref=np.load(G/f'waterfilling_trees/{r}_native_spectrum.npz')
    edge_ref=np.vstack([Mref['S1_submitted'],Mref['S2']])
    Mc=edge_ref.reshape(a,15,5).sum(-1)
    def bottom(x,frac=.68):
        return np.sort(x.ravel())[:int(x.size*frac)].sum()/x.sum()
    def count(m):return (np.cumsum(np.sort(m,axis=0)[::-1],axis=0)[:,:,None]<m.sum(0)[None,:,None]*np.array(info['targets'])).sum(0)+1
    Y=np.zeros((128,15));np.add.at(Y,np.arange(a)%128,Mc[p])
    assert np.allclose(z['M'],z['edge'].reshape(a,15,5).sum(-1))
    assert np.array_equal(z['q'],np.load(f'circuits/{a}_real/words.npz')['q'])
    sources={k:json.loads(Path(f'raw/{r}_{k}.json').read_text()) for k in ['original','permuted','q']}
    drift={k:[(m[t]-sources['original'][t])*1000 for t in ('error_1','error_2')] for k,m in sources.items()}
    assert max(abs(x) for v in drift.values() for x in v)<.0000005
    info.update(**oracle(M,g,info['targets']),witnesses=witnesses,linear_low_obstruction=low_kernel,
        bottom68_two_body=bottom(z['edge'][76:]),bottom68_joint=bottom(z['edge']),bottom68_batch=bottom(M),
        bottom68_two_ref137=bottom(edge_ref[76:]),bottom68_batches_two_body=bottom(M[76:]),
        row_K_137=count(Mc),bank_K_137=count(Y),differences_137=int((np.abs(z['edge']-edge_ref)>1.e-9).sum()),
        raw=sources,drifts_mHa=drift,occupancy_hist=np.bincount(info['occupancy']),
        weakest_K20_tail=float(min(info['tail_by_batch'][0])),
        fraction_counts=np.array(info['stiff_count']))
    info['optimistic_tail_by_batch']=1-info.pop('upper')[np.array(info['stiff_count'])-1]
    info['proof_peak_bytes']=peak()
    save(f'bounds{r}.json',info)
if __name__=='__main__':
    for r in inputs:compute(r)
