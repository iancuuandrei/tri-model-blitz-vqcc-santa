# SPDX-License-Identifier: Apache-2.0
"""Optional m=16 or m=18 symmetry chart for two adjacent L12 locks."""
from terminal85 import *


def triple_chart(x):
    H=weighted(x,.12)
    leaves=[i for i in range(75) if not np.isin(x.e[i],x.e[i+1:]).any()]
    opts=[]
    for comb in combinations(leaves,3):
        h=np.sort(H[:,comb],axis=1)
        # Match a stiff rotation to two cheap ones, robust to the high-cost tail.
        s=np.sqrt(h[:,0]+.7*h[:,1]+1.e-25)
        value=np.minimum(s[N:],np.quantile(s[N:],.9)).mean()+.04*np.mean(s[:N])
        opts.append((value,comb))
    edge=[]
    for value,comb in sorted(opts):
        if not any(set(comb)&set(other) for other in edge):edge.append(comb)
        if len(edge)==5:break
    end=[edge[j][i] for i in range(3) for j in range(5)]
    cols=[i for i in range(75) if i not in end]+end
    original=x.u.copy()
    x.e=x.e[cols];x.q=om.replant(x.q[:,cols],x.e,GA)
    x.u=decode(x.q,x.e);x.H=x.H[:,cols]
    dist=np.max(abs(x.u-original*np.sign((x.u*original).sum(1))[:,None]))
    assert dist<1.e-13
    print('terminal triples',edge,dist,flush=True)
    return dict(column_order=cols,terminal_triples=edge,max_component_delta=dist,leaf_count=len(leaves))


def tune(m):
    name=f'X_42_2_{m}_12'
    if Path('tables/'+name+'.npz').exists():return name
    x=load(42);extra=triple_chart(x)
    q,w,o,meta=proj85(x,42,2,m,12,10,steps=4,seed=985,learn=True)
    meta.update(mode='X',**extra)
    tighten(x,q,w,o,meta,name,rounds=19,refresh=True,its=105,frac=.015)
    return name

if __name__=='__main__':
    from emit85 import make
    for m in sys.argv[1:]:
        name=tune(int(m))
        readback(['tables/'+name+'.npz','tables/order_42_2_12_985_3.npz'])
        make(name,'beam')
        if json.loads(Path('receipts/'+name+'.json').read_text())['passed']:make(name,'full')
