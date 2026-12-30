# SPDX-License-Identifier: Apache-2.0
from growth63 import *
def deps(rows):
    d={};ker=[]
    for i,x in enumerate(rows):
        v,w=reduce(d,x);w^=1<<i
        if not v:ker.append(w)
        else:d[v.bit_length()-1]=v,w
    return ker
def all_indices(m):
    while m:
        yield (m&-m).bit_length()-1
        m&=m-1
def check(R):
    f=R['k']+4
    a,b=zip(*R['terms'])
    ker=deps([x|y<<f for x,y in R['terms']])
    assert len(ker)==R['dim']
    if len(ker)>16:
        D=json.loads((p/'minor_constraints_22181.json').read_text())
        all_class=set((a<<12)|b for a,b in D['sample_features'])
        assert set(R['m'])<=all_class and len(all_class)==77
        assert set((a<<12)|b for a,b,w in terms())<=all_class
        span=basis([outer(a,b)for a,b,w in terms()])
        assert len(basis([outer(a,b) for a,b in D['sample_features']]))==63
        assert sum(not reduce(span,outer(a,b))[0]for a,b in D['sample_features'])==67
        return -1
    x=0;good=[]
    for j in range(1,1<<len(ker)):
        x^=ker[(j&-j).bit_length()-1]
        k=x.bit_count()
        if k>f+1:continue
        L=[a[i] for i in all_indices(x)]
        if len(set(L))!=len(L) or len(basis(L))!=k-1:continue
        for y in good:
            idx=list(all_indices(x|y))
            if len(basis([a[i] for i in idx]))==len(basis([a[i]|b[i]<<f for i in idx])):
                print("possible saving",R, x,y);raise AssertionError
        good.append(x)
    return len(good)
if __name__=="__main__":
    Ts=terms()
    file=(src/'tmp/neighbor63.out').read_text().splitlines()
    core=list(map(int,file[0].split()[1:]))
    arms=[indices(x) for x in core]
    assert len(arms)==5 and len(set(sum(arms,[])))==10
    labels=Counter([t[2] for t in Ts]+[Ts[i][2]^Ts[j][2]for i,j in arms])
    print("Pair max",max(labels.values()))
    assert not labels[0] and max(labels.values())<=2
    data=json.loads((src/'tmp/grow63.json').read_text())
    counts=Counter(check(r)for r in data)
    print("Independent compatible circuits per extension",counts)
    sizes={int(l.split()[1]):int(l.split()[3]) for l in (src/'tmp/neighbor63.log').read_text().splitlines() if l.startswith('size ')}
    assert 67+sum(i*n for i,n in sizes.items())==4095**2
    assert len(file)-1-int(file[-1].startswith('WINDOWS'))==sum(v for k,v in sizes.items() if k>=3)
    s=dict(nonzero_product_forms=4095**2,contained=67,distinct_outside_cosets=sum(sizes.values()),histogram=sizes,checked_large_groups=sum(counts.values()),simple_mask_excluded=sum(v for k,v in sizes.items() if k>=3)-sum(counts.values()),max_new_pair_savings=max(labels.values()),compatible_circuits=counts,minimum_terms=62)
    print(s)
    (src/'receipts/growth63.json').write_text(json.dumps(s,indent=2))
