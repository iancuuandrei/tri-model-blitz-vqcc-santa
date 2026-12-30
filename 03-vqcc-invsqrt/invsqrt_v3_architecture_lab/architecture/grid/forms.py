"""Strengthen the degree bound for a fully specified Boolean completion.
Test whether its highest degree survives every codimension-1 or -2
linear restriction. No search over actual input values is needed.
"""
from itertools import combinations
import numpy as np

def nullspace(rows,n):
    piv={}
    for x in rows:
        while x:
            k=x.bit_length()-1
            if k not in piv:piv[k]=x;break
            x^=piv[k]
    out=[]
    for i in range(n):
        if i in piv:continue
        v=1<<i
        for k,r in sorted(piv.items()):
            v|=((r&v).bit_count()&1)<<k
        assert all(not (v&r).bit_count()%2 for r in rows)
        out.append(v)
    return out

pairs=list(combinations(range(23),2))

def bivector_rank(t):
    m=[0]*23
    for i,(a,b) in enumerate(pairs):
        if (t>>i)&1:
            m[a]|=1<<b;m[b]|=1<<a
    return 23-len(nullspace(m,23))

def obstruction(coeff,d):
    assert d in (19,20)
    n=23;full=(1<<23)-1
    def masks(k):
        return np.array([sum(1<<j for j in c)for c in combinations(range(n),k)],dtype=np.int32)
    def matrix(r):
        columns=masks(r);rows=masks(n-d-r)
        union=rows[:,None]|columns
        mat=coeff[full^union]&((rows[:,None]&columns)==0)
        return nullspace([int.from_bytes(b,'little') for b in np.packbits(mat,axis=1,bitorder='little')],len(columns))
    k1=matrix(1)
    out=dict(degree=d,nullity_1=len(k1),extra=int(not k1))
    if d==19 and not k1:
        k2=matrix(2)
        out['nullity_2']=len(k2)
        if len(k2)<=10:
            span=[0]
            for a in k2:span+=[a^b for b in span]
            out['minimum_nonzero_rank']=min((bivector_rank(x) for x in span[1:]),default=None)
            if out['minimum_nonzero_rank']!=2:out['extra']=2
    out['one_way']=d-1+out['extra']
    return out
if __name__=='__main__':
    from extend import complete,legal,read,ROOT,anf_inplace,save
    q,g,h=legal()
    doc=read(ROOT/'extension3.json')
    results=[]
    for v in doc['tables']:
        j=v['j']
        a,r=complete(j,q,g,h,22-v['degree_at_most'])
        assert r['table_sha256']==v['table_sha256']
        anf_inplace(a)
        info=dict(j=j,**obstruction(a,v['degree_at_most']))
        results.append(info)
        print(info,flush=True)
    total=2*sum(u['one_way'] for u in results)
    save('forms.json',dict(rows=results,clean_separate_lower=total))
    print(total)
