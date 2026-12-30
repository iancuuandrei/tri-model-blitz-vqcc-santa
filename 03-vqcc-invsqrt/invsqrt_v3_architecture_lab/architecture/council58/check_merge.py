# SPDX-License-Identifier: Apache-2.0
"""Exact audit of all 528 pairs of controls and 16 truth functions."""
from check_phase import *
from itertools import combinations
def check():
    data=json.loads((HERE/'merges.json').read_text())
    assert data['unresolved']==[]
    cases={(i,j,m)for i,j in combinations(range(33),2)for m in (1,2,4,8,6)}
    assert len(data['index'])==len(cases)==2640
    idx=sorted({x for p in data['proofs']for x,r in p})
    assert min(idx)>0 and max(idx)<=3133452
    k,q,p,_,_=adjust_pre_div2(np.asarray(idx,dtype=np.int64))
    u=(2*p+correction()[(p>>7)+2048])&~1
    ys=[main(q,u|b)[0]for b in (0,1)]
    ref={}
    for ix,x in enumerate(idx):
        r=math.isqrt((1<<130)//x)
        ref[x]=((r+1)//2,r>>25,[features(int(y[ix]),int(k[ix]))for y in ys])
    min_gap=None
    for i,j,m,index in data['index']:
        cases.remove((i,j,m))
        mask=((1<<33)-1)^(1<<i)^(1<<j)
        def merged(w):
            truth_bit=(m>>(((w>>i)&1)+2*((w>>j)&1)))&1
            return (w&mask)|(truth_bit<<i)
        cost=target=0
        terms=[0]*33
        coeff=data['proofs'][index]
        assert sum(r for _,r in coeff)==0
        for x,r in coeff:
            v,t,ab=ref[x]
            assert merged(ab[0])==merged(ab[1])
            target+=r*v;cost+=abs(r)*t
            a=merged(ab[0])
            while a:
                lowest=(a&-a).bit_length()-1
                terms[lowest]+=r
                a&=a-1
        assert not any(terms)
        gap=distance(target,1<<61)-cost
        assert gap>0,(i,j,m,gap)
        normalized=gap/sum(abs(r) for _,r in coeff)
        if min_gap is None or min_gap>normalized:min_gap=normalized
    assert not cases
    # m and m XOR 15 are equivalent up to a free global phase. 0,3,5
    # and their complements are already excluded by the single deletions.
    assert sorted([i for h in (0,1,2,3,4,5,6,8) for i in (h,15^h)])==list(range(16))
    return dict(pairs=528,truth_functions=16,nontrivial_cases_up_to_complement=2640,
                all_assignments=8448,inputs=len(idx),unique_witnesses=len(data['proofs']),
                least_contradiction=min_gap,sha256=hashlib.sha256((HERE/'merges.json').read_bytes()).hexdigest())
if __name__=='__main__':
    out=dict(phase=run(),merge=check())
    small=json.loads((HERE/'phase_certificate.json').read_text())
    pairs=json.loads((HERE/'merges.json').read_text())
    x1={x for row in small['cases']+[small['ceiling']] for x in row['x']}
    x2={x for row in pairs['proofs'] for x,_ in row}
    out['distinct_inputs_across_certificates']=len(x1|x2)
    assert len(x1|x2)==665
    print(json.dumps(out,indent=2));(HERE/'proof.json').write_text(json.dumps(out,indent=2)+'\n')
