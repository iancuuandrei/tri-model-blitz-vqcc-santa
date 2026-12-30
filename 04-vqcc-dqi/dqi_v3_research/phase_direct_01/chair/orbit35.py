# SPDX-License-Identifier: Apache-2.0
"""A complete side of the tree, even if D and its powers share wires:
can its required coefficient functions be read by binary affine maps?
The test is on all D with nonzero leading word and arbitrary n, not
solely the weighted support. No bound on a partial or mixed projection."""
from tree35 import *
def rotate12(k,i):
    return ((k<<i)|(k>>(12-i)))&4095
def period(k):
    return next(i for i in range(1,13) if rotate12(k,i)==k)
def shifted(m,i):
    return sum(a<<((s+i)%12) for s,a in enumerate(m))
def pick(k):
    # Include 140 distinct unrotated exponents and arrange that every
    # nontrivial stabilizer rotation exits the public window 0..4095.
    p=period(k)
    assert p!=12
    active=[v for v in range(6) if k>>v&1]
    seed=[0]*12
    if p==2 and k&1:seed[6]=16
    if p<6:
        # Force at least one exponent high enough at the last rotation.
        i=active[0];seed[i]=1<<max(p-i,0)
        if p==2 and i==1:seed[3]=2
        if p==2 and i==0:seed[2]=4;seed[4]=4
    xs={shifted(seed,0):seed}
    for i in active:
        z={}
        for a,v in xs.items():
            for n in range(36-v[i]):
                y=v.copy();y[i]+=n
                z[a+(n<<i)]=y
        xs=z
    ok={a:v for a,v in xs.items() if a<3886 and all(shifted(v,r)>4095 for r in range(p,12,p))}
    assert len(ok)>=140,(k,p,seed,len(ok))
    return ok
def verify():
    public=masks()[0];_,r=opened(public);r=np.pad(r,(0,len(public)-len(r)))
    u,j=squarefree()
    proof=[];sets=Counter();total=Counter()
    for k in range(1,4095):
        S=[i for i in range(6) if k>>i&1]
        # S contains no numerator. Its complement contains the numerator.
        if len(S) in (2,3):total['numerator_side']+=1
        if len(S) not in (3,4):continue
        p=period(k)
        if p==12:
            total['distinct_orbits']+=1
            continue
        total['periodic']+=1;sets[str(p)]+=1
        xs=pick(k)
        opp=[-1]+[i for i in range(6) if i not in S]
        b=inds(opp)
        assert b==list(range(len(b)))
        if len(b)>=210:
            used=sorted(xs)[:140]
            ref=np.array(used)[:,None]+np.arange(70,210)[None,:]
            deltas=tuple(enumerate(u))
            method='U'
        else:
            assert opp==[-1,0,1] and p==6
            # The right J^4 filter uses 35 backward strides. Ensure
            # every underlying multiplicity still has protected addresses.
            ref=4*np.arange(51,191)[:,None]+np.arange(140)[None,:]
            deltas=tuple((4*i,c) for i,c in enumerate(frob(j,2)))
            used=list(range(64,761,4))
            assert all(i in xs for i in used)
            method='J^4'
        assert ref.min()>=70 and ref.max()<4095
        a=zeros(140,140);b0=a.copy()
        for delta,c in deltas:
            if c:a^=mul(c,public[ref-delta]);b0^=mul(c,r[ref-delta])
        eq(a,b0)
        assert rank(a)==140
        nums=[]
        for loc in used:
            vals=xs[loc]
            assert shifted(vals,0)==loc and all(0<=v<=35 for v in vals)
            assert all(k>>i&1 or v==0 for i,v in enumerate(vals))
            assert all(shifted(vals,z)>4095 for z in range(p,12,p))
            nums.append(vals)
        proof.append(dict(mask=k,period=p,filter=method,
             first=used[0],last=used[-1],source_monomials=len(used),
             rank=140,witness_sha=sha(np.array(nums)),minor_sha=sha(a)))
    branches=read(HERE35/'receipts/tree.json')['VERIFIED']
    assert branches['verified_rank']==140 and branches['binary_trees']==945
    assert total['periodic']==40 and sum(total.values())==4480
    return dict(periodic=sets,all=total,certificates=proof,
        required_affine_bits=12*140,tree_source=digest(HERE35/'receipts/tree.json'))
if __name__=='__main__':
    data=verify();print('VERIFIED',data['periodic'],data['all'],data['required_affine_bits'])
    result('orbits',data,dict(scope='Binary affine readout of every residual coefficient of an unmodified separated tree on all d0!=0 and n, with repeated D allowed. Not an information bound on arbitrary circuits or support-restricted programs.'))
