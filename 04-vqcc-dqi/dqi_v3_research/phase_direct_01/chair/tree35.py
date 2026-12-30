# SPDX-License-Identifier: Apache-2.0
"""All binary contraction trees have a large *formal* cut.
A fixed 7-leaf certificate works for all public moment corrections.
Other factors are fixed at coefficient index zero in the witness."""
from frontier35 import *
from frontier35 import right as stride_filter
import itertools
def inds(low,limit=4026):
    a={0}
    for l in low:
        step=1 if l<0 else 1<<l
        rng=range(35 if l<0 else 36)
        a={x+i*step for x in a for i in rng if x+i*step<=limit}
    return sorted(a)
def invariant(mask,r):
    u,j=squarefree()
    H=prod(mask[:,None],u[:,None])[:,0]
    H[:len(H)-4095]^=H[4095:];H=H[:4095]
    rp=np.pad(r,(0,len(mask)-len(r)))
    proof=[];sets=list(range(-1,6))
    for small in itertools.combinations(sets,3):
        other=tuple(i for i in sets if i not in small)
        left,right=(small,other) if -1 in small else (other,small)
        a=inds(left);b=inds(right)
        assert a==list(range(len(a))) and len(b)>=140
        if len(a)>=210:
            # H=U lambda mod (X^4095+1) on exponents >=70. Only rows from
            # 2 through 209 are used; freedom at exponent 0 does not matter.
            x=np.arange(70,210)[:,None]+np.array(b[:140])[None,:]
            assert x.max()<4095
            z=H[x]
            for v in (mask,rp):
                probe=np.zeros_like(z)
                for k,c in enumerate(u):
                    if c:probe^=mul(c,v[x-k])
                eq(z,probe)
            mode='U'
        else:
            assert left==(-1,0,1) and len(a)==140 and right==(2,3,4,5)
            assert b==list(range(0,2101,4))
            x=np.arange(140)[:,None]+4*np.arange(36,176)[None,:]
            assert x.max()<4095
            z=stride_filter(mask,2,j)[:,:140]
            for v in (mask,rp):
                probe=np.zeros_like(z)
                for k,c in enumerate(frob(j,2)):
                    if c:probe^=mul(c,v[x-4*k])
                eq(z,probe)
            mode='J^4'
        rr=rank(z)
        assert rr==140,(small,rr)
        proof.append(dict(small=small,mode=mode,full_rows=len(a),full_cols=len(b),
                          largest=int(x.max()),digest=sha(z),rank=rr))
    assert len(proof)==35
    return proof
def all_trees():
    # Trees are unrooted after suppressing the degree-two root; each edge
    # gives an unordered split. Check all 9!!=945 labelled binary trees at 7.
    todo=[{(0,7),(1,7),(2,7)}]
    for i in range(3,7):
        nxt=[]
        for tree in todo:
            for a,b in tree:
                node=5+i
                nxt.append((tree-{(a,b)})|{(a,node),(b,node),(i,node)})
        todo=nxt
    assert len(todo)==945
    seen=set();counts=Counter()
    for tree in todo:
        splits=set()
        for u,v in tree:
            S={u}
            while True:
                k=len(S)
                for a,b in tree-{(u,v)}:
                    if a in S or b in S:S|={a,b}
                if len(S)==k:break
            X=S&set(range(7))
            if len(X)>3:X=set(range(7))-X
            if len(X)==3:splits.add(tuple(sorted(X)))
        assert splits
        seen|=splits;counts[len(splits)]+=1
    assert len(seen)==35
    return dict(binary_trees=len(todo),balanced_splits=len(seen),multiplicity={str(k):v for k,v in counts.items()})
def profile():
    mask=masks()[0];p,r=opened(mask)
    proof=invariant(mask,r)
    base=read(HERE35/'receipts/span.json')['PROJECTED']
    cap=base['same_price']*(325266.92369466147-base['port_charge'])/889**2
    floor=12*140
    return dict(**all_trees(),mask_sha=sha(mask),proof=proof,verified_rank=140,
         explicit_bits=floor),dict(scope='One complete materialized child, independent formal inputs and linear recombination. Excludes bitwise compression on equal factors, streaming or interleaved evaluation.',
          conditional_score_floor_B=cap*floor**2/1e9,max_Q_at_zero_T={str(k):int(math.sqrt(k*1e9/cap)) for k in (280,290,300)})
if __name__=='__main__':
    data,hyp=profile()
    print('VERIFIED',data['binary_trees'],data['multiplicity'],data['verified_rank'],data['explicit_bits'])
    print('PROJECTED',hyp)
    result('tree',data,hyp)
