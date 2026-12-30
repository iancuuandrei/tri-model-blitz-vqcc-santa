# SPDX-License-Identifier: Apache-2.0
"""Exact rank-86 two-plane packing test for any fixed P66 row space, with affine freedom at banks 4 and 58."""
from match169 import *
def catalog(M):
    phi=[pack(r) for r in d._gf2_nullspace(M)]
    assert len(phi)==10
    F=[[dot(a,[(r>>(i*16))&65535 for i in range(6)]) for r in phi] for a in range(64)]
    return [(s,a,b) for a in range(1,64) for b in range(a+1,64) if (a^b)>b for s in nullv(F[a]+F[b],16)]
def admissible(ps):
    rows=[(lift(s,a,16),lift(s,b,16)) for s,a,b in ps]
    # Matrix columns are paired. Simultaneous independence means the omitted coordinates
    # form a full basis of the dependency space. Enumerate omissions for small catalogs.
    from global3slice_47_166 import int_kernel
    K=int_kernel([v for p in rows for v in p])
    rank=2*len(rows)-len(K)
    if rank<86:return dict(rank=rank,possible=False,reason='span')
    nr=len(ps)-43
    cols=[sum(((row>>i)&1)<<j for j,row in enumerate(K)) for i in range(len(rows)*2)]
    if nr>4:
        # Resolve larger catalogs by branching on whole pairs in the relation matrix.
        # Each chosen omission must add two independent coordinates. Prune a branch
        # whenever the remaining pairs have insufficient total projected rank.
        calls=0
        def visit(S,rest):
            nonlocal calls
            calls+=1
            if len(S)==2*nr:return []
            cand=[]
            T=S.copy()
            for i in rest:
                R=S.copy()
                a,b=cols[2*i:2*i+2]
                if insert(R,a)<0 or insert(R,b)<0:continue
                cand.append(i)
                insert(T,a);insert(T,b)
            if len(T)<2*nr:return None
            while cand:
                i=cand.pop()
                R=S.copy()
                insert(R,cols[2*i]);insert(R,cols[2*i+1])
                tail=visit(R,cand)
                if tail is not None:return [i]+tail
            return None
        omit=visit({},list(range(len(ps))))
        return dict(rank=rank,possible=omit is not None,omit=omit,nodes=calls)
    n=0
    for omit in itertools.combinations(range(len(rows)),nr):
        n+=1
        if len(d._span(cols[2*i+j] for i in omit for j in (0,1)))==len(K):
            return dict(rank=rank,possible=True,omit=omit,examined=n)
    return dict(rank=rank,possible=False,reason='paired dependency',examined=n)
def analyze(w,dead,k):
    fd=data(w,dead,k)
    M=fd['X_m'][1:,P66].reshape(91,96)
    free=[6,7,9,10,11]
    active=[(i,v[np.array(P66)-1].ravel()) for i in (3,57) for _,v in fd['bank_gens'][i] if v[np.array(P66)-1].any()]
    rec=[]
    for mask in range(1<<len(active)):
        p=M.copy()
        for j in each(mask):
            i,vec=active[j]
            p[i]^=vec
        p=np.delete(p,free,0)
        if _rank(p)!=86:
            rec.append(dict(mask=mask,rank=_rank(p)));continue
        ps=catalog(p)
        rec.append(dict(mask=mask,planes=len(ps),**admissible(ps)))
    return rec
def _rank(M):
    return len(d._span(pack(r) for r in M))
if __name__=='__main__':
    w,fac,_=load_candidate_input(Z)
    dead=compute_givens_deadmask(w,fac['tree_edges'])
    rs={}
    for k in (10,12,14):
        rows=analyze(w,dead,k)
        print(k,len(rows),rows[:5],flush=True)
        rs[k]=rows
        g.safe_dump_json('exact66.json',rs)

