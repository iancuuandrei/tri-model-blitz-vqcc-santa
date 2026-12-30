"""Solve the affine rules with zero or one added product, including high/high conflicts."""
from transfer import *
from itertools import combinations
def fit(A,rhs,clauses,seed):
    # Solve linear equalities. Check remaining forbidden pairs on actual solution vectors.
    width=A.shape[1]
    row=lambda v:int.from_bytes(np.packbits(v,bitorder='little'),'little')
    piv={}
    for v,b in zip(A,rhs):
        z=row(v);b=int(b)
        while z:
            i=z.bit_length()-1
            if i not in piv:
                piv[i]=(z^(1<<i),b);break
            p,w=piv[i];z^=p^(1<<i);b^=w
        if not z and b:return None
    ids=sorted(piv)
    free=[j for j in range(width) if j not in piv]
    conditions=[(row(a),i,row(b),j) for a,i,b,j in clauses]
    best=None
    for it in range(min(1024,1<<len(free))):
        rnd=it if len(free)<=10 else seed.getrandbits(len(free))
        m=sum(((rnd>>j)&1)<<i for j,i in enumerate(free))
        for i in ids:
            x,y=piv[i]
            m|=(((x&m).bit_count()&1)^y)<<i
        if best is not None and m.bit_count()>=best.bit_count():continue
        if any(((a&m).bit_count()&1)==i and ((b&m).bit_count()&1)==j for a,i,b,j in conditions):continue
        best=m
    return best
def main_rule():
    import random
    seed=random.Random(741031)
    x=np.arange(1,16384,dtype=np.int64)
    k,q,p,u,y,r=oracle.words(x,'root')
    f=np.minimum(k,7)&3; v=u^idle.folded_bit(q,u,k)
    needed=np.load(HERE/'control_constraints.npz')['needed']
    assert not needed.all(axis=0).any()
    must=needed.any(axis=0);rhs=needed[0,must].astype(int)
    conflicts=set()
    for col in range(2):
        ks=np.r_[keys(k,q,v-1)[col],keys(k,q,v+1)[col]]
        vals,inv,cnt=np.unique(ks,return_inverse=True,return_counts=True)
        for t in np.flatnonzero(cnt>1):
            for i,j in combinations(np.flatnonzero(inv==t),2):conflicts.add((int(i%len(x)),int(i//len(x)),int(j%len(x)),int(j//len(x))))
    cols={f'{z}{i}':(a>>i)&1 for z,a,b in [('u',v,20),('q',q,7),('f',f,2)] for i in range(b)}
    cols['one']=np.ones_like(v)
    names=list(cols);C=np.array(list(cols.values()),np.uint8).T.copy()
    best=None;res=None
    pairs=[None]+list(range(len(names)-1))
    for j in pairs:
        X=C if j is None else np.column_stack([C,C*C[:,j,None]])
        clauses=[(X[a],i,X[b],l) for a,i,b,l in sorted(conflicts)]
        m=fit(X[must],rhs,clauses,seed)
        if m is None:continue
        picks=[i for i in range(X.shape[1]) if m>>i&1]
        if best is not None and len(picks)>=best:continue
        best=len(picks);sel=X[:,picks].sum(axis=1).astype(np.int64)&1
        up=v+2*sel-1
        assert not needed[sel,np.arange(len(x))].any()
        assert ((up>=-(1<<19))&(up<(1<<19))&((up^p)>=0)).all()
        post,yr=keys(k,q,up)
        assert len(np.unique(post))==len(x)==len(np.unique(yr))
        slack=direct(*phase(x,main(q,up)[0],k))
        assert slack.min()>=cfg['margin']
        res=dict(affine=[names[i] for i in picks if i<len(names)],control=names[j] if j is not None else None,other_input=[names[i-len(names)] for i in picks if i>=len(names)],forced=int(must.sum()),forbidden_pairs=len(conflicts),high_rows=len(x),low_rows=N-len(x),min_high_slack=int(slack.min()),high_failures=int((slack<=0).sum()),high_duplicates=0,intersections_with_low=0)
        if j is None:break
    print(res)
    (HERE/'selector.json').write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':main_rule()
