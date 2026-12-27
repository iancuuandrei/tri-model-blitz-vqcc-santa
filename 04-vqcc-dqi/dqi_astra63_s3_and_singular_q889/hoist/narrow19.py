# SPDX-License-Identifier: Apache-2.0
"""GF(64) reciprocal from a rank-four projection of the product layer."""
from functools import cache
from itertools import combinations, permutations
from half_search import lin,pack,rref,rowrep,mul
RAW=(72,6199,3295,7622,38,2049)
PROJ=(6,17,40)
PAIRS=((29189,3346),(20561,11782),(23558,9169),(32274,5))
OFFSET=(11779,29184,23555)
def wedge(a,b):
    return sum(((((a>>j)&(b>>i))^((b>>j)&(a>>i)))&1)<<k for k,(i,j)in enumerate((i,j)for j in range(6)for i in range(j)))
def rep(v,base):
    val=rowrep(v,base)
    assert val is not None,('not in span',v,base)
    return val[0]
@cache
def geometry():
    x,w,a,b=[pack(i) for i in range(4)]
    planes={wedge(i,j):(i,j) for i,j in combinations(range(1,64),2) if i^j>j}
    pairs=[planes[i] for i in RAW]
    raw=[lin(x,i)&lin(x,j) for i,j in pairs]
    signals=x+w+raw
    prod=[lin(signals,u)&lin(signals,v)for u,v in PAIRS]
    assert [lin(signals,o)^prod[0]^prod[j+1]for j,o in enumerate(OFFSET)]==[a[0],a[0]^a[1],a[0]^a[2]]
    norm=[sum((((mul(t&7,t&7)^mul(t&7,t>>3)^mul(5,mul(t>>3,t>>3)))>>j)&1)<<t for t in range(64)) for j in range(3)]
    nr=[rep(t,x+raw)for t in norm]+[t<<6 for t in PROJ]
    assert len(rref([h>>6 for h in nr]))==6
    init=x+w+[lin(raw,m)for m in PROJ]
    return x,w,a,b,pairs,nr,init,signals+prod
def desired(done):
    terms=[8,16,32,64,128,256]+[s for j,cc in enumerate(PAIRS) if j not in done for s in cc]
    terms += [z^(1<<15 if 0 in done else 0)^(1<<(16+j) if j+1 in done else 0)for j,z in enumerate(OFFSET)]
    return list(rref(terms))
def basis(rows):return list(rref(rows))
def complete(rows,extra):
    full=rows[:]
    for e in extra:
        if rowrep(e,full) is None:full.append(e)
    return full
def payments(live,mid,x):
    # Find erasure functions that are quadratic in the signals that remain
    # or linear in the original x. Pay the latter by an old-input mask.
    full=live[:];erase=[]
    while len(full)<len(mid):
        v=full+[a&b for a,b in combinations(full,2)]+x
        n=len(v)
        for t in mid:
            res=rowrep(t,v)
            if res is None:v.append(t);continue
            u=res[0]&((1<<n)-1)
            t=lin(v,u)
            if rowrep(t,full) is None:
                full.append(t)
                erase.append(u)
                break
        else:return None
    return full,erase
def trial(order,verbose=False):
    x,w,a,b,pairs,nr,init,signals=geometry()
    done=[]
    cur=init
    steps=[]
    def retire(tgt,old):
        z=payments(tgt,old,x)
        if z is None:return False
        full,debts=z
        mat=[rep(t,old)for t in full]
        assert len(rref(mat))==len(mat)==len(old)
        steps.append(('retire',mat,debts))
        return True
    tgt=[lin(signals,u)for u in desired(done)]
    assert retire(tgt,cur);cur=tgt
    for j in order:
        done.append(j)
        u,v=[lin(signals,a)for a in PAIRS[j]]
        g=u&v
        need=[lin(signals,t)for t in desired(done)]
        if len(done)==4:need=a+x[3:]+w
        assert len(cur)<=12
        if len(cur)<12 and len(done)!=4:
            steps.append(('append',rep(u,cur),rep(v,cur),len(cur)))
            cur=cur+[g]
        else:
            sub=complete([u,v],need)
            if len(sub)>len(cur) or rowrep(g,sub):return None
            full=complete(sub,cur)[:len(cur)]
            assert len(full)==len(cur)
            mat=[rep(t,cur+[g]) for t in full]
            mask=sum(((t>>len(cur))&1)<<i for i,t in enumerate(mat))
            mat=[t&((1<<len(cur))-1) for t in mat]
            if len(rref(mat))!=len(cur):return None
            assert not mask&3
            steps.append(('replace',mat,mask))
            cur=full
        if len(done)==4:
            if len(cur)!=11:return None
            left=lin(x[3:],2);right=lin(w,2)
            steps.append(('append',rep(left,cur),rep(right,cur),len(cur)))
            cur=cur+[left&right];need=need+[left&right]
        if not retire(need,cur):
            if verbose:print('no payment',done,len(need),len(cur))
            return None
        cur=need
    return steps
if __name__=='__main__':
    print(geometry()[4:6])
    for seq in permutations(range(4)):
        t=trial(seq,True)
        if t:
            print('SUCCESS',seq,t);break

