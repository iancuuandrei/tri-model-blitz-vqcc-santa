"""Exact quotient mapping, counting, one extra binary product search. No files written."""
from raw import *
import itertools,collections
def chart(R,ms,gate=None,B=127,verbose=False):
    a=76+R*B
    x=np.arange(a)
    A=x.copy()
    if gate:
        f,g,v=gate
        assert (f&v).bit_count()%2==(g&v).bit_count()%2==0
        def mul(t):
            return np.array([(int(i)&t).bit_count()%2 for i in range(32)])
        t=(mul(f)&mul(g))[x>>7]
        A^=(v*t)<<7
    p=[]
    count=0
    for m in ms:
        for pivot,d in p:
            if m&pivot:m^=d
        assert m
        top=1<<(m.bit_length()-1)
        p.append((top,m)); count+=m.bit_count()-1
        A^=((A&top)!=0)*(m^top)
    ids=np.zeros_like(A)
    out=0
    for j in range((a-1).bit_length()):
        if 1<<j not in {t for t,m in p}:
            ids|=((A>>j)&1)<<out
            out+=1
    assert len(set(ids[:76]))==76
    for pivot,d in p[::-1]: A^=((A&pivot)!=0)*(d^pivot)
    if gate:A^=(v*t)<<7
    assert np.array_equal(A,x)
    if verbose:print('chart',R,ms,'extra',gate,'pivots',p,'CNOTs each way',count,'effective bits',out)
    return ids
def stats(ids,R,B=127):
    ids=ids.copy()
    forced=np.isin(ids[76:],ids[:76])
    ids[76:][forced]=-1
    nums=ids[76:].reshape(R,B)
    # union of live ordered pairs in each group, including diagonals
    masks=[0]*(int(ids.max())+1)
    dup=0
    for row in nums:
        js=set(row.tolist())-{-1}
        dup+=len(row)-np.count_nonzero(row<0)-len(js)
        mask=sum(1<<int(k) for k in js)
        for k in js:masks[k]|=mask
    cnt=np.bincount(nums[nums>=0])
    sizes=np.sum(nums>=0,axis=1)
    return (sum(k.bit_count() for k in masks),int((cnt>0).sum()),int(forced.sum()),int(dup),
            tuple(np.bincount(cnt)[1:].tolist()),(int(sizes.min()),int(sizes.max())))
def sweep(R):
    N=76+R*127
    best=(-1,None)
    for k in range(N,2048):
        if any((i^k)<N for i in range(76)): continue
        st=stats(chart(R,(k,)),R)
        if st[0]>best[0] and st[1]==948 and not st[3]:best=(st[0],k,st)
    print('best one-mask,zero-waste',R,best)
def new(ms):
    out=[]
    seen=set()
    H=np.arange(32)
    parity=np.asarray([(i.bit_count()&1) for i in range(32)])
    for f,g in itertools.combinations(range(1,32),2):
        mark=parity[f&H]&parity[g&H]
        for v in range(1,32):
            if parity[f&v] or parity[g&v]:continue
            keys=tuple((H^(mark*v)).tolist())
            if keys in seen:continue
            seen.add(keys)
            src=(ms[0]>>7,ms[1]>>7,(ms[0]^ms[1])>>7)
            if min(keys[s] for s in src)<27:continue
            gate=(f,g,v)
            ids=chart(26,ms,gate)
            st=stats(ids,26)
            if st[1]==948 and not st[2] and not st[3]:
                out.append((st[0],gate,st))
    print('one extra product',ms,len(out),max(out,default=None),flush=True)
def reversible_permutation(extra=False):
    a=np.arange(4096)
    m1,m2,f=(902,3452,7) if extra else (766,3456,4)
    def shear(x):
        if extra:x=x^((((x>>7)^(x>>8))&1)<<9)
        x=x^(((x>>10)&1)<<11)
        x=x^(((x>>7)&1)<<11)
        x=x^(((x>>9)&(x>>11)&1)<<10)
        x=x^(((x>>7)&1)<<11)
        x=x^(((x>>10)&1)<<11)
        if extra:x=x^((((x>>7)^(x>>8))&1)<<9)
        return x
    def kernel(x):
        x=x^(((x>>9)&1)*(m1^512))
        return x^(((x>>11)&1)*(m2^2048))
    y=kernel(shear(a))
    assert len(set(y))==4096 and np.array_equal(shear(kernel(y)),a)
    ids=(y&511)|((y>>1)&512)
    assert np.array_equal(ids[:3378],chart(26,(m1,m2),(f,25,24),verbose=True))
    assert np.all(np.bincount(ids)==4)
    print('quadratic chart all 4096 restored; physical IDs',stats(ids[:3378],26))
if __name__=='__main__':
    reversible_permutation()
    reversible_permutation(True)
    for r,ks in [(10,(1600,)),(13,(1856,)),(26,(2662,3776)),(26,(1680,2112)),(26,(832,3466)),(26,(3164,2861,681))]:
        print(stats(chart(r,ks,verbose=True),r))
    for r in [10,11,12,13,14]:sweep(r)
    for ms in [(832,3466),(1680,2112),(2662,3776)]:new(ms)
    peak()
