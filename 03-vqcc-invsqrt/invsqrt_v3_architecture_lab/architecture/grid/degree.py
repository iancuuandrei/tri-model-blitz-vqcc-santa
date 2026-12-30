"""Algebraic degree witnesses for separate XOR predicates.

The input to each predicate excludes its target. The lower bound assumes
a self-contained, target-independent clean toggle, not shared products or
a circuit that exploits the old target value on unreachable extensions.
"""
from peel import *
from anchor import control
def coef(z):
    # The full-cube XOR is the coefficient on the product of all free
    # variables. When this vanishes, test codimension-one subcubes.
    z=z.astype(np.uint8)
    d=z.size.bit_length()-1
    assert (1<<d)==z.size
    if np.bitwise_xor.reduce(z):return d,[]
    for b in range(d):
        h=z.reshape(-1,2,1<<b)[:,0,:]
        if np.bitwise_xor.reduce(h.ravel()):return d-1,[b]
    # Rare. Finish the full Boolean Möbius transform for a witness.
    v=z.copy()
    for b in range(d):
        m=v.reshape(-1,2,1<<b)
        m[:,1]^=m[:,0]
    indices=np.flatnonzero(v)
    best=max(indices.tolist(),key=int.bit_count)
    return best.bit_count(),[b for b in range(d) if not (best>>b)&1]
def family(last=14,anchor=True):
    # w packs the unprocessed g (or translated g) at the bottom,
    # j is the target and the high bits are previous decisions.
    # Here we specifically test implementing the formula on the total
    # domain, even on unoccupied cells. The legal-only test is separate.
    result=[]
    for j in range(last,-1,-1):
        qs=range(128,256)
        nh=2 if j==15 else 1<<(16-j)
        z=[]
        for q in qs:
            d=2*q+1
            base=np.arange(nh,dtype=np.int64)<<(j+1)
            p=((signed(base)>>(j+1))*2+1)<<(j+2)
            v=theta(p,d)
            if anchor:v=v- theta((1-2*(base>>16))<<17,d)-1
            # At j>0 summing the comparison over all m low bits XORs
            # to 1 XOR v[0]. At j=0 the toggle itself is 1 XOR v[0].
            z.append(1^(v&1))
        z=np.concatenate(z)
        k,absent=coef(z)
        free=min(j,14)
        result.append(dict(j=j,degree_bound=k+free,missing_high_variables=absent))
    return dict(rows=result,two_way=2*sum(r['degree_bound']-1 for r in result))

def find_cube(row):
    n=row.size.bit_length()-1
    def pack(v):return int.from_bytes(np.packbits(v,bitorder='little'),'little')
    occ=pack(row>=0);odd=pack(row>0)
    allbits=(1<<(1<<n))-1
    masks=[allbits//(1+(1<<(1<<b))) for b in range(n)]
    best=(0,0,0);nodes=0
    def visit(valid,par,first,axes):
        nonlocal best,nodes
        nodes+=1
        depth=axes.bit_count()
        if (depth>best[0] or not depth) and valid&par:
            hit=valid&par
            best=depth,(hit&-hit).bit_length()-1,axes
        need=max(0,best[0]-depth)
        for b in range(first,n-need):
            if nodes>=1800:return
            low=valid&(valid>>(1<<b))&masks[b]
            if not low or low.bit_count()<(1<<need):continue
            dp=par^(par>>(1<<b))
            if dp&low:visit(low,dp,b+1,axes|(1<<b))
    visit(occ,odd,0,0)
    degree,a,m=best
    z=np.array([a],dtype=np.int64)
    for j in range(n):
        if m>>j&1:z=np.r_[z,z+(1<<j)]
    if not degree:return dict(degree_bound=0,base=None,free_mask=0,vertices=0)
    assert (row[z]>=0).all() and np.bitwise_xor.reduce(row[z])==1
    return dict(degree_bound=degree,base=a,free_mask=m,vertices=len(z))

def legal_witness(anchor,start=208,count=8,side=None):
    # Every occupied point has a legal x in the k=0 interval.
    seen=np.full((15,count<<(15 if side else 14)),-1,dtype=np.int8)
    for begin in range(start,start+count,2):
        x=np.arange((8*begin)**2,(8*(begin+2))**2,dtype=np.int64)
        assert np.all(x<=N)
        k,q,d,g=normalized(x);assert not k.any()
        h=midpoint(g,d)
        u=(g-theta(np.where(g<0,1<<17,-(1<<17)),d)-1 if anchor else g)&32767
        w=u|((h&0x18000))
        for j in range(14,-1,-1):
            keep=(h>=0)&(h<32768)
            a=control(w,d,j) if anchor else toggle(w,d,j)
            idx=((q-start)<<14)|(((w>>1)&16383)&~((1<<j)-1))|(w&((1<<j)-1))
            if side:
                # This time the physical target can be used as data.
                src=w if side=='forward' else w^(a<<j)
                idx=((q-start)<<15)|(src&32767)
            i=idx[keep]
            assert np.all((seen[j,i]<0)|(seen[j,i]==a[keep]))
            seen[j,i]=a[keep]
            w^=a<<j
        assert np.array_equal(signed(w),h)
    out=dict(rows=[dict(j=j,**find_cube(seen[j]))for j in range(14,-1,-1)])
    out['one_way']=sum(max(0,row['degree_bound']-1) for row in out['rows'])
    if not side:out['two_way']=2*out['one_way']
    out['q_range']=[start,start+count-1]
    out['sha256']=hashlib.sha256(seen.tobytes()).hexdigest()
    return out
if __name__=='__main__':
    data={}
    for anchor in (False,True):
        for legal in (True,False):
            doc=legal_witness(anchor) if legal else family(14 if anchor else 15,anchor)
            data[('anchor' if anchor else 'direct')+('_legal' if legal else '_extended')]=doc
            print(anchor,legal,doc['two_way'],[x['degree_bound'] for x in doc['rows']],flush=True)
    save('degree.json',data)
