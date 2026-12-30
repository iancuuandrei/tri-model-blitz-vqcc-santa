"""Use unreachable controller addresses to cancel high-degree monomials.
All arrays are regenerated from exact legal inputs. There is no sampled
assumption about reachability. A Boolean extension is not a gate schedule.
"""
from peel import *
from itertools import combinations
def anf_inplace(f):
    for i in range(f.size.bit_length()-1):
        m=f.reshape(-1,2,1<<i)
        m[:,1]^=m[:,0]

def zeros(free,axes):
    # A truth vector at address x contributes to ANF coefficient M when
    # x is a subset of M. For M missing i,j this is [x_i=x_j=0].
    one=(1<<len(free))-1
    z=[int.from_bytes(np.packbits(1^((free>>j)&1),bitorder='little'),'little')for j in range(23)]
    for axis in axes:
        a=one
        for bit in axis:a&=z[bit]
        yield a

def solve(rows,b):
    # Row echelon over GF(2). Vectors are Python integers.
    piv={}
    for row,rhs in zip(rows,b,strict=True):
        t=int(rhs)
        while row:
            k=row.bit_length()-1
            if k not in piv:
                piv[k]=(row,t)
                break
            a,s=piv[k]
            row^=a;t^=s
        if not row and t:return None,len(piv)
    val=0
    for i in sorted(piv):
        a,b=piv[i]
        val|=(b^((val&a).bit_count()&1))<<i
    return val,len(piv)
def legal():
    q=np.empty(N,np.int32);g=np.empty_like(q);h=np.empty_like(q)
    sha=hashlib.sha256()
    for x in batches():
        ix=slice(int(x[0]-1),int(x[-1]))
        _,a,d,v=normalized(x)
        u=midpoint(v,d)
        q[ix]=a-128;g[ix]=v;h[ix]=u
        sha.update(u.astype('<i4').tobytes())
    assert sha.hexdigest()==read(ROOT/'peel.json')['code_sha256']
    return q,g,h

def address(q,w,j):
    return (q<<16)|(((w>>(j+1))&((1<<(16-j))-1))<<j)|(w&((1<<j)-1))

def complete(j,q,g,h,r=2):
    # W starts as signed g on bits 0..14 and the inverted sign on 16.
    # All higher targets have already become H. Bit j never controls itself.
    w=(h&~((1<<(j+1))-1))|(g&((1<<min(15,j+1))-1))
    idx=address(q,w,j)
    val=((h^w)>>j)&1
    a=np.full(1<<23,2,np.uint8)
    a[idx]=val
    assert np.array_equal(a[idx],val)
    used=a.size-int((a==2).sum())
    rng=np.random.default_rng(43300+j)
    subset=rng.integers(0,1<<23,4096 if r==3 else 1<<(r*3+5),dtype=np.int32)
    free=np.unique(subset[a[subset]==2])
    free=free[rng.permutation(len(free))]
    axes=[v for i in range(r+1) for v in combinations(range(23),i)]
    mon=np.array([a.size-1-sum(1<<k for k in v) for v in axes],dtype=np.int32)
    a&=1
    coeff=a.copy();anf_inplace(coeff)
    syn=coeff[mon]
    x,rank=solve(zeros(free,axes),syn)
    if x is None:
        if r==2:raise ValueError('No extension on this set of unused addresses')
        # A failed subset is not a degree obstruction. Keep the
        # independently checked codimension-two completion for the row.
        a,fallback=complete(j,q,g,h,r=2)
        fallback['failed_trial_rank_before_conflict']=rank
        return a,fallback
    changed=free[np.unpackbits(np.frombuffer(x.to_bytes((len(free)+7)//8,'little'),np.uint8),bitorder='little')[:len(free)]!=0]
    a[changed]^=1
    assert np.array_equal(a[idx],val)
    coeff=a.copy();anf_inplace(coeff)
    assert not coeff[mon].any()
    # Explicit nonzero monomial at the claimed maximum degree, if present.
    witness=next((sum(1<<i for i in group) for group in combinations(range(23),r+1)
                  if coeff[a.size-1-sum(1<<i for i in group)]),None)
    result=dict(j=j,occupied=used,free=a.size-used,rank=rank,constraints=len(mon),
           modified=int(len(changed)),degree_at_most=22-r,top_witness_excluded_mask=witness,
           anf_weight=int(coeff.sum()),table_sha256=hashlib.sha256(np.packbits(a,bitorder='little')).hexdigest())
    return a,result

def run(r=2):
    q,g,h=legal()
    w=(g&32767)|((1^((g>>14)&1))<<16)
    data=[];cache=[]
    for j in range(15,-1,-1):
        a,row=complete(j,q,g,h,r)
        data.append(row)
        w^=a[address(q,w,j)].astype(np.int32)<<j
        cache.append(np.packbits(a,bitorder='little'))
        print(j,row['occupied'],row['rank'],row['modified'],row['anf_weight'],flush=True)
    assert np.array_equal(signed(w),h)
    for j,packed in enumerate(reversed(cache)):
        a=np.unpackbits(packed,bitorder='little')
        w^=a[address(q,w,j)].astype(np.int32)<<j
    w^=(1^((w>>14)&1))<<16
    assert np.array_equal((w^16384)-16384,g)
    return dict(inputs=N,domain_per_control=1<<23,tables=data,quotient_errors=0,inverse_errors=0,
        degree_upper=max(row['degree_at_most'] for row in data),naive_anf_terms=sum(row['anf_weight'] for row in data),
        code_sha256=hashlib.sha256(h.astype('<i4').tobytes()).hexdigest())
if __name__=='__main__':
    r=int(sys.argv[1]) if len(sys.argv)>1 else 2
    if r not in (2,3):raise ValueError('Choose 2 or 3')
    save('extension.json' if r==2 else 'extension3.json',run(r))
