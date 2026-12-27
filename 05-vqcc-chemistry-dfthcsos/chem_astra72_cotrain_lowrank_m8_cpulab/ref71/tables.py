"""Exact address layouts, reversible sign chart and GF(2) preprocessing."""
from pathlib import Path
import numpy as np, random, json, itertools, hashlib, math
def bits(x):
    while x:
        a=x&-x
        yield a.bit_length()-1
        x^=a
def vec(a):
    return int.from_bytes(np.packbits(a,bitorder="little"),'little')
def xor(xs):
    a=0
    for b in xs:a^=b
    return a
def put(b,x,t=0):
    while x:
        p=x.bit_length()-1
        if p not in b:
            b[p]=(x,t)
            return
        y,w=b[p];x^=y;t^=w
    return t
def solve(b,x):
    tag=0
    while x:
        p=x.bit_length()-1
        v=b.get(p)
        if v is None:return
        x^=v[0];tag^=v[1]
    return tag
def span(cols):
    b={}
    for i,x in enumerate(cols):put(b,x,1<<i)
    return b
def null(cols):
    b={};out=[]
    for i,x in enumerate(cols):
        t=put(b,x,1<<i)
        if t is not None:out.append(t)
    return out
def load(path):
    with np.load(path,allow_pickle=False) as f:return {k:f[k] for k in f}
def addr(n,L):
    a=np.arange(n,dtype=np.int64)
    if L==7:return a//8,a%8
    # 1840 = (92+23) * 16. The last 23 codes have residues 28..31,0..18.
    # An affine permutation sends their complement {19,20..27} to {23..31}.
    assert L==9 and n==1840
    b=a>>4
    tail=b>=92
    c=b&31
    alt=c^4^((c&4)<<1)
    h=((a>>1)&7)+8*np.where(tail,alt,b>>2)
    l=(a&1)+2*np.where(tail,4,b&3)
    assert np.array_equal(np.sort(10*h+l),np.arange(n))
    return h,l
def pack_words(q):
    return sum((q[:,j].astype(np.uint64)&63)<<(6*j) for j in range(q.shape[1]))
def delta(q,k,J=5):
    right=q[:,J*k:J*(k+1)]
    left=np.zeros_like(right) if not k else q[:,J*(k-1):J*k]
    return pack_words(left^right)
def grid(q,k,L):
    h,l=addr(len(q),L);n=h.max()+1
    g=np.zeros((n,L+1),np.uint64)
    g[h,l]=delta(q,k)
    if len(q)==1473:g[-1,1:]=g[-1,0]^g[0,0]^g[0,1:]
    return g
def mixed(g):
    return g[1:,1:]^g[:1,1:]^g[1:,:1]^g[0,0]
def colmat(z,m):
    return [vec((x>>i)&1)<<1 for x in z.T for i in range(m)]
def select(g):
    z=mixed(g)
    piv={};keep=[];fans=[]
    for j in range(30):
        x=vec((z>>j)&1)
        if put(piv,x,1<<j) is None: keep.append(j)
    for j in keep:fans.append(0)
    for j in range(30):
        t=solve(piv,vec((z>>j)&1))
        for i,k in enumerate(keep):
            if t>>k&1:fans[i]|=1<<j
    reduced=sum(((z>>j)&1)<<i for i,j in enumerate(keep))
    return colmat(reduced,len(keep)),fans
def signs(q,e,labels):
    # Desired sign = bit 5 XOR bit 6. Pull daughter signs up through the tree.
    a=q.astype(np.int16);carry=np.zeros((len(a),76),np.int16)
    for k in reversed(range(75)):
        p,c=e[k]
        x=np.where(carry[:,p]^carry[:,c],-a[:,k],a[:,k])&127
        toggle=labels[:,k%5]^((x>>6)^(x>>5))%2
        a[:,k]=x^(toggle<<6)
        carry[:,p]^=toggle
    return a.astype(np.uint8),carry[:,0]
def gauge(q,e,seed=71):
    # A sign chart is constant within each eight-address bank. Choose it in
    # the kernel of every root sign equation in that bank, including quarter turns.
    rng=random.Random(seed)
    n=len(q);h=np.arange(n)//8;H=int(h[-1])+1
    tag=np.zeros((H,5),np.uint8)
    basis=np.eye(5,dtype=np.uint8)
    eq=np.array([signs(q,e,np.tile(v,(n,1)))[1] for v in basis],np.uint8).T
    for b in range(H):
        f=eq[b*8:b*8+8]
        candidates=np.arange(32,dtype=np.uint8)[:,None]>>np.arange(5)&1
        good=candidates[~((candidates@f.T)%2).any(1)]
        tag[b]=good[rng.randrange(len(good))]
    a,flip=signs(q,e,tag[h])
    assert not flip.any() and np.array_equal((a>>6)^((a>>5)&1),np.tile(tag[h],(1,15)))
    return a,[vec(x) for x in tag.T]
def trace(q,e):
    y=np.zeros((len(q),76),np.float64);y[:,0]=1
    for x,(p,c) in zip(q.T,e):
        angle=x.astype(float)*np.pi/64
        y[:,c]=np.sin(angle)*y[:,p];y[:,p]*=np.cos(angle)
    return y
def split_rank(q,J):
    n=len(q);a=np.arange(n)
    inputs=[(1<<n)-1]+[vec(a>>i&1) for i in range(11)]
    out=[];prev=None
    for t in range(0,75,J):
        b=np.pad(q[:,t:t+J],((0,0),(0,max(0,t+J-75))))
        cols=[vec(x>>i&1) for x in b.T for i in range(6)]
        if prev is None:prev=[0]*len(cols)
        out.append([len(span(inputs+cols))-12,len(span(inputs+[x^y for x,y in zip(prev,cols)]))-12,
              len(span([((x<<n)|y) for x,y in zip(inputs+cols,inputs+prev)]))-12])
        prev=cols
    return out
if __name__=="__main__":
    result={}
    for p in sorted(Path('inputs').glob('*.npz')):
        t=load(p);q=t["angle_words"];n=len(q);a=np.arange(n)
        assert np.all(q>>6==(q>>5&1))
        inp=[2**n-1]+[vec(a>>i&1) for i in range(11)]
        cols=[vec(w>>i&1) for w in q.T for i in range(6)]
        z=dict(rank_mod_affine=len(span(inp+cols))-12,rank_raw=len(span(cols)),
               rank_by_layout={j:split_rank(q,j) for j in range(1,17)})
        for L in ([7,9] if n==1840 else [7]):
            info=[]
            for k in range(15):
                c,f=select(grid(q,k,L))
                info.append(dict(output=len(f),mixed=len(span(c)),dual=len(null(c))))
            z['m'+str(L+1)]=info
        result[p.name]=z
        print(p.name,z["rank_mod_affine"],z["rank_by_layout"][5],flush=True)
    Path('logs/rank.json').write_text(json.dumps(result,indent=2)+'\n')
