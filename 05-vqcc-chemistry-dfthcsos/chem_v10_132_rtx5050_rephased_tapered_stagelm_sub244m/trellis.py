# Modified by FeMoCo #132, Apache-2.0. See NOTICE.
# SPDX-License-Identifier: Apache-2.0
# Modified from #129 trellis129.py for rank 12/16, bounded chunks and L10.
from absorb import *
from functools import lru_cache
def compiled():
    global lib
    if 'lib' not in globals():
        lib=Native(Path('project.cu').read_text(encoding='utf-8-sig'),['pairprice','trellis','minxor','coset','triples'])
def i32(x):return gpu(x,t.int32).contiguous()
def rngs(n):return t.arange(n,device='cuda')
def kernel(n):return max(64,min(256,n))
def lane(p):
    n=len(p)
    v=t.empty((n,5,64),device='cuda',dtype=t.float32)
    root=t.empty_like(v,dtype=t.int32)
    lib('pairprice',(5*n,1),(64,1),p[:,:5].contiguous(),p[:,5:].contiguous(),v,root)
    return v,root
def solve(z,lookup,k,tag=None):
    n,S=len(z),1<<k
    x=t.full((n,S),1e30,device='cuda',dtype=t.float32)
    x[:,0]=0
    z=z.contiguous()
    back=[]
    for i in range(5):
        val=t.empty_like(x)
        W=t.empty_like(x,dtype=t.uint8) if tag is not None else t.empty(0,device='cuda',dtype=t.uint8)
        lib('trellis',(max(1,S//kernel(S)),n),(kernel(S),1),x,z,lookup,val,W,S,i)
        x=val
        if tag is not None:back.append(W)
    if tag is None:return x
    r=rngs(n)
    out=t.empty((n,5),device='cuda',dtype=t.long)
    total=x[r,tag]
    for i in range(4,-1,-1):
        a=back[i][r,tag].long()
        out[:,i]=a
        tag=tag^lookup[i,a]
    assert not bool(tag.any())
    return out,total
def eliminate(P):
    # Right inverse and independent kernel generators in the 30-bit lane basis.
    lut=P.ravel().tolist()
    basis={};ker=[]
    for i,u in enumerate(lut):
        mask=1<<i
        while u:
            k=u.bit_length()-1
            if k not in basis:basis[k]=u,mask;break
            y,t0=basis[k];u^=y;mask^=t0
        if not u:ker.append(mask)
    inv=[]
    for i in range(len(basis)):
        x=1<<i;v=0
        while x:
            y,b=basis[x.bit_length()-1];x^=y;v^=b
        inv.append(v)
    def span(K):
        z=np.array([0],'i4')
        for a in K:z=np.r_[z,z^np.int32(a)]
        return i32(z)
    assert len(ker) in (12,16,20,24) and len(basis)==int(P.max()).bit_length()
    return span(inv),span(ker)
def quads(n,l):
    return np.array([[a,a+1,a+8,a+9] for v in range(0,n,16) for a in ([v,v+2,v+4,v+6] if l==10 else [v,v+2,v+4]) if a+9<n],int).reshape(-1,4)
def terminal(z,tag,P,l,K=40):
    # Keep whole banks together. At most 256 MiB through r20. The optional
    # r24 L12 path needs one 16-row bank (1 GiB). No r24 run is claimed.
    cap=max(16,min(2048,1<<(26-(30-int(P.max()).bit_length()))))
    if len(z)>cap:
        tiles=[terminal(z[i:i+cap],tag[i:i+cap],P,l,K) for i in range(0,len(z),cap)]
        return tuple(t.cat(a) for a in zip(*tiles))

    n=len(z)
    inv,code=eliminate(P)
    raw=inv[tag]
    costs=t.empty((n,len(code)),device='cuda',dtype=t.float32)
    lib('coset',(len(code)//256,n),(256,1),z.contiguous(),code,raw,costs,len(code))
    top=costs.topk(K,largest=False).indices.int().contiguous()
    lead=top[:,0].clone()
    Q=quads(n,l)
    # Store only a small tile of meet-in-the-middle trials.
    for a in range(0,len(Q),32):
        ids=i32(Q[a:a+32])
        scores=t.empty((len(ids),K**3),device='cuda',dtype=t.float32)
        pick=t.empty_like(scores,dtype=t.int32)
        lib('triples',((K**3+255)//256,len(ids)),(256,1),top,costs,ids,scores,pick,K,len(code))
        arg=scores.argmin(1)
        ix=(pick[rngs(len(ids)),arg].long()[:,None]+rngs(4))%4
        rows=ids.gather(1,ix).long()
        vals=top[rows[:,:3],t.stack([arg%K,arg//K%K,arg//(K*K)],1)]
        lead[rows[:,:3]]=vals
        lead[rows[:,3]]=vals[:,0]^vals[:,1]^vals[:,2]
        del scores,pick
    if l==10: close_even(costs,lead)
    d=raw^code[lead]
    a=d[gpu(Q,t.long)]
    assert not bool((a[:,0]^a[:,1]^a[:,2]^a[:,3]).any())
    return (d[:,None]>>(6*rngs(5)))&63,costs[rngs(n),lead]
def close_even(costs,lead):
    # For L10, four closed quartets imply mask 15. Mask 14 needs zero
    # XOR across the eight even rows. Solve the best single pair repair,
    # then descend over weight-four moves in the intersection of both codes.
    n=len(lead)//16
    base=16*rngs(n)
    v=lead[:16*n].view(n,16)
    syn=v[:,0]^v[:,2]^v[:,4]^v[:,6]^v[:,8]^v[:,10]^v[:,12]^v[:,14]
    opts=[(a,b) for j in (0,2,4,6) for a in (j,j+8) for b in (j+1,j+9)]
    g=t.stack([sum(costs[base+k,v[:,k]^syn]-costs[base+k,v[:,k]] for k in pair) for pair in opts],1).argmin(1)
    take=base[:,None]+i32(opts)[g]
    lead[take]^=syn[:,None]
    # The common move may touch any codeword. Evaluate in small tiles.
    for j in (0,2,4,6):
        group=base[:,None]+i32([j,j+1,j+8,j+9])
        for a,b in ((0,2),(1,3)):
            ix=group[:,[a,b]]
            dy=lead[ix[:,0]]^lead[ix[:,1]]
            r=rngs(costs.shape[1]).int()
            z=costs[ix[:,0]]+costs[ix[:,1,None],dy[:,None]^r]
            best=z.argmin(1).int()
            lead[ix[:,0]]=best
            lead[ix[:,1]]=best^dy
    assert not bool((v[:,0]^v[:,2]^v[:,4]^v[:,6]^v[:,8]^v[:,10]^v[:,12]^v[:,14]).any())
