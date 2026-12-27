# SPDX-License-Identifier: Apache-2.0
"""GF(2), separability and sequential ANGLE cost accountant. No circuit files."""
from lab import *

def bits(q):
    assert np.all(q>>6==(q>>5)&1)
    return ((q[:,:,None]>>np.arange(6,dtype='u1'))&1).reshape(len(q),-1)
def vectors(x):
    return [int.from_bytes(r,'little') for r in np.packbits(x.T,axis=1,bitorder="little")]
def add(d,x,tag):
    while x:
        n=x.bit_length()-1
        if n not in d:
            d[n]=x,tag
            return None
        y,c=d[n]; x^=y;tag^=c
    return tag
def span(seq):
    d={}
    for x in seq: add(d,x,0)
    return d
def rank(x): return len(span(vectors(x)))
def affine(n):
    return vectors(np.column_stack((np.ones(n,dtype='u1'),((np.arange(n)[:,None]>>np.arange((n-1).bit_length()))&1))))
def independent(x,base=()):
    d=span(base);keep=[];tags=[]
    for i,v in enumerate(vectors(x)):
        tag=add(d,v,1<<len(keep))
        if tag is None:
            tag=1<<len(keep);keep.append(i)
        else: tag^=1<<len(keep)
        tags.append(tag)
    mat=((np.array(tags,dtype=np.uint64)[None,:]>>np.arange(len(keep),dtype=np.uint64)[:,None])&1).astype('u1')
    return keep,mat
def mixed(x,m=8):
    g=x.reshape(-1,m,x.shape[1])
    return (g[1:,1:]^g[:1,1:]^g[1:,:1]^g[:1,:1])
def separability(x):
    # 128 possible low masks after setting low[0]=0. Fit the high bit per bank independently.
    assert len(x)%8==0
    packed=np.packbits(x.reshape(-1,8,x.shape[1]),axis=1,bitorder='little')[:,0]
    masks=np.arange(0,256,2,dtype='u1')
    dist=np.bitwise_count(masks[:,None]^np.arange(256,dtype='u1')[None,:])
    v=np.minimum(dist,8-dist)[:,packed].sum(1)
    return v.min(0).tolist()
def packrank(f):
    # Exact rank factorization of one high x low matrix over GF(2).
    result=[]
    f=f.copy()
    while f.any():
        i,j=divmod(f.argmax(),f.shape[1]); x=f[:,j].copy();y=f[i].copy()
        f^=x[:,None]&y
        result.append((x,y))
    return result
def cost(x,m=8,witness=False):
    # Compile an XOR of the sequential difference. Basis changes are free CNOTs.
    # Mixed pairs (a*b XOR c*d) = (a XOR d)*(c XOR b) XOR a*c XOR d*b.
    n=x.shape[0]; h=(n+m-1)//m
    z=np.pad(x,((0,m*h-n),(0,0))).reshape(h,m,-1)
    if n%m: z[-1,n%m:]=z[-1,:1]^z[0,n%m:]^z[0,:1]
    mix=z^z[:,:1]^z[:1]^z[:1,:1]
    flat=mix.reshape(h*m,-1)
    keep,T=independent(flat)
    assert np.array_equal(flat,flat[:,keep]@T&1)
    hi=z[:,0,:].copy();lo=z[0,:,:]^z[0,0,:]
    terms=[];pairs=0;high=[];low=[];sched=[]
    for r,j in enumerate(keep):
        F=packrank(mix[:,:,j]);terms.append(len(F))
        if len(F)%2: F.append((np.zeros(h,'u1'),np.zeros(m,'u1')))
        for (a,b),(c,d) in zip(F[::2],F[1::2]):
            pairs+=1
            high.extend([a,c]);low.extend([b,d])
            hi^=(a&c)[:,None]&T[r];lo^=(b&d)[:,None]&T[r]
            sched.append((a,b,c,d,T[r]))
    if witness:
        trial=hi[:,None,:]^lo[None,:,:]
        for a,b,c,d,t in sched:
            prod=(a[:,None]^d)&(c[:,None]^b)
            trial^=prod[:,:,None]&t
        assert np.array_equal(trial,z)
    ph=h-1-(h-1).bit_length();pl=m-1-(m-1).bit_length()
    def charge(vecs,correction):
        A=affine(len(correction))
        return len(span(A+vectors(np.column_stack(vecs+[correction]))))-len(A)
    sh=charge(high,hi);sl=charge(low,lo)
    width=(h-1).bit_length()+(m-1).bit_length()+35+ph+pl+2
    # Plain monomial caches over two down-sets + two controls. No steering assumption.
    return dict(m=m,H=h,output_rank=len(keep),mixed_high=rank(mix.reshape(h,-1)),
                paired_writes=pairs,ranks=terms,pure_anf=[ph,pl],pure_span=[sh,sl],
                span_proxy=pairs+sh+sl,anf_proxy=pairs+ph+pl,anf_width=width)
def batch_array(q):
    q=np.pad(q,((0,0),(0,(-q.shape[1])%5)))
    return list(np.split(bits(q),q.shape[1]//5,axis=1))
def info(x,p,detail):
    a=affine(len(x));A=vectors(x);P=vectors(p);d=p^x
    raw=cost(x,8,detail)
    delta=cost(d,8,detail)
    value=dict(raw_rank=len(span(A)),affine_rank=len(span(a+A))-len(a),
        incremental_rank=len(span(a+P+A))-len(span(a+P)),
        delta_affine_rank=len(span(a+vectors(d)))-len(a),
        M8=raw,transition_M8=delta)
    if detail:
        value['H_current_given_prev_address']=0
        # empirical word entropy given previous, without address
        def H(arr):
            counts=np.unique(np.packbits(arr,axis=1),axis=0,return_counts=True)[1]/len(arr)
            return -(counts*np.log2(counts)).sum()
        value.update(H_current_given_prev=float(H(np.hstack((p,x)))-H(p)),
            sep_distance=separability(x),delta_sep_distance=separability(d),
            single=[rank(mixed(b).reshape(len(x)//8-1,-1)) for b in np.split(x,5,axis=1)])
        if len(x)==1840:
            value['transition_M32']=cost(d,32,True)
            assert value['transition_M32']['anf_width']<=128
    return value
def audit(q,detail=True):
    assert len(q)%8==0
    z=bits(q); A=vectors(z);aff=affine(len(z))
    p=np.zeros((len(z),30),'u1');batches=[]
    for x in batch_array(q):
        batches.append(info(x,p,detail));p=x
    def series(k): return [v[k] for v in batches]
    def group(k,f):return [v[k][f] for v in batches]
    out=dict(addresses=len(q),angles=q.shape[1],canonical=True,rank=len(span(A)),
        rank_mod_affine=len(span(aff+A))-len(aff),local=series('affine_rank'),conditional=series('incremental_rank'),
        delta=series('delta_affine_rank'),mixed=group('M8','mixed_high'),delta_mixed=group('transition_M8','mixed_high'),
        writes=group('transition_M8','paired_writes'),CCX8=sum(group('transition_M8','span_proxy')),
        CCX8_anf=sum(group('transition_M8','anf_proxy')),width8=batches[0]['transition_M8']['anf_width'])
    if detail:
        out.update(sep=sum(map(sum,series('sep_distance'))),delta_sep=sum(map(sum,series('delta_sep_distance'))),
              separable_planes=sum(z.count(0) for z in series('sep_distance')),separable_delta_planes=sum(z.count(0) for z in series('delta_sep_distance')))
        if len(q)==1840:out.update(CCX32=sum(group('transition_M32','anf_proxy')),width32=batches[0]['transition_M32']['anf_width'])
    return out,batches
def full(path):
    d=load(path);q=d["angle_words"];out,rows=audit(q)
    rec=json.loads(Path(path).with_suffix('.official.json').read_text())
    assert rec['sha256']==sha(path)
    lam=rec['metrics']['lambda_eff'];s=rec['resources'];qcost=s["Q"];t=s["T"]
    score=lambda v:lam*qcost*(t+2*v)/1e6
    out.update(sha256=sha(path),threshold={str(k):math.ceil((k*1e6/(lam*qcost)-t)/2)-1 for k in (195,220,230,240,255)},
               score8_M=score(out['CCX8']),score32_M=score(out['CCX32']))
    dump(Path(path).with_suffix('.audit.json'),dict(summary=out,per_loader=rows,official=rec,system=stats()))
    print(path,encode(out),flush=True)
if __name__=="__main__":
    for f in sys.argv[1:] or files:full(f)
