# SPDX-License-Identifier: Apache-2.0
"""Witnesses for the supplied-control DQI cut. Word identities, no gate emitter."""
import sys
import hashlib
import json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import seven as j
np, mul, I, eq = j.np, j.mul, j.I, j.eq
HERE=Path(__file__).resolve().parent
XOR=np.bitwise_xor.reduce
grid=np.arange(4096,dtype=np.int32)
parity=np.array([i.bit_count()&1 for i in range(4096)],dtype=np.uint8)

def advance(d,b,L,M):
    h=j.blank(len(d)+1,d.shape[1])
    h[:-1]=mul(d,L)
    h[1:]^=mul(d,M)
    if len(b):
        h[2:]^=b
    return h

def peel(d,b):
    # Euclidean division in X=1/z, in descending order in X.
    inv=I[b[0]]
    L=mul(d[0],inv)
    M=mul(d[1]^(mul(b[1],L) if len(b)>1 else 0),inv)
    q=d[2:].copy()
    if len(b)>1:
        q^=mul(M,b[1:])
    if len(b)>2:
        q[:-1]^=mul(L,b[2:])
    return q,L,M

def mirror(d,b):
    # Reverse all symmetric step matrices. Return the other column and validity.
    good=d[0]!=0
    a=j.homogeneous(d.shape[1])
    p=a[:0]
    for i in range(len(b),0,-1):
        good &= b[0]!=0
        q,L,M=peel(d,b)
        a,p=advance(a,p,L,M),a
        d,b=b,q
    good &= d[0]==1
    return p,good

def slice_ratio(v,d,at,size):
    # Only requested coefficients, no raw prefix available on this port.
    inv=j.inv_series(d,at+size)
    return np.stack([XOR(mul(v,inv[k-len(v)+1:k+1][::-1]),axis=0)
                     for k in range(at,at+size)])

def step(d,b,e):
    y=I[e[0]]
    L=mul(y,I[d[0]])
    M=mul(mul(j.sq(y),e[1])^mul(d[1],L),I[d[0]])
    return advance(d,b,L,M)

def pivots(a,b,e):
    q=step(a,b,e)
    h0=mul(q[0],e[2])^mul(q[1],e[1])^mul(q[2],e[0])
    h1=mul(q[0],e[3])^mul(q[1],e[2])^mul(q[2],e[1])^mul(q[3],e[0])
    p=mul(I[a[0]],h0)
    r=mul(I[a[0]],h1^mul(a[1],p))
    d=step(q,a,(p,r))
    return d,q,p,(e[0]!=0)&(p!=0)

def residual(a,b,t):
    v,good=mirror(a,b)
    delta=slice_ratio(v,a,14,4)
    x=t^delta
    return np.stack([XOR(mul(a[:i+1],x[i::-1]),axis=0) for i in range(4)]),good

def forward(a,b,t):
    e,good=residual(a,b,t)
    d,q,p,ok=pivots(a,b,e)
    assert (good&ok).all()
    return d,q,p

def inverse(d,q):
    # No selector history, old A,B or raw values are used.
    v,good=mirror(d,q)
    a=peel(d,q)[0]
    b=peel(q,a)[0]
    t=slice_ratio(v,d,14,4)
    return a,b,t,I[a[0]],good

def wire_indices(m):
    a,b=[0],[]
    for i in range(m):
        a,b=[2*i+1,2*i+2]+b,a
    return a,b

L7,R7=wire_indices(7)
L9,R9=wire_indices(9)
assert L9==[17,18]+L7 and R9==[15,16]+R7
CUT=L7+R7
END=L9+R9
def transform(words,c,packet,back):
    out=words.copy()
    p=packet.copy()
    z=words[:,c]
    if back:
        d,q=z[L9],z[R9]
        eq(packet[c],I[d[0]])
        a,b,t,h,good=inverse(d,q)
        assert good.all()
        y=np.vstack((a,b,t))
        order=CUT+[15,16,17,18]
    else:
        a,b=z[L7],z[R7]
        eq(packet[c],I[a[0]])
        d,q,h=forward(a,b,z[15:19])
        y=np.vstack((d,q))
        order=END
    out[np.ix_(order,c)]=y
    p[c]=h
    assert not p[~c].any()
    eq(out[:,~c],words[:,~c])
    eq(out[19:],words[19:])
    return out,p

def rank_extend(basis,cols):
    for col in cols:
        while col:
            k=col.bit_length()-1
            prev=basis.get(k)
            if prev is None:
                basis[k]=col
                break
            col^=prev

def bits(x):
    for a in x:
        for i in range(12):
            yield int.from_bytes(np.packbits((a>>i)&1,bitorder='little').tobytes(),'little')

def rank_rows(matrix):
    basis={}
    rank_extend(basis,bits(matrix))
    return len(basis)

def physical_ranks(u,y,c,p,w,rc):
    # One column per binary function. Include 1 and c, the full occupied suffix,
    # and one reciprocal. Previous states are NOT arguments to transform().
    const=(1<<len(c))-1
    enable=int.from_bytes(np.packbits(c,bitorder='little').tobytes(),'little')
    a=list(bits(u))
    b=list(bits(y[:19]))
    pi=list(bits(p[None,:]))
    po=list(bits(w[None,:]))
    common=[const,enable]+a[19*12:]
    pre=a[:19*12]+pi
    post=b+po
    mu=[f&enable for f in pre]
    my=[f&enable for f in post]
    assert all(f^g==s^t for f,g,s,t in zip(pre,post,mu,my))
    def rank(*groups):
        base={}
        for g in groups:
            rank_extend(base,g)
        return len(base)
    joint=rank(common,pre,post)
    ans=dict(samples=len(c),active=j.pop(c),input=rank(common,pre),output=rank(common,post),
             joint=joint,joint_plus_masked_in=rank(common,pre,post,mu),
             joint_plus_masked_out=rank(common,pre,post,my),
             joint_plus_both=rank(common,pre,post,mu,my))
    ans['extra_for_masks']=ans['joint_plus_both']-joint
    ans['forward_increment']=joint-ans['input']
    ans['return_increment']=joint-ans['output']
    if rc is not None:
        ans['joint_plus_chart']=rank(common,pre,post,bits(rc))
    return ans

def reference_chart(s,a):
    # Test readout for chart witnesses only.
    m=len(a)-1
    missing=np.argmax(a[::-1]!=0,axis=0)
    return np.where(np.arange(m)[:,None]<missing,s[:m],s[m:2*m])

def samples():
    names=['in_ABT','out_DQ','in_ART','out_ARE','in_ABE','control','packet_A','packet_D']
    hashes={name:hashlib.sha256() for name in names}
    count=np.zeros(3,np.int64)
    hits={}
    picked=[]
    seeds=[]
    defect_ids=[]
    mask_ids=[]
    short_ids=[]
    short_changed=0
    for pos,v,c,a,b,t,d,q in j.batches7():
        n=len(c)
        s=v['S']
        index=pos+np.arange(n)
        lane=index[c]
        bad=a[-1]==0
        defect_ids.extend(lane[bad].tolist())
        mask_ids.extend(index[~c].tolist())
        short=(v['level']>=7)&(~c)
        if short.any():
            short_ids.extend(index[short].tolist())
            d7,q7=j.rows6(j.subset(v,short),7)
            raw=np.vstack((j.homogeneous(j.pop(short)),s[:14,short]))
            short_changed+=j.pop(np.any(raw[CUT]!=np.vstack((d7,q7)),axis=0))
        count+=[n,j.pop(c),j.pop(bad)]
        for name,sl in j.COHORTS.items():
            if name!='all':
                hits[name]=hits.get(name,0)+j.pop((lane>=sl.start)&(lane<sl.stop))
        u=np.vstack((j.homogeneous(n),s))
        u[np.ix_(CUT,c)]=np.vstack((a,b))
        p=np.zeros(n,np.int32)
        p[c]=I[a[0]]
        y,w=transform(u,c,p,False)
        eq(y[END][:,c],np.vstack((d,q)))
        eq(w[c],I[d[0]])
        r,z=transform(y,c,w,True)
        eq(r,u)
        eq(z,p)
        # Reconstruct the four old reference boundaries solely for checks.
        rec=reference_chart(s[:,c],a)
        ref=np.stack([XOR(mul(a,s[7+i:15+i,c][::-1]),axis=0) for i in range(4)])
        eq(residual(a,b,t)[0],ref)
        art=u.copy()
        art[np.ix_(R7,c)]=rec
        are=art.copy()
        are[np.ix_(range(15,19),c)]=ref
        abe=are.copy()
        abe[np.ix_(R7,c)]=b
        for key,x in zip(names,(u,y,art,are,abe,c,p,w)):
            hashes[key].update(j.canonical_bytes(x))
        take=(index<2304)|(~c)
        take[c]|=bad
        if take.any():
            picked.append([x[...,take] for x in (u,y,c,p,w,art[R7],index,abe)])
        seed=(lane<80)|bad
        if seed.any():
            seeds.append(np.vstack((a,b,t))[:,seed])
    h={name:value.hexdigest() for name,value in hashes.items()}
    old=j.rec6('recent')['VERIFIED']['sites']['7']
    assert (h['in_ART'],h['out_ARE'])==(old['port']['input_hash'],old['port']['output_hash'])
    assert (h['in_ABE'],h['out_DQ'])==(old['rows_E']['input_hash'],old['rows_E']['output_hash'])
    assert h['control']==old['control_sha'] and hits==old['active_cohorts']
    assert count.tolist()==[103078,102209,28]
    u,y,c,p,w,r,ix,abe=[np.concatenate(col,axis=-1) for col in zip(*picked)]
    stats={}
    for name,sel in [('active',c),('all',np.ones_like(c)),('off',~c)]:
        stats[name]=physical_ranks(u[:,sel],y[:,sel],c[sel],p[sel],w[sel],r[:,sel])
    assert stats['all']['forward_increment']==stats['all']['return_increment']==240
    assert stats['off']['forward_increment']==stats['off']['return_increment']==0
    assert stats['all']['extra_for_masks']==216
    assert (stats['all']['joint_plus_masked_in']==stats['all']['joint_plus_masked_out']
            ==stats['all']['joint_plus_both'])
    assert len(short_ids)==59
    raw_e={}
    for name,x in (('T',u),('E',abe)):
        joint=np.vstack((x[:,c],p[None,c],r[:,c]))
        joint_rank=rank_rows(joint)
        switch=x[:,c].copy()
        switch[R7]=r[:,c]
        left=rank_rows(joint[:72])
        right=rank_rows(np.vstack((switch,p[None,c])))
        assert joint_rank-left==joint_rank-right==84
        raw_e[name]=dict(B_bits=left,R_bits=right,joint_bits=joint_rank)
    tab=dict(rows=int(count[0]),active=int(count[1]),off=len(mask_ids),hits=hits,
             A7_zero=defect_ids,off_ids_sha=j.sha(np.array(mask_ids,dtype='<u4')),
             local_chart_linear_ranks=raw_e,short_after_7=len(short_ids),
             short_changed_data=short_changed,short_ids_sha=j.sha(np.array(short_ids,dtype='<u4')),
             sha256=h,word_failures=0,rank_selection_sha=j.sha(ix.astype('<u4')),rank=stats)
    return tab,np.hstack(seeds)

def affine_polynomials(alpha,beta,P,H):
    # In descending X: (X+alpha)P(chi), H(chi), chi=(X+alpha)(X+beta).
    def compose(poly):
        y=poly[:1].copy()
        for row in poly[1:]:
            z=j.blank(len(y)+2,y.shape[1])
            z[:-2]=y
            z[1:-1]^=mul(y,alpha^beta)
            z[2:]^=mul(y,mul(alpha,beta))
            z[-1]^=row
            y=z
        return y
    u=compose(P)
    return advance(u,u[:0],1,alpha),compose(H)

def hyperplanes(good):
    # Choose linearly independent affine equations on the full field grid.
    # Each returned half consists of 2^11 valid parameters.
    outside=np.flatnonzero(~good)
    start=int(outside[0]) if len(outside) else 0
    options=grid[1:]
    for pt in outside[1:]:
        options=options[parity[options&(int(pt)^start)]==0]
        if len(options)==0:
            return []
    chosen=[]
    basis={}
    for mask in options:
        mask=int(mask)
        const=1^int(parity[mask&start])
        if len(outside)==0 and mask==1:
            const=0
        old=len(basis)
        rank_extend(basis,[mask|(const<<12)])
        if len(basis)>old:
            chosen.append((mask,const))
        if len(chosen)==12:
            break
    return chosen

class Witness:
    def __init__(self,width):
        self.width=width
        self.base={}
        self.used=self.defect=self.checked=0
        self.hash=hashlib.sha256()
    def add(self,inp,out,good,bad):
        if self.ready():
            return
        outside=np.flatnonzero(~good)
        if len(outside)>24:
            return
        planes=hyperplanes(good)
        if not planes:
            return
        self.used+=1
        assert out.shape==(self.width,4096)
        # Coordinate-by-coordinate proof of an affine parameterization.
        # Inputs are affine over the field, hence also over the bits.
        eq(inp,inp[:,:1]^mul(inp[:,:1]^inp[:,1:2],grid))
        self.hash.update(j.canonical_bytes(inp[:,:2]))
        for mask,const in planes:
            use=parity[grid&mask]==const
            assert good[use].all() and j.pop(use)==2048
            self.checked+=1
            self.defect+=j.pop(bad&use)
            top=XOR(out[:,use],axis=1)
            self.hash.update(j.canonical_bytes(np.array([mask,const])))
            self.hash.update(j.canonical_bytes(top))
            rank_extend(self.base,[sum(int(a)<<(12*i) for i,a in enumerate(top))])
    def ready(self):
        return len(self.base)==12*self.width
    def report(self):
        return dict(width=self.width,rank=len(self.base),lines=self.used,
                    cubes=self.checked,defect_vertices_with_repeats=self.defect,
                    sha256=self.hash.hexdigest())

def constant(x):
    return np.broadcast_to(np.asarray(x,dtype=np.int32).reshape(-1,1),(len(x),len(grid)))

def cubes(seeds):
    rng=np.random.default_rng(763907)
    def draw(n):
        return rng.integers(1,4096,size=n,dtype=np.int32)
    fw=Witness(20)
    bw=Witness(20)
    order=np.argsort(seeds[7]!=0,kind='stable')
    for col in seeds[:,order].T:
        a,b=constant(col[:8]),constant(col[8:15])
        t=constant(col[15:])^mul(draw(4)[:,None],grid)
        v,good=mirror(a[:,:1],b[:,:1])
        delta=slice_ratio(v,a[:,:1],14,4)
        x=t^delta
        e=np.stack([XOR(mul(a[:i+1],x[i::-1]),axis=0) for i in range(4)])
        d,q,p,ok=pivots(a,b,e)
        fw.add(np.vstack((a,b,t,I[a[0]])),np.vstack((d,q,p)),good&ok,a[-1]==0)
        if fw.ready():
            break
    for i in range(120):
        alpha,beta=draw(2)
        if i%7==0:
            alpha=0
        P=constant(draw(5)).copy()
        H=constant(draw(5)).copy()
        H[-1]=1
        P[1:]^=mul(draw(4)[:,None],grid)
        H[:-1]^=mul(draw(4)[:,None],grid)
        d,q=affine_polynomials(alpha,beta,P,H)
        a,b,t,u,good=inverse(d,q)
        bw.add(np.vstack((d,q,I[d[0]])),np.vstack((a,b,t,u)),good,a[-1]==0)
        if bw.ready():
            break
    chart={s:Witness(7) for s in ('BT_RT','RT_BT','BE_RE','RE_BE')}
    for i in range(100):
        alpha,beta=draw(2)
        if i%7==0:
            alpha=0
        P=constant(draw(4))
        H=constant(draw(4)).copy()
        H[-1]=1
        H[:-1]^=mul(draw(3)[:,None],grid)
        a,b=affine_polynomials(alpha,beta,P,H)
        v,valid=mirror(a,b)
        z,ok=mirror(a,v)
        assert ok[valid].all()
        eq(z[:,valid],b[:,valid])
        # Holding T or E fixed is necessary at the corresponding boundary.
        for which,src,dual in [('B',b,v),('R',v,b)]:
            s=j.ag.solve(j.cut(dual,18),a,18)
            r=reference_chart(s,a)
            data,target=(src,r) if which=='B' else (r,src)
            for tag in ('T','E'):
                name=which+tag+'_'+('R' if which=='B' else 'B')+tag
                fixed=constant(draw(4))
                e=fixed
                if tag=='T':
                    x=fixed^s[14:18]
                    e=np.stack([XOR(mul(a[:k+1],x[k::-1]),axis=0) for k in range(4)])
                _,_,_,on=pivots(a,src,e)
                chart[name].add(np.vstack((a,data,fixed,I[a[0]])),target,
                                valid&on,a[-1]==0)
        if all(w.ready() for w in chart.values()):
            break
    result={name:w.report() for name,w in dict(fused_forward=fw,fused_back=bw,**chart).items()}
    assert all(w['rank']==12*w['width'] and w['defect_vertices_with_repeats'] for w in result.values())
    return result

def realize(s):
    # Every 18-moment prefix has a realization on at most 18 nonzero nodes.
    n=s.shape[0]
    assert n==18
    xs=np.arange(1,n+1,dtype=np.int32)
    V=j.blank(70,n)
    V[0]=1
    for i in range(1,70):
        V[i]=mul(V[i-1],xs)
    aug=np.hstack((V[:n],s.copy()))
    for i in range(n):
        assert aug[i,i]!=0
        aug[i]=mul(aug[i],I[aug[i,i]])
        c=aug[:,i].copy()
        c[i]=0
        aug^=mul(c[:,None],aug[i])
    weights=aug[:,n:]
    full=XOR(mul(V[:,:,None],weights[None,:,:]),axis=1)
    eq(full[:n],s)
    return dict(nonzero=np.count_nonzero(weights,axis=0).tolist(),
                nodes=xs.tolist(),weights=weights.T.tolist(),
                full_sha=j.sha(full.T.astype('<u2')))

def collisions(seeds,ids):
    # A true deficient seed. V -> V+t*A changes only S0 and leaves A intact
    # precisely on the normalized, unit Euclidean branch checked below.
    cols=seeds[:,seeds[7]==0]
    assert len(ids)==cols.shape[1]==28 and cols[6].all()
    results=[]
    example=None
    for ix,u in zip(ids,cols.T):
        one=u[:,None]
        v,ok=mirror(one[:8],one[8:15])
        assert ok.all()
        a=constant(u[:8])
        t=constant(u[15:])
        shifted=v^mul(a[:-1],grid)
        b,good=mirror(a,shifted)
        assert good[0]
        used=np.flatnonzero(good)
        aa,bb,tt=a[:,used],b[:,used],t[:,used]
        checked,valid=mirror(aa,bb)
        assert valid.all()
        eq(checked,shifted[:,used])
        s=j.ag.solve(j.cut(checked,18),aa,18)
        eq(s[1:],np.broadcast_to(s[1:,:1],s[1:].shape))
        eq(s[0]^s[0,0],used)
        e,_=residual(aa,bb,tt)
        eq(e,np.broadcast_to(e[:,:1],e.shape))
        d,q,p,on=pivots(aa,bb,e)
        assert on[0]
        alt=np.flatnonzero(on&(used!=0))
        results.append(len(alt))
        if not len(alt):
            continue
        assert np.all(np.any(q[:,alt]!=q[:,:1],axis=0))
        repaired=reference_chart(s,aa)
        eq(repaired[0],s[0])
        if example is None:
            k=int(alt[0])
            pick=[0,k]
            prefix=np.vstack((s[:14,pick],tt[:,pick]))
            example=dict(seed=ix,change_S0=int(used[k]),S0=prefix[0].tolist(),
                         A=u[:8].tolist(),B=bb[:,pick].T.tolist(),T=u[15:].tolist(),
                         uncorrected=prefix[7:14,0].tolist(),E=e[:,0].tolist(),
                         Q=q[:,pick].T.tolist(),D0=d[0,pick].tolist(),
                         output_packet=p[pick].tolist(),completion=realize(prefix))
    assert example is not None
    # Identical local data words, but controls and packets differ.
    a=j.homogeneous(1)
    b=a[:0]
    for _ in range(7):
        a,b=advance(a,b,1,0),a
    v,ok=mirror(a,b)
    assert ok.all() and not a[1:].any() and b[-1,0]==1
    t=np.array([1,0,0,0],np.int32)[:,None]
    first=np.vstack((j.ag.solve(j.cut(v,14),a,14),t))
    local=j.blank(19,1)
    local[CUT]=np.vstack((a,b))
    local[15:]=t
    assert local[0,0]==1 and local[1,0]==0
    pair=np.hstack((first,local[1:]))
    words=np.hstack((local,local))
    sel=np.array([True,False])
    packet=np.array([1,0],np.int32)
    y,w=transform(words,sel,packet,False)
    x,p=transform(y,sel,w,True)
    eq(x,words)
    eq(p,packet)
    assert np.any(y[:,0]!=y[:,1])
    clash=dict(local_input=local[:,0].tolist(),on_output=y[:,0].tolist(),
               off_output=y[:,1].tolist(),controls=[1,0],in_packets=packet.tolist(),
               out_packets=w.tolist(),completion=realize(pair))
    return dict(seed_count=len(ids),additional_cases=sum(results),
                seeds_with_alternative=sum(n!=0 for n in results),
                additional_per_seed=results,first=example,
                supplied_control=clash,shared_suffix_claim=False)

def algebra():
    # A[t] = (-1)^Tr(t). Sum over the values w=u²+u hits each nonzero
    # trace-zero element twice. Direct enumeration checks every multiplier.
    t=grid.copy()
    h=t.copy()
    for _ in range(11):
        h=j.sq(h)
        t^=h
    assert t.max()==1 and int(t.sum())==2048
    w=j.sq(grid[2:])^grid[2:]
    assert not t[w].any() and np.unique(w).size==2047
    # Walsh-Hadamard transform of the histogram, indexed by binary dual mask.
    vals=np.bincount(I[w],minlength=4096).astype(np.int32)
    size=1
    while size<4096:
        m=vals.reshape(-1,2*size)
        l,r=m[:,:size].copy(),m[:,size:].copy()
        m[:,:size]=l+r
        m[:,size:]=l-r
        size*=2
    assert vals[0]==4094
    minimum=int((4094-np.abs(vals[1:]).max())//2)
    assert minimum>2*407
    poly=[1,1]
    while len(poly)<8:
        poly.append(poly[-2]+2*poly[-1])
    assert sum(poly[1:])==407
    return dict(Walsh_max_abs=int(np.abs(vals[1:]).max()),minimum_per_bit=minimum,
                trace_zero_pairs=4094,pseudo_remainders=poly,
                bad_pivot_degree_pair=2*sum(poly[1:]),offset_degree=105,
                grid_degree_cap=2*sum(poly[1:])+105+1,
                forward_direction_bits=84,chart_direction_bits=36)

def ledger():
    archive=j.read(j.OLD6.parent/'free_width_arch_01'/'receipts'/'budget.json')
    cert=archive['CERTIFIED']
    assert cert['Q']==889 and cert['value_errors']==cert['phase_errors']==0
    a=archive['VERIFIED']
    old=a['stage_charged_means']
    assert abs(sum(old.values())-cert['charged_T'])<1e-8
    rate=a['R0']*889**2
    assert abs(rate*cert['charged_T']-cert['official_score'])<0.001
    chien=old['chien']
    s3=old['converter']+old['converter_return']
    prefix=j.read(j.OLD6/'astra_seven'/'receipt.json')['VERIFIED']['measured']
    assert (prefix['forward_T'],prefix['return_T'])==(7083,7143)
    closed=prefix['forward_T']+prefix['return_T']
    assert prefix['reverse_prep_T']==69 and prefix['forward_close_T']==39
    sites=j.rec6('recent')['VERIFIED']['sites']
    exchange=j.rec6('exchange')['VERIFIED']['sites']
    entries=[]
    for m in range(7,35,2):
        v=sites[str(m)]
        f,b=v['port'],v['rows_E']
        for op in (f,b):
            assert (op['forward_T'],op['return_T'])==(op['inside_fwd']+69,op['inside_back']+39)
            assert op['failed_values']==op['failed_phases']==op['unclean_scratch']==0
        # Independently price the four scalings, diagonal, strict triangular
        # block and middle product. Pivots from the verified row receipts.
        unit=4*42+12+(5+m+3)*(42+12)
        assert f['inside_fwd']==f['inside_back']==unit
        assert (b['inside_fwd'],b['inside_back'])==(84*m+1302,84*m+1326)
        for tag in ('raw','projected'):
            r=exchange[str(m)]['rank'][tag]
            assert r['joint']-r['R']==r['joint']-r['B']==12*m
        inside=2*unit+b['inside_fwd']+b['inside_back']
        entries.append(dict(m=m,projection_each=unit,rows_fwd=b['inside_fwd'],
                 rows_back=b['inside_back'],inside=inside,clean_chart_rank=48*m,
                 comparator=inside+48*m))
    blocks=sum(e['inside'] for e in entries)
    rank=sum(e['clean_chart_rank'] for e in entries)
    assert (closed,blocks,rank)==(14226,131208,13440)
    first=entries[0]
    assert first['comparator']==6120 and all(r['comparator']==324*r['m']+3852 for r in entries)
    base=closed+blocks
    # Analytic direction lower bound and independent degree-only bound.
    each=84-1+36//2
    forward=240-1+84//2
    back=240+11-2
    bit7=first['inside']+4*each
    assert (each,forward,back,bit7)==(101,281,249,6188)
    stronger=rank+4*(each-84)
    chart_M=rank//12+4*3
    fullcap=285e9/rate
    frontcap=fullcap-chien
    avail=frontcap-closed
    legacy=s3+6084+654
    assert abs(frontcap-base-113316.4250819399)<1e-7
    assert abs(frontcap-base-rank-99876.4250819399)<1e-7
    stats=dict(archive=cert['archive'],prefix=closed,prefix_without_local_packet=closed-108,
               sites=entries,regular=base,rank_all=rank,rank_all_with_only_first_tightened=stronger,
               site7=dict(internal=first['inside'],two_test_pairs_gross=first['inside']+2*108,
                 inherited_rank_floor=first['comparator'],closed_0_9=closed+first['comparator'],
                 degree_only_chart=93,degree_only_separate=first['inside']+4*93,
                 strengthened_chart=each,separate=bit7,closed_0_9_separate=closed+bit7,
                 fused_forward_T_min=forward,fused_back_T_min=back,fused_total_T_min=forward+back,
                 degree_only_fused_both=2*(240+11-2),with_all_masks_each_min=456,
                 scalar_only_fused_each_M_min=23,scalar_only_charts_each_M_min=10))
    budget=dict(assume_Q=889,zero_errors=True,rate=rate,keep_chien_T=chien,legacy_S3_T=s3,
                all_T_exclusive=fullcap,except_Chien_T_exclusive=frontcap,
                fourteen_fused_plus_rest_exclusive=avail,
                separate_missing_exclusive=frontcap-base,
                separate_after_rank_exclusive=frontcap-base-rank,
                separate_after_stronger_rank_exclusive=frontcap-base-stronger,
                after_stronger_with_legacy_exit_exclusive=frontcap-base-stronger-legacy,
                legacy_exit_assumption=legacy,affine_site_cost_coefficients=[14,182],
                max_g7_exclusive_slope324_legacy=(avail-182*324-legacy)/14,
                max_slope_exclusive_g7_6120_legacy=(avail-14*6120-legacy)/182,
                all_14_legacy_max_T_exclusive=avail-legacy,
                all_14_legacy_scalar_only_42T_integer_max=int((avail-legacy)//42),
                all_14_legacy_symmetric_M_per_sense_max=int((avail-legacy)//84),
                separate_scalar_chart_M_min=chart_M,at_42T_per_scalar_chart_T_min=42*chart_M,
                remaining_after_scalar_charts_exclusive=frontcap-base-42*chart_M,
                deficit_scalar_charts_even_with_only_S3=base+42*chart_M+s3-frontcap)
    return stats,budget

def main():
    source=j.sha(j.data6())
    assert source=='4287662131e3d3ee235fc92cbe21abce321950db447ee554f4bd4d903ec979f8'
    record,limits=ledger()
    checks=algebra()
    data,seeds=samples()
    print('VERIFIED word paths',data['rows'],data['active'],data['off'],data['short_changed_data'],flush=True)
    examples=collisions(seeds,data['A7_zero'])
    assert (examples['seeds_with_alternative'],examples['additional_cases'])==(22,39)
    faces=cubes(seeds)
    print('VERIFIED cube ranks',{k:v['rank'] for k,v in faces.items()},flush=True)
    print('VERIFIED floors',record['site7'],flush=True)
    scope=('DQI 7→9 cu c furnizat, pe perechi unitare, și identitate pe date ocupate la c=0. '
           'Limitele cu direcții și cuburi cer exactitate pe toată familia admisă și fără acces la coadă. '
           'Modelul binar fixează rezultatele HMR și contorizează câte un produs binar nou per T.')
    missing=['Implementarea reversibilă, HMR, fazele și lățimea globală.',
             'Producerea lui c și tratarea coerentă a opririlor și salturilor.',
             'Celelalte 13 treceri fuzionate, ieșirea și integrarea cu Chien.']
    v=dict(scope=scope,input_sha=source,trajectories=data,counterexamples=examples,
           affine_cubes=faces,algebra=checks,ledger=record,gates=None,HMR=None,global_Q=None)
    p=dict(assumption='Chien fix, prefix închis o singură dată. Costurile vechi S3 + 6084 + 654 sunt un scenariu separat.',
           budget_285=limits,gates=None,HMR=None,global_Q=None,complete_T=None,
           new_score=None,missing=missing,build=False,net_saving=None)
    summary=dict(rows=data['rows'],active=data['active'],bypass=data['off'],
                 active_A7_zero=len(data['A7_zero']),short_after_7=data['short_after_7'],
                 rank_each=240,extra_rank_masked_both=216,collision_seeds=22,alternatives=39,
                 output_sha=data['sha256']['out_DQ'],gates=None,HMR=None,global_Q=None,**record['site7'])
    handoff=dict(track='astra_bound',scope=scope,verified=summary,projected=p,
                 missing=missing,build=False,net_saving=None)
    for name,payload in [('receipt.json',dict(VERIFIED=v,PROJECTED=p)),('handoff.json',handoff)]:
        path=HERE/name
        text=json.dumps(payload,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
        path.write_text(text,encoding='utf-8')
        assert json.loads(path.read_text(encoding='utf-8'))==payload
    print('PROJECTED separate balance',limits['separate_after_stronger_rank_exclusive'],
          'fused envelope',limits['fourteen_fused_plus_rest_exclusive'],flush=True)

if __name__=='__main__':
    main()

