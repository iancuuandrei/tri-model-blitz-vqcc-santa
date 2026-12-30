# SPDX-License-Identifier: Apache-2.0
"""A regular in-place coordinate change on ten words for each RHS.
At any of the three sites, the B factor may vanish. A still works there.
The guaranteed pivot [B3]_3 is borrowed as the predicate and then restored.
No external source labels are fed to the physical program.
"""
from fan34 import *
from lift33 import mat as apply_chart
TAIL=(5,6,7)
@cache
def chart_pair(n,sites):
    raw=np.array([r for j in sites for r in remcols(n,j)]+np.eye(n,dtype=F.Z)[2*len(sites):].tolist(),dtype=F.Z)
    inv=F.invmat(raw)
    eq(F.lin(inv,raw),np.eye(n,dtype=F.Z))
    return raw,inv
def select(s,w,back,book,wound=False,cheap=False):
    a=w[:10];b=w[10:21];idx=Counter()
    for j in TAIL[::-1] if back else TAIL:
        d=ops(int(Z.delta(3,j)))
        pair=b[:2];saved=b[2:4]
        bb,aa,pp=map(flat,(pair,a[:2],saved))
        def on():
            # Invertible coordinates aj = [m3 A4]_j, bj=[B3]_j, p=[B3]_3.
            rem(s,a,j)
            for x in a[:2]:s.apply_linear(x,d)
            apply_chart(s,b,chart_pair(11,(j,3))[0].tolist())
            if not cheap:
                u=s.alloc(1);zero(s,bb,u)
                cswap(s,u,bb,aa);cswap(s,u,aa,pp)
                zero(s,pp,u);s.release(u)
        def off():
            if not cheap:
                u=s.alloc(1);zero(s,pp,u)
                cswap(s,u,aa,pp);cswap(s,u,bb,aa)
                zero(s,bb,u);s.release(u)
            apply_chart(s,b,chart_pair(11,(j,3))[1].tolist())
            for x in a[:2]:s.apply_linear(x,d[::-1])
            rem(s,a,j)
        t=s.t_count();on();assert s.live==865
        idx['predicate']+=s.t_count()-t
        t=s.t_count();native(s,pair,j)
        rows=[w[i:i+2] for i in (27+4*(j-4),29+4*(j-4))]
        items=[]
        for row,x in enumerate(rows):
            native(s,x,j)
            if back:add(s,pair[1],pair[0])
            tmp=s.alloc(24)
            s.emit_bipartite(bb,flat(x),tmp,[(u,u,v) for u,v in P.tensor_masks(24)])
            if back:add(s,pair[1],pair[0])
            s.swap(tmp,flat(x))
            m=s.hmr(tmp)
            if back:items.append((x,(m[:12],m[12:]),False,True))
            else:book[j,row]=m
        idx['products']+=s.t_count()-t
        if back:
            t=s.t_count();pt.narrow(s,pair,items,False)
            for row,x in enumerate(rows):
                v=flat(x)
                if wound and row==0 and j==7:v=v[1:]+v[:1]
                pt.pay(s,book.pop((j,row)),v)
            idx['joint_scale']+=s.t_count()-t
        for x in rows:native(s,x,j)
        native(s,pair,j)
        t=s.t_count();off();assert s.live==865
        idx['predicate']+=s.t_count()-t
    assert idx['predicate']==(0 if cheap else 3*188)
    return dict(idx)
def expected(src):
    dest=src.copy();flags=np.zeros(len(src),np.int32)
    a=src[:,:10].T.astype(np.int32);b=src[:,10:21].T.astype(np.int32)
    assert not Z.missing(Z.rem(b,3)).any()
    lost=np.zeros(len(src),bool)
    for k,j in enumerate(TAIL):
        den=Z.rem(b,j);miss=Z.missing(den)
        flags|=miss.astype(np.int32)<<k
        alt=Z.mul(int(Z.delta(3,j)),Z.rem(a,j))
        w=np.where(miss,alt,den)
        assert not Z.missing(w).any()
        for row in (0,1):
            t=27+4*(j-4)+2*row
            v=src[:,t:t+2].T.astype(np.int32)
            p=Z.km(w,v,j)
            dest[:,t:t+2]=p.T
            Z.eq(Z.ratio(p,w,j),v)
            lost |= miss & ~Z.missing(v)
    return dest,np.bincount(flags,minlength=8),int(lost.sum())
def boundary(x,y):
    v=x.copy()
    v[:,10:21]=y[:,10:21]
    v[:,23:27]=y[:,23:27]
    return v
def test(sources):
    xx=[];yy=[];cnt=np.zeros(8,np.int64);lost=0
    for v in sources:
        y,f,h=expected(v)
        xx.append(v);yy.append(y);cnt+=f;lost+=h
    return np.vstack(xx),np.vstack(yy),cnt.tolist(),lost
def regular(fast,info):
    for name,i,x in chunks(fast):
        reasons,d,n,_,_=P.run_76_batch(x.T.astype(np.int32))
        ok=[j for j,z in enumerate(reasons) if not z]
        grp=info.setdefault(name,Counter())
        grp['loaded']+=len(reasons);grp['admitted']+=len(ok)
        if not ok:continue
        X,Y,ct=stages(d[:,ok],n[:,ok])
        grp['leading_zeros']+=ct['zero_lc_any_admitted']
        if i%20480==0:print('VERIFIED',name,i,len(ok),flush=True)
        yield boundary(X,Y)
def balanced(fast):
    rng=np.random.default_rng(7634671)
    for k in range(1 if fast else 50):
        n=64 if fast else 2048
        src=rng.integers(0,4096,(n,71),dtype=F.Z)
        pattern=np.arange(n)%8
        for start,r,sites in ((0,10,TAIL),(10,11,(3,*TAIL))):
            p=src[:,start:start+r].T.copy()
            for h,j in enumerate(sites):
                v=p[2*h:2*h+2]
                v[0,Z.missing(v)]=1
                if j==3:continue
                missing=(pattern>>(j-5))&1
                if start:v[:,missing!=0]=0
                else:v[:,(missing==0)&(np.arange(n)%3==0)]=0
            src[:,start:start+r]=F.lin(chart_pair(r,sites)[1],p).T
        yield src
def experiment(inputs):
    x,y,freq,loss=test(inputs)
    n=len(x);w=[list(range(i,i+12)) for i in range(0,852,12)]
    bits=model.pack(x.T);ext=[bits[7*i]^bits[519-i] for i in range(13)]
    s=g.ExactGateSim(list(bits)+ext,n,24,865)
    fast30.enter(s);init=s.v.copy();book={}
    f=select(s,w,False,book)
    model.equal(s,w,y.T)
    assert len(s.hmr_targets)==144 and len(book)==6 and s.v[852:865]==ext
    m=s.next_mid;ops0=s.ops.copy();v=s.t_count();phase=model.ag.phase_probe(s,852);poi=s.ops.copy()
    b=select(s,w,True,book)
    fast30.leave(s)
    assert s.v==init and not s.hmr_targets and not book
    rec=model.ag.measurement(s,init,phase,ops0,m,n,v,s.t_count()-v,poi)
    rec.update(forward=f,backward=b,source_sha=sha(x),result_sha=sha(y),
               pending_at_probe=144,charged_local_T=s.t_count(),untouched_spectators=13,
               forced_patterns=freq,unguarded_loss=loss)
    s=g.ExactGateSim(list(model.pack(x[:13].T))+[0]*13,13,24,865);book={}
    select(s,w,False,book)
    try:select(s,w,True,book,wound=True)
    except AssertionError as e:
        assert 'HMR sign mismatch' in str(e)
        rec['rotated_payment']=str(e)
    else:raise AssertionError('rotated payment escaped')
    print('VERIFIED',n,f,b,rec['charged_local_T'],rec['peak_Q'],rec['sign_lane_pairs'],freq,loss,flush=True)
    return rec
if __name__=='__main__':
    quick='--fast' in sys.argv
    info={}
    h=experiment(balanced(quick))
    assert h['forced_patterns']==[h['rows']//8]*8
    v=experiment(regular(quick,info))
    assert h['charged_local_T']==v['charged_local_T'] and h['peak_Q']==v['peak_Q']==889
    result('select',dict(gate=v,groups=info,synthetic=h),
           dict(scope='Reversible scaled coordinates after source restoration. Does not provide both projected products for each j.'))
