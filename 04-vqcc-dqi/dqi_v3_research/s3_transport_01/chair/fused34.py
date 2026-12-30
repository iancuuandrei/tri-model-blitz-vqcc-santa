# SPDX-License-Identifier: Apache-2.0
"""A complete matched-interface microbenchmark for an encoded suffix
and its three B projections. Compare independent and fused implementations.
The optional chain leaves coefficient pairs in a DIFFERENT reversible
representation between the two legs. The ordinary form preserves them.
"""
from select34 import *
from pair import cadd
@cache
def projection_chart():
    # The degree 8 and 9 coefficients are paired as a third evaluation.
    V=np.array([[weight(p,j) for j in TAIL] for p in (0,1,3)],dtype=F.Z)
    M=np.kron(V,np.eye(2,dtype=F.Z))
    N=F.invmat(M)
    eq(F.lin(M,N),np.eye(6,dtype=F.Z))
    return M.tolist(),N.tolist()
def wires(w,j,z):
    t=j-5
    x=31+4*t+2*z;y=55+7*z+2*t
    return w[x:x+2],w[y:y+2]
def reference(s,w,back,book):
    b=w[10:21];idx=Counter()
    def inject():
        for j in TAIL:
            rem(s,b,j)
            for row in (0,1):
                y=w[55+7*row:61+7*row]
                x=wires(w,j,row)[0]
                s.emit_bipartite(flat(b[:2]),flat(x),flat(y),
                    primitive(j,tuple(weight(p,j) for p in (0,1,3))))
            rem(s,b,j)
    if not back:inject()
    v=select(s,w,back,book)
    if back:inject()
    return dict(v,projections=594)
def fused(s,w,back,book,chain=False,damage=None):
    a=w[:10];b=w[10:21];idx=Counter()
    def entry(inv):
        if not inv:
            apply_chart(s,b,chart_pair(11,(3,*TAIL))[0].tolist())
            apply_chart(s,a,chart_pair(10,TAIL)[0].tolist())
        for h,j in enumerate(TAIL):
            d=ops(int(Z.delta(3,j)))
            for x in a[2*h:2*h+2]:s.apply_linear(x,d[::-1] if inv else d)
        if inv:
            apply_chart(s,a,chart_pair(10,TAIL)[1].tolist())
            apply_chart(s,b,chart_pair(11,(3,*TAIL))[1].tolist())
    if not chain or not back:entry(False)
    for k in (55,62):apply_chart(s,w[k:k+6],projection_chart()[1])
    for j in TAIL[::-1] if back else TAIL:
        i=2*(j-5)
        pair=b[i+2:i+4]
        prev=b[i:i+2] if chain else b[:2]
        bb,aa,pp=map(flat,(pair,a[i:i+2],prev))
        rows=[wires(w,j,row) for row in (0,1)]
        def flag(x):
            u=s.alloc(1);zero(s,x,u)
            idx['zero']+=23;return u
        def put(u):
            # Undo the A product only on fallback. No zero target assumed.
            for x,y in rows:
                add(s,flat(x),flat(y))
                if damage!='skip':cadd(s,u,flat(x),flat(y))
            idx['correction']+=48
        def exchange(u,inv):
            if inv:
                cswap(s,u,aa,pp);cswap(s,u,bb,aa)
            else:
                cswap(s,u,bb,aa);cswap(s,u,aa,pp)
            idx['moves']+=48
        def settle(m,u):
            check=[u]
            if damage=='mask' and back and j==7:s.x(u)
            pt.pay(s,m,check)
        t=s.t_count()
        if not back or not chain:
            u=flag(bb)
            if back:
                settle(book.pop((j,'active')),u);put(u)
            exchange(u,False)
            tag=s.hmr(u)
        else:
            u=flag(pp)
            settle(book.pop((j,'active')),u);put(u)
            tag=s.hmr(u)
        assert s.live==865
        start=s.t_count()
        native(s,pair,j);items=[]
        for row,(x,_) in enumerate(rows):
            native(s,x,j)
            if back:add(s,pair[1],pair[0])
            tmp=s.alloc(24)
            s.emit_bipartite(bb,flat(x),tmp,[(u,u,v) for u,v in P.tensor_masks(24)])
            if back:add(s,pair[1],pair[0])
            s.swap(tmp,flat(x));m=s.hmr(tmp)
            if back:items.append((x,(m[:12],m[12:]),False,True))
            else:book[j,row]=m
        idx['products']+=s.t_count()-start
        if back:
            start=s.t_count()
            pt.narrow(s,pair,items,False)
            for row,(x,_) in enumerate(rows):pt.pay(s,book.pop((j,row)),flat(x))
            idx['joint_scale']+=s.t_count()-start
        for x,_ in rows:native(s,x,j)
        native(s,pair,j)
        v=flag(pp)
        settle(tag,v)
        if not back:put(v)
        if back or not chain:exchange(v,True)
        if not back:book[j,'active']=s.hmr(v)
        else:
            zero(s,bb,v);s.release(v)
            idx['zero']+=23
        assert s.live==865
    for k in (55,62):apply_chart(s,w[k:k+6],projection_chart()[0])
    if not chain or back:entry(True)
    return dict(idx)
def oracle(src,chain):
    dst,freq,lost=expected(src)
    a=src[:,:10].T.astype(np.int32);b=src[:,10:21].T.astype(np.int32)
    pivot=Z.rem(b,3)
    for j in TAIL:
        bj=Z.rem(b,j);miss=Z.missing(bj)
        for row in (0,1):
            o=31+4*(j-5)+2*row
            prod=Z.km(bj,src[:,o:o+2].T.astype(np.int32),j)
            for h,p in enumerate((0,1,3)):
                k=55+7*row+2*h;dst[:,k:k+2]^=Z.mul(weight(p,j),prod).T.astype(F.Z)
        if chain:
            aj=Z.mul(int(Z.delta(3,j)),Z.rem(a,j))
            i=2*(j-5)
            dst[:,i:i+2]=np.where(miss,pivot,aj).T
            dst[:,10+i:12+i]=np.where(miss,0,pivot).T
            pivot=np.where(miss,aj,bj)
            assert not Z.missing(pivot).any()
    if chain:dst[:,16:18]=pivot.T
    return dst,freq,lost
def measure(x,y,mode):
    n=len(x);w=[list(range(i,i+12)) for i in range(0,852,12)]
    bits=model.pack(x.T);ext=[bits[7*i]^bits[519-i] for i in range(13)]
    s=g.ExactGateSim(list(bits)+ext,n,24,865)
    fast30.enter(s);init=s.v.copy();book={}
    def circuit(back):
        t=s.t_count()
        v=reference(s,w,back,book) if mode=='separate' else fused(s,w,back,book,mode=='chain')
        assert s.t_count()-t==sum(v.values()),v
        return v
    f=circuit(False)
    model.equal(s,w,y.T)
    pending=len(s.hmr_targets)
    assert pending==(144 if mode=='separate' else 147) and s.v[852:865]==ext
    m=s.next_mid;ops0=s.ops.copy();v=s.t_count();phase=model.ag.phase_probe(s,852);poi=s.ops.copy()
    b=circuit(True)
    fast30.leave(s)
    assert s.v==init and not s.hmr_targets and not book
    rec=model.ag.measurement(s,init,phase,ops0,m,n,v,s.t_count()-v,poi)
    rec.update(forward=f,backward=b,source_sha=sha(x),result_sha=sha(y),
               pending_at_probe=pending,charged_local_T=s.t_count(),untouched_spectators=13,
               coefficients_in_input_basis=(mode!='chain'))
    print('VERIFIED',mode,n,f,b,rec['charged_local_T'],rec['peak_Q'],rec['sign_lane_pairs'],flush=True)
    return rec
def gather3(sources):
    xx=[];yy=[];zz=[];tot=np.zeros(8,np.int64);lost=0
    for v in sources:
        y,f,h=oracle(v,False);z,f2,h2=oracle(v,True)
        assert h==h2 and (f==f2).all() and (y[:,21:]==z[:,21:]).all()
        xx.append(v);yy.append(y);zz.append(z)
        tot+=f;lost+=h
    return np.vstack(xx),np.vstack(yy),np.vstack(zz),tot.tolist(),lost
def batch(gen,controls):
    x,y,z,counts,lost=gather3(gen)
    data={name:measure(x,z if name=='chain' else y,name) for name in ('separate','eager','chain')}
    assert data['eager']['result_sha']==data['separate']['result_sha']
    assert all(v['peak_Q']==889 for v in data.values())
    if controls:
        w=[list(range(i,i+12)) for i in range(0,852,12)]
        for chain,expect in [(False,y),(True,z)]:
            for damage in ('skip','mask'):
                book={};s=g.ExactGateSim(list(model.pack(x[:64].T))+[0]*13,64,24,865)
                fused(s,w,False,book,chain,damage)
                if damage=='skip':
                    diff=[s.v[i]^b for i,b in enumerate(model.pack(expect[:64].T))]
                    bad=0
                    for a in diff:bad|=a
                    assert bad.bit_count()==56
                    data['chain' if chain else 'eager']['skip_failed_lanes']=bad.bit_count()
                else:
                    try:fused(s,w,True,book,chain,damage)
                    except AssertionError as e:
                        assert 'HMR sign mismatch' in str(e)
                        data['chain' if chain else 'eager']['flipped_mask']=str(e)
                    else:raise AssertionError('missing payment escaped')
    return dict(programs=data,patterns=counts,unguarded_loss=lost,matched_delta=data['separate']['charged_local_T']-data['eager']['charged_local_T'])
if __name__=='__main__':
    quick='--fast' in sys.argv
    info={};s=batch(balanced(quick),True)
    h=batch(regular(quick,info),False)
    assert h['matched_delta']==s['matched_delta']
    print('VERIFIED normalized suffix and B projections',h['matched_delta'],info)
    result('fused',dict(real=h,groups=info,synthetic=s),
           dict(scope='Three-site scaled suffix and additive B projections with arbitrary prior data. Only separate and eager have the same midpoint. No claim against #76.'))
