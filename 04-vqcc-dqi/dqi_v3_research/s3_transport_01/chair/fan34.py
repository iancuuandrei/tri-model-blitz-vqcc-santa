# SPDX-License-Identifier: Apache-2.0
"""Change the final public fan in the R33 uniform four-frame product.
Output the coefficient V8 and sigma=V9 without another product.
The extra word is an XOR result, not a clean scratch allocation.
"""
from supplement import *
def share(s,xs,ws,signs):
    for pos,p in enumerate((0,1,3)):
        for i in range(2):axpy(s,xs[i],signs[2*pos+i],ws[p])
def work(s,w,rev,record=None,damage=None):
    a=w[:10];b=w[10:21];q=b[:2];r=w[21:23]
    h=w[23:27];eta=w[27:43];x=w[43:55];v=w[55:69]
    costs=Counter()
    def before(row):
        # A4*eta contributes to U0...U3. Only U3 is stored separately.
        # The three earlier pairs receive XOR each on top of current data.
        z=s.alloc(24);yy=h[2*row:2*row+2]
        tem=x[6*row:6*row+6]
        for j in SITES:
            e=eta[4*(j-4)+2*row:4*(j-4)+2*row+2]
            rem(s,a,j)
            weights=tuple(int(Z.wt[p,4,j]) for p in range(4))
            s.emit_bipartite(flat(a[:2]),flat(e),flat(tem)+z,primitive(j,weights))
            rem(s,a,j)
        s.emit_bipartite(flat(q),z,flat(yy),primitive(3))
        ids=s.hmr(z)
        for j in SITES:
            e=eta[4*(j-4)+2*row:4*(j-4)+2*row+2]
            rem(s,a,j)
            s.pay_bipartite_hmr(flat(a[:2]),flat(e),ids,primitive(j,(int(Z.wt[3,4,j]),)))
            rem(s,a,j)
        s.settle(ids)
    def after(row):
        # B3 is fully restored. The anchor z3 is in h. [rT_j]_j
        # includes exactly the common r_1*sigma correction at every p.
        yy=h[2*row:2*row+2];xp=x[6*row:6*row+6];vp=v[7*row:7*row+7]
        for j,alpha in zip(SITES,anchor()):
            e=eta[4*(j-4)+2*row:4*(j-4)+2*row+2]
            ww=tuple(weight(p,j) for p in range(4))
            rem(s,b,j)
            t=s.alloc(24);u=[t[:12],t[12:]]
            s.emit_bipartite(flat(b[:2]),flat(e),t,primitive(j))
            def inject():
                for a,d in zip(yy,u):axpy(s,a,d,alpha)
            inject()
            share(s,u,ww,vp)
            s.emit_bipartite(flat(r),t,flat(xp),primitive(j,ww[:3]))
            if damage!='phase':inject()
            ids=s.hmr(t)
            s.pay_bipartite_hmr(flat(b[:2]),flat(e),ids,primitive(j))
            s.settle(ids)
            rem(s,b,j)
    def gate():
        # q aliases precisely the two remainder positions of B3.
        # Keep the original pair of masks for the scan boundary.
        rem(s,a,3)
        if rev:rem(s,b,3)
        native(s,a,3);native(s,q,3)
        if rev:add(s,a[1],a[0])
        tmp=s.alloc(24)
        s.emit_bipartite(flat(a[:2]),flat(q),tmp,[(u,u,v) for u,v in P.tensor_masks(24)])
        if rev:add(s,a[1],a[0])
        s.swap(tmp,flat(q))
        masks=s.hmr(tmp)
        if rev:
            pt.narrow(s,a[:2],[(q,(masks[:12],masks[12:]),False,True)],False)
            pt.pay(s,record,flat(q))
        native(s,q,3);native(s,a,3)
        if not rev:rem(s,b,3)
        rem(s,a,3)
        return masks
    def leg(key,fn,*args):
        t=s.t_count();z=fn(*args);costs[key]+=s.t_count()-t
        assert s.live==865
        return z
    if rev:
        for i in (1,0):leg('stream',after,i)
        leg('source',gate)
        for i in (1,0):leg('pre',before,i)
    else:
        for i in range(2):leg('pre',before,i)
        record=leg('source',gate)
        for i in range(2):leg('stream',after,i)
    assert costs['stream']==2*4*2*99 and costs['pre']==2*5*99
    return dict(costs),record
def stages(d,n):
    st=Counter()
    ok,gamma,border,even,a,b,r,q,hs,Y=Z.split_source(d,n,st)
    assert len(ok)==len(gamma)==d.shape[1]
    tau=Z.mul(Y[-1][0],Z.inv[b[8][0]])
    h=[None]*8;eta={};z={};ss=0
    for i in reversed(range(8)):
        h[i]=hs[i]^Z.mul(q[i],tau)
        ss=ss^h[i][1]
        tau^=Z.mul(r[i][1],ss)
        u=0 if i==7 else Z.km(q[i],Z.contract(a[i+1],eta,i,i+1),i)
        z[i]=h[i]^u
        eta[i]=Z.ratio(Z.mul(Z.R[i],z[i]),Z.rem(b[i],i)[:,None],i)
    # Layout of actual frontier data, order chosen only for this test.
    # The 26 accumulator words (12+14) have data, no zeros assumed.
    orig=[a[4],q[3][:,0],b[3][2:],r[3][:,0],h[3].transpose(1,0,2).reshape(4,-1)]
    orig.extend(eta[j].transpose(1,0,2).reshape(4,-1) for j in SITES)
    orig.extend(np.vstack([h[p][:,row] for p in range(3)]) for row in range(2))
    for row,a0 in enumerate((r,q)):orig.append(np.vstack([*[a0[p][:,0] for p in range(3)],tau[row]]))
    orig.extend([gamma,border])
    src=np.vstack(orig);assert src.shape==(71,len(ok)),(src.shape,[u.shape for u in orig])
    dest=src.copy();dest[10:21]=b[3];dest[23:27]=z[3].transpose(1,0,2).reshape(4,-1)
    # Oracle from the standard #76 A3 and B3 cross products INCLUDING eta_3.
    xv=np.stack([Z.contract(a[3],eta,p,3) for p in range(3)])
    yv=np.stack([Z.contract(b[3],eta,p,3) for p in range(2)])
    V=np.zeros((10,2,len(ok)),np.int32)
    for j in range(3,8):
        vj=Z.km(Z.rem(b[3],j)[:,None],eta[j],j)
        V^=Z.lift(Z.mul(Z.beta[3,j],vj),Z.quotient(Z.P[3],j)[:,None])
    sigma=np.bitwise_xor.reduce([h[j][1] for j in range(3,8)])
    Z.eq(V[-1],sigma)
    for row in range(2):
        dest[43+6*row:49+6*row]^=xv[:,:,row].reshape(6,-1)
        dest[55+7*row:61+7*row]^=np.vstack([yv[:,:,row].reshape(4,-1),V[-2:,row]])
    assert not np.any(src>=4096)
    for row in range(2):
        X=dest[43+6*row:49+6*row]^src[43+6*row:49+6*row]
        Y=dest[55+7*row:61+7*row]^src[55+7*row:61+7*row]
        saved=np.vstack([dest[23+2*row:25+2*row],dest[27+2*row:29+2*row]])
        target=np.vstack([eta[j][:,row] for j in range(3,8)])
        restored,hits=decode(a[3],b[3],X,Y,saved)
        Z.eq(restored,target)
        st['A_path']+=hits
    return src.T.astype(F.Z),dest.T.astype(F.Z),st
@cache
def matrices():
    X=np.array([[weight(p,j) for j in (5,6,7)] for p in (0,1,2)],dtype=F.Z)
    Y=np.array([[weight(p,j) for j in (5,6,7)] for p in (0,1,3)],dtype=F.Z)
    return F.invmat(X),F.invmat(Y)
def decode(a,b,X,Y,saved):
    # No suffix values except the retained z3 and eta4 arrive here.
    X=X.reshape(3,2,-1).copy();Y=Y.reshape(3,2,-1).copy()
    tail=[Z.ratio(Z.mul(Z.R[3],saved[:2]),Z.rem(b,3),3),saved[2:]]
    for j,t in enumerate(tail,3):
        av=Z.km(Z.rem(a,j),t,j);bv=Z.km(Z.rem(b,j),t,j)
        for i in range(3):
            X[i]^=Z.mul(weight(i,j),av)
            Y[i]^=Z.mul(weight((0,1,3)[i],j),bv)
    A,B=matrices()
    aa=F.lin(A,X.reshape(3,-1)).reshape(3,2,-1)
    bb=F.lin(B,Y.reshape(3,-1)).reshape(3,2,-1)
    branch=0
    for i,j in enumerate((5,6,7)):
        wa=Z.rem(a,j);wb=Z.rem(b,j)
        sel=Z.missing(wb);branch+=int(sel.sum())
        assert not np.any(sel&Z.missing(wa))
        den=np.where(sel,wa,wb);num=np.where(sel,aa[i],bb[i])
        tail.append(Z.ratio(num,den,j))
    return np.vstack(tail),branch
def synthetic():
    frames=read(HOME/'receipts/supplement.json')['VERIFIED']['witnesses']
    ins=[];outs=[];summ=[]
    for f in frames:
        D=np.tile(arr(f['D']),(1,35));N=np.eye(35,dtype=np.int32)
        X,Y,ct=stages(D,N)
        ins.append(X);outs.append(Y)
        summ.append([f['rank'],ct['A_path']])
    case=read(HOME/'receipts/kernel.json')['VERIFIED']
    D=np.tile(arr(case['D']),(1,2));N=np.hstack([np.zeros((35,1),np.int32),arr(case['nonzero_N'])])
    X,Y,ct=stages(D,N)
    ins.append(X);outs.append(Y)
    # Inspect the collision in the coordinates that used to lose rank.
    delta=X^Y
    Z.eq(delta[0,43:49],delta[1,43:49]);Z.eq(delta[0,[55,56,57,58,60]],delta[1,[55,56,57,58,60]])
    assert np.any(Y[0,[23,24,27,28]]!=Y[1,[23,24,27,28]]) or delta[0,59]!=delta[1,59]
    return np.vstack(ins),np.vstack(outs),summ
def gather(fast):
    src=[];dst=[];grp={}
    for name,i,x in chunks(fast):
        reasons,d,n,_,_=P.run_76_batch(x.T.astype(np.int32))
        ok=[j for j,z in enumerate(reasons) if not z]
        if not ok:continue
        X,Y,ct=stages(d[:,ok],n[:,ok])
        src.append(X);dst.append(Y)
        g0=grp.setdefault(name,Counter())
        g0['loaded']+=len(reasons);g0['admitted']+=len(ok)
        g0['leading_zeros']+=ct['zero_lc_any_admitted']
        g0['A_selected']+=ct['A_path']
        if i%20480==0:print('VERIFIED',name,i,len(ok),flush=True)
    return np.vstack(src),np.vstack(dst),grp
def run(x,y):
    n=len(x);w=[list(range(i,i+12)) for i in range(0,852,12)]
    bits=model.pack(x.T);ext=[bits[7*i]^bits[519-i] for i in range(13)]
    s=g.ExactGateSim(list(bits)+ext,n,24,865)
    fast30.enter(s);init=s.v.copy()
    f,book=work(s,w,False)
    model.equal(s,w,y.T)
    assert len(s.hmr_targets)==len(book)==24 and s.v[852:865]==ext
    print('VERIFIED forward',f,len(s.hmr_targets),flush=True)
    m=s.next_mid;ops=s.ops.copy();v=s.t_count();phase=model.ag.phase_probe(s,852);poi=s.ops.copy()
    b,_=work(s,w,True,book)
    fast30.leave(s)
    assert s.v==init and not s.hmr_targets
    rec=model.ag.measurement(s,init,phase,ops,m,n,v,s.t_count()-v,poi)
    rec.update(forward=f,backward=b,source_sha=sha(x),result_sha=sha(y),
               pending_at_probe=24,charged_local_T=s.t_count(),untouched_spectators=13)
    # Deliberately skip the cancellation of the injected anchor.
    s=g.ExactGateSim(list(model.pack(x[:13].T))+[0]*13,13,24,865)
    try:work(s,w,False,damage='phase')
    except AssertionError as e:
        assert 'HMR sign mismatch' in str(e)
        rec['missing_uninject']=str(e)
    else:raise AssertionError('missing payment escaped')
    return rec
if __name__=='__main__':
    quick='--fast' in sys.argv
    cols=basis()
    print('VERIFIED tensor basis',cols,anchor(),flush=True)
    x,y,groups=gather(quick);v=run(x,y)
    print('VERIFIED total',v['charged_local_T'],v['peak_Q'],v['sign_lane_pairs'],v['backward'],v['missing_uninject'],groups)
    ref=read(S33/'receipts/transport.json')['VERIFIED']['gate']
    for k in ('forward_T','return_T','HMR_forward','HMR_return','peak_Q'):
        assert v[k]==ref[k]
    if not quick:assert v['source_sha']==ref['source_sha']
    xx,yy,z=synthetic()
    ctrl=run(xx,yy)
    result('fan',dict(gate=v,groups=groups,synthetic=ctrl,covered_ranks=z,extra_T=v['charged_local_T']-ref['charged_local_T'],
         matrices=[a.tolist() for a in matrices()]),dict(scope='Physical additive projection. Word-only inverse from 16 coordinates and coefficients. No in-place overwrite or score claimed.'))
