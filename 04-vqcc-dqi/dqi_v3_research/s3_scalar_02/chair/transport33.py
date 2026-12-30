# SPDX-License-Identifier: Apache-2.0
"""Prefix of the four-frame transport. Interface of 71 live words.
Compute additive differences, including the anchor and the shared trace.
The earlier r,q and h slots are dirty. No zero values are promised there.
This is a local reversible test, not a complete replacement for S3.
"""
import os
from lift33 import *
HERE0=Path.cwd()
try:
    os.chdir(HERE/'max_pencil')
    Z=lib('pencil_interpolation',HERE/'max_pencil/check.py','3b52f735d7cb050c1b28686bf25fcef7029c852b278202c5906cbc4bf65f6cec')
finally:os.chdir(HERE0)
pt=lib('pencil_paired24',old(11)/'max_pair24/check.py','361010f1bec7ea8c63edd8f62d69e9cde203931ee32be96843fccaf0d786a965')
K=3
SITES=tuple(range(4,8))
def flat(rows):return sum(list(rows),[])
def weight(p,j):
    return int(Z.wt[p,3,j] if p!=3 else Z.beta[3,j])
@cache
def anchor():
    mat=np.array([[weight(p,k) for k in SITES] for p in range(4)],dtype=F.Z)
    col=np.array([Z.iv(Z.delta(p,3)) for p in range(3)]+[1],dtype=F.Z)[:,None]
    assert Z.rank(mat)==4
    a=F.lin(F.invmat(mat),col)
    eq(F.lin(mat,a),col)
    return tuple(map(int,a[:,0]))
@cache
def shift(j):
    return next(x for x in range(4096) if int(sq[x])^x==2048^Z.d[j])
@cache
def primitive(j,weights=(1,)):
    # Transform the 99 binary forms (tower delta 2048) to X^2+X+d_j.
    # Fan the field coordinates to all destinations at the same CCX.
    d=shift(j)
    def row(x):return x^sum(((mm(1<<i,d)&x).bit_count()&1)<<(12+i) for i in range(12))
    def out(v):
        lo=(v&4095)^mm(d,v>>12)
        return sum((mm(c,lo)|(mm(c,v>>12)<<12))<<(24*i) for i,c in enumerate(weights))
    terms=tuple((row(u),row(u),out(v)) for u,v in P.tensor_masks(24))
    assert len(terms)==99 and all(a and b and z for a,b,z in terms)
    return terms
@cache
def remcols(length,j):
    h=np.eye(length,dtype=np.int32)
    return tuple(tuple(map(int,x)) for x in Z.rem(h,j))
def rem(s,w,j):
    # First two registers become [w]_j. This shear is an involution.
    for row,c in enumerate(remcols(len(w),j)):
        for t in range(2,len(w)):
            axpy(s,w[t],w[row],c[t])
def native(s,x,j):axpy(s,x[1],x[0],shift(j))
def basis():
    tests=0
    for j in (3,*SITES):
        weights=(1,) if j==3 else tuple(weight(p,j) for p in range(3))
        raw=np.eye(2,dtype=F.Z)
        for coeffs in {(1,),weights}:
            t=primitive(j,coeffs)
            for x in range(24):
                for y in range(24):
                    z=0
                    for a,b,w in t:
                        if a>>x&b>>y&1:z^=w
                    lo,hi=Z.km(raw[:,x//12]<<(x%12),raw[:,y//12]<<(y%12),j)
                    assert z==sum((mm(int(lo),v)|(mm(int(hi),v)<<12))<<(24*i) for i,v in enumerate(coeffs))
                    tests+=1
    return tests
def share(s,xs,ws,signs):
    # V and sigma are added to occupied targets from the same temp pair.
    for p,w in enumerate(ws):
        if p==3:
            axpy(s,xs[1],signs[-1],w)
        else:
            for i in range(2):axpy(s,xs[i],signs[2*p+i],w)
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
    yv=np.stack([Z.contract(b[3],eta,p,3) for p in range(3)])
    sigma=np.bitwise_xor.reduce([h[j][1] for j in range(3,8)])
    for row in range(2):
        dest[43+6*row:49+6*row]^=xv[:,:,row].reshape(6,-1)
        dest[55+7*row:62+7*row]^=np.vstack([yv[:,:,row].reshape(6,-1),sigma[row]])
    assert not np.any(src>=4096)
    return src.T.astype(F.Z),dest.T.astype(F.Z),st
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
        g0['dirty_X_instead_of_clean_rows']+=int(src[-1][:,43:55].any(axis=1).sum())
        g0['dirty_Y_sigma_instead_of_clean_rows']+=int(src[-1][:,55:69].any(axis=1).sum())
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
    write_result('transport',dict(groups=groups,gate=v,anchor=anchor(),basis_pairs=cols),
      scope='Two RHS, both directions, including the B3 quotient alias. Projections are XORs on existing data, not clean registers. Additional actions needed for the next frames are unpriced.')
