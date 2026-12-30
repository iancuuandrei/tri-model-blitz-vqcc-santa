# SPDX-License-Identifier: Apache-2.0
"""A complete four-frame normalized-head transport at the #76 boundary.
An additive affine pass with arbitrary borrowed words followed by a
homogeneous pass erases their effect. Both return all borrowed bits.
"""
from transport33 import *
from lift33 import j as scalar_ops
@cache
def pencil(n):
    # Multiplication by X at n distinct quadratic sites, one shared
    # coefficient of the trace. A0=[I,0], A1=[J,e].
    e=zeros(2*n,1);e[::2]=1
    J=zeros(2*n,2*n)
    for i in range(n):
        J[2*i:2*i+2,2*i:2*i+2]=[[0,Z.d[i]],[1,1]]
    eye=np.eye(2*n,dtype=F.Z)
    col=[]
    for t in range(2*n+1):
        m=F.lin(F.invmat(J^mul(t,eye)),e)
        col.append(np.vstack([m,np.ones((1,1),F.Z)]))
    C=np.hstack(col);R=F.invmat(C)
    a=np.hstack([eye,zeros(2*n,1)])
    b=np.hstack([J,e])
    assert Z.rank(C)==2*n+1
    eq(F.lin(a,C),C[:-1]);eq(F.lin(b,C),mul(C[:-1],np.arange(2*n+1,dtype=F.Z)))
    return C[:-1].T.tolist(),R.tolist()
def sweep(s,unit,inputs,extra,outputs,weights):
    n=len(weights);cols,rows=pencil(n)
    assert len(inputs)==len(outputs)==2*n
    inreg=inputs+([] if extra is None else [extra])
    assert len({q for x in unit+inreg+outputs for q in x})==12*(len(inreg)+len(outputs)+2)
    start=s.t_count()
    for t,(left,right) in enumerate(zip(cols,rows,strict=True)):
        source,restore=scalar_ops.hold(s,inreg,right[:len(inreg)])
        axpy(s,unit[1],unit[0],t)
        directions=[mm(weights[i//2],c) for i,c in enumerate(left)]
        scalar_ops.ag.spread(s,unit[0],source,outputs,directions)
        axpy(s,unit[1],unit[0],t);restore()
    assert s.t_count()-start==42*(2*n+1)
def distances(i):
    return [int(Z.iv(Z.delta(p,i))) for p in range(i)]
def shear(s,heads,R,Q,space,feed,rev):
    X=space[:6];Y=space[6:12];sigma=space[12]
    def push(i):
        if not feed:return
        h=heads[2*i:2*i+2];add(s,h[1],sigma)
        for p,w in enumerate(distances(i)):
            for a,b in zip(h,Y[2*p:2*p+2],strict=True):axpy(s,a,b,w)
    def advance(i):
        for p,v in enumerate(distances(i)):
            s.emit_bipartite(flat(Q[2*i:2*i+2]),flat(X[2*p:2*p+2]),flat(Y[2*p:2*p+2]),primitive(p,(v,)))
    def rmove(i):
        sweep(s,R[2*i:2*i+2],Y[:2*i],sigma,X[:2*i],[1]*i)
    def close_head(i):
        h=heads[2*i:2*i+2]
        if i==2:
            sweep(s,Q[4:6],X,None,Y[:4]+h,distances(i)+[1])
        else:
            advance(i)
            s.emit_bipartite(flat(Q[2*i:2*i+2]),flat(X[2*i:2*i+2]),flat(h),primitive(i))
    def root():
        s.emit_bipartite(flat(Q[:2]),flat(X[:2]),flat(heads[:2]),primitive(0))
    # For feed=True the input head is read before it is changed. The
    # downward pass does not touch it. Undo the projections immediately
    # before the write to that head on the ascent.
    schedule=[]
    for i in (2,1):schedule.extend([(push,i),(advance,i),(rmove,i)])
    schedule.append((lambda i:root(),0))
    for i in (1,2):schedule.extend([(rmove,i),(push,i),(close_head,i)])
    init=s.t_count()
    for op,i in (reversed(schedule) if rev else schedule):op(i)
    assert s.t_count()-init==1560,s.t_count()-init
def work(s,w,rev,record=None,damage=None):
    a=w[:10];b=w[10:21];q=b[:2];r=w[21:23]
    h=w[23:27];eta=w[27:43];x=w[43:55];v=w[55:69]
    costs=Counter()
    def before(row):
        # A4*eta contributes to U0...U3. Only U3 is stored separately.
        # Other U components are evaluated after the source has returned.
        z=s.alloc(24);yy=h[2*row:2*row+2]
        for j in SITES:
            e=eta[4*(j-4)+2*row:4*(j-4)+2*row+2]
            rem(s,a,j)
            s.emit_bipartite(flat(a[:2]),flat(e),z,primitive(j,(int(Z.wt[3,4,j]),)))
            rem(s,a,j)
        s.emit_bipartite(flat(q),z,flat(yy),primitive(3))
        ids=s.hmr(z)
        for j in SITES:
            e=eta[4*(j-4)+2*row:4*(j-4)+2*row+2]
            rem(s,a,j)
            s.pay_bipartite_hmr(flat(a[:2]),flat(e),ids,primitive(j,(int(Z.wt[3,4,j]),)))
            rem(s,a,j)
        s.settle(ids)
    def after(row,space):
        # B3 is fully restored. The anchor z3 is in h. [rT_j]_j
        # includes exactly the common r_1*sigma correction at every p.
        yy=h[2*row:2*row+2];xp=space[:6];vp=space[6:]
        for j,alpha in zip(SITES,anchor()):
            e=eta[4*(j-4)+2*row:4*(j-4)+2*row+2]
            ww=tuple(weight(p,j) for p in range(4))
            rem(s,a,j)
            weights=tuple(int(Z.wt[p,4,j]) for p in range(3))
            s.emit_bipartite(flat(a[:2]),flat(e),flat(xp),primitive(j,weights))
            rem(s,a,j)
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
    def rowpass(i):
        adj=1-i
        space=x[6*adj:6*adj+6]+flat([eta[k*4+2*adj:k*4+2*adj+2] for k in range(4)])[:7]
        assert len(space)==13
        taken=[s.v[bit] for bit in flat(space)]
        heads=x[6*i:6*i+6];R=v[:6];Q=v[7:13]
        def homogeneous():
            if damage!='dirty':leg('remove',shear,s,heads,R,Q,space,False,rev)
        if rev:homogeneous()
        leg('stream',after,i,space)
        leg('apply',shear,s,heads,R,Q,space,True,rev)
        leg('stream',after,i,space)
        if not rev:homogeneous()
        assert taken==[s.v[bit] for bit in flat(space)]
    if rev:
        for i in (1,0):rowpass(i)
        leg('source',gate)
        for i in (1,0):leg('pre',before,i)
    else:
        for i in range(2):leg('pre',before,i)
        record=leg('source',gate)
        for i in range(2):rowpass(i)
    assert costs['stream']==2*2*4*3*99 and costs['pre']==2*5*99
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
    for row in range(2):
        dest[43+6*row:49+6*row]=np.vstack([z[p][:,row] for p in range(3)])
    # Independent check of the actual #76 equation after its remaining
    # three divisions, final cells and gain, evaluated on words only.
    expected=Z.pack(a,even,eta,tau,gamma,border)
    Z.check_equation(d,n,expected)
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
        g0['two_unchanged_heads']+=int(np.sum(~np.any(X[:,43:55]^Y[:,43:55],axis=1)))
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
    # Erase the entire homogeneous pass as a control. All borrowed
    # words still match. Only the resulting heads reveal the mistake.
    damaged=g.ExactGateSim(list(bits)+ext,n,24,865)
    fast30.enter(damaged)
    work(damaged,w,False,damage='dirty')
    diff=0
    for i,(p,q) in enumerate(zip(damaged.v,model.pack(y.T)+ext+[0]*24,strict=True)):
        if not (43*12<=i<55*12):assert p==q
        diff|=p^q
    assert diff
    rec['missing_echo_rows']=diff.bit_count()
    fast30.leave(damaged)
    return rec
if __name__=='__main__':
    quick='--fast' in sys.argv
    x,y,groups=gather(quick);v=run(x,y)
    assert v['charged_local_T']==4*5991+471
    print('VERIFIED complete normalized heads',v['charged_local_T'],v['peak_Q'],v['sign_lane_pairs'],v['backward'],v['missing_echo_rows'],groups)
    write_result('echo',dict(groups=groups,gate=v,replaced_cross_T=4*2412,source_test_T=471,
        measured_cross_T=4*5991,delta_cross_T=4*(5991-2412)),
        scope='Fused 4-level normalized heads. Both rows, both directions, including B3 restoration. Matching external costs excluded. No global improvement or compiler run.')
