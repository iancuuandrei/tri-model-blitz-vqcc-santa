# SPDX-License-Identifier: Apache-2.0
"""Reversible high half of the Frobenius contraction. The payload represents
the preprojected low half, not an assertion that it is free to prepare.
Keep 71 occupied words. Use the same raw #76 D, including D[0]=0."""
from frontier35 import *
assert digest(A32/'scalar.py')=='da4b596b5978eba9ac17bbc2024092b6c9301485357052e679c937a27a42e487'
from scalar import g,fast30,model,make18,erase,scale_hold,pa,xorprod,payprod,add
from pivot import mulTerms
@cache
def cols(t):return tuple(map(int,frob(1<<np.arange(12),t)))
@cache
def basis_ops(t):
    M=cols(t)
    return g.cx_ops_for_rows(tuple(sum(((M[i]>>k)&1)<<i for i in range(12)) for k in range(12)))
@cache
def trace_pairs():
    return [(i,j) for i in range(12) for j in range(12) if P.gf_trace12(P.smul(1<<i,1<<j))]
@cache
def twisted(t):
    return [(int(u),sum(((int(v)&z).bit_count()&1)<<i for i,z in enumerate(cols(t))),int(o))
            for u,v,o in mulTerms[12]]
def cross(s,x,y,z,t):
    forms=twisted(t)
    if x!=y:
        s.emit_bipartite(x,y,z,forms)
    else:
        for u,v,o in forms:
            if u==v:
                for i in g.bits(u):
                    for j in g.bits(o):s.cx(x[i],z[j])
            else:s.emit_mixed(x,z,[(u,v,o)])
@cache
def schedule(n):
    assert 2<=n<=35
    terms=[]
    # Product_{s=1,2,4,...,2^{k-1}} (1+2^s)=2^{2^k}-1.
    # An element of 1+z F[z]/(z^n) raised to 2^{2^k} is 1 once 2^{2^k}>=n.
    t=1
    while (1<<t)<n:
        h=1<<t
        for j in reversed(range(h,n)):
            for k in range(1,1+j//h):terms.append((t,k,j-h*k,j))
        t*=2
    return tuple(terms)
def invert(s,f,back,plan=schedule):
    if hasattr(plan,"emit"):return plan.emit(s,f,back)
    work=plan(len(f))
    for t,k,i,j in reversed(work) if back else work:
        assert j>k and j>i and i+(k<<t)==j
        if not i:s.xor_linear_cols(f[k],f[j],cols(t))
        else:cross(s,f[i],f[k],f[j],t)
def contract(s,rev,cur,u,power,hurt=False):
    # Phi=tr(1/d0 * sum cur_i^(1/h) c_i), c=d0/d truncated, c0=1.
    for row in cur:s.apply_linear(row,basis_ops((12-power)%12))
    t=s.alloc(12);add(s,cur[0],t)
    for x,y in zip(cur[1:],rev[1:],strict=True):xorprod(s,x,y,t)
    for i,j in trace_pairs():s.cz(t[i],u[j])
    m=s.hmr(t)
    for i,k in enumerate(m):
        if not hurt or i:s.pay_z(k,cur[0][i])
    for x,y in zip(cur[1:],rev[1:],strict=True):payprod(s,x,y,m)
    s.settle(m)
    for row in cur:s.apply_linear(row,basis_ops((12-power)%12)[::-1])
def active_pair(d,n,r,power):
    h=1<<power
    a=jet(n[::-1],d[::-1],len(r),power)
    H=active(r,h)
    return linear(H.T,a)
def highgate(x,power,desired=None,hurt=False,plan=schedule):
    n=len(x);k=(L-1)//(1<<power)+1
    assert 2<=k<=35
    w=[list(range(i,i+12)) for i in range(0,852,12)]
    f=w[:36][::-1][:k];cur=w[36:36+k]
    d=x[:,:36].T[::-1];assert d[0].all()
    # Coefficient test against ordinary long division, independently
    # of the three triangular circuits.
    c=divide(np.ones_like(d[:1]),d,k)
    dot=np.bitwise_xor.reduce(mul(frob(c,power),x[:,36:36+k].T),axis=0)
    if desired is not None:eq(dot,desired)
    ph=np.array([P.gf_trace12(i) for i in range(4096)],dtype=np.uint8)[dot]
    wanted=int.from_bytes(np.packbits(ph,bitorder='little').tobytes(),'little')
    bits=model.pack(x.T);ext=[bits[9*j]^bits[519-j] for j in range(13)]
    s=g.ExactGateSim(list(bits)+ext,n,24,865)
    fast30.enter(s)
    init=s.v.copy();cost={}
    def leg(key,fn,*args):
        t=s.t_count();y=fn(*args);cost[key]=s.t_count()-t
        return y
    u=leg('reciprocal',make18,s,f[0])
    def scale(p,q):
        for ww in f[1:]:erase(s,q,[scale_hold(s,p,ww)])
    leg('normalize',scale,u,f[0]);leg('series',invert,s,f,False,plan)
    model.equal(s,f[1:],mul(c[1:],d[0]))
    model.equal(s,[u],iv[d[:1]])
    assert s.live==877 and s.v[852:865]==ext and not s.hmr_targets
    ops=s.ops.copy();m=s.next_mid;v=s.t_count()
    leg('phase',contract,s,f,cur,u,power,hurt)
    assert s.phase==wanted and not s.hmr_targets
    leg('undo_series',invert,s,f,True,plan)
    leg('restore',scale,f[0],u)
    leg('close',pa.unrcpt,s,f[0],u,False)
    fast30.leave(s)
    assert s.v==init and not s.hmr_targets and s.live==865
    assert s.peak==889 and s.t_count()==sum(cost.values()) and s.phase==wanted
    s.check_clean()
    assert s.hmr_checked_lanes==s.next_mid*n
    print('VERIFIED',power,k,n,s.t_count(),s.peak,cost,s.hmr_checked_lanes,flush=True)
    return dict(power=power,coefficients=k,rows=n,gate_T=s.t_count(),peak_Q=s.peak,
          stages_T=cost,hmr=s.next_mid,sign_lane_pairs=s.hmr_checked_lanes,ops=dict(s.ops),
          open_before_phase=0,open_end=0,source_sha=sha(x),dot_sha=sha(dot),parity_sha=sha(ph),
          failed_values=0,failed_phases=0,unclean_scratch=0)
def gateset(quick):
    xs=[];groups={}
    for name,i,x in chunks(quick):
        reasons,d,n,_,_=P.run_76_batch(x.T.astype(np.int32))
        ok=[j for j,z in enumerate(reasons) if not z]
        if not ok:continue
        row=np.vstack((d[:,ok],n[:,ok])).T.astype(F.Z)
        xs.append(row)
        z=groups.setdefault(name,Counter())
        z['seen']+=len(reasons);z['admitted']+=len(ok);z['zero_D0']+=int((row[:,0]==0).sum())
        if not i%20480:print('VERIFIED',name,i,len(ok),flush=True)
    return np.vstack(xs),groups
def active_test(quick,t,plan=schedule):
    mask,lam,probe,wu=masks()
    p,r=opened(mask)
    xx=[];checks=[];seen=set()
    for pos,k,X,E,S in arrays(quick):
        if k in seen:continue
        seen.add(k)
        n=1 if quick else 5
        errors,d,b,_,_=P.run_76_batch(S[:n].T.astype(np.int32));assert not any(errors)
        a=active_pair(d.astype(F.Z),b.astype(F.Z),r,t)
        raw=np.vstack((d,b)).T.astype(F.Z)
        raw[:,36:36+len(a)]=a.T
        xx.append(raw)
        dot=np.bitwise_xor.reduce(mul(probe[X[:,:n]],E[:,:n]),axis=0)
        head=np.bitwise_xor.reduce(mul(p[:,None],S[:n].T),axis=0)
        checks.append(dot^head)
    return highgate(np.vstack(xx),t,np.hstack(checks),plan=plan)
def negative(x,t,plan=schedule):
    try:highgate(x[:67],t,hurt=True,plan=plan)
    except AssertionError as e:
        assert 'HMR sign mismatch' in str(e)
        return str(e)
    raise AssertionError('missing payment escaped')
if __name__=='__main__':
    quick='--fast' in sys.argv
    x,groups=gateset(quick)
    actual=active_test(quick,7)
    bad=negative(x,7)
    print('VERIFIED negative',bad,flush=True)
    recs=[highgate(x,t) for t in (10,9,8,7)]
    if not quick:assert actual['dot_sha']==read(HERE35/'receipts/opening.json')['VERIFIED']['target_sha']
    result('series',dict(groups=groups,weighted_ports=recs,projected_input_gate=actual,negative=bad),dict(scope='Physical high-side phase with supplied low-side projections in existing registers. Their reversible generation and the in-place change of basis are excluded.'))
