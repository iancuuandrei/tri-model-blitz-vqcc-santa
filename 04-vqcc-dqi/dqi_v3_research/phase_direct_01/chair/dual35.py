# SPDX-License-Identifier: Apache-2.0
"""A universal reversible interface for 4,8,16 low projections.
The two additions of functions of D and of a disjoint numerator half
are checked algebraically; the phase gates between them are physical.
The cost of implementing the additions is deliberately left open."""
from completion35 import *
def fixtures(fn,fast):
    mask,lam,mu,wu=masks()
    p,r=opened(mask)
    cases=read(HERE35/'receipts/completion.json')['VERIFIED']['collision']
    out=[];whole=[];first=[];group={}
    # The incoming mask correction p is not part of this phase.
    checks=hashlib.sha256()
    def push(y):
        left=y.copy();left[:,36+17:]=0
        T=compute(fn,y,r);Fst=compute(fn,left,r)
        out.append(y)
        whole.append(T);first.append(Fst)
        return T
    for name,i,x in chunks(fast):
        reasons,d,n,_,_=P.run_76_batch(x.T.astype(np.int32))
        ok=[j for j,z in enumerate(reasons) if not z]
        if not ok:continue
        row=np.ascontiguousarray(np.vstack([d[:,ok],n[:,ok]]).T,dtype=F.Z)
        T=push(row)
        group[name]=group.get(name,0)+len(ok)
        if name=='weighted':
            a=np.bitwise_xor.reduce(mul(p[:,None],x[ok].T),axis=0)
            checks.update(canon(T[:,0]^a))
        if i%20480==0:print('VERIFIED',name,i,len(ok),flush=True)
    if not fast:assert checks.hexdigest()==read(HERE35/'receipts/domain.json')['VERIFIED']['dot_sha']
    for case in cases:
        y=np.array([case['D']+v for v in case['N']],dtype=F.Z)
        push(y)
    group['synthetic_native_collisions']=len(cases)*2
    return np.vstack(out),np.vstack(whole),np.vstack(first),group
def inputs2(src,T,Fst,t):
    b=32>>(t-7)
    assert b<=17
    # Indices start at 0 in the native constant-first N array.
    # Split the 35 independent live slots into 17 and 18.
    left=src[:,36:36+b];right=src[:,53:53+b]
    zl=projected(src,Fst,t).T
    zr=projected(src,T^Fst,t).T
    z=projected(src,T,t).T
    eq(zl^zr,z)
    a=left^right^zl
    w=left^right^zr
    eq(a^w,z)
    # Exact restoration at the boundaries of the two XORs.
    eq(a^zl^left,right);eq(w^zr^right,left)
    # A and W are obtained by loading an already updated register,
    # never by giving a mask or a sample index to the gate simulator.
    return a,w
def probe(s,f,cur,back,t,unit,price,plan):
    def charge(key,fn,*args):
        m=s.t_count();v=fn(*args);price[key]+=s.t_count()-m;return v
    def scale(p,q):
        for ww in f[1:]:erase(s,q,[scale_hold(s,p,ww)])
    if unit is None:
        unit=charge('inverse',make18,s,f[0])
        charge('scale',scale,unit,f[0])
        charge('series',invert,s,f,False,plan)
    charge('probes',contract,s,f,cur,unit,t,False)
    if back:
        charge('series',invert,s,f,True,plan)
        charge('scale',scale,f[0],unit)
        charge('inverse',pa.unrcpt,s,f[0],unit,False)
        return None
    return unit
def test(src,T,Fst,t,share):
    n=len(src);A,B=inputs2(src,T,Fst,t)
    b=A.shape[1];plan=Grouped();cost=Counter()
    w=[list(range(i,i+12)) for i in range(0,852,12)]
    f=w[:36][::-1][:b]
    bits=model.pack(src.T);ext=[bits[9*j]^bits[519-j] for j in range(13)]
    s=g.ExactGateSim(list(bits)+ext,n,24,865)
    fast30.enter(s);init=s.v.copy();unit=None
    phase=0;bad=0;labels=[]
    tr=np.array([P.gf_trace12(i) for i in range(4096)],dtype=np.uint8)
    def packed(y):
        return int.from_bytes(np.packbits(tr[y],bitorder='little').tobytes(),'little')
    c=divide(np.ones_like(src[:,:1].T),src[:,:36].T[::-1],b)
    H=frob(c,t)
    for k,data in enumerate((A,B)):
        # No gate or cost claimed for this externally prepared boundary.
        # Check both physical probe calls with exactly their assumed inputs.
        i=53 if k==0 else 36
        cur=w[i:i+b]
        previous=s.v[12*i:12*(i+b)]
        values=model.pack(data.T)
        s.v[12*i:12*(i+b)]=values
        pre=s.v.copy()
        unit=probe(s,f,cur,not share or k==1,t,unit,cost,plan)
        assert not s.hmr_targets and not s.hmr_paid
        yy=np.bitwise_xor.reduce(mul(data.T,H),axis=0)
        phase^=packed(yy)
        assert s.phase==phase
        assert s.v[12*i:12*(i+b)]==values
        if not share:assert s.v==pre and s.live==865
        if share and k==0:
            model.equal(s,f[1:],mul(c[1:],src[:,35]))
            model.equal(s,[unit],iv[src[:,35]][None])
            assert s.live==877
        s.v[12*i:12*(i+b)]=previous
        labels.append(sha(data))
    fast30.leave(s)
    assert s.v==init and unit is None
    assert phase==packed(T[:,0])
    diff=src[:,36:36+b]^src[:,53:53+b]
    bad=packed(np.bitwise_xor.reduce(mul(diff.T,H),axis=0)).bit_count()
    assert bad
    s.check_clean()
    assert s.t_count()==sum(cost.values()) and s.peak==889
    assert s.hmr_checked_lanes==s.next_mid*n
    print('VERIFIED',t,b,n,share,cost,s.t_count(),s.hmr_checked_lanes,bad,flush=True)
    return dict(b=b,retained_series=share,live_between=877 if share else 865,peak_Q=s.peak,
         source_sha=sha(src),port_sha=labels,combined_phase_sha=sha(tr[T[:,0]]),
         rows=n,T_probes_only=s.t_count(),stages=dict(cost),HMR=s.next_mid,
         sign_lane_pairs=s.hmr_checked_lanes,wrong_bits_without_one_linear_tap=bad,
         residual_signs=0,probe_mismatches=0)
if __name__=='__main__':
    quick='--fast' in sys.argv
    fn=build()
    x,T,first,groups=fixtures(fn,quick)
    ports=[test(x,T,first,t,share) for t in (10,9,8) for share in (False,True)]
    result('dual',dict(groups=groups,ports=ports),dict(scope='Both projected XOR additions are mathematical operations supplied as test boundaries, not gates. With retained series both producers additionally require access to modified d. No claim for the complete map.'))
