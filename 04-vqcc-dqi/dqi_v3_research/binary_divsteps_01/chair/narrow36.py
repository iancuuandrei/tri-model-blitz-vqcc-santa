# SPDX-License-Identifier: Apache-2.0
"""Isolated physical #76 npclose block 4-6. All four moving quarters,
no second copy of the input norm. Repay deferred signs only AFTER
reconstructing C. Exhaust the independent 6-bit phase mask."""
from wide36 import *
def narrow15(s,z,plan):
    ledger=[]
    initial=s.live
    before=s.t_count()
    q=list(z)
    for step in plan:advance(s,q,step,later=ledger)
    assert q==z and s.live==initial and s.t_count()==before+15
    return ledger
def paylater(s,c,ledger,damage=False):
    for mid,bits in ledger:
        if damage and bits>>6:
            bits^=bits&~63&-(bits&~63)
            damage=False
        for i,k in enumerate(c):
            if bits>>i&1:s.pay_z(mid,k)
        for i,(l,r) in enumerate(combinations(c,2),6):
            if bits>>i&1:s.pay_cz(mid,l,r)
        assert not bits>>21
        s.settle([mid])
def phase_ref():
    assert sha(LAB/'source76/vendor/dqi_source.zip')=='49e2b331d4008afb724985caf1038765b7a910f08838b590bf6e8fb692772763'
    u=g.quad_basis(6)['to_tower']
    for mask in range(1,64):
        s=g.ExactGateSim(list(X),64,6,6)
        result=g.emit_phase_inv6_checked(s,list(range(6)),mask,s.one)
        assert result==ls([ls(Y,t) for t in u],mask)
        assert s.t_count()==4 and s.v[:6]==X and s.peak==10
        assert s.hmr_checked_lanes==4*64
        s.check_clean()
    return dict(nonzero_masks=63,zero_mask='empty phase',cells=64*64,hmr=63*4*64,T_nonzero=4,helpers=4)
def entry(plan,damage=False):
    s=g.ExactGateSim(list(X),64,6,6)
    debt=narrow15(s,list(range(6)),plan)
    assert s.v[:6]==Y and s.peak==12 and s.live==6
    # In this small stand-alone test the later six-bit input is a
    # fixture. The real closure below rebuilds it with 15 products.
    c=s.alloc(6)
    for k,j in enumerate(c):s.v[j]=X[k]
    paylater(s,c,debt,damage)
    assert s.hmr_checked_lanes==s.next_mid*64 and not s.hmr_targets
    return dict(peak=s.peak,T=s.t_count(),HMR=s.next_mid,late=len(debt),ops=dict(s.ops),truth=64,
                checked=s.hmr_checked_lanes,scope='Fixture for the later input only')
M=np.array(g.M6,dtype=np.int32)
INV6=np.array(INV,dtype=np.int32)
tower=np.array([g.apply_rows(g.quad_basis(12)['to_tower'],i)for i in range(4096)])
delta=g.quad_basis(12)['delta']
def norm(x):
    l,r=x&63,x>>6
    return M[l,l]^M[l,r]^M[delta,M[r,r]]
def make(s,x):
    w=s.alloc(6)
    for h,v in zip((x[:6],x[6:]),g.norm_cols(6,delta)):s.xor_linear_cols(h,w,v)
    s.emit_bipartite(x[:6],x[6:],w,g.tensor_gf64_15()[0])
    return w
def block(x,v0,plan,baseline=False,drop=False):
    C=norm(x)
    scaled=[M[C,v]for v in v0]
    n=len(C)
    initial=planes(x,12)+sum([planes(v,6)for v in scaled],[])
    s=g.ExactGateSim(initial,n,12,36)
    normreg=list(range(12));q=[list(range(i,i+6))for i in range(12,36,6)]
    c=make(s,normreg)
    assert [s.v[i] for i in c]==planes(C,6)
    if baseline:
        later=g.emit_narrow19(s,c)
        g.repay_narrow19_debts_on_norm(s,normreg[:6],normreg[6:],delta,later)
    else:later=narrow15(s,c,plan)
    assert [s.v[i] for i in c]==planes(INV6[C],6)
    masks=[];prod=g.tensor_gf64_15()[0]
    for small,v in zip(q,v0):
        tmp=s.alloc(6)
        s.emit_bipartite(small,c,tmp,prod)
        s.swap(small,tmp);masks.append(s.hmr(tmp))
        assert [s.v[i] for i in small]==planes(np.where(C,v,0),6)
    s.apply_linear(c,g.quad_basis(6)['to_ops'])
    cm=s.hmr(c)
    old=make(s,normreg)
    assert [s.v[i] for i in old]==planes(C,6)
    if not baseline:paylater(s,old,later,drop)
    # The physical implementation executes ONE phase network conditioned
    # on the random mask. Verify its other 62 branches separately on the
    # exact live C at this boundary, without mutating paid gate totals.
    before=s.t_count()
    z=[s.v[i] for i in old]
    expected=[s.hmr_targets[m] for m in cm]
    for mask in range(1,64):
        if mask==1:sim=s;reg=old
        else:sim=g.ExactGateSim(z,n,6,6);reg=list(range(6))
        val=g.emit_phase_inv6_checked(sim,reg,mask,sim.one)
        assert val==ls(expected,mask)
        if mask&(mask-1)==0:s.hmr_paid[cm[mask.bit_length()-1]]=val
        if mask>1:
            sim.check_clean()
            assert sim.t_count()==4 and sim.peak==10 and sim.hmr_checked_lanes==4*n
    assert s.t_count()==before+4 and [s.v[i] for i in old]==z
    s.settle(cm)
    for h,m in zip(q,masks):
        s.pay_bipartite_hmr(h,old,m,prod)
        s.settle(m)
    s.erase_norm_hmr(normreg[:6],normreg[6:],old,delta,6)
    assert s.v[:12]==initial[:12] and s.phase==0
    assert s.hmr_checked_lanes==s.next_mid*n and s.peak==48 and s.t_count()==(113 if baseline else 109)
    s.check_clean()
    digest=hashlib.sha256()
    for v in s.v[:36]:digest.update(v.to_bytes((s.n+7)//8,'little'))
    return dict(inputs=n,zero=int((C==0).sum()),T=s.t_count(),HMR=s.next_mid,
       peak=s.peak,scratch=s.peak-36,ops=dict(s.ops),output=digest.hexdigest(),
       paid=s.hmr_checked_lanes,additional_sign_checks=62*4*n,errors=0)
def data(fast):
    # At synthesis step zero, previous D is Nout. X(alpha) = P0(alpha) D(alpha).
    # D here denotes the previous denominator. alpha=t_0+theta, theta^2+theta=2048.
    tape=np.load(LAB/'free_width_arch_06/tmp/tape.npy',mmap_mode='r',allow_pickle=False)
    t=P.build_76_tables()['t_of'][0]
    def at(a):
        u=(0,0)
        for c in reversed(a):
            p,h=P.kmul(u,(t,1))
            u=p^c,h
        return u
    xs=[];ys=[];zs=[];stats={}
    for tag,arr in [('weighted',tape[:2048 if fast else 102400,:70]),('historical',tape[102400:102414,:70]),('directed',tape[102414:,:70])]:
        ok=zero=0
        for j in range(0,len(arr),2048):
            fail,D,N,p0,_=P.run_76_batch(arr[j:j+2048].T.astype(np.int32))
            ix=[i for i,f in enumerate(fail) if not f];ok+=len(ix)
            den=at(N[:,ix]);num=at(D[:,ix])
            p=p0[0,ix]^P.mul(t,p0[1,ix]),p0[1,ix]
            exp=P.kmul(den,p)
            assert all(np.array_equal(a,b) for a,b in zip(exp,num))
            a,b=den
            top=P.mul(a,a^b)^P.mul(2048,P.mul(b,b))
            zero+=int((top==0).sum())
            xs.append(tower[top]);ys.append(tower[p[0]]);zs.append(tower[p[1]])
        stats[tag]=dict(seen=len(arr),admitted=ok,zero=zero)
    return np.hstack(xs),[a for v in (np.hstack(ys),np.hstack(zs)) for a in (v&63,v>>6)],stats
def main():
    pl=read(ROOT/'receipts/delayed.json')['VERIFIED']['best']['plan']
    check0=entry(pl);ph=phase_ref()
    print('VERIFIED core',check0,ph,flush=True)
    neg=[]
    for run in (lambda:entry(pl,True),lambda:block(np.arange(4096),[np.arange(4096)&63]*4,pl,drop=True)):
        try:run()
        except AssertionError as e:
            assert 'HMR sign mismatch' in str(e)
            neg.append(str(e))
        else:raise AssertionError
    v=np.arange(4096);q=[((v>>j)^v*13^j)&63 for j in (0,1,3,7)]
    a=block(v,q,pl);ref=block(v,q,pl,True)
    assert a['output']==ref['output']
    print('VERIFIED exhaustive',a,ref,flush=True)
    x,v0,stats=data('--fast' in sys.argv)
    b=block(x,v0,pl);b0=block(x,v0,pl,True)
    assert b['output']==b0['output']
    print('VERIFIED actual',b,stats,flush=True)
    save('narrow',dict(core=check0,phase=ph,exhaustive=a,reference=ref,port=b,
        reference_port=b0,groups=stats,negative=neg,delta=4),
        scope='Isolated npclose steps 4-6. Parent norm and four scaled quarters in, restored quarters out. Peak 48 includes 36 live data wires. Synthesis slot zero. Reappearance of the norm is required. No entire-program claim.')
if __name__=='__main__':main()
