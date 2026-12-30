# SPDX-License-Identifier: Apache-2.0
"""Isolated yes/no test for each class of deferred phase routes.
S1 and S3 visits use native norm values at the arithmetic interfaces.
This is not a trace from the integrated compiler."""
from chain36 import *
from dataclasses import dataclass
import inspect
chart=local('c36',LAB/'source76/chart63.py','fb2b0389da95c5d77fda110d472e930841b664c1eb54759cf606860881b1766c')
@dataclass
class Route:
    key:str
    where:str
    source:np.ndarray
    restore:np.ndarray
    zero:bool=False
def n64(c12):return norm(tower[c12])
def n24(q):return n64(P.knorm(q))
def onebatch():
    # Capture the scalar witnesses of all first and second extraction nodes
    # without changing the existing vectorized #76 recurrence.
    src=inspect.getsource(P.run_76_batch)
    needle='        pb_val = ksq(kinv0(x))'
    assert src.count(needle)==1
    slots={}
    src=src.replace(needle,'        slots[a]=(n,x)\n'+needle)
    ns=dict(vars(P),slots=slots)
    exec(compile(src,'<R36 S1 operands>', 'exec'),ns)
    return ns['run_76_batch'],slots
def pick(q,ix):return tuple(v[ix] for v in q)
def divmod2(g,d):
    t=g.copy()
    for i in range(len(t)-1,1,-1):
        t[i-1]^=t[i]
        t[i-2]^=P.mul(t[i],d)
    return t[:2],t[2:]
def restore(poly,u,r,d):
    x=np.zeros((len(poly)+2,len(poly[0])),np.int32)
    x[2:]^=poly;x[1:-1]^=poly;x[:-2]^=P.mul(poly,d)
    x[:-1]^=P.mul(u,r[0]);x[1:]^=P.mul(u,r[1])
    return x
def reduce_step(a,b,d):
    (u,v),_=divmod2(a,d)
    (l,h),_=divmod2(b,d)
    z=P.mul(l,l^h)^P.mul(d,P.mul(h,h))
    f=P.INV[z]
    r=(P.mul(P.mul(u,l^h)^P.mul(d,P.mul(v,h)),f),P.mul(P.mul(u,h)^P.mul(v,l),f))
    x=a.copy();x[:-1]^=P.mul(b,r[0]);x[1:]^=P.mul(b,r[1])
    rem,y=divmod2(x,d)
    assert not np.any(rem[:,z!=0])
    return y,r,n64(z)
def c_rem(b,d):
    (l,h),_=divmod2(b,d)
    return n64(P.mul(l,l^h)^P.mul(d,P.mul(h,h)))
def final_norms(a,b,d):
    # N(B + sqrt(z)A) at z^2+z+d=0. Norm commutes with squaring.
    (a0,a1),_=divmod2(a,d);(b0,b1),_=divmod2(b,d)
    t=P.SQRT[d]
    u=b0^P.mul(t,a0)^P.mul(d,a1)
    v=b1^a0^a1^P.mul(t,a1)
    return n64(P.mul(u,u^v)^P.mul(d,P.mul(v,v)))
def routes(fn,slots,arr,inspect_step=False):
    fail,D,N,p0,_=fn(arr)
    if inspect_step:
        old=P.run_76_batch(arr)
        assert old[0]==fail and np.array_equal(old[1],D) and np.array_equal(old[2],N)
    ix=[i for i,f in enumerate(fail) if not f]
    D=D[:,ix];N=N[:,ix]
    z=[]
    def add(key,form,a,b,hook=False):z.append(Route(key,form,a,b,hook))
    def compose(a,b):return P.kmul(a,b)
    for k in range(1,17):
        den,sec=[pick(q,ix)for q in slots[k]]
        x=n24(den)
        rec=P.kinv0(den);back=P.kinv0(rec)
        u=n24(rec);v=n24(back)
        assert np.array_equal(x,INV6[u]) and np.array_equal(x,v)
        name='S1.pivot.%02d.'%k
        if k<=15:
            add(name+'open','opposite_out',x,INV6[u])
            add(name+'undo','opposite_out',u,INV6[v])
        else:add(name+'open','same_in',x,v)
        # 6 streamed returns, 10 retained until chart norm rebuild.
        add(name+'finish','recover_gated',v,n24(den))
        if k>2:
            # The second word is squared in S1 and square-rooted on return.
            sq=P.ksq(P.kinv0(sec))
            old=P.ksqrt(sq)
            q=n24(sec);y=n24(old)
            assert np.array_equal(q,INV6[y])
            name='S1.second.%02d.'%k
            add(name+'open','opposite_out',q,INV6[y])
            after=P.kinv0(old)
            add(name+'undo','phase6_out',y,INV6[n24(after)],True)
    # S3 before monic scaling. D's leading coefficient is explicitly retained.
    A=P.SQRT[D[1::2]];B=P.SQRT[D[0::2]]
    a=A;b=(B^P.mul(A,P.mul(B[-1],P.INV[A[-1]])))[:-1]
    aa=a;bb=b
    history=[];sing=np.zeros(len(ix),dtype=bool)
    for i,d in enumerate(chart.places()):
        c,r,cr=reduce_step(a,b,d);e,q,cq=reduce_step(b,c,d)
        history.append((d,r,q,cr,cq))
        sing|=(cr==0)|(cq==0)
        a,b=c,e
    assert len(b)==1
    sing|=b[0]==0
    add('S3.leaf','phase6_in',n64(b[0]),n64(b[0]))
    for i in reversed(range(8)):
        d,r,q,cr,cq=history[i]
        prev_b=restore(b,a,q,d)
        prev_a=restore(a,prev_b,r,d)
        rr=c_rem(prev_b,d);qq=c_rem(a,d)
        assert np.array_equal(rr[~sing],cr[~sing]) and np.array_equal(qq[~sing],cq[~sing])
        up='S3.upper.%02d.'%i;lo='S3.lower.%02d.'%i
        add(up+'first','same_in',cr,rr)
        if i:add(up+'second','same_in',rr,cr)
        add(up+'reentry','same_in',cr,rr)
        add(up+'stream','recover_gated',rr,rr)
        add(lo+'first','same_in',cq,qq)
        add(lo+'reentry','same_in',qq,cq)
        add(lo+'stream','recover_gated',cq,qq)
        a,b=prev_a,prev_b
        sw=final_norms(A,B,d)
        dv=c_rem(D,d)
        assert np.array_equal(M[sw,sw],dv)
        sing|=sw==0
        add('S3.cell.%02d.u'%i,'same_in',sw,sw)
        add('S3.cell.%02d.v'%i,'npclose',sw,sw)
    assert np.array_equal(a[:,~sing],aa[:,~sing]) and np.array_equal(b[:,~sing],bb[:,~sing])
    assert len(z)==147
    return z,len(ix),int(sing.sum())
def collect(fast):
    fn,slots=onebatch()
    tape=np.load(LAB/'free_width_arch_06/tmp/tape.npy',mmap_mode='r',allow_pickle=False)
    top=2048 if fast else 102400
    data=np.empty((147,2,top+678),dtype=np.uint8)
    trace=None;stats={};n=0
    for tag,a in [('weighted',tape[:top,:70]),('historical',tape[102400:102414,:70]),('directed',tape[102414:,:70])]:
        n0=n;bad=0
        for i in range(0,len(a),2048):
            rr,sz,alerts=routes(fn,slots,a[i:i+2048].T.astype(np.int32),i==0)
            meta=[(r.key,r.where,r.zero) for r in rr]
            if trace is None:trace=meta
            else:assert trace==meta
            for j,r in enumerate(rr):
                data[j,0,n:n+sz]=r.source
                data[j,1,n:n+sz]=r.restore
            n+=sz;bad+=alerts
        diff=data[:,0,n0:n]!=data[:,1,n0:n]
        stats[tag]=dict(seen=len(a),admitted=n-n0,exceptional_converter=bad,unmatched=int(diff.sum()),
             unmatched_shots=int(np.any(diff,axis=0).sum()))
        print('VERIFIED',tag,stats[tag],flush=True)
    return trace,stats,data[:,:,:n]
def testcase(inp,after,zero):
    # Two distinct boundaries. The reconstructed value is supplied by
    # a tested *word relation* rather than by a whole emitted circuit.
    x=planes(inp,6);y=planes(after,6)
    s=g.ExactGateSim(x,len(inp),6,6)
    def hook(s,q):
        s.phase^=s.one
        for k,r in enumerate(q):
            if leaf.MASK_NONZERO>>k&1:s.z_ext(r,s.one)
        for k,(u,v) in enumerate(combinations(q,2),12):
            if leaf.MASK_NONZERO>>k&1:s.cz(u,v)
        assert s.phase==planes((inp==0).astype(np.int32),1)[0]
    debt=leaf.inplace15(s,list(range(6)),hook if zero else None)
    assert s.v[:6]==planes(INV6[inp],6)
    c=s.alloc(6)
    for j,k in enumerate(c):s.v[k]=y[j]
    leaf.pay(s,c,debt)
    assert s.peak==12 and s.t_count()==15 and not s.hmr_targets
    return s.hmr_checked_lanes
def main():
    meta,stats,a=collect('--fast' in sys.argv)
    assert stats['weighted']['unmatched']==0
    locations=[];counts=Counter()
    for i,(name,kind,zero) in enumerate(meta):
        inp,paid=a[i];ok=inp==paid
        count=testcase(inp[ok],paid[ok],zero)
        locations.append(dict(name=name,kind=kind,zero=int((inp==0).sum()),zero_hook=zero,
            failed_match=int((~ok).sum()),checks=count,T=15,peak=12,
            word_sha256=hashlib.sha256(a[i].tobytes()).hexdigest()))
        counts[kind]+=1
    checks=sum(d['checks'] for d in locations)
    print('VERIFIED',counts,checks,flush=True)
    save('routes',dict(routes=locations,groups=stats,sign_checks=checks,types=counts,
       verified_leaf_count=147,gate_delta_per_match=4,places=chart.places()),
       scope='Word-fed separate interfaces in S1 and S3. Sign measurements use actual leaf gates and a supplied future word. Future register identity, caller controls and routing require a complete composed implementation.')
if __name__=='__main__':main()
