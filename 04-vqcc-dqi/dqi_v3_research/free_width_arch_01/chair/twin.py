# SPDX-License-Identifier: Apache-2.0
"""Paired triangular shears for both m=17 and m=18 in one fixed gate schedule.
Only the prefix length and phase-free public linear operations are specialized.
Imports the council's Apache-2.0 gate libraries. See NOTICE and the two members."""
from core import *
from cross import member,front
from chart import pack
from pivot import g,bitpack,xorprod,payprod
from lifting import convergents,series
from direct import special
from functools import cache
nb=member('neon_blocks')

# T_c(x)=x+z^2*c*x^2. The public block schedule supports the inverse by
# changing the order, as every block reads only indices below its targets.
def add_cost(lo,n,shift,alen):
    out=0
    for p in (0,1):
        ids=[j for j in range(lo,n) if j>=shift and (j-shift)%2==p]
        if ids:
            out+=nb._cross_mul_cost(len(ids),(ids[-1]-shift)//2+1,(alen+1-p)//2,(ids[0]-shift)//2)
    return out
def stage_price(n,m):return 0 if n<=2 else nb._stage1_dp(n,m)[0]
@cache
def plan(n):
    if n<=2:return 0,()
    best=(10**9,())
    h=(n-1)//2
    for b in range(max(h,n-(10 if n==35 else 12)),n):
        k=max(0,(n-b-3)//2)
        assert k<=4
        diag=k*(k+1)//2+2*max(0,k-2)+sum(range(n-b-4,0,-2))
        cost=plan(b)[0]+42*(2*stage_price(n-2,b)+2*stage_price(h,n-2)+
                 add_cost(b,n,2,n-2)+diag)
        if n==35:cost+=12*(1+int(k>0))
        v=(cost,((b,n),)+plan(b)[1])
        if v<best:best=v
    return best
def guarded_finish(sim,ctrl,tgt,w,terms):
    # terms are (left,right,frob_left,frob_right) before the controlled XOR.
    for a,b in zip(w,tgt):sim.ccx(ctrl,a,b)
    mids=sim.hmr(w)
    for a,b,f,h in terms:nb.payprod_frob(sim,a,b,mids,f,h)
    sim.settle(mids)
def band(sim,co,x,lo,hi,shift=2,ctrl=None):
    assert ctrl is None or (hi==35 and len(x)==35)
    w=sim.alloc(12) if ctrl is not None else None
    for p in (0,1):
        ids=[j for j in range(lo,hi) if j>=shift and (j-shift)%2==p]
        if not ids:continue
        src=x[:(ids[-1]-shift)//2+1]
        assert len(src)<=lo
        dst=[w if w and i==34 else x[i] for i in ids]
        nb.toeplitz_block_xor(sim,co[p::2],src,dst,(ids[0]-shift)//2,frob_B=1)
    if w:
        terms=[(co[34-shift-2*j],x[j],0,1) for j in range((34-shift)//2+1) if 34-shift-2*j<len(co)]
        guarded_finish(sim,ctrl,x[34],w,terms)
def shear(sim,co,x,inv=False):
    if len(x)<=2:return
    steps=nb._stage1_dp(len(x),len(co))[1]
    for lo,hi in (steps if inv else reversed(steps)):
        band(sim,co,x,lo,hi)
def diagonal(sim,co,x,b,n,ctrl):
    # For 0<=k<=4 only, M_Q(e) equals T_Q(e) at the first k positions.
    k=max(0,(n-b-3)//2)
    if not k:return
    assert k<=4 and (ctrl is None or k<4)
    def prefix():
        for j in range(2,k):nb.xorprod_frob(sim,co[j-2],x[0],x[j],0,1)
    prefix()
    v=[sim.alloc(12) for _ in range(k)]
    for j in range(k):
        for i in range(j+1):xorprod(sim,co[i],x[j-i],v[j])
    for i in range(n-1,b+3,-1):
        cond=ctrl is not None and i==34
        dst=sim.alloc(12) if cond else x[i]
        terms=[(v[j],x[i-4-2*j],1,0) for j in range((i-b-4)//2+1)]
        for a,p,r,s in terms:nb.xorprod_frob(sim,a,p,dst,r,s)
        if cond:guarded_finish(sim,ctrl,x[i],dst,terms)
    for j in range(k-1,-1,-1):
        masks=sim.hmr(v[j])
        for i in range(j+1):payprod(sim,co[i],x[j-i],masks)
        sim.settle(masks)
    prefix()
def mobius(sim,D,Q,x,c,parts):
    # Borrow 15 occupied D words as a suffix of Q. M_B M_A = M_(A+B).
    q=Q+D[:15]
    before=sim.t_count()
    for b,n in plan(35)[1]:
        h=(n-1)//2
        ctrl=c if n==35 else None
        t=sim.t_count()
        diagonal(sim,q,x,b,n,ctrl)
        parts['diagonal']+=sim.t_count()-t
        t=sim.t_count()
        shear(sim,x[:b],q[:n-2])
        shear(sim,q[:n-2],x[:h],True)
        parts['prepare']+=sim.t_count()-t
        t=sim.t_count()
        band(sim,q[:n-2],x,b,n,2,ctrl)
        parts['high']+=sim.t_count()-t
        t=sim.t_count()
        shear(sim,q[:n-2],x[:h])
        shear(sim,x[:b],q[:n-2],True)
        parts['restore']+=sim.t_count()-t
    assert sim.t_count()-before==plan(35)[0],(sim.t_count()-before,plan(35),parts)
    t=sim.t_count()
    band(sim,D[:15],x,20,35,20,c)
    parts['borrow_correction']+=sim.t_count()-t
def apply_d(sim,D,x,c,inv,parts):
    before=sim.t_count()
    def last():
        # On the short cut x[34] is data. Otherwise it holds D18.
        w=sim.alloc(12)
        terms=[(D[i],x[33-i],0,0) for i in range(17)]
        for a,b,_,_ in terms:xorprod(sim,a,b,w)
        guarded_finish(sim,c,x[34],w,terms)
    if not inv:last()
    z=sim.alloc(12)
    sim.x(c)
    for a,b in zip(x[34],z):sim.ccx(c,a,b)
    nb.tri_toeplitz_inplace(sim,D+[z],x[:34],1,inv)
    mids=sim.hmr(z)
    for m,a in zip(mids,x[34]):sim.pay_cz(m,c,a)
    sim.settle(mids)
    sim.x(c)
    if inv:last()
    parts['multiply_or_divide_D']+=sim.t_count()-before
def circuit(sim,inv=False):
    words=[list(range(i*12,12*i+12)) for i in range(70)]
    D=words[:17];Q=words[17:35];x=words[35:];c=840
    parts=collections.Counter()
    if inv:apply_d(sim,D,x,c,True,parts)
    mobius(sim,D,Q,x,c,parts)
    if not inv:apply_d(sim,D,x,c,False,parts)
    sim.check_clean()
    return dict(parts)
def fixtures(src):
    z=np.zeros((70,len(src)),np.uint16);out=np.zeros_like(z)
    label=np.full(len(src),-1,np.int32)
    for i in range(0,len(src),2048):
        s=src[i:i+2048].T.astype(np.int32)
        for ix,n,d,_,q in convergents(s[:36],18):
            m=len(n);idx=i+ix;label[idx]=m
            if m not in (17,18):continue
            u=s[:,ix]
            E=front.residual(n[::-1],d[::-1],u[2*m:],False)
            qq=front.flip(d[::-1],n[::-1])[::-1]
            assert np.array_equal(qq,q)
            den=prod(q,u)[2*m-2:68]
            F=series(E,den,70-2*m)
            assert np.array_equal(front.tail(d[::-1],qq[::-1],F,True),E)
            if m==17:
                assert not E[0].any() and not F[0].any()
                z[:,idx]=np.vstack([d[1:],np.zeros_like(q[:1]),q,E[1:]])
                out[:,idx]=np.vstack([z[:35,idx],F[1:]])
            else:
                z[:,idx]=np.vstack([d[1:18],q,E,d[-1:]])
                out[:,idx]=np.vstack([z[:35,idx],F,d[-1:]])
    assert (label>=0).all()
    good=label>=17
    return z[:,good],out[:,good],label[good]==17,dict(collections.Counter(map(int,label)))
def random_cases():
    rng=np.random.default_rng(35889);m=2048
    Z=rng.integers(0,4096,size=(70,m),dtype=np.int32)
    Z[17,m//2:]=0
    for row in (Z[17:35],Z[35:],Z[:17]):row[:,::131]=0
    Z[17,::5]=0;Z[35,::7]=0
    def model(X):
        d=np.vstack([np.ones_like(X[:1]),X[:17],X[-1:]])
        d[-1,m//2:]=0
        den=np.zeros_like(X[35:]);den[0]=1
        den[2:]=prod(X[17:35],X[35:])[:33]
        F=series(prod(d,X[35:])[:35],den,35)
        F[34,:m//2]=X[-1,:m//2]
        return np.vstack([X[:35],F])
    return Z,model(Z),np.arange(m)>=m//2
def run_sim(z,out,flag):
    c=bitpack(flag.astype(np.int32))[0]
    init=pack(z)+[c]
    sim=g.ExactGateSim(init,z.shape[1],48,841)
    f=circuit(sim)
    assert sim.v[:841]==pack(out)+[c]
    ops=sim.ops.copy();masks=sim.next_mid
    phase=0
    for j in range(420,840,11):phase^=sim.v[j];sim.z_ext(j,sim.one)
    after=sim.ops.copy()
    rev=circuit(sim,True)
    assert f==rev and sim.ops-after==ops and sim.v[:841]==init and sim.phase==phase
    assert sim.t_count()==2*sum(f.values()) and sim.peak<=889
    assert sim.next_mid==2*masks and sim.hmr_checked_lanes==z.shape[1]*sim.next_mid
    sim.check_clean()
    return dict(rows=z.shape[1],input_hash=sha(z.T),output_hash=sha(out.T),controls_sha=sha(flag),
                peak_Q=sim.peak,ops_each=dict(ops),T_each=sum(f.values()),parts_each=f,HMR_both=2*masks,
                hmr_checked=sim.hmr_checked_lanes,value_errors=0,phase_errors=0,dirty_scratch=0)
def main():
    print('PLAN',plan(35),flush=True)
    src=np.load(ROOT/'tmp'/'S.npy',allow_pickle=False,mmap_mode='r')
    gold=read(ROOT/'receipts'/'direct.json')['VERIFIED']
    assert sha(src)==gold['raw_70_moments_sha256']
    fast='--fast' in sys.argv
    if fast:src=np.vstack([src[::137][:700],src[-14:]])
    extra=np.column_stack([s for _,_,s in special()]+[np.zeros((70,1),np.int32)]).T.astype(np.uint16)
    z,y,f,hist=fixtures(extra)
    packets=[(z,y,f),random_cases()]
    extras=run_sim(*(np.hstack([r[j] for r in packets]) for j in range(3)))
    print('VERIFIED extra',extras,flush=True)
    z,y,f,labels=fixtures(src)
    assert z.shape[1]==len(src)
    full=run_sim(z,y,f)
    assert full['ops_each']==extras['ops_each'] and full['parts_each']==extras['parts_each']
    print('VERIFIED common circuit',full,flush=True)
    if fast:return
    assert labels=={17:38,18:102376} and hist[17]+hist[18]==317
    previous=read(ROOT/'neon_blocks'/'receipt.json')['VERIFIED']['gate_verified_circuits']
    separate={m:previous[f'B4_E_to_F_L{2*(35-m)}_main']['both_ways_T'] for m in (17,18)}
    store('twin',dict(VERIFIED=dict(
        scope='E to F and back. One fixed circuit for both degrees. One live cut bit supplied and preserved. Separate long jumps excluded.',
        local=full,extras=extras,weighted=102400,historical=14,source_hash=sha(src),
        labels=labels,all_directed=hist,unsupported_directed=631-317,random=2048,plan=plan(35)[1],
        previous_aligned_only=separate,HMR_checks=full['hmr_checked']+extras['hmr_checked']),
        PROJECTED=dict(front_T=None,complete_Q=None,new_score=None,net_saving=None,build=False)))
if __name__=='__main__':main()
