# SPDX-License-Identifier: Apache-2.0
r"""Isolated word proof for #76 S3 17->15 and a price screen. No emitter or verifier.
Reuses read-only Apache-2.0 word arithmetic from the council and #76. See source76/NOTICE.
Run only with python -I -B ..\guard.py check.py from the assigned folder.
"""
import os, sys, json, zipfile, collections
from pathlib import Path
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
HERE=Path(__file__).resolve().parent
assert Path.cwd()==HERE
ROOT=HERE.parents[1]
SRC=ROOT/"source76"
CHAIR=ROOT/"council/chair"
BASE=ROOT.parent/"dqi_astra76_grandfusion_q889"
sys.path.insert(0,str(CHAIR))
import stress as a
from stress import M, np, p, mul, prod, plus, divide, poly, lift, ds, rem4, jet_div, m, R, ms, P
import join
from join import rank
from projective import divmod2, ratio, I, S
from functools import reduce
from operator import xor

def equal(x,y):
    if not np.array_equal(x,y):
        raise AssertionError((x.shape,y.shape,np.argwhere(x!=y)[:3].tolist(),x[:,0],y[:,0]))
def fold(values):return reduce(xor,values)
def mag(i,j,skip=-1):
    val=1
    for v in range(i,8):
        if v!=skip: val=M.mul(val,int(ds[v])^int(ds[j]))
    return val
def lam(i,j):
    return M.div(mag(i+1,i,j),mag(i+1,j,j))
# R_i is P[i+1]. T_i/R_i in the first two m_i-adic digits.
weights=[(M.inv(mag(0,j,j)),M.inv(M.mul(mag(0,j,j),ds[0]^ds[j]))) for j in range(1,8)]
def multi(x,y,d):
    k=mul(x[1],y[1])
    v=mul(x[0],y[0])
    return np.array([v^mul(d,k),v^mul(x[0]^x[1],y[0]^y[1])])
def invmulti(x,y,d):
    adj,n=ratio(x,y,d)
    assert n.all()
    return mul(adj,I[n])
def theta(x,d):return multi(x,poly([M.sqrt(d),1]),d)
def tojet(x,d):
    v=x[1::2]
    return x[::2]^theta(v,d),v.copy()
def fromjet(u,v,d):return a.flat(u^theta(v,d),v)
def times(x,y,d):
    return a.flat(multi(x,y[::2],d),multi(x,y[1::2],d))
def by(x,y,d):
    return a.flat(invmulti(x[::2],y,d),invmulti(x[1::2],y,d))
def jetmul(x,y):return rem4(prod(x,y),ds[0])
def jetquot(x,y):
    a0,a1=tojet(y,ds[0]); u,v=tojet(x,ds[0])
    p0=invmulti(u,a0,ds[0])
    return fromjet(p0,invmulti(v^multi(a1,p0,ds[0]),a0,ds[0]),ds[0])
def K(w):
    # Multiplication by a root of X^2+X+2048. No eigenvalue over F.
    return np.array([mul(2048,w[1]),w[0]^w[1]])
def U(w,gamma):
    # [D_2,D_3] contribution of [alpha_{0,1},alpha_{0,2}].
    return np.array([w[0]^mul(gamma,w[1]),w[1]])
def B(w,gamma):return np.array([w,mul(gamma,w)])
def fwd_frame(gamma,r,q):
    b=np.array([gamma,np.ones_like(gamma)])
    g=plus(poly([1]),prod(b,lift(r)))
    c=times(q,g,ds[0])
    d=multi(q,r,ds[0])
    k5=1^mul(r[1],q[1])
    D=np.array([r[1],k5])
    return (gamma,r,q,b,g,c,d,D)
def pre(f,h,H,tau,sigma):
    gamma,r,q,b,g,c,d,D=f
    # Carry the root h heads unchanged through the child, except for this public linear shear.
    tau_pre=tau^K(sigma^h[2:])
    x=jetquot(h^a.flat(mul(d,H),np.zeros_like(d)),c)
    e=U(invmulti(tau_pre,D,2048)^B(H,gamma),gamma)
    return x,e,H.copy()
def unpre(f,wire):
    gamma,r,q,b,g,c,d,D=f
    x,e,H=wire
    h=jetmul(c,x)^a.flat(mul(d,H),np.zeros_like(d))
    tau=multi(U(e,gamma)^B(H,gamma),D,2048)^K(h[2:])
    return h,H,tau
def post(f,wire,z0,z1):
    gamma,r,q,b,g,c,d,D=f
    x,e,H=wire
    w=z1.copy()
    w[0]^=H
    v=jetmul(c,x)^times(d,w,ds[0])
    u=multi(U(e,gamma)^B(H,gamma)^z0[2:],D,2048)^K(v[2:])
    raw=v^prod(lift(q),u)
    top=prod(b,u)
    top[0]^=H
    return plus(z0,prod(g,raw),prod(m,top))
def unpost(f,high,z0,z1):
    gamma,r,q,b,g,c,d,D=f
    t=plus(high,z0)
    raw=jetquot(rem4(t,ds[0]),g)
    top,rem=divide(t^prod(g,raw),m)
    assert not rem.any()
    u=np.array([top[1]^mul(gamma,top[2]),top[2]])
    H=top[0]^mul(gamma,u[0])
    v=raw^prod(lift(q),u)
    w=z1.copy()
    w[0]^=H
    x=jetquot(v^times(d,w,ds[0]),c)
    e=U(invmulti(u^K(v[2:]),D,2048)^B(H,gamma)^z0[2:],gamma)
    return x,e,H
def add_alpha(wire,h,j):
    x,e,H=wire
    l0,l1=weights[j-1]
    return x^mul(l1,h),e^mul(l0,h[1:3]),H^mul(l0,h[3])
def low_digits(z):
    return tuple(fold(mul(c[zidx],v) for c,v in zip(weights,z,strict=True)) for zidx in (0,1))
def suffix_jets(A,V,eta_or_z,wire,reverse,check_old=None):
    """Fixed 24-qubit temporary for each forward cell. Read the actual U,W again on return.
    AW and AU fan out to the bank with no storage of alpha. Return uses the native
    sequential quotient order. No masking operation is inserted by the fanouts.
    """
    out=[None]*7
    for j in (reversed(range(1,8)) if reverse else range(1,8)):
        d=ds[j];a0=divmod2(A,d)[0]
        s=divmod2(V,d)[0]^theta(a0,d)
        u,v=tojet(eta_or_z[j-1],d)
        if not reverse:
            # 99 T each. First t=AW, fan out, then t^=(A+S)(U+W).
            t=multi(a0,v,d)
            wire=add_alpha(wire,fromjet(np.zeros_like(t),t,d),j)
            t^=multi(a0^s,u^v,d)
            # AU fans out to the bank via a temporary erased in bank76.product_fan.
            add=multi(a0,u,d)
            wire=add_alpha(wire,fromjet(add,np.zeros_like(add),d),j)
            p0=multi(s,u,d)
            out[j-1]=fromjet(p0,t^p0,d)
        else:
            u=invmulti(u,s,d)
            # Use two equal public CNOT maps, before and after the already paid AU.
            wire=add_alpha(wire,fromjet(v,np.zeros_like(v),d),j)
            v^=multi(a0,u,d)
            wire=add_alpha(wire,fromjet(v,np.zeros_like(v),d),j)
            v=invmulti(v,s,d)
            aw=multi(a0,v,d)
            wire=add_alpha(wire,fromjet(np.zeros_like(aw),aw,d),j)
            um,wm=tojet(check_old[j-1],d)
            equal(u,um);equal(v,wm)
            out[j-1]=fromjet(u,v,d)
    return out,wire
def down(A,B,Y):
    frames=[]
    for i,d in enumerate(ds):
        r,c=a.step(A,B,d);q,e=a.step(B,c,d)
        new=[];h=[]
        for row in Y:
            hh,t=a.step(row,c,d)
            h.append(hh);new.append(t)
        frames.append((r,q,c,e,a.flat(*h),divmod2(B,d)[0]))
        A,B,Y=c,e,new
    assert (B[0]!=0).all()
    return frames,mul(a.flat(*Y),I[B[0]])
def center_child(frames,leaf):
    # Same updates as centre_outer154 at levels 7..1. No root products.
    sig=np.zeros_like(leaf)
    tau=leaf.copy()
    heads=[None]*8
    for j in reversed(range(1,8)):
        r,q,c,e,h,B=frames[j]
        heads[j]=h^prod(lift(q),tau)
        sig^=heads[j][2:]
        tau^=mul(r[1],sig)
    return heads,tau,sig
def cross(frames,h,eta,i):
    v=np.zeros_like(h)
    for j in range(i+1,8):
        c_j=divmod2(frames[i][2],ds[j])[0]
        v^=mul(lam(i,j),times(c_j,eta[j-1],ds[j]))
    return times(frames[i][1],v,ds[i])
def finish_child(frames,heads):
    eta=[None]*7
    for j in reversed(range(1,8)):
        y=mul(heads[j],mag(j+1,j))^cross(frames,heads[j],eta,j)
        eta[j-1]=by(y,frames[j][5],ds[j])
    return eta
def undo_child(frames,eta,tau):
    sig=np.zeros_like(tau); heads=[None]*8
    for j in range(1,8):
        y=times(frames[j][5],eta[j-1],ds[j])
        heads[j]=mul(y^cross(frames,y,eta,j),M.inv(mag(j+1,j)))
        sig^=heads[j][2:]
    sig_out=sig.copy()
    tau=tau^K(sig_out)
    for j in range(1,8):
        tau=tau^mul(frames[j][0][1],sig)
        sig^=heads[j][2:]
        equal(heads[j]^prod(lift(frames[j][1]),tau),frames[j][4])
    assert not sig.any()
    return tau,sig_out
def reference(frames,leaf,b,H):
    s=np.empty((0,len(H)),dtype=np.int32);t=leaf.copy()
    for j in reversed(range(8)):
        r,q,c,e,h,B=frames[j]
        s=plus(prod(ms[j],s),prod(lift(q),t),prod(P[j+1],h))
        t=plus(prod(ms[j],t),prod(lift(r),s))
        if j==1: suffix=(s.copy(),t.copy())
    return plus(prod(P[0],H[None,:]),s,prod(b,t)),suffix
def run(A,V,Y,H,stats,packed=False):
    gamma=mul(V[-1],I[A[-1]])
    E=(V^mul(A,gamma))[:-1]
    frames,leaf=down(A,E,Y)
    r,q,c,e,h,B=frames[0]
    f=fwd_frame(gamma,r,q)
    heads,tau,sigma=center_child(frames,leaf)
    # This precomputation needs sigma at centre; only the tau shear runs there.
    wire=pre(f,h,H,tau,sigma)
    eta=finish_child(frames,heads)
    z,bank=suffix_jets(A,V,eta,wire,False)
    z0,z1=low_digits(z)
    high=post(f,bank,z0,z1)
    lo=a.combine(z)
    Z=plus(lo,prod(R,high))
    ref,(s,t)=reference(frames,leaf,f[3],H)
    equal(Z,ref)
    tt,lowT=divide(t,R)
    equal(tt,tau);equal(s[-2:],sigma)
    # Directly compare the seven-coordinate update with the original J.
    k=plus(prod(f[3],m),prod(lift(q),f[4]))
    J,low=divide(plus(prod(prod(m,f[4]),s),prod(k,lowT)),R)
    equal(lo,low)
    noJ=plus(prod(f[4],h^prod(lift(q),tau)),prod(m,plus(H[None,:],prod(f[3],tau))))
    equal(J,high^noJ)
    # Recover the unmeasured side by the reverse inverse, from the output only.
    high2,lo2=divide(Z,R)
    zret=[rem4(lo2,d) for d in ds[1:]]
    ret=unpost(f,high2,*low_digits(zret))
    for x,y in zip(bank,ret,strict=True):equal(x,y)
    old,wr=suffix_jets(A,V,zret,ret,True,eta)

    # sigma will be physically available only after the child's cross operations.
    hr,Hr,tr=unpre(f,wr)
    now,sig1=undo_child(frames,old,tr)
    equal(sigma,sig1);equal(hr,h);equal(Hr,H);equal(tr^K(sig1),tau);equal(now,leaf)
    equal(hr^prod(lift(q),tr^K(sig1)),h^prod(lift(q),tau))
    stats['trials']+=len(H)
    stats['r1_zero']+=int((r[1]==0).sum())
    stats['k5_zero']+=int((k[5]==0).sum())
    stats['omit_J_detected']+=int(J.any(axis=0).sum())
    stats['jets']+=7*len(H)
    if packed:
        for i in range(len(H)):
            vref=join.packed(*join.project(A[:,i].tolist(),E[:,i].tolist(),[y[:,i].tolist() for y in Y]),int(H[i]),int(gamma[i]))
            assert list(mul(Z[:,i],Z[:,i]))==join.pad(vref,35)
            stats['packed']+=1
def fromDN(D,N,ct,packed=False):
    A,V=S[D[1::2]],S[D[::2]]
    H=mul(S[N[-1]],I[A[-1]])
    Y=[(S[N[::2]]^mul(A,H))[:-1],S[N[1::2]]]
    run(A,V,Y,H,ct,packed)
def history():
    with zipfile.ZipFile(BASE/"evidence.zip") as f:
        rows=[*json.loads(f.read('audit/controls.json')),*json.loads(f.read('audit/extra.json'))]
        ck=json.loads(f.read('audit/ranks76.json'))
    assert ck['places']==list(ds) and tuple(ck['order'])==p.d.order
    assert len(rows)==len(ck['cases'])==14
    advertised=json.loads((SRC/'cases63.json').read_text())+json.loads((SRC/'additional76.json').read_text())
    def sid(x):return x['syndrome_sha256']
    assert set(map(sid,advertised))<=set(map(sid,rows))
    Ds=[];Ns=[]
    for row,w in zip(rows,ck['cases'],strict=True):
        assert (row['batch'],row['lane'])==(w['batch'],w['lane'])
        t=p.d.trace(row,ds)
        assert t['place'][0]=='ok' and t['rt'].startswith('ret_ok')
        assert w['word_model']['Df']==t['Df']
        Ds.append(join.pad(t['Df'],36));Ns.append(join.pad(t['Nf'],35))
    ct=collections.Counter()
    fromDN(np.array(Ds,dtype=np.int32).T,np.array(Ns,dtype=np.int32).T,ct,True)
    return dict(ct)
def weighted(n=102400):
    seed=0x76D310
    rng=np.random.default_rng(seed)
    hist=np.bincount(rng.choice(36,size=n,p=p.weights()),minlength=36)
    assert not hist[:18].any()
    ct=collections.Counter()
    for t,count in enumerate(hist):
        for start in range(0,int(count),4096):
            D,N,xs,es=p.word_sample(t,min(4096,int(count)-start),rng)
            fromDN(D,N,ct,False)
    assert ct['trials']==n
    return dict(seed=seed,weights=hist.tolist(),**ct)

def directed():
    """Basis checks, including rank-seven child from moments.json, no promise of physical inputs."""
    w=json.loads((CHAIR/'moments.json').read_text())['VERIFIED']['rank_loss_witness']
    c,e=w['c'],w['e']
    assert join.mod(join.add(c,e),join.R[::2])==[]
    out=[];ct=collections.Counter()
    for r,q,gamma in [([0,0],[1,0],0),([0,1],[0,1],2),([8,2],[9,4],7),([12,0],[55,42],11)]:
        b=join.add(join.mul(join.ms[0].poly,e),join.mul(q,c))
        A=join.add(join.mul(join.ms[0].poly,c),join.mul(r,b))
        V=join.add(b,join.scale(A,gamma))
        assert len(A)==18 and all(any(v.reduce(join.add(join.square(V),[0]+join.square(A)))) for v in join.ms)
        AA=np.repeat(poly(A),35,axis=1)
        VV=np.repeat(poly(join.pad(V,18)),35,axis=1)
        eye=np.eye(35,dtype=np.int32)
        run(AA,VV,[eye[:17],eye[17:34]],eye[-1],ct,True)
        f=fwd_frame(np.array([gamma],dtype=np.int32),poly(r),poly(q))
        cols=[]
        for i in range(7):
            arr=np.eye(7,dtype=np.int32)[:,i:i+1]
            cols.append(post(f,(arr[:4],arr[4:6],arr[-1]),poly([0]*4),poly([0]*4))[:,0].tolist())
        assert rank(cols)==7
        out.append(dict(r=r,q=q,gamma=gamma,D=f[-1][:,0].tolist(),post_rank=7))
    return dict(counts=dict(ct),rank7_example_u=w['u'],frames=out)

def transpose_screen():
    """Rank of cross updates regrouped as (q,C) versus (payload,output).
    F-linear circuits with a single q*C layer. A 15-word encoding of q*C alone cannot fit.
    """
    from compact_finish import at_l,point_l,kmul,places
    def column(i,j,k):
        # q=X^i, C_j=X^k. All other residue pairs set to zero.
        row=[]
        for l in range(1,8):
            for v in [[1,0],[0,1]]:
                x=kmul(places[j],[1-k,k],v)
                t=at_l(point_l(0,8,j),x)
                row+=list(kmul(places[0],[1-i,i],t) if l==j else (0,0))
        return row
    cols=[column(i,j,k) for i in range(2) for j in range(1,8) for k in range(2)]
    assert rank(cols)==28
    # Rank of joint summary from arbitrary per-place alpha (after the low output is available).
    bank=[]
    for j in range(1,8):
        for k in range(4):
            value=np.eye(4,dtype=np.int32)[:,k:k+1]
            x,y,z=add_alpha((poly([0]*4),poly([0,0]),np.zeros(1,dtype=np.int32)),value,j)
            bank.append([*map(int,x[:,0]),*map(int,y[:,0]),int(z[0])])
    assert rank(bank)==7
    # New bank dimension is minimal under fixed F-linear fanouts from alpha and z.
    # Hold z at zero, process the formal alpha channels with varying frames.
    # With h=tau=H=sigma=0, recoverable arbitrary bank yields seven independent columns.
    # For the genuine alpha-only J, sigma varies with alpha; check rank separately.
    ranks=[]
    for rr,qq,gamma in [([0,0],[1,0],0),([0,1],[0,1],2),([8,2],[9,4],7)]:
        r,q=poly(rr),poly(qq)
        f=fwd_frame(np.array([gamma],dtype=np.int32),r,q)
        cols=[]
        for k in range(7):
            e=np.eye(7,dtype=np.int32)[:,k:k+1]
            x=e[:4];tail=e[4:6];d=e[6]
            dhi=U(tail,f[0])^B(d,f[0])
            W=jetmul(f[4],x)^a.flat(mul(r,d),np.zeros_like(r))
            u=mul(r[1],dhi)
            raw=times(q,W,ds[0])^prod(lift(q),u)
            y=plus(prod(f[4],raw),prod(m,plus(d[None,:],prod(f[3],u))))
            cols.append(y[:,0].tolist())
        ranks.append(rank(cols))
    assert ranks==[5,7,7],ranks
    assert M.trace(2048)==1 and all(M.mul(z,z)^z^2048 for z in range(4096))
    return dict(qC_regrouped_F_rank=28,xform_paid_F_products=15,
                fixed_alpha_summary_rank=7,raw_alpha_transfer_ranks=ranks,
                fixed_matrix_has_no_F_eigenvalue=True)
def prices():
    old=json.loads((ROOT/'audit/budget.json').read_text())['VERIFIED']
    c=old['baseline_scoped_buckets']
    assert c==dict(top_cross=2916,fused0_forward=366,fused0_reverse=810,
              one_centre_level_both_directions=476,first_reentry_557_replaced_by_289=268,
              border_shears=168,seven_jets_without_top_trace=903)
    assert old['entry_live']==865
    prior=sum(c.values())+7*(252+726)
    assert prior==12753
    jet=7*(396+825)
    assert jet==8547
    # Explicit reference-priced decomposition. Neither a tensor lower bound nor a measured circuit.
    p=dict(seven_modified_cells=jet,c_pre_and_post=2*(726+252),D_pre_and_post=2*(338+99),
        U_and_B_gamma_shears=4*(42+42),dH_both_ways=2*84,dZ_both_ways=2*2*99,
        q_times_u=2*154,g_lower_jet=252+726,b_times_u=2*84)
    t=sum(p.values());assert t==13731
    # Hypothetically allow all 4 guarded inverse gates to vanish at each npclose site.
    gu=4*(7+2+2+1)
    assert gu==48
    return dict(old_optimistic_allocated_static_T=prior,unchanged_seven_static_T=7*(297+810),
           reduced_seven_static_T=jet,seven_extra_static_T=jet-7*(297+810),
           remaining_optimistic_T_before_500=prior-jet-500,
           projected_program_buckets=p,partial_static_T=t,all_12_closing_discounts=gu,
           partial_T_even_dropping_all_in_scope_guards=t-gu,regression_after_gifts=t-gu-prior,
           isolated_suffix_Q=865+24,naive_D_division_Q=865+12+24,
           outside_Q_known=False,charged_T=None,net_saved_T=None)

def native_cells():
    """Exercise bank76 against the actual r2_early.sequential body with isolated
    word-level substitutes for its opaque arithmetic routines. Compare every
    exposed HMR coefficient. This is not a test of the internal gate lists.
    """
    import bank76, r2_early
    from types import SimpleNamespace
    rng=np.random.default_rng(763311)
    n=48*48
    def shift(d):return next(z for z in range(4096) if M.mul(z,z)^z==d^2048)
    def cv(a,t):return np.array([a[0]^mul(t,a[1]),a[1]])
    class Q:
        def __init__(self,val):self.v=val.copy()
        def __getitem__(self,s):
            assert s in (slice(None,12),slice(12,None))
            return self.v[0 if s.start is None else 1]
    class Mask:
        def __init__(self):self.pending=None
        def pay(self,x):
            equal(x,self.pending)
            self.pending=None
    class Builder:
        def __init__(self):
            self.num_allocated_qubits=865;self.peak=865
            self.exposed=0;self.extra=0;self.masks=[]
        def cx(self,x,y):y.v^=x.v
        def swap(self,x,y):x.v,y.v=y.v,x.v
        def alloc_qubits(self,size):
            self.num_allocated_qubits+=size
            self.peak=max(self.peak,self.num_allocated_qubits)
            return Q(np.zeros((size//12,n),dtype=np.int32))
        def alloc_bits(self,size):
            m=Mask();self.masks.append(m);return m
        def hmr(self,q,m):
            assert m.pending is None
            m.pending=q.v.copy();q.v.fill(0)
            self.exposed+=12*len(q.v)
        def bit_store(self,m,x):
            assert x is False
        def free(self,w):
            if isinstance(w,Q):
                assert not w.v.any()
                self.num_allocated_qubits-=12*len(w.v)
            else:assert w.pending is None
    class Arithmetic:
        def product(self,b,x,y,z,d):
            assert d==2048
            z.v^=multi(x.v,y.v,d)
            b.extra+=99
        def make_record(self,b,m):return SimpleNamespace(m=m,closed=False)
        def tensor24(self,d):return d
        def emit_prefix(self,b,s,x,d):
            t=b.alloc_qubits(24)
            self.product(b,s,x,t,d);b.swap(x,t)
            m=b.alloc_bits(24);b.hmr(t,m);b.free(t)
            return self.make_record(b,m)
        def repay_product_input(self,b,x,r):
            assert not r.closed
            r.m.pay(x.v);b.free(r.m);r.closed=True
    class Ops:
        A=Arithmetic()
        def _adjoint_consume(self,b,s,u,d):
            t=b.alloc_qubits(24)
            conj=s.v.copy();conj[0]^=conj[1]
            t.v[:]=multi(conj,u.v,d)
            b.swap(t,u);mask=b.alloc_bits(24);b.hmr(t,mask);b.free(t)
            return mask
        def _inverse_norm(self,b,s,d):
            t=b.alloc_qubits(12)
            t.v[0]=I[ratio(s.v,s.v,d)[1]]
            assert t.v.all()
            return t
        def _consume_halves(self,b,inv,u):
            prev=u.v.copy()
            u.v[:]=mul(u.v,inv.v[0])
            return prev
    def closing(ar,b,s,v,r,earlier):
        assert r.m.pending is None
        u,old,im=earlier
        n0=ratio(s.v,s.v,2048)[1]
        equal(old,mul(n0,u.v));im.pay(I[n0][None,:]);b.free(im)
        v.v[:]=invmulti(v.v,s.v,2048)
        return Mask()
    def phase(b,x,y,m,d):m.pay(multi(x.v,y.v,d))
    def axpy(b,u,t,c):t^=mul(u,c)
    f=dict(O=Ops(),M=M,axpy=axpy,shift_to_native=shift,places=join.ms,phase_product=phase)
    assert 'npclose' not in sys.modules and 'tower_inverse' not in sys.modules
    sys.modules['npclose']=SimpleNamespace(_body=closing)
    sys.modules['tower_inverse']=SimpleNamespace(phase_product=phase)
    try:
        # A binary basis of (S,A), each of whose S is a unit.
        basis=np.zeros((4,48),dtype=np.int32)
        for k in range(48):basis[k//12,k]=1<<(k%12)
        lb=basis.copy();lb[0,24:]=1
        left=np.repeat(lb,48,axis=1);right=np.tile(basis,(1,48))
        change_count=0
        for j in range(1,8):
            b=Builder();d=ds[j];t=shift(d)
            s,A,U0,W0=[Q(x) for x in (left[:2],left[2:],right[:2],right[2:])]
            h=rng.integers(4096,size=(7,n),dtype=np.int32);init=h.copy()
            recs=bank76.forward(f,b,s,A,U0,W0,h,j)
            equal(s.v,left[:2]);equal(A.v,left[2:])
            want_u=multi(left[:2],right[:2],2048)
            want_w=multi(left[2:],right[:2],2048)^multi(left[:2],right[2:],2048)
            equal(U0.v,want_u);equal(W0.v,want_w)
            alpha=times(cv(left[2:],t),fromjet(cv(right[:2],t),cv(right[2:],t),d),d)
            x,e,H=add_alpha((init[:4],init[4:6],init[6]),alpha,j)
            equal(h,np.vstack((x,e,H)))
            change_count+=int((h!=init).any(axis=0).sum())
            assert b.extra==396 and b.num_allocated_qubits==865
            bank76.backward(f,b,s,A,U0,W0,h,j,recs,r2_early.sequential)
            equal(h,init);equal(U0.v,right[:2]);equal(W0.v,right[2:])
            equal(s.v,left[:2]);equal(A.v,left[2:])
            assert all(m.pending is None for m in b.masks)
            assert all(r.closed for r in recs)
            assert b.peak==889 and b.num_allocated_qubits==865
            # 396 forward, the 99 AU inside sequential, plus the 99 AW outside it.
            assert b.extra==396+99+99 and b.exposed==24*5+12
        return dict(places=7,pairs=n*7,nonzero_updates=change_count,binary_basis_each_side=48,
           forward_T_from_products=396,backward_increment_T_over_sequential=99,
           logical_peak_including_865=b.peak,extra_mask_coefficients_each_way=24,
           exposed_mask_coefficients_per_case=b.exposed,exposed_mismatches=0,
           excludes="interior of the inherited divisions, full generator, postpass")
    finally:
        sys.modules.pop('npclose');sys.modules.pop('tower_inverse')

def transposed_subspaces():
    """Ambient basis (q0*C_k, q1*C_k), k=0..15. All under the public old chart."""
    from compact_finish import places
    g=next(x for x in range(2,4096) if M.mul(M.mul(x,x),M.mul(x,x))^x==1)
    g2=M.mul(g,g);gp=[1,g,g2,M.mul(g,g2)]
    pts=[fold(gp[j] for j in range(4) if (z>>j)&1) for z in range(1,16)]
    assert len(set(pts))==15
    paid=[]
    for pt in pts:
        x=[1]
        for i in range(16):x.append(M.mul(pt,x[-1]))
        paid.append(x[:16]+x[1:])
    def qrow(u,j):return (u+[0]*16 if not j else [0]*16+u)
    def projections(j):
        return list(zip(*(places[j].reduce([0]*i+[1]) for i in range(16))))
    need=[qrow(list(u),j)for k in range(1,8) for u in projections(k)for j in range(2)]
    local=[qrow(list(u),j)for u in projections(0) for j in range(2)]
    fullconv=[[int(i==k) for i in range(16)]+[int(i+1==k) for i in range(16)] for k in range(17)]
    assert rank(need)==28 and rank(need+local)==32
    result=[]
    for label,cols in [('xform',paid),('all_qC_coefficients',fullconv),('xform_plus_any_m_products',paid+local)]:
        joinrank=rank(need+cols)
        result.append(dict(family=label,rank=rank(cols),intersection=rank(cols)+28-joinrank,
                           missing=joinrank-rank(cols)))
    assert [z['missing']for z in result]==[16,14,13]
    assert rank(fullconv+local)==rank(paid+local)==19
    return dict(ambient=32,required=28,projections=result)
def check_slots():
    """Read the recorded counts; no circuit input."""
    with zipfile.ZipFile(BASE/"evidence.zip") as f:
        calls=json.loads(f.read('isolated/stack/calls.json'))
        jet=json.loads(f.read('isolated/stack/jet.json'))
        scanner=json.loads(f.read('isolated/stack/scan_fusion_calls.json'))
    assert scanner["live_qubits"]==865 and scanner["physical_words"]==[36,35]
    def level(k):
        return sum(x['static_T'] for x in calls if x['path'].count('/fwalk_unified')==1 and f':{k}/fwalk_unified' in x['path'])
    def terminal(k):
        return sum(x['static_T'] for x in calls if f':{k}/final_cells_fused0' in x['path'])
    assert level(1212)==level(1245)==1458
    assert level(1190)==557 and level(1196)==289
    assert sum(level(k)for k in (1274,1277,1278,1288,1290,1291))==366
    assert terminal(1367)==7*726 and terminal(1365)==726 and terminal(1371)==8*84
    assert terminal(1339)+terminal(1333)-jet['savings']['converter']==7*297
    assert level(1244)==level(1213)==15*42
    return dict(archive='isolated/stack',fwalk_unified_cross_one_way=level(1212),
                seven_jet_forward_after_postpass=7*297,seven_jet_return=7*810,
                guard_slots_per_npclose=4)
if __name__=="__main__":
    result={"track":"astra_fusion","eligible":False,
            "verified":{"scope":"regular S3 word level. Circuit API test only on suffix jets with stub arithmetic.",
                "places":ds,"archive":check_slots(),"subspaces":transposed_subspaces(),
                "native_cells":native_cells(),"directed":directed(),"ranks":transpose_screen(),
                "history":history(),"weighted":weighted(),"word_mismatches":0},
            "projected":prices()}
    (HERE/"receipt.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result))
