# SPDX-License-Identifier: Apache-2.0
"""FeMoCo76o113e. Local, single-core experiment via ../guard.py only."""
import os, sys, json, time, gc, hashlib
from pathlib import Path
assert sys.flags.isolated and sys.dont_write_bytecode
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
assert all(os.environ[k + "_NUM_THREADS"] == "1" for k in ("OPENBLAS","MKL","OMP","NUMEXPR"))
import psutil
proc = psutil.Process()
assert len(proc.cpu_affinity()) == 1
import numpy as np
from scipy.optimize import linear_sum_assignment
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
VER = ROOT / "data/official/verifiers"
CACHE = HERE.parent/"chair/femoco_ref_cache.npz"
BASE = ROOT/"sota_strike/chem_astra_v6apex_rtx5050_allgreen/submission_base_11_127_37.npz"
sys.path.insert(0,str(VER))
from dfthcsos.scoreinfra import dfthc_math as dm
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()
from dfthcsos.scoreinfra import reference as rr
from scipy.linalg import cho_factor, cho_solve

N,R,B,C,A=76,11,127,37,1473
H=92                      # full banks; the final address is separate
T=5                       # matched number of simultaneous steps
eta=113
rad=np.pi/64
p0=np.array([3,5,6,9,10])
gauge=((np.arange(93)[:,None]&p0)==p0).astype(int)
G=gauge[np.arange(A)//16]
# Four groups of terminal rotations, chosen using #88's native37 sensitivities.
terminal=np.array([67,62,68,63,64,66,72,56,71,61,47,46,57,59,44,48,74,73,41,69])
rest=[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,34,35,36,38,40,45,49,54,55,58,60,32,33,37,39,42,43,50,51,52,53,65,70]
perm=np.r_[rest[:35],np.concatenate([rest[35+5*j:40+5*j]+terminal[j*5:j*5+5].tolist() for j in range(4)])]
F=np.r_[40:45,50:55,60:65,70:75]
L=F-5
masks=np.arange(16)
# 11, 14 and 15 absent <=> equal parity of the 4 fibers indexed by bits 0,2.
cells=np.array([[a+b for b in (0,2,8,10)] for a in (0,1,4,5)])
flat=cells.ravel()
undo=np.argsort(flat)
xor8=np.bitwise_xor.outer(np.arange(8),np.arange(8))
mids=(np.arange(64)+32)%64-32
table=np.stack((np.cos(rad*mids),np.sin(rad*mids)),axis=-1)
dmask=[1,2,3,4,5,6,7,8,9,10,12,13]
bits=lambda m:[i for i in range(7) if m>>i&1]
def ah(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def resources(r=R,b=B,c=C):
    cost=SpinFreeData_V1(R=r,B=b,C=c,N=76,chi=10,beta=7)
    a=cost.outer_state_prep_qubit_cost()
    bq=cost.inner_state_prep_qubit_cost()
    q=int(a["persistent"]+bq["persistent"]+35+max(a["temporary"],bq["temporary"],82))
    ts=list(map(int,(cost.outer_state_prep(),cost.inner_state_prep(),cost.givens_rotations())))
    ans=dict(Q=q,T_components=ts,T_nonloader=sum(ts))
    for target in (243,200):
        ans["max_pass_below_"+str(target)+"M_at_46.94"]=int(np.ceil((target*1e6/(q*46.94)-sum(ts))/2)-1)
    return ans

def checktree(t):
    used={0}
    for p,c in t:
        assert p in used and c not in used
        used.add(int(c))
    for i in F:
        assert not np.isin(t[i+1:],t[i]).any()
    assert len(set(t[F].flatten()))==40

def sign_chart(words,t):
    # Unique reverse sign propagation up to the sign of the whole vector.
    q=words.copy()
    flips=np.zeros((A,N),int)
    for i in range(74,-1,-1):
        p,c=t[i]
        a=(words[:,i]*(1-2*(flips[:,p]^flips[:,c])))%128
        switch=(a>>6)^((a>>5)&1)^G[:,i%5]
        q[:,i]=a^(switch<<6)
        flips[:,p]^=switch
    assert np.array_equal((q>>6)^((q>>5)&1),np.tile(G,(1,15)))
    return q,flips[:,0]

def read_inputs():
    global h0,oei,beta,S,ecore,eup,ii,jj,ww,raw,tree,qinit,W0,o0
    assert sha(BASE)=="2d7bdece9073b806ea90137fef9609c4c77eae82ddd7d5c23287d8732dc3d22e"
    shifts=rr.load_fixed_shifts()
    with np.load(CACHE,allow_pickle=False) as z, np.load(BASE,allow_pickle=False) as b:
        assert int(z["orbitals"])==76 and int(z["electrons"])==eta
        assert str(z["fcidump_sha256"])==rr.FCIDUMP_SHA256
        for key in ["H1_I","Hsym_lower"]:
            assert np.array_equal(np.ravel(z[key]),np.ravel(shifts[key])) and np.array_equal(np.ravel(b[key]),np.ravel(z[key]))
        S=z["S"]; beta=float(z["beta_1"]); ecore=float(z["ecore"]); eup=float(z["energy_upper"])
        assert np.array_equal(S,dm.symmetric_from_lower(shifts["Hsym_lower"],N))
        assert beta==float(shifts["H1_I"])-.5*np.trace(S)
        ii,jj,ww=z["tril_i"],z["tril_j"],z["w_pair"]
        oei=z["oei"]; h0=z["h1_thc"]-.5*eta*S+beta*np.eye(N)
        W0=b["W"]; o0=b["H2_I"]-W0.sum(1)
        assert W0.shape==(R,B,C)
        tree=b["tree_edges"][perm]; checktree(tree)
        orig=b["angle_words"][:,perm].astype(int)
        raw,sign=sign_chart(orig,tree)
        diff=np.max(abs(dm.reconstruct_u_vectors(orig/64,tree)-
                        (1-2*sign[:,None])*dm.reconstruct_u_vectors(raw/64,tree)))
        assert diff<1e-13
        qinit=raw.copy()
        qinit[:,F]=qinit[:,L]    # D=0. Redact all 29,460 target words.
        return dict(sign_max=float(diff),erased=int(A*20),start_table=ah(qinit),
                    tree_permutation=perm.tolist(),terminal_old_columns=terminal.tolist())

def pack(h):
    return h[...,ii,jj]*ww
def unpack(v):
    u=np.empty((*v.shape[:-1],N,N))
    u[...,ii,jj]=v/ww
    u[...,jj,ii]=u[...,ii,jj]
    return u

def batch_P(u):
    v=u[N:].reshape(R,B,N)
    p=np.empty((R,B,len(ii)))
    for r in range(R):
        p[r]=v[r][:,ii]*v[r][:,jj]*ww
    return p

def spectral(x,o,q):
    h=h0-unpack(o.ravel()@x)
    ev,V=np.linalg.eigh(h)
    ids=linear_sum_assignment(-abs(q@V))[1]
    lam=ev[ids]
    u=V[:,ids].T
    e=(q.T*lam)@q-h
    gap=eup-ecore+eta*beta+np.abs(ev).sum()-ev.sum()+.5*np.sum(o**2)
    return e,lam,u,gap

def joint_grad(M,q,t,w,o,mu=2e-6,alpha=.125):
    # Exact half-squared losses and lambda_eff on a fixed Hungarian cell.
    u=dm.reconstruct_u_vectors(q/64,t)
    p=batch_P(u)
    x=(w.transpose(0,2,1)@p).reshape(R*C,-1)
    E,d,V,gap=spectral(x,o,u[:N])
    lam=abs(d).sum()+dm.lambda_h2(w,o)
    le=np.sqrt(gap*(2*lam-gap))
    a=mu*gap/le
    b=mu*(lam-gap)/le
    proj=np.einsum("ij,ij->i",u[:N]@E,u[:N])
    gH=(V.T@(V*(alpha*proj+(a+b)*np.sign(d)-b)[:,None])-alpha*E)
    gHp=pack(gH)
    go=-(x@gHp).reshape(R,C)+b*o
    den=np.sum(np.abs(w),axis=1)+np.abs(o+w.sum(1))
    go+=.5*a*den*np.sign(o+w.sum(1))
    D=x.T@x
    D-=M
    e2=np.linalg.norm(D)
    gx=2*(x@D)-o.reshape(-1,1)*gHp
    del D
    X=x.reshape(R,C,-1)
    gx=gx.reshape(R,C,-1)
    gw=p@gx.transpose(0,2,1)
    gw+=.5*a*den[:,None,:]*(np.sign(w)+np.sign(o+w.sum(1))[:,None,:])
    gu=np.empty_like(u)
    gu[:N]=2*alpha*d[:,None]*(u[:N]@E)
    curv=np.empty(A)
    curv[:N]=2*alpha*d**2
    for r in range(R):
        sl=slice(N+r*B,N+(r+1)*B)
        gt=unpack(w[r]@gx[r])
        gu[sl]=2*np.einsum("ijk,ik->ij",gt,u[sl])
        ar=w[r]@X[r]
        curv[sl]=4*np.sum(ar*ar,axis=1)+2*alpha*(w[r]@o[r])**2
    stats=dict(e1_mHa=1000*np.linalg.norm(E),e2_mHa=1000*e2,lambda_eff=le,gap=gap,
               objective=.5*(e2**2+alpha*np.sum(E*E))+mu*le)
    return u,p,x,gw,go,gu,curv,V,stats

def gap_value(x,o):
    h=h0-unpack(o.ravel()@x)
    ev,V=np.linalg.eigh(h)
    g=eup-ecore+eta*beta+abs(ev).sum()-ev.sum()+.5*np.sum(o*o)
    dg=o-(x@pack((V*(np.sign(ev)-1))@V.T)).reshape(R,C)
    return g,dg

def coupled_step(w,o,p,x,gw,go,u_new):
    # Damped two-sided inverse frame and shared trust region. Retraction uses
    # the proposed decoded words, not the pre-update dictionary.
    X=x.reshape(R,C,-1)
    dl=np.linalg.solve(p@p.transpose(0,2,1)+.08*np.eye(B),gw)
    dr=2*(X@X.transpose(0,2,1))+.25*o[:,:,None]*o[:,None,:]+.03*np.eye(C)
    dw=-np.linalg.solve(dr,dl.transpose(0,2,1)).transpose(0,2,1)
    do=-np.linalg.solve(.125*(x@x.T)+.03*np.eye(R*C),go.ravel()).reshape(R,C)
    scale=min(.06,.0006/(np.linalg.norm(dw)+1e-12),.0006/(np.linalg.norm(do)+1e-12))
    w=w+scale*dw
    o=o+scale*do
    xx=(w.transpose(0,2,1)@batch_P(u_new)).reshape(R*C,-1)
    for _ in range(7):
        g,dg=gap_value(xx,o)
        if abs(g-3.914912)<1e-10: break
        change=(3.914912-g)*dg/np.sum(dg*dg)
        o=o+change*min(1.,.001/(np.linalg.norm(change)+1e-14))
    return w,o


def angular_target(M,t,q,u,x,w,gu,curv,V,iteration):
    # Damped, coupled GN proposal on the visible-visible / visible-hidden
    # submatrix. It uses no hidden target angles. Later steps price the full
    # residual. The proposal is a tangent cost, never an off-circuit iterate.
    cols=t[F].ravel()
    ids=np.setdiff1d(np.arange(N),cols)
    U=u[:,cols].copy()
    if len(ids):
        k=np.nonzero(np.isin(ii,ids)&np.isin(jj,ids))[0]
        pair=np.empty((N,N),int)
        pair[ii,jj]=pair[jj,ii]=np.arange(len(ii))
        kt=pair[np.ix_(ids,cols)].ravel()
        z=(w@x[:,k].reshape(R,C,-1)).reshape(R*B,-1)
        v=u[N:][:,ids]
        # D = Z^T X_kt - M_kk,kt/sqrt(2), derivative via Khatri-Rao.
        res=x[:,k].T@x[:,kt]-M[np.ix_(k,kt)]
        grad=np.einsum("ijk,ij->ik",(z@res).reshape(R*B,len(ids),len(cols)),v)/np.sqrt(2)
        gram=(z@z.T)*(v@v.T)
        gram.flat[::R*B+1]+=np.maximum((1e-4 if iteration==0 else .002)*np.diag(gram),1e-13)
        U[N:]-=cho_solve(cho_factor(gram,check_finite=False),grad,check_finite=False)
        U[:N]=(V*np.where((u[:N,ids]*V[:,ids]).sum(1)<0,-1.,1.)[:,None])[:,cols]
    if iteration>0:
        # Bounded forcing from the full residual. Cap each 2-vector at 2% of
        # the branch amplitude. The correlated cross proposal remains primary.
        z=(.02/np.maximum(curv[:,None],1e-10)*gu[:,cols]).reshape(A,20,2)
        r0=np.linalg.norm(u[:,cols].reshape(A,20,2),axis=2)
        z*=np.minimum(1.,.02*r0/(np.linalg.norm(z,axis=2)+1e-14))[:,:,None]
        U-=z.reshape(A,40)
    # Signed amplitude of each terminal before the 7-bit rotation.
    ref=np.array(q,dtype=float)
    ref[:,F]=np.tile(G,(1,4))*64
    r=dm.reconstruct_u_vectors(ref/64,t)[:,t[F,0]]
    trg=U.reshape(A,20,2)
    a=trg[:,:,0]*r; b=trg[:,:,1]*r
    ang=np.arctan2(b,a)/rad
    # single-valued chart -32..31; choose the closer endpoint at the cut
    ang=np.where(ang>31.5,np.where(ang>63.5,-32.,31.),np.maximum(-32.,ang))
    mag=np.maximum(1e-16,curv[:,None]*np.hypot(a,b))
    return ang,mag

def prices(ang,mag):
    # Weighted squared chord distance on S^1, up to a common factor.
    return mag[:,:,None]*(1.-np.cos(rad*(ang[:,:,None]-mids)))

def regroup(a):
    return a[:-1].reshape(H,16,20,*a.shape[2:]).swapaxes(1,2).reshape(H*20,16,*a.shape[2:])
def ungroup(a):
    return a.reshape(H,20,16).swapaxes(1,2).reshape(A-1,20)

def solve12(cost,lead):
    # Native chart: three shared low syndrome bits, three upper bits with
    # 12 low features. For each low syndrome all 8 upper XOR states in each
    # fiber are solved by min-sum. Then choose one common upper parity.
    n=len(cost)
    idx=np.arange(n)
    low=lead&7
    bval=np.full(n,np.inf)
    bd=np.zeros((n,16),int)
    r=np.arange(4)[None,:,None]
    c=np.arange(8)[None,None,:]
    rows=np.arange(n)[:,None,None]
    parity=np.bitwise_xor.reduce((lead[:,flat]>>3).reshape(n,4,4),axis=2)
    for s in range(8):
        l=low^s
        pc=np.take_along_axis(cost,l[...,None]+8*np.arange(8),axis=2)[:,flat].reshape(n,4,4,8)
        # dp state = XOR of high bits of follower, then translate by leader parity
        dp=pc[:,:,0,:]
        trace=[]
        for j in range(1,4):
            alts=dp[:,:,xor8]+pc[:,:,j,None,:]
            choose=np.argmin(alts,axis=-1)
            dp=alts[rows,r,c,choose]
            trace.append(choose)
        total=np.sum(dp[rows,r,c^parity[...,None]],axis=1)
        opt=np.argmin(total,axis=1)
        val=total[idx,opt]
        upd=val<bval
        state=opt[:,None]^parity
        hp=np.empty((n,4,4),int)
        for j in (3,2,1):
            hp[:,:,j]=trace[j-1][idx[:,None],r[0,:,0],state]
            state=state^hp[:,:,j]
        hp[:,:,0]=state
        solution=(hp.reshape(n,16)[:,undo]<<3)^l
        bd[upd]=solution[upd]
        bval[upd]=val[upd]
    return bd,bval

def solve6(cost,lead,old):
    # Fully native 4 by 4 additive XOR model in each bank/lane.
    # Start with a feasible incumbent where available; two exact block sweeps.
    n=len(cost)
    d=(lead^old).reshape(n,4,4)
    d=d[:,:,:1]^d[:,:1,:]^d[:,:1,:1]
    sel=np.arange(64)
    ix=np.arange(n)[:,None,None,None]
    ll=np.arange(16).reshape(1,4,4,1)
    for _ in range(2):
        for axis in (1,2):
            qq=(lead^d.reshape(n,16)).reshape(n,4,4,1)^sel
            val=cost[ix,ll,qq].sum(axis=axis)
            d=d^np.expand_dims(np.argmin(val,axis=-1),axis)
    y=d.reshape(n,16)^lead
    return y,np.take_along_axis(cost,y[:,:,None],axis=-1)[:,:,0].sum(1)

def chart_candidate(q,t,ang,mag,method,trial,sparse,nu):
    # A proposal acts on the entire shared row order plus a legal tree schedule.
    # Move only within a bank and a rho (or within one-body). Sign functions survive.
    row=np.arange(A)
    tp=np.arange(20)
    if trial:
        rng=np.random.default_rng(76300+trial)
        group=np.maximum(0,(row-N)//B+1)
        sortkey=row//16*20+group+rng.random(A)
        row=np.argsort(sortkey)
        if not sparse:
            # One lane at a time across three disjoint terminal groups.
            lanes=rng.choice(5,size=3,replace=False)
            for lane in lanes:
                src=np.arange(5+lane,20,5)
                tp[src]=rng.permutation(src)
    qq=q[row].copy()
    tt=t.copy()
    tt[F]=t[F[tp]]
    checktree(tt)
    assert np.all(row//16==np.arange(A)//16)
    assert np.all((row[N:]-N)//B==np.arange(R*B)//B)
    cc=prices(ang[row][:,tp],mag[row][:,tp])
    lead=regroup(qq[:,L].astype(int)&63)
    old=regroup(qq[:,F[tp]].astype(int)&63)
    cost=regroup(cc)
    if method=="L6":
        sol,err=solve6(cost,lead,old)
        codes=["L6"]*4
    else:
        sol,err=solve12(cost,lead)
        codes=["L12"]*4
        if method=="mixed":
            alt,ae=solve6(cost,lead,old)
            for j in range(4):
                sel=(np.arange(H*20)%20)//5==j
                if ae[sel].sum()+173*nu<err[sel].sum()+178*nu:
                    sol[sel]=alt[sel];err[sel]=ae[sel];codes[j]="L6"
    if sparse:
        sol[sparse,:]=0
        err[sparse]=cost[sparse,:,0].sum(1)
    yy=np.vstack([ungroup(sol),np.argmin(cc[-1],axis=1)])
    qq[:,F]=yy^(((yy>>5)^np.tile(G,(1,4)))<<6)
    price=err.sum()+cc[-1].min(1).sum()+nu*sum(173 if i=="L6" else 178 for i in codes)
    return price,qq.astype(int),tt,row,codes

def make_sparse(q,t):
    # Force exactly six full banks per terminal/terminal lane in last two pairs
    # to be zero on both sides. Choose low-mass banks before the first loss call.
    u=dm.reconstruct_u_vectors(q/64,t)
    forced=[]
    for j in range(10,20):
        loc=np.r_[t[L[j]],t[F[j]]]
        assert len(set(loc))==4 and not np.isin(t[L[j]+1:],t[L[j]]).any()
        mass=np.sum(u[:-1,loc]**2,axis=1).reshape(H,16).sum(1)
        allowed=(gauge[:H,j%5]==0)&(np.arange(H)>=5)
        for h in np.argsort(np.where(allowed,mass,np.inf))[:6]:
            forced.append(20*h+j)
            q[16*h:16*h+16,[L[j],F[j]]]=0
    return forced


def anf(v):
    a=v.copy()
    for b in (1,2,4,8):
        for j in range(16):
            if j&b: a[:,j]^=a[:,j^b]
    return a

def wide(xx):
    return np.bitwise_or.reduce((xx.astype(np.uint32)&63)<<np.arange(0,30,6,dtype=np.uint32),axis=1)

def highbasis():
    # High monomial evaluations on the down-set {0,...,92}. Signs are five
    # quadratics. Each other nonlinear monomial uses one CCX + HMR/CZ.
    hs=np.arange(93)
    basis=np.zeros((93,93),np.uint8)
    basis[0]=1
    products=[]
    for i in range(1,93):
        a=i&-i
        if a==i: basis[i]=(hs&i)!=0
        else:
            basis[i]=basis[i^a]&basis[a]
            if i not in p0: products.append(i)
    assert np.array_equal(basis,((hs[:,None]&hs)==hs[:,None]))
    assert np.array_equal(basis[p0].T,gauge)
    assert np.array_equal(np.tril(basis,-1),np.zeros_like(basis))
    assert np.array_equal(basis.diagonal(),np.ones(93))
    assert products[-1]==92 and len(products)==80
    return basis

def replay(q,codes):
    # Rebuild the 15 reachable transitions from paired products, XOR gates and
    # axis corrections. Count our actual template, including redundant writes.
    basis=highbasis()
    assert q.shape==(A,75) and q.min()>=0 and q.max()<128
    assert np.array_equal((q>>6)^((q>>5)&1),np.tile(G,(1,15)))
    prev=np.zeros((A,5),int)
    records=[]
    for k in range(15):
        kind=codes[(k-8)//2] if k in [8,10,12,14] else "free"
        post=q[:,5*k:5*k+5].astype(int)
        sig0=prev[:,0:5]>>6^(prev[:,0:5]>>5&1)
        sig1=post>>6^(post>>5&1)
        if k==0: assert np.array_equal(sig1,gauge[np.arange(A)//16])
        else: assert np.array_equal(sig0,sig1)
        D=wide(prev^post)
        coeff=anf(D[:-1].reshape(H,16))
        high=coeff[:,0].copy()
        low=np.zeros(16,dtype=np.uint32)
        out=np.zeros((H,16),dtype=np.uint32)
        lm=((masks[:,None]&masks)==masks[:,None]).astype(np.uint32)
        # On k=0 the five signs flip. They must NEVER control a write.
        # Use a truncated high space 0..86 (79 scratch), then complete
        # monomials 87..92 after freeing the other nonessential products.
        # Only 87..91 require mixed tail writes since l=0 on the singleton.
        fix_mixed=np.zeros((H,16),dtype=np.uint32)
        if k==0:
            hcoef=coeff.copy()
            for b in (1,2,4,8,16,32,64):
                iset=np.nonzero(np.arange(H)&b)[0]
                hcoef[iset]^=hcoef[iset^b]
            for m in range(87,92):
                for ls in range(1,16):
                    fix_mixed^=(basis[m,:H,None]&lm[ls])*hcoef[m,ls]
            # Derive the part priced by the paired template.
            coeff^=anf(fix_mixed)
            residual=coeff.copy()
            for b in (1,2,4,8,16,32,64):
                iset=np.nonzero(np.arange(H)&b)[0]
                residual[iset]^=residual[iset^b]
            assert not residual[87:,1:].any()
            # The second visit needs only 6 monomials and their ancestors.
            keep=set(range(87,93))
            for v in range(92,0,-1):
                if v in keep: keep.update([v&-v,v^(v&-v)])
            assert len(keep)+11<=82
            # Pay the signs by CX from the corresponding high products at
            # the end of their lifetime. The construction XORs from either end.
        writes=0
        # The 92-dimensional high space is spanned before the last monomial.
        # Its value at h=92 is the XOR over all proper submasks of 92.
        sub=np.nonzero((np.arange(H)&92)==np.arange(H))[0]
        tail_product=0
        # (f xor z)(g xor y)=fy xor gz xor fg xor yz.
        # Distinct low functions provide reversible CX pivots, independent
        # of the active payload. A multi-output mask uses CX conjugation.
        def pair(a,b,f,g,s):
            nonlocal writes,tail_product
            assert a!=b and a and b
            f=f.astype(np.uint32); g=g.astype(np.uint32)
            x=(f[:,None]^lm[b])&(g[:,None]^lm[a])
            out[:]^=x*np.uint32(s)
            high[:]^=(f&g)*np.uint32(s)
            low[a|b]^=np.uint32(s)
            tail_product^=int(np.bitwise_xor.reduce(f[sub])&np.bitwise_xor.reduce(g[sub]))*s
            writes+=1
        def term(a,j):
            return (coeff[:,a]>>j)&1
        if kind=="free":
            # 3 free directions x 2 payload bits via 3 products.
            for j in range(0,30,2):
                pair(1,2,term(1,j)^term(1,j+1),term(2,j),1<<j)
                pair(2,4,term(2,j+1),term(4,j+1)^term(4,j),2<<j)
                pair(1,4,term(1,j+1),term(4,j),3<<j)
            pairs=[(5,13),(6,14),(9,11),(8,10),(3,12),(7,15)]
            active=range(30)
            # allocate +m as product of its proper submasks, -m via HMR/CZ.
            plan=[5,13,-13,-5,6,14,-14,-6,9,11,-11,-9,10,-10,3,12,-12,7,15,-15,-7,-3]
        elif kind=="L12":
            assert not coeff[:,[11,14,15]].any()
            assert not (coeff[:,1:]&np.uint32(sum(7<<(6*j) for j in range(5)))).any()
            pairs=[(1,9),(2,10),(4,6),(8,12),(3,7),(5,13)]
            active=[j for j in range(30) if j%6>=3]
            plan=[9,-9,10,-10,6,-6,12,-12,3,7,-7,-3,5,13,-13,-5]
        else:
            assert kind=="L6"
            assert not coeff[:,[5,6,7,9,10,11,13,14,15]].any()
            pairs=[(1,3),(4,12),(2,8)]
            active=range(30)
            plan=[3,-3,12,-12,10,-10]
        for a,b in pairs:
            for j in active:
                pair(a,b,term(a,j),term(b,j),1<<j)
        # Replay the scratch schedule. Each computed AND is erased while
        # both operands live. Its HMR outcome m gives m*xy twice, hence zero.
        live={1,2,4,8}
        dependencies={}
        seen=set(live); available=[set(live)]
        peak=0
        for op in plan:
            if op>0:
                x,y=next((x,y) for x in live for y in live if x|y==op and x&y==0)
                assert np.array_equal(lm[x]&lm[y],lm[op])
                dependencies[op]=x,y
                seen.add(op);live.add(op)
                available.append(set(live))
                peak=max(peak,len(live)-4)
            else:
                x,y=dependencies[-op]
                assert x in live and y in live
                live.remove(-op)
        assert len(live)==4 and peak<=3
        assert all(any(a in u and b in u for u in available) for a,b in pairs)
        assert all(int(j) in seen for j in np.nonzero(low)[0])
        # Axis corrections can be placed when each needed monomial is live.
        for j in seen:
            out^=lm[j]*low[j]
        # Include the singleton a=1472; all low bits zero, so a single
        # additional monomial suffices after the low register is recycled.
        fix=np.r_[high,D[-1]^np.uint32(tail_product)].astype(np.uint32)
        coef=fix.copy()
        for bit in (1,2,4,8,16,32,64):
            i=np.nonzero(np.arange(93)&bit)[0]
            coef[i]^=coef[i^bit]
        hi=np.bitwise_xor.reduce(coef[:,None]*basis.astype(np.uint32),axis=0)
        assert np.array_equal(hi,fix)
        out^=hi[:H,None]
        out^=fix_mixed
        actual=np.r_[out.ravel(),hi[-1]^np.uint32(tail_product)]
        assert np.array_equal(actual,D)
        delta=(actual[:,None]>>np.arange(0,30,6))&63
        delta^=(((delta>>5)^(G if k==0 else 0))<<6)
        assert np.array_equal(prev^delta,post) and np.array_equal(post^delta,prev)
        scratch=max(79+peak,80)
        writes+=75*int(k==0)
        low_count=len(plan)//2+11*int(k==0)
        total=80+(5 if k==0 else 0)+writes+low_count
        assert total==dict(free=316+91*int(k==0),L6=173,L12=178)[kind]
        records.append(dict(k=k,kind=kind,CCX=total,writes=writes,high=80+5*int(k==0),
                            low=low_count,Q=46+scratch,digest=ah(actual)))
        prev=post
    assert max(r["Q"] for r in records)<=128
    return dict(records=records,pass_CCX=sum(r["CCX"] for r in records),Z_POW=0,
                max_angle_qubits=max(r["Q"] for r in records),address_directions=A*2*15,
                scope="symbolic paired CCX template, both orbits and live HMR operands; no emitted KMX, no salts")


def validq(q):
    assert q.min()>=0 and q.max()<=127 and np.all(q==np.rint(q))
    assert np.array_equal((q>>6)^((q>>5)&1),np.tile(G,(1,15)))

def optimize(M,mode):
    start=time.monotonic()
    q=qinit.copy();t=tree.copy()
    w=W0.copy();o=o0.copy()
    sparse=make_sparse(q,t) if mode=="sparse" else []
    # All arms actually start on the same feasible D=0 family; sparse forces
    # zero at both endpoints before even the first physics evaluation.
    order=np.arange(A)
    hist=[]; pre=None
    water=mode.startswith("water")
    code=mode.removeprefix("water_")
    for step in range(T):
        u,p,x,gw,go,gu,curv,V,stats=joint_grad(M,q,t,w,o)
        ang,mag=angular_target(M,t,q,u,x,w,gu,curv,V,step)
        stats["step"]=step
        stats["old_word_table"]=ah(q)
        if water:
            q=q.astype(float)
            q[:,F]=ang+64*np.tile(G,(1,4))
            row=np.arange(A)
            tt=t
        else:
            nu=0. if code!="mixed" else 1e-4*((step+1)/T)**2
            choices=[chart_candidate(q,t,ang,mag,code,j,sparse,nu) for j in (0,step+1)]
            price,qq,tt,row,codes=min(choices,key=lambda a:a[0])
            del choices
            validq(qq)
            stats.update(cost_chord=price,chart_move=bool(np.any(row!=np.arange(A))),
                         tree_move=bool(np.any(t!=tt)),code=codes)
            q=qq
        uu=dm.reconstruct_u_vectors(q/64,tt)
        w,o=coupled_step(w,o,p,x,gw,go,uu[np.argsort(row)])
        w=w.reshape(R*B,C)[row[N:]-N].reshape(R,B,C)
        order=order[row];t=tt
        del u,p,x,gw,go,gu,curv,V
        hist.append(stats)
        print(mode,step,round(stats["e1_mHa"],3),round(stats["e2_mHa"],3),
              "s",round(time.monotonic()-start,1),flush=True)
    if water:
        rounded=np.floor(np.clip(ang,-32,31)+.5).astype(int)&63
        q=q.astype(int)
        q[:,F]=rounded^(((rounded>>5)^np.tile(G,(1,4)))<<6)
        validq(q)
        pre=(q.copy(),t.copy(),w.copy(),o.copy())
        # Match the total number of chart oracle calls: 2T here vs two/step.
        price,qq,tt,row,codes=min(
            (chart_candidate(q,t,mids[rounded],mag,code,j,[],0.) for j in range(2*T)),
            key=lambda a:a[0])
        t=tt;q=qq
        w=w.reshape(R*B,C)[row[N:]-N].reshape(R,B,C)
        order=order[row]
    validq(q)
    if sparse:
        for index in sparse:
            h,j=divmod(index,20)
            assert not q[16*h:16*h+16,[L[j],F[j]]].any()
    proof=replay(q,codes)
    log=dict(arm=mode,start=hist[0]["old_word_table"],steps=hist,chart_calls=2*T,
             n_forced_pairs=len(sparse),elapsed_seconds=time.monotonic()-start,
             norm_delta_W=float(np.linalg.norm(w.reshape(-1,C)[np.argsort(order[N:])]-W0.reshape(-1,C))),
             norm_delta_o=float(np.linalg.norm(o-o0)),moved_rows=int(np.sum(order!=np.arange(A))),
             tree_changed_edges=int(np.sum(np.any(t!=tree,axis=1))),circuit=proof)
    return (q,t,w,o),log,pre

def evaluate_ref():
    # Build exactly the chemist-order reference modulo isometric unpacking.
    # No M_shifted, Hessian or residual survives into this high-water phase.
    with np.load(CACHE,allow_pickle=False) as z:
        mat=z["M_packed"]
    mat/=ww[None,:]
    mat/=ww[:,None]
    index=np.empty((N,N),np.int32)
    index[ii,jj]=index[jj,ii]=np.arange(len(ii))
    ar=index.ravel()
    # The official evaluator materializes both a four-index residual and its
    # contiguous ravel. Map the fixed reference read-only to keep private
    # commit low. Add a stricter resident-set limit on this process only.
    import ctypes as ct
    win=ct.WinDLL("kernel32",use_last_error=True)
    ok=win.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(4*1024**2),
                                       ct.c_size_t(550*1024**2),4)
    if not ok: raise ct.WinError(ct.get_last_error())
    tei=np.memmap(HERE/"tei.local",dtype=np.float64,mode="w+",shape=(N*N,N*N))
    for j in range(0,N*N,N):
        tei[j:j+N]=mat[ar[j:j+N,None],ar[None,:]]
    del mat
    tei.flush()
    del tei
    tei=np.memmap(HERE/"tei.local",dtype=np.float64,mode="r",shape=(N,)*4)
    return dict(oei=oei,tei=tei,electrons=eta,ecore=ecore)

def evaluate(ref,params):
    q,t,w,o=params
    # Simulate storage conversion to H2_I and the inverse mapping in verify.py.
    h2=o+w.sum(1)
    o=h2-w.sum(1)
    met=dm.evaluate_dfthc_angle_words(q,w,o,S,beta,ref,brot=7,tree_edges=t,energy_upper=eup)
    met["pass_chemistry"]=bool(met["error_1"]<=.02 and met["error_2"]<=.02 and met["Lambda"]>49
                               and 3.914898<met["E_gap"]<2*met["Lambda"] and met["gap_in_domain"])
    met["table_sha256"]=ah(q)
    met["tree_sha256"]=ah(t)
    met["W_sha256"]=ah(w)
    met["H2_I_sha256"]=ah(h2)
    return met

def plain(v):
    if isinstance(v,np.generic): return v.item()
    raise TypeError(type(v))


def relax_bounds(M,states):
    # For any normalized vectors P fixed, relax block PSD to one unrestricted
    # PSD of rank <= R*C with image in span(P). Orthonormal completion in
    # case of dependence can only weaken the resulting bound.
    from scipy.linalg import eigvalsh,qr
    mass=np.sum(M*M)
    def bound(evs,k):
        top=np.maximum(evs[-k:],0.)
        return float(1000*np.sqrt(max(0.,mass-top@top)))
    ev=eigvalsh(M,check_finite=False)
    out={"global_rank_mHa":{str(k):bound(ev,k) for k in (289,290,405,407,430)},
         "fixed_dictionary_relaxed_mHa":{}}
    del ev
    for name in states:
        q,t=states[name][:2]
        p=batch_P(dm.reconstruct_u_vectors(q/64,t)).reshape(R*B,-1)
        z,d=qr(p.T,mode="economic",overwrite_a=True,check_finite=False)
        del p
        eig=eigvalsh(z.T@(M@z),check_finite=False)
        out["fixed_dictionary_relaxed_mHa"][name]=dict(
             e2=bound(eig,R*C),min_abs_Rii=float(np.min(abs(np.diag(d)))))
        del z,d
    return out

def derivative_test(M):
    # Check smooth directions only, without retraction. Avoid sign and 
    # assignment boundaries. Project ambient angular test onto unit rows.
    rng=np.random.default_rng(7633)
    mu=2e-6
    alpha=.125
    q=raw.copy()
    u,p,x,gw,go,gu,cv,V,info=joint_grad(M,q,tree,W0,o0,mu,alpha)
    dw=rng.normal(size=W0.shape)
    dw/=np.linalg.norm(dw)
    do=rng.normal(size=o0.shape)
    do/=np.linalg.norm(do)
    du=rng.normal(size=u.shape)
    du-=np.sum(du*u,axis=1)[:,None]*u
    du/=np.linalg.norm(du)
    # Check using exact LCU and energy formulas, independently forming R.
    def fn(h):
        w=W0+h*dw
        o=o0+h*do
        v=u+h*du
        v/=np.linalg.norm(v,axis=1)[:,None]
        X=pack(dm.reconstruct_x(v[N:].reshape(R,B,N),w)).reshape(R*C,-1)
        E,d,Ve,gap=spectral(X,o,v[:N])
        le=np.sqrt(gap*(2*(np.abs(d).sum()+dm.lambda_h2(w,o))-gap))
        err=X.T@X
        err-=M
        return .5*(np.linalg.norm(err)**2+alpha*np.sum(E*E))+mu*le
    eps=5e-7
    num=(fn(eps)-fn(-eps))/(2*eps)
    ana=np.sum(dw*gw)+np.sum(do*go)+np.sum(du*gu)
    # Report the discrepancy including any nonsmoothness at a kink.
    return dict(numeric=num,analytic=ana,abs_diff=abs(num-ana),epsilon=eps)

def main():
    start=time.monotonic()
    inputs=read_inputs()
    inputs["sha256"]={f.name:sha(f) for f in [BASE,CACHE,Path(__file__),Path("../guard.py"),
                       Path("../limit.py"),Path(dm.__file__),Path(rr.__file__),
                       VER/"dfthcsos/scoreinfra/costs_prepare.py",VER/"dfthcsos/scoreinfra/circuits.py",
                       VER/"dfthcsos/verify.py",rr.PACKAGED_FIXED_SHIFTS,
                       ROOT/"sota_strike/chem_astra88_physics_shape_tree_lab/edge_sensitivities.csv"]}
    inputs["fcidump_sha256_from_cache_checked_against_reference"]=rr.FCIDUMP_SHA256
    inputs["numpy"]=np.__version__
    inputs["reference_storage"]="read-only mapped float64; 550 MiB hard working set during official evaluation"
    rt=resources()
    assert rt["Q"]==405 and rt["T_nonloader"]==6439
    print(inputs["sign_max"],rt,flush=True)
    with np.load(CACHE,allow_pickle=False) as z: M=z["M_shifted"]
    fitted={};log={}
    for mode in ("water_L12","L12","sparse","L6","mixed"):
        res,report,pre=optimize(M,mode)
        fitted[mode]=res
        log[mode]=report
        if pre is not None: fitted["round"]=pre
    bounds=relax_bounds(M,fitted)
    grad_check=derivative_test(M)
    print("Bounds",bounds,"gradient",grad_check,flush=True)
    del M
    gc.collect()
    ref=evaluate_ref()
    print("prepared read-only mapped tensor",proc.memory_info().peak_wset,flush=True)
    control=evaluate(ref,(raw,tree,W0,o0))
    assert abs(control["error_2"]-.018967807228625864)<1e-11
    output=dict(relaxations=bounds,gradient_check=grad_check,verified_reference=control,inputs=inputs,resources=rt,experiments=log)
    for k,states in fitted.items():
        met=evaluate(ref,states)
        print(k,met,flush=True)
        if k=="round":
            output["water_before_projection"]=met
        else:
            log[k]["verified"]=met
            full=log[k]["circuit"]["pass_CCX"]
            log[k]["conditional_product_not_score"]=met["lambda_eff"]*rt["Q"]*(rt["T_nonloader"]+2*full)
    del ref
    gc.collect()
    (HERE/"tei.local").unlink()
    output["runtime_seconds"]=time.monotonic()-start
    output["peak_RSS_bytes"]=proc.memory_info().peak_wset
    output["CPU_affinity"]=proc.cpu_affinity()
    assert output["peak_RSS_bytes"]<880000000
    Path("receipt.json").write_text(json.dumps(output,indent=2,default=plain,allow_nan=False)+"\n",encoding="utf-8")
    print("Done",output["peak_RSS_bytes"],flush=True)

if __name__=="__main__":
    main()
