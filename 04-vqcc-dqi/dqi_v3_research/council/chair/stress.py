# SPDX-License-Identifier: Apache-2.0
"""Vectorized algebraic checks at the #76 S3 top split, without a circuit or a verifier."""
from pathlib import Path
import sys, os, json, collections
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
sys.path.insert(0,str(Path(__file__).resolve().parent))
import projective as p
from projective import np, mul, M, S, I, places, divmod2, ratio, pencil, HERE

def prod(a,b):
    if len(a)>len(b):a,b=b,a
    z=np.zeros((len(a)+len(b)-1,max(a.shape[1],b.shape[1])),dtype=np.int32)
    for i,x in enumerate(a):
        if a.shape[1]==1 and x[0]==0:continue
        z[i:i+len(b)]^=mul(x,b)
    return z
def plus(*args):
    z=np.zeros((max(map(len,args)),max(x.shape[1] for x in args)),dtype=np.int32)
    for a in args:z[:len(a)]^=a
    return z
def poly(a):
    return np.array(a,dtype=np.int32).reshape(-1,1)
def lift(g):
    z=np.zeros((2*len(g)-1,g.shape[1]),dtype=np.int32)
    z[::2]=g
    return z
def flat(a,b):
    assert len(a)==len(b)
    z=np.empty((2*len(a),a.shape[1]),dtype=np.int32)
    z[::2]=a;z[1::2]=b
    return z
def divide(g,m):
    assert (m[-1]==1).all()
    n=len(m)-1;buff=g.copy()
    for i in range(len(g)-1,n-1,-1):
        buff[i-n:i]^=mul(m[:-1],buff[i])
    return buff[n:],buff[:n]
ds=places()
ms=[poly([k,0,1,0,1]) for k in ds]
P=[None]*9;P[8]=poly([1])
for i in reversed(range(8)):P[i]=prod(P[i+1],ms[i])
R=P[1];m=ms[0]
def rem4(g,k):
    return flat(divmod2(g[::2],k)[0],divmod2(g[1::2],k)[0])
def jet_div(num,den,k):
    # g(t)^2 belongs to the field F[X]/(X^2+X+k), X=t^2.
    norm,_=divmod2(mul(den,den),k)
    pair,base=ratio(poly([1,0]),norm,k)
    inv=mul(pair,I[base])
    return rem4(prod(prod(num,den),lift(inv)),k),base
def crt():
    # cardinal vectors for R(t) at all seven double places
    out=[]
    for i in range(1,8):
        f,rem=divide(R,ms[i]);assert not rem.any()
        for u in range(4):
            mon=np.eye(4,dtype=np.int32)[:,u:u+1]
            v,n=jet_div(mon,rem4(f,ds[i]),ds[i]);assert n[0]
            col=prod(v,f)
            for j in range(1,8):assert np.array_equal(rem4(col,ds[j]),mon*(i==j))
            out.append(col[:,0])
    return np.array(out)
basis=crt()
def combine(res):
    V=np.concatenate(res)
    z=np.zeros_like(V)
    for row,w in zip(basis,V):z^=mul(row[:,None],w)
    return z
def step(a,b,k):
    u,_=divmod2(a,k); w,_=divmod2(b,k)
    p0,h=ratio(u,w,k)
    assert h.all(),"nonregular #76 fwalk pivot"
    p0=mul(p0,I[h])
    r,g=divmod2(a^pencil(b,p0),k)
    assert not r.any()
    return p0,g
def data(D,N):
    A,V=S[D[1::2]],S[D[::2]]
    gamma=V[-1];assert (A[-1]==1).all()
    B=(V^mul(A,gamma))[:-1]
    H=S[N[-1]]
    rows=[(S[N[::2]]^mul(A,H))[:-1],S[N[1::2]]]
    a,b=A,B;frames=[]
    for i,k in enumerate(ds):
        r,c=step(a,b,k)
        q,e=step(b,c,k)
        # For a degree n-1 payload use the full (n-1)-word polynomial C.
        new=[];h=[]
        for y in rows:
            v,w=step(y,c,k)
            new.append(w);h.append(v)
        frames.append((lift(r),lift(q),flat(*h)))
        if not i:first=(c,e)
        rows=new;a,b=c,e
    assert b[0].all()
    s=np.zeros((0,D.shape[1]),dtype=np.int32)
    t=mul(flat(*rows),I[b[0]])
    for i in reversed(range(1,8)):
        r,q,h=frames[i]
        s=plus(prod(ms[i],s),prod(q,t),prod(P[i+1],h))
        t=plus(prod(ms[i],t),prod(r,s))
    r,q,h=frames[0]
    Btop=np.array([gamma,np.ones_like(gamma)])
    g=plus(poly([1]),prod(Btop,r))
    k=plus(prod(m,Btop),prod(q,g))
    c,e=first
    return Btop,g,k,q,h,H[None,:],s,t,c,e
def check(D,N,ct):
    batch=D.shape[1]
    b,g,k,q,h,H,s,t,c,e=data(D,N)
    L=S[D]
    assert np.array_equal(L,plus(prod(prod(m,g),lift(e)),prod(k,lift(c))))
    tau,t0=divide(t,R)
    assert len(s)==28 and len(t0)==28 and len(tau)==2
    xi=[];zlo=[];back=[];sig=[];th=[];fallback=np.zeros(batch,dtype=bool)
    for j in range(1,8):
        d=ds[j]
        C=divmod2(c,d)[0]
        E=divmod2(e,d)[0]
        nz=C.any(axis=0);fallback |= ~nz
        # The child ratio class is always stored in the nonsplit local ring.
        den=np.where(nz,C,E); u=np.where(nz,rem4(t0,d),rem4(s,d))
        x,n=jet_div(u,lift(den),d)
        assert n.all()
        xi.append(x)
        l=rem4(L,d)
        z=rem4(prod(l,x),d)
        zlo.append(z)
        inv,n=jet_div(z,l,d)
        assert n.all() and np.array_equal(x,inv)
        back.append(inv)
        sig.append(rem4(prod(lift(E),inv),d))
        th.append(rem4(prod(lift(C),inv),d))
    eta=combine(xi)
    lo=combine(zlo)
    assert np.array_equal(lo,divide(prod(L,eta),R)[1])
    assert np.array_equal(combine(back),eta)
    assert np.array_equal(combine(sig),s) and np.array_equal(combine(th),t0)
    jv,rr=divide(plus(prod(prod(m,g),s),prod(k,t0)),R)
    assert np.array_equal(rr,lo)
    v=plus(h,prod(q,tau))
    w=plus(H,prod(b,tau))
    high=plus(prod(g,v),prod(m,w),jv)
    z=plus(lo,prod(R,high))
    # Recover J differently on the way back. Each local product gives BOTH
    # a remainder for the lower block and a quotient for the upper update.
    recovered_high,recovered_low=divide(z,R)
    Jback=np.zeros_like(high)
    lowback=np.zeros_like(lo)
    for u in range(1,8):
        d=ds[u];M0=ms[u]
        Lj,res=divide(R,M0)
        assert not res.any()
        ell=rem4(Lj,d)
        X,nx=jet_div(sig[u-1],ell,d)
        Y,ny=jet_div(th[u-1],ell,d)
        assert nx.all() and ny.all()
        W=plus(prod(prod(m,g),X),prod(k,Y))
        top,bot=divide(W,M0)
        Jback^=top
        lowback^=prod(Lj,bot)
    assert np.array_equal(Jback,jv) and np.array_equal(lowback,recovered_low)
    ct['joined_local_quotients']+=7*batch
    # Inverse uses only the seven reassembled coefficients, no retained J.
    old=recovered_high^Jback
    v2,units=jet_div(rem4(old,ds[0]),g,ds[0])
    assert units.all()
    w2,rem=divide(old^prod(g,v2),m)
    assert not rem.any()
    assert np.array_equal(v,v2) and np.array_equal(w,w2)
    tau2=np.array([w2[1]^mul(b[0],w2[2]),w2[2]])
    H2=w2[0]^mul(b[0],tau2[0])
    h2=v2^prod(q,tau2)
    assert np.array_equal(tau,tau2) and np.array_equal(h,h2) and np.array_equal(H2,H[0])
    # Independent equation checked coefficient by coefficient after squaring.
    DD=lift(D[1::2])
    check=plus(prod(DD,mul(z,z)),prod(mul(P[0],P[0]),N))
    assert not divide(check,D)[1].any()
    # Test the actual residue loss if the seven-way update is omitted.
    # A nonzero change of degree <35 cannot be a multiple of monic D.
    ct['omitted_J_changed_payload']+=int(jv.any(axis=0).sum())
    ct['zero_k5']+=int((k[5]==0).sum())
    ct['optional_C_to_E_fallback_inputs']+=int(fallback.sum())
    ct['passed']+=batch
    ct['unit_tests']+=8*batch
    ct['returned_boundary_bits']+=35*12*batch

def main():
    # Identical batches to the S2 screen; do not add sample counts across the two.
    seed=0x76D310;n=102400
    rng=np.random.default_rng(seed)
    hist=np.bincount(rng.choice(36,size=n,p=p.weights()),minlength=36)
    assert not hist[:17].any()
    ct=collections.Counter()
    for t,count in enumerate(hist):
        for start in range(0,int(count),4096):
            D,N,xs,es=p.word_sample(t,min(4096,int(count)-start),rng)
            check(D,N,ct)
    assert ct['passed']==n
    result=dict(VERIFIED=dict(scope="ideal monic #76 regular S3 input law, shared with projective.py, algebra only",
             seed=seed,counts=dict(ct),unit_failures=0,value_failures=0,modular_identity_failures=0),
             PROJECTED=dict(build_eligible=False,new_gate_schedule=None,physical_Q=None,charged_T=None,HMR="unmeasured"))
    (HERE/'stress.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=="__main__":main()
