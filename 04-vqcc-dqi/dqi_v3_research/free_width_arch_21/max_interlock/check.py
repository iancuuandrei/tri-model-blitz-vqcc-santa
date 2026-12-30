# SPDX-License-Identifier: Apache-2.0
"""Clean-room local experiment on the two outer S2 updates and the first #76 S3 cofactor.
Only immutable numerical fixtures, receipts and frozen source arithmetic are read. No circuit files or generators.
"""
from pathlib import Path
from collections import Counter
import csv, hashlib, importlib.util, json, os, sys, zipfile
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
SRC = LAB/'source76'
SC = LAB/'s3_chien_s2_council_01'
D76 = LAB/'direct76_night_01'/'s2_batch'
assert Path.cwd() == HERE and sys.flags.isolated and sys.flags.dont_write_bytecode
assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['OPENBLAS_NUM_THREADS'] == '1'
assert HERE.name == 'max_interlock' and HERE.parent.name == 'free_width_arch_21'

def read(p):
    return json.loads(p.read_bytes())

def sha(b):
    return hashlib.sha256(b).hexdigest()

def canonical(o):
    return json.dumps(o, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)+'\n'

def eq(x,y):
    assert np.array_equal(x,y), (np.shape(x),np.shape(y))

def count(z):
    return int(np.count_nonzero(z))

def q(x):
    return np.asarray(x,dtype=np.int32)

def tables():
    exp=np.zeros(16385,np.int32)
    log=np.full(4096,8192,np.int32)
    x=1
    for i in range(4095):
        assert log[x]==8192
        exp[i]=exp[i+4095]=x
        log[x]=i
        x=(x<<1) ^ (0x1053 if x&2048 else 0)
    assert x==1
    inv=np.zeros(4096,np.int32)
    inv[1:]=exp[4095-log[1:]]
    sq=exp[log*2]
    rt=np.empty_like(sq)
    rt[sq]=np.arange(4096)
    return exp,log,inv,sq,rt
EXP,LOG,I,SQ,RT=tables()

def mul(x,y):
    return EXP[LOG[x]+LOG[y]]

def eye(n):
    return np.eye(n,dtype=np.int32)

def zero(n,k):
    return np.zeros((n,k),np.int32)

def mm(a,b):
    # Compose over F. Never expand a rows x columns x shots tensor.
    out=zero(len(a),b.shape[1])
    for i in range(a.shape[1]):
        out ^= mul(a[:,i,None],b[i])
    return out

def reduce_matrix(a,n):
    t=a.copy()
    row=0
    for j in range(n):
        pos=np.flatnonzero(t[row:,j])
        if not len(pos):continue
        k=row+int(pos[0])
        t[[row,k]]=t[[k,row]]
        t[row]=mul(t[row],I[t[row,j]])
        weights=t[:,j].copy()
        weights[row]=0
        t ^= mul(weights[:,None],t[row])
        row+=1
    return row,t

def rank(a):
    return reduce_matrix(a,a.shape[1])[0]

def inv(a):
    n=len(a)
    k,b=reduce_matrix(np.hstack([a,eye(n)]),n)
    assert k==n
    eq(b[:,:n],eye(n))
    return b[:,n:]

def ev(points,n):
    pts=q(list(points))
    a=np.ones((len(pts),n),np.int32)
    for i in range(1,n):a[:,i]=mul(pts,a[:,i-1])
    return a

def divide(a,k):
    b=a.copy()
    for i in range(len(b)-1,1,-1):
        b[i-1]^=b[i]
        b[i-2]^=mul(k,b[i])
    return b[:2],b[2:]

def lift(a,k):
    b=zero(len(a)+2,a.shape[1])
    b[2:]^=a
    b[1:-1]^=a
    b[:-2]^=mul(k,a)
    return b

def pencil(a,p):
    b=zero(len(a)+1,a.shape[1])
    b[:-1]^=mul(p[0],a)
    b[1:]^=mul(p[1],a)
    return b

def merge(even,odd):
    a=zero(len(even)+len(odd),even.shape[1])
    a[::2]=even
    a[1::2]=odd
    return a

def red(a,k):
    return divide(a,k)[0]

def pair(u,v,k):
    t=mul(u[1],v[1])
    return q([mul(u[0],v[0])^mul(k,t),mul(u[0],v[1])^mul(u[1],v[0])^t])

def conj(u):
    return q([u[0]^u[1],u[1]])

def quotient(u,v,k,allow_zero=False):
    a=pair(u,conj(v),k)
    d=pair(v,conj(v),k)
    assert not d[1].any()
    if not allow_zero:assert d[0].all()
    return mul(a,I[d[0]])

def native(a,t):
    return q([a[0]^mul(t,a[1]),a[1]])

D0,D1,M=2048,2054,3092
F0,F1=int(RT[D0]),int(RT[D1])
TM=next(i for i in range(4096) if SQ[i]^i==M^D0)
theta=q([[F0],[1]])
for k in (D0,D1,F0,F1,M):
    assert (SQ^np.arange(4096)^k).all()
eq(pair(theta,theta,D0),q([[0],[1]]))

# x = z^2. The z polynomial contains the square roots of the raw coefficients.
# V and A are its even and odd sections. Store 2+2+13 CRT coordinates plus top.
def view(n):
    base=eye(n)
    return np.vstack([red(base,M),red(base,D0),ev(range(13),n),base[-1:] if n==18 else base[:0]])
T18,T17=view(18),view(17)
J18,J17=inv(T18),inv(T17)
# #76 enters the next divider with C in the M chart (M residue and 14 evaluations).
# We compare in coefficient coordinates, or change by free public linear maps.
EA=T18@eye(36)[1::2]
EV=T18@eye(36)[::2]
EARLY=np.vstack([np.delete(EA,3,axis=0),np.delete(EV,3,axis=0)])
FIRST_TRY=np.vstack([EA,np.delete(EV,[2,3],axis=0)])
assert EARLY.shape==FIRST_TRY.shape==(34,36)
XFORM=mm(EARLY,lift(eye(34),F0))
assert rank(XFORM)==rank(mm(FIRST_TRY,lift(eye(34),F0)))==34
# Nullspace G(z^2) span{1,z}. The same missing axis in both sections.
G=J18[:,3:4]
assert not G[-1].any()
GZ=merge(G,zero(17,1))
null=np.hstack([np.vstack([GZ,zero(1,1)]),np.vstack([zero(1,1),GZ])])
assert not mm(EARLY,null).any() and rank(null)==2
u=next(i for i in range(36) if mm(ev([i],35),GZ)[0,0]!=0)
def evh(points,n):
    # -1 is the public projective point at infinity.
    a=ev([max(0,i) for i in points],n)
    for i,b in enumerate(points):
        if b<0:a[i]=eye(n)[-1]
    return a

zz=np.arange(4096,dtype=np.int32)
pol=np.zeros_like(zz)
for k in GZ[::-1,0]:pol=mul(pol,zz)^k
direct=[int(x) for x in np.flatnonzero(pol==0)]+[-1]
assert 14<=len(direct)<=15 and GZ[-1,0]==0
points=(direct+[i for i in range(50) if i!=u and i not in direct])[:35]
FAN=len(direct)
E35,E34=evh(points,35),evh(points,34)
E35INV=inv(E35)
F1J=mm(E35,lift(eye(33),F1))
assert rank(F1J)==33
defl=q([int(I[i^u]) if i>=0 else 1 for i in points])
# Y*=(Y+GZ Y(u)/GZ(u))/(z+u), deg <=33. No stored quotient is needed.
wu=ev([u],35)
project_y=eye(35)^mul(GZ,mul(wu,I[mm(wu,GZ)[0,0]]))
YVIEW=mul(mm(E35,project_y),defl[:,None])
PVIEW=evh(points,2)
eq(YVIEW[:FAN],mul(E35[:FAN],defl[:FAN,None]))
assert (YVIEW!=0).any(axis=1).all()
outmap=mul(eye(36)[:,:35],u)^eye(36)[:,1:]
PROJ=mm(EARLY,mm(outmap,E35INV))
for k in (0,1):
    eq(mm(PROJ,mul(PVIEW[:,k,None],YVIEW)),EARLY[:,k:k+35])
assert (PROJ!=0).any(axis=0).all()
old_projection=mm(FIRST_TRY,inv(ev(range(36),36)))
eq(mm(old_projection,ev(range(36),36)),FIRST_TRY)
CCH=np.vstack([red(eye(16),D0),ev(range(13),16),eye(16)[-1:]])
CINV=inv(CCH)
# Actual fwalk_unified chart immediately before native_place(c,q,*h).
g16=next(i for i in range(2,4096) if SQ[SQ[i]]^i^1==0)
gp=[1,g16,int(SQ[g16]),int(mul(SQ[g16],g16))]
grid76=[int(np.bitwise_xor.reduce([gp[j] for j in range(4) if (k>>j)&1])) for k in range(1,16)]+[0]
assert len(set(grid76))==16
def physical_chart(n):
    return np.vstack([red(eye(n),M),ev(grid76[:n-2],n)])
BB76,CC76=physical_chart(17),physical_chart(16)
BB76I,CC76I=inv(BB76),inv(CC76)
eq(mm(mm(CC76,CINV),CCH),CC76)
eq(mm(mm(BB76,J17),T17),BB76)
for m in (33,34):
    beta=RT[np.arange(m)]
    v=ev(beta,m+2)
    eq(SQ[v],ev(range(m),m+2))
# Condition the 34 image coordinates so 34 products have one field target.
# One dense fanout is enough. This is a linear rebase on occupied wires.
def condition_output():
    a=PROJ.copy()
    pick=[]
    for i in range(len(a)):
        j=int(np.flatnonzero(a[i:].any(axis=0))[0])
        pivot=i+int(np.flatnonzero(a[i:,j])[0])
        pick.append(j)
        a[[i,pivot]]=a[[pivot,i]]
        a[i]=mul(a[i],I[a[i,j]])
        weights=a[:,j].copy()
        weights[i]=0
        a^=mul(weights[:,None],a[i])
    rebase=PROJ[:,pick]
    eq(a[:,pick],eye(34))
    eq(mm(rebase,a),PROJ)
    return rebase,a,mm(inv(rebase),XFORM),pick
RESTORE,SPARSE,INITIAL,PICK=condition_output()
assert PICK[:FAN]==list(range(FAN))
direct_scale=q([1 if t<0 else int(mul(SQ[t]^t^F0,I[t^u])) for t in direct])
eq(INITIAL[:FAN],mul(direct_scale[:,None],E34[:FAN]))
eq(SPARSE[:,:FAN],eye(34)[:,:FAN])
PRODUCT12=[tuple(t) for t in read(SRC/'tower_terms.json')['terms']]

# Load only the frozen, pure numerical GF(4)/GF(16) tensor identities.
spec=importlib.util.spec_from_file_location('paired_tensor76',SRC/'tensor.py')
tt=importlib.util.module_from_spec(spec)
spec.loader.exec_module(tt)
grp,_=tt.lift()
CROSS,LEFT,RIGHT=grp
LIN=tt.check(CROSS+LEFT+RIGHT)
assert list(map(len,grp))==[25,17,17]

def xor(seq):
    v=0
    for x in seq:v^=x
    return v

def bits(x):
    x=int(x)
    while x:
        v=x&-x
        yield v.bit_length()-1
        x^=v

def linear(items,mask):
    return xor(items[j] for j in bits(mask))

def ff(a,b):
    return int(mul(int(a),int(b)))

def kprod(a,b):
    x,y=a&4095,a>>12
    z,w=b&4095,b>>12
    t=ff(y,w)
    return (ff(x,z)^ff(D0,t))|((ff(y,z)^ff(x,w)^t)<<12)

def karatsuba99():
    # Build the extension multiplication at eleven public places. GF(16) is
    # lifted via a quadratic over GF(4). The tower is internal, not a wire bank.
    f4=next(i for i in range(2,4096) if SQ[i]^i==1)
    f16=next(i for i in range(2,4096) if SQ[i]^i==f4)
    basis=[1,f4,f16,ff(f4,f16)]
    grid=[linear(basis,i) for i in range(11)]
    def powers(a,n):
        out=[1]
        for j in range(n-1):out.append(kprod(a,out[-1]))
        return out
    for t in range(4096,4128):
        cols=[kprod(p,x) for p in powers(t,6) for x in basis]
        if tt.rank(cols)==24:break
    else:raise AssertionError
    system=tt.gauss((w,1<<i) for i,w in enumerate(cols))
    to16=tt.gauss((x,1<<i) for i,x in enumerate(basis))
    elts=[tt.red(system,1<<i) for i in range(24)]
    terms=[]
    for a in grid:
        lagrange=1
        for b in grid:
            if b!=a:lagrange=kprod(lagrange,kprod(t^b,int(I[a^b])))
        evals=[tt.red(to16,xor(ff(linear(basis,(u>>(4*j))&15),p)
                         for j,p in enumerate(powers(a,6)))) for u in elts]
        lo,hi,c,d=[sum(((v>>i)&1)<<j for j,v in enumerate(evals)) for i in range(4)]
        for x,y,z in [(lo,hi,1^f16),(c,d,f4),(lo^c,hi^d,f16)]:
            for v,w in [(x,1^f4),(y,1),(x^y,f4)]:
                terms.append((v,v,kprod(lagrange,ff(z,w))))
    return terms

PRODUCT24=karatsuba99()
def check_tensor(terms,n,fn):
    for i in range(n):
        for j in range(n):
            assert xor(w for a,b,w in terms if (a>>i)&(b>>j)&1)==fn(1<<i,1<<j)
    return len(terms)
assert check_tensor(PRODUCT12,12,ff)==42 and check_tensor(PRODUCT24,24,kprod)==99

# A bit-sliced CCX and its exact CX conjugations. Controls and targets are
# disjoint. The two controls may be general independent forms of the same words.
def planes(a):
    return [int.from_bytes(np.packbits((v>>j)&1,bitorder='little').tobytes(),'little')
            for v in a for j in range(12)]

def decode(w,n):
    out=zero(len(w)//12,n)
    for j,v in enumerate(w):
        out[j//12]^=np.unpackbits(np.frombuffer(v.to_bytes((n+7)//8,'little'),np.uint8),bitorder='little')[:n].astype(np.int32)<<(j%12)
    return out

def ccx(src,l,r,dst,w,stat):
    # Accumulate a simultaneous fanout via one pivot and its CX conjugates.
    i=(l&-l).bit_length()-1
    toggle=(r>>i)&1
    v=r^(l if toggle else 0)
    assert v and w
    j=(v&-v).bit_length()-1
    k=(w&-w).bit_length()-1
    # The l pivot is unused by v. The v pivot is restored before undoing l.
    a,b=src[i],src[j]
    src[i]=linear(src,l)
    src[j]=linear(src,v)
    if toggle:src[j]^=src[i]
    tail=tuple(bits(w^(1<<k)))
    for h in tail:dst[h]^=dst[k]
    dst[k]^=src[i]&src[j]
    for h in tail:dst[h]^=dst[k]
    src[j]=b
    src[i]=a
    stat['CCX']+=1
    stat['CX_in_conjugations']+=2*(l.bit_count()+v.bit_count()-2+toggle+len(tail))

def acc(x,y,target,terms,stat):
    src=x+y
    for l,r,w in terms:
        ccx(src,l,r<<len(x),target,w,stat)
    assert src==x+y

def sweep(x,scalars,targets,stat,pending=None):
    # Early: omit both scalar-only corrections. After backing out the row
    # basis they affect only one ordinary lane, kept inside the 17-word bank.
    # Late: put that lane first and include it only in the scalar fanout.
    early=pending is None
    accs=[planes(t) if early else planes(np.vstack([saved,t]))
          for saved,t in zip((None,None) if early else pending,targets)]
    a=[planes(u[None]) for u in scalars]
    off=int(not early)
    size=len(x)+off
    if not early:
        for j,u in enumerate(a):
            for i,col in enumerate(LIN[:12]):
                for b in bits(col):
                    for h in range(size):accs[j][h*12+b]^=u[i]
            for l,r,w in LEFT:ccx(u,l,r,accs[j],sum(w<<(h*12) for h in range(size)),stat)
    for k in range(len(x)):
        h=k+off
        y=planes(x[k:k+1])
        tmp=accs[0][12*h:12*h+12]+accs[1][12*h:12*h+12]
        for i,col in enumerate(LIN[12:]):
            for b in bits(col):
                tmp[b]^=y[i]
                tmp[b+12]^=y[i]
        for l,r,w in RIGHT:ccx(y,l>>12,r>>12,tmp,w|(w<<12),stat)
        for j in (0,1):
            t=a[j]+y
            for l,r,w in CROSS:ccx(t,l,r,tmp,w<<(j*12),stat)
            assert t==a[j]+y
        for j in (0,1):accs[j][12*h:12*h+12]=tmp[12*j:12*j+12]
    return [decode(w,x.shape[1]) for w in accs]

def mix3(x):
    return q([x[0],x[0]^x[1],x[0]^x[2]])

def projected_terms():
    # The other 34 coordinates live on the old L wires. Every evaluation
    # contributes directly to them using a single field multiply, no accumulator.
    terms=[]
    for h in range(35):
        col=SPARSE[:,h]
        terms.append([(l,r,sum(ff(c,w)<<(i*12) for i,c in enumerate(col))) for l,r,w in PRODUCT12])
    return terms
PROJECTED_TERMS=projected_terms()

def digest_rows(h,*arrays):
    h.update(np.ascontiguousarray(np.vstack(arrays).T,dtype='<u2').tobytes())

def advance_source(j,l,p1,p0):
    n=lift(j,F1)^pencil(l,p1)
    d=lift(l,F0)^pencil(n,p0)
    return d,n

def peel(d,n,p,k):
    rem,x=divide(d^pencil(n,p),k)
    assert not rem.any()
    return x

def upper(d,n):
    a,v=d[1::2],d[::2]
    h,w=n[::2],n[1::2]
    s=a[-1]
    assert s.all()
    H,g=mul(h[-1],I[s]),mul(v[-1],I[s])
    u,b=h^mul(a,H),v^mul(a,g)
    assert not b[-1].any() and not u[-1].any()
    u,b=u[:-1],b[:-1]
    r=quotient(red(a,M),red(b,M),M)
    c=peel(a,b,r,M)
    return c,b,u,w,r,H,g

def phase_words(s,H,g,b,r):
    # Reconstruct the measured words on the native common basis. The
    # closing uses the inverse mask via the next appearance of the same inverse.
    bm=native(red(b,M),TM)
    rm=native(r,TM)
    am=pair(bm,rm,D0)
    norm=pair(bm,conj(bm),D0)[0]
    assert norm.all()
    adj=pair(conj(bm),am,D0)
    eq(adj,mul(rm,norm))
    return np.vstack([mul(s,H),mul(s,g),I[s],am,adj,I[norm]])

def retire_head(old,new,stat,name):
    assert len(old)==len(new)==24
    for bit in range(24):old[bit],new[bit]=new[bit],old[bit]
    record=[]
    for bit in range(24):
        record.append(new[bit])
        new[bit]=0
        stat[name]+=1
    assert not any(new)
    return old,record

def interlock(j,l,p1,p,stat):
    # The first full live state is J(33), L(34), p1(2), p(2).
    # F1J has full column rank: its two additional words occupy the helpers.
    width=j.shape[1]
    dst=planes(mm(INITIAL,l))
    bank=planes(mm(F1J,j))
    # Nonshared lanes use linear forms in the full L before it changes.
    lv=mm(mm(E34[FAN:],inv(INITIAL)),decode(dst,width))
    a1=mm(PVIEW,p1)
    pvalues=mm(PVIEW,p)
    for i in range(FAN,35):
        target=bank[12*i:12*i+12]
        acc(planes(a1[i:i+1]),planes(lv[i-FAN:i-FAN+1]),target,PRODUCT12,stat)
        bank[12*i:12*i+12]=target
    # In each direct lane use the old L value, then update that exact
    # same destination with the n value just calculated. No stored n tape.
    for i in range(FAN):
        target=bank[12*i:12*i+12]
        old=dst[12*i:12*i+12]
        control=mul(I[direct_scale[i]],decode(old,width))
        acc(planes(a1[i:i+1]),planes(control),target,PRODUCT12,stat)
        bank[12*i:12*i+12]=target
        value=mul(defl[i],decode(target,width))
        acc(planes(pvalues[i:i+1]),planes(value),old,PRODUCT12,stat)
        dst[12*i:12*i+12]=old
    last,debt1=retire_head(planes(native(SQ[p1],2)),bank[-24:],stat,'HMR_old_p1')
    bank[-24:]=last
    n=mm(E35INV,decode(bank,width))
    # Each remaining row is a nonzero view of n, used and restored separately.
    nvalues=mm(YVIEW[FAN:],n)
    for i in range(FAN,35):
        acc(planes(pvalues[i:i+1]),planes(nvalues[i-FAN:i-FAN+1]),dst,PROJECTED_TERMS[i],stat)
    early=mm(RESTORE,decode(dst,width))
    a=early[:17]
    v=early[17:]                 # M, low at f0, ordinary 0..12, infinity
    # Compare against the unbalanced first attempt, which needs 36 products.
    first=mm(old_projection,mul(mm(ev(range(36),2),p),mm(ev(range(36),35),n)))
    first^=mm(mm(FIRST_TRY,lift(eye(34),F0)),l)
    eq(np.delete(first[:18],3,axis=0),a)
    eq(np.delete(v,2,axis=0),first[18:])
    h=mm(T18,n[::2])
    w=mm(T17,n[1::2])
    s=a[-1]
    assert s.all()
    H,g=mul(h[-1],I[s]),mul(v[-1],I[s])
    htop,vtop=h[-1].copy(),v[-1].copy()
    h[-1],v[-1]=H,g
    # Both high words changed in place. The f0 coordinates remain independent.
    # The first ordinary lane is at 0. In the 17-word chart it sits at
    # index 3, in the complete one at 4. No access to h or w at f0.
    ah=mix3(a[[3,0,1]])
    terms=sweep(ah,[H,g],[mix3(h[[4,0,1]]),mix3(v[[3,0,1]])],stat)
    ph,pv=map(mix3,terms)
    um,bm=ph[1:],pv[1:]
    eq(um,h[:2]^mul(a[:2],H))
    eq(bm,v[:2]^mul(a[:2],g))
    ph0,pv0=ph[0],pv[0]
    h[4],v[3]=ph0,pv0
    ar=a[:2].copy()
    r=quotient(ar,bm,M)
    # This is the actual first S3 quotient. The second synthesis residue
    # and the last 15 paired updates have not happened.
    a[:2]=r
    h[:2]=um
    v[:2]=bm
    assert stat['CCX']==70*42+3*67
    # The last missing two coordinates are in the fresh 24-bit target.
    # Initial payload at alpha_0 is h(alpha_0)+sqrt(alpha_0) w(alpha_0).
    # All the following input expressions are invertible public parity views.
    y=h[2:4]^pair(theta,w[2:4],D0)
    t=native(p,F0)
    out=[0]*24
    acc(planes(t),planes(y),out,PRODUCT24,stat)

    # Swap the target into p. Only its old value is measured. The physical
    # mask is in raw (square, not square-root) coordinates at t=0.
    head,debt=retire_head(planes(SQ[p]),out,stat,'HMR_old_p')
    py=decode(head,width)
    # The first coordinates are available. The map on the two fresh words
    # is triangular and invertible since D0 != 0.
    a1=mul(I[D0],py[0]^v[2]^mul(F0,a[2]))
    v1=py[1]^a[2]^mul(F0^1,a1)
    a=np.insert(a,3,a1,axis=0)
    v=np.insert(v,3,v1,axis=0)
    eq(a[2:4],first[2:4])
    eq(v[2:4],py^pair(theta,a[2:4],D0))

    # The ordinary lane returns from the correction-only update.
    rest=[2,3]+list(range(5,17))
    us,bs=sweep(a[rest],[H,g],[h[rest],v[rest]],stat,[h[4],v[4]])
    reorder=[1,2,0]+list(range(3,15))
    utail,btail=us[reorder],bs[reorder]
    b=mm(J17,np.vstack([bm,btail]))
    u=mm(J17,np.vstack([um,utail]))
    # Mixed chart for C: f0, 13 ordinary points, infinity. All 16 destinations
    # are the same wires as A outside M. A(M) is no longer available.
    cf=planes(a[2:4])
    acc(planes(r),planes(btail[:2]),cf,PRODUCT24,stat)
    fs=mul(decode(cf,width),I[M^D0])
    regular=[]
    for i in range(13):
        dst=planes(a[4+i:5+i])
        acc(planes((r[0]^mul(i,r[1]))[None]),planes(btail[2+i:3+i]),dst,PRODUCT12,stat)
        regular.append(mul(decode(dst,width)[0],I[SQ[i]^i^M]))
    tc=planes(s[None])
    acc(planes(r[1:]),planes(b[-1:]),tc,PRODUCT12,stat)
    c=mm(CINV,np.vstack([fs,*regular,decode(tc,width)]))
    assert stat['CCX']==70*42+3*67+99+14*67+34+99+14*42
    # Untouched division records: check each measured parent and the adjoint
    # against the exact operands available to the original return.
    bm0=native(bm,TM)
    am0=native(ar,TM)
    norm=pair(bm0,conj(bm0),D0)[0]
    entry=np.vstack([htop,vtop,I[s],am0,pair(conj(bm0),am0,D0),I[norm]])
    eq(entry,phase_words(c[-1]^mul(r[1],b[-1]),H,g,b,r))
    return (c,b,u,mm(J17,w),r,H,g),debt,debt1,entry

def return_step(d,n,k,shift):
    # Same as the original closing. Compute the quotient from the new words,
    # including the common-basis change, then use r scalar places.
    dk=native(red(SQ[d],SQ[k]),shift)
    nk=native(red(SQ[n],SQ[k]),shift)
    common=quotient(dk,nk,D0)
    eq(pair(common,nk,D0),dk)
    p=RT[native(common,shift)]
    sz=len(d)-2
    grid=ev(RT[np.arange(sz)],len(d))
    raw=mm(grid,d)^mul(mm(grid[:,:2],p),mm(grid[:,:-1],n))
    z=mm(inv(grid[:,:sz]),mul(raw,I[grid[:,2]^grid[:,1]^k,None]))
    eq(lift(z,k)^pencil(n,p),d)
    return z,p,common

def backward(port,record):
    c,b,u,w,r,H,g=port
    # Reference return uses 16 ordinary locations, no quadratic multiplication
    # in the C sweep. A(M) is restored by the unchanged 317-T service.
    grid=ev(grid76,18)
    mvals=grid[:,2]^grid[:,1]^M
    vals=mul(mvals[:,None],mm(grid[:,:16],c))^mul(mm(grid[:,:2],r),mm(grid[:,:17],b))
    am=pair(r,red(b,M),M)
    a=mm(inv(np.vstack([red(eye(18),M),grid])),np.vstack([am,vals]))
    eq(a,lift(c,M)^pencil(b,r))
    s=a[-1]
    eq(record,phase_words(s,H,g,b,r))
    # Reconstruct both high words and the lower 17 components, as in finish_map.
    v=np.vstack([b,zero(1,len(s))])^mul(a,g)
    h=np.vstack([u,zero(1,len(s))])^mul(a,H)
    d=merge(v,a)
    n=merge(h,w)
    l,p0,m0=return_step(d,n,F0,0)
    j,p1,m1=return_step(n,l,F1,2)
    return (j,l,p1,p0),m0,m1,d,n

def probes():
    # 512 directed regular inputs at exactly the same word ports, including
    # zero heads, zero H or gamma, r=0, sparse and cancelled leading terms.
    gen=np.random.default_rng(0x2176)
    size=512
    j=gen.integers(4096,size=(33,size),dtype=np.int32)
    l=gen.integers(4096,size=(34,size),dtype=np.int32)
    p1=gen.integers(4096,size=(2,size),dtype=np.int32)
    p0=gen.integers(4096,size=(2,size),dtype=np.int32)
    j[:20,::5]=0
    l[:20,::5]=0
    p0[:,::2]=0
    p1[:,::3]=0
    p1[:,1::8]=q([[1],[0]])
    p0[:,1::8]=q([[0],[1]])
    # Set the two leading coefficients of L and J's top in a stratum
    # with p0=p1=0. Then prescribe both residues of d via an invertible map.
    ids=np.arange(0,size,6)
    j[-1,ids]=0
    l[-1,ids]=1
    l[-2,ids]=1
    l[:4,ids]=0
    g=lift(l[:,ids],F0)
    def remboth(a):return np.vstack([red(a[::2],M),red(a[1::2],M)])
    goal=zero(4,len(ids))
    goal[0]=1
    goal[2,1::2]=1
    l[:4,ids]=mm(inv(remboth(lift(eye(4),F0))),goal^remboth(g))
    d,n=advance_source(j,l,p1,p0)
    assert d[-1].all() and red(n,F0).any(axis=0).all() and red(l,F1).any(axis=0).all()
    return j,l,p1,p0

def test_set(tag,blocks,gates):
    hh={k:hashlib.sha256() for k in ('input','join','physical_71','return')}
    ct=Counter()
    for j,l,p1,p0 in blocks:
        d,n=advance_source(j,l,p1,p0)
        ref=upper(d,n)
        stat=Counter()
        got,old,old1,record=interlock(j,l,p1,p0,stat)
        for t,v in zip(ref,got,strict=True):eq(t,v)
        if not gates:gates.update(stat)
        assert gates==stat
        c,b,u,w,r,H,g=got
        # The next native quotient and its two co-divided payloads are
        # cross-checked from the produced cofactor, with no supplied child tape.
        cm=red(c,M)
        for root,pol in zip(ref[1:4],(b,u,w)):
            x=quotient(red(pol,M),cm,M)
            y=quotient(red(root,M),red(ref[0],M),M)
            eq(x,y)
            eq(lift(peel(pol,c,x,M),M)^pencil(c,x),pol)
        # Re-enter the actual 71 words in original D,N wire order. The
        # unchanged native_place call that follows consumes these residues.
        ca,bb,uu,ww=mm(CC76,c),mm(BB76,b),mm(BB76,u),mm(BB76,w)
        dp=merge(np.vstack([bb,g]),np.vstack([r,ca]))
        npay=merge(np.vstack([uu,H]),ww)
        assert dp.shape[0]+npay.shape[0]==71
        digest_rows(hh['physical_71'],dp,npay)
        # Reconstruct the cut from the physical wire chart alone, without
        # any cached D, N, head, or quotient input on the return leg.
        rp=dp[1:4:2]
        cp=mm(CC76I,dp[5::2])
        bp=mm(BB76I,dp[:34:2])
        up=mm(BB76I,npay[:34:2])
        wp=mm(BB76I,npay[1::2])
        back,m0,m1,d2,n2=backward((cp,bp,up,wp,rp,npay[-1],dp[-2]),record)
        eq(d,d2);eq(n,n2)
        for x,y in zip((j,l,p1,p0),back,strict=True):eq(x,y)
        # Each formal old-p mask coefficient separately, no sampled mask.
        paid=planes(m0)
        assert old==paid and old1==planes(m1)
        eq(native(SQ[p1],2),m1)
        digest_rows(hh['input'],j,l,p1,p0)
        digest_rows(hh['join'],*got)
        digest_rows(hh['return'],*back)
        ct.update(rows=len(H),zero_p0=count(~p0.any(axis=0)),zero_p1=count(~p1.any(axis=0)),
                  zero_H=count(H==0),zero_gamma=count(g==0),zero_r=count(~r.any(axis=0)),
                  zero_r_slope=count(r[1]==0),zero_C15=count(c[-1]==0),zero_B16=count(b[-1]==0),
                  old_p0_signs=len(H)*24,old_p1_signs=len(H)*24,
                  nonzero_old_head_signs=sum(v.bit_count() for v in old+old1),
                  measured_input_boundary_bits=len(H)*record.shape[0]*12)
    out={k:h.hexdigest() for k,h in hh.items()}
    assert out['input']==out['return']
    print('VERIFIED',tag,ct['rows'],out['join'],flush=True)
    return dict(counts=dict(ct),hashes=out,word_or_port_errors=0,old_head_sign_errors=0)

def native_blocks(rows,heads,start,stop):
    for i in range(start,stop,4096):
        sl=slice(i,min(stop,i+4096))
        d,n=RT[q(rows[sl,:36].T)],RT[q(rows[sl,36:].T)]
        p0,p1=RT[q(heads[sl,:2].T)],RT[q(heads[sl,2:4].T)]
        l=peel(d,n,p0,F0)
        j=peel(n,l,p1,F1)
        yield j,l,p1,p0

def fixtures():
    nr=read(SC/'receipts'/'native.json')['VERIFIED']
    hr=read(SC/'receipts'/'fixtures.json')['VERIFIED']
    assert hr['order'][:2]==[0,1] and hr['places'][0]==M
    rows=np.load(SC/'tmp'/'native.npy',mmap_mode='r')
    heads=np.load(SC/'tmp'/'heads.npy',mmap_mode='r')
    assert rows.shape==(102414,71) and heads.shape==(102414,66)
    assert sha(memoryview(rows))==nr['sha256']=='6cbfa8077a45d20252cc3de61e0bcee46823e14dd18ed97c48e1a25c8a1af7d8'
    assert sha(memoryview(heads))==hr['heads_hash']=='d3fc425f23940d7afb99d6d5265776d0742c4ec218749d137b52e020c00ed548'
    return rows,heads,dict(native=nr['sha256'],heads=hr['heads_hash'],scale='raw #76 F10',order='weighted then historical')


def lift_m2(a):
    # Multiply in z by M(z^2).
    b=zero(len(a)+4,a.shape[1])
    b[4:]^=a
    b[2:-2]^=a
    b[:-4]^=mul(M,a)
    return b

def pad(a,n):
    assert len(a)<=n
    return np.vstack([a,zero(n-len(a),a.shape[1])])

def prev_matrix():
    # Even on the specialization p0=p1=0 the eight head/leading/residue
    # directions extend to an open family of regular original ports.
    j,l=eye(67)[:33],eye(67)[33:]
    d,n=lift(l,F0),lift(j,F1)
    return np.vstack([d[-1],d[-2],n[-1],red(d[1::2],M),red(d[::2],M),
                      red(n,F0),red(l,F1)])

def solve_ports(v):
    mat=prev_matrix()
    r,_=reduce_matrix(mat,mat.shape[1])
    assert r==11
    # Full row rank. Solve by selecting eleven pivot columns.
    m=mat.copy()
    cols=[]
    for i in range(len(m)):
        j=int(np.flatnonzero(m[i:].any(axis=0))[0])
        h=i+int(np.flatnonzero(m[i:,j])[0])
        cols.append(j)
        m[[i,h]]=m[[h,i]]
        m[i]=mul(m[i],I[m[i,j]])
        weights=m[:,j].copy()
        weights[i]=0
        m^=mul(weights[:,None],m[i])
    z=zero(67,v.shape[1])
    z[cols]=mm(inv(mat[:,cols]),v)
    eq(mm(mat,z),v)
    return z[:33],z[33:]

def witnesses():
    # Fixed N, p0=p1=H=gamma=0, unit closing sources. Only low L varies.
    a=q([0,1,0,1,0,1,0,0])
    b=q([1,1,2,2,1,1,1,0])
    goals=zero(11,len(a))
    goals[[0,7,9]]=1
    goals[3]=a
    goals[5]=b
    goals[4,6]=1
    goals[3,7]=1
    j,l=solve_ports(goals)
    p=zero(2,len(a))
    d,n=advance_source(j,l,p,p)
    assert not (n^n[:,:1]).any() and not np.bitwise_xor.reduce(l[:,:4],axis=1).any()
    A=red(d[1::2],M)
    B=red(d[::2],M)
    r=quotient(A,B,M,True)
    eq(r[:,:4],q([[0,1,0,I[2]],[0,0,0,0]]))
    assert int(np.bitwise_xor.reduce(r[0,:4]))!=0
    assert not r[:,7].any() and A[:,7].any() and not B[:,7].any()
    # Taking r free still leaves a non-affine rectangle in C. The same
    # perturbation of L is added on both sides, with p1 and p0 unchanged.
    offsets=pad(lift_m2(eye(28)),34)
    rect=[]
    for t in (5,6):
        base=l[:,[4,t]]
        L=np.hstack([base,np.repeat(base[:,:1],28,axis=1)^offsets,
                     np.repeat(base[:,1:],28,axis=1)^offsets])
        D=lift(L,F0)
        A,B=D[1::2],D[::2]
        assert not B[-1].any()
        B=B[:-1]
        R=quotient(red(A,M),red(B,M),M)
        C=peel(A,B,R,M)
        for x in (D,A,B,R):
            assert not (x[:,0:1]^x[:,1:2]^x[:,2:30]^x[:,30:]).any()
        delta=C[:,0:1]^C[:,1:2]^C[:,2:30]^C[:,30:]
        eq(delta,pencil(lift(eye(28),F0)[::2],r[:,t:t+1]))
        rect.append(delta)
    image=np.hstack(rect)
    assert rank(image)==16
    # Independent analytical check for the legal cofactor computation
    # even with s=1 fixed. The native nonunit case cannot be reversed.
    return dict(raw_constraint_rank=rank(prev_matrix()),raw_constraints=11,
        shift_to_native_M=TM,pivot_rectangle=dict(A=[0,1,0,1],
        B=b[:4].tolist(),r=r[0,:4].tolist(),xor=int(np.bitwise_xor.reduce(r[0,:4]))),
        cofactor_rectangles=image.shape[1],cofactor_F_rank=16,cofactor_binary_rank=192,
        cofactor_image_sha256=sha(image.astype('<u2').tobytes()),
        nonunit_negative_control=dict(A=[1,0],B=[0,0],inv0_ratio=[0,0],reconstructed_A=[0,0],rejected=True))

def sensitivities(k,back):
    # All variations are in square-root coefficients. Specialize at the
    # regular formal port p0=p1=H=g=0, r=1. A fixed output change removes
    # the nominal xform. We use both polynomials of that output, never a tape.
    assert k in (1,2)
    if not back:
        m=29 if k==1 else 27
        t=m+28
        J,L=eye(t)[:m],eye(t)[m:]
        Z=lift_m2(J)
        if k==2:Z=lift(Z,F1)
        L=lift_m2(L)
        D=lift(L,F0)
        A,B=D[1::2],D[::2]
        # Leading words, and both M residues, are constant in these directions.
        assert not red(A,M).any() and not red(B,M).any()
        assert len(Z)==33 and len(D)==34
    else:
        # Keep the computed p's fixed. Z is the packed U+zW. Unlike A and B
        # its sections need not vanish separately at the two synthesis places.
        m=34-2*k
        cb=16-2*k
        t=m+cb+cb+1
        Z,C,B=eye(t)[:m],eye(t)[m:m+cb],eye(t)[m+cb:]
        for f,k0 in [(F0,D0),(F1,D1)][:k]:
            Z=lift(Z,f)
            C=lift(C,k0)
            B=lift(B,k0)
        A=lift(C,M)
        A[:len(B)]^=B
        D=merge(pad(B,18),A)
        rem,L=divide(D,F0)
        assert not rem.any() and not red(Z,F0).any()
        if k==2:assert not red(L,F1).any() and not red(Z,F1).any()
    # Three disjoint sets of derivatives after the base change. Here
    # "odd" and "even" place coefficients at powers 2i+1 and 2i.
    def place(a,start,n):
        b=zero(n,t)
        b[start:start+2*len(a):2]=a
        return b
    u0=[pad(Z,36),pad(np.vstack([zero(1,t),Z]),36)]
    u1=[place(A,0,36),place(B,1,36),place(np.vstack([zero(1,t),B]),1,36)]
    u2=[place(A,0,35)]
    if k==2:u2.extend([pad(L,35),pad(np.vstack([zero(1,t),L]),35)])
    assert all(not x[:,:m].any() for x in u1+u2)
    col=rank(np.vstack(u0)[:,:m])
    assert col==m
    target=rank(np.hstack(u1)[:,[j*t+i for j in range(3) for i in range(m,t)]])
    rest=[x[:,m:] for x in u2]
    if k==1:
        wedge=None
        last=rank(rest[0])
    else:
        a,b,c=rest
        z=np.zeros_like(a)
        mat=np.block([[b,a,z],[c,z,a],[z,c,b]])
        wedge=rank(mat)
        assert wedge==3*(t-m)
        last=(wedge+1)//2
    return dict(input_columns=col,output_rows=target,remaining_inputs=t-m,
                koszul_rank=wedge,last_block=last,lower_products=col+target+last)

def price():
    # Count only the outer two legs, not the independent middle traversal.
    def paircost(n):return (2*len(CROSS)+len(RIGHT))*n+2*len(LEFT)
    d12=read(D76/'receipt.json')['VERIFIED']['source']
    s3=read(LAB/'audit'/'intake.json')['VERIFIED']['S3_static']
    assert [z['kappa'] for z in d12['slots'][:2]]==[D0,D1]
    assert [z['r'] for z in d12['slots'][:2]]==[34,33]
    assert d12['closures_untouched_static_T']==33*338
    assert s3['converter']['ratio']==8*289 and s3['converter_return']['single_return']==8*317
    assert all(s3[a]['border']==paircost(17)+17*42+84 for a in s3)
    with (LAB/'audit'/'levels.csv').open() as f:l0=next(csv.DictReader(f))
    assert int(l0['scalar_c'])==4*16*42
    # In forward subtract mul_keep(s,g). In return subtract scalar_div(s,[g]).
    div2=s3['converter']['outer']-42
    pay2=s3['converter_return']['outer']-(57+42)
    assert (div2,pay2)==(141,170)
    f=dict(s2_1=35*42,s2_0=36*42,late=0,SCALAR=div2,paired=paircost(17),R=289,C=16*42)
    z=dict(C=16*42,R=317,paired=paircost(17),SCALAR=pay2,s2_0=34*42+338,s2_1=33*42+338)
    f2=dict(f,s2_0=35*42,late=99,paired=paircost(17),C=14*42+99)
    base=sum(f.values())+sum(z.values())
    repl=sum(f2.values())+sum(z.values())
    assert (base,repl)==(11079,11151)
    bounds={}
    for k in (1,2):
        a,b=sensitivities(k,False),sensitivities(k,True)
        # The old reverse services may freely supply s*H,s*g (two scalar
        # products) and the quadratic r*B_M (three by Karatsuba). All
        # fixed head quotients and every phase are granted for free here.
        direction_total=a['lower_products']+b['lower_products']
        tariff=(direction_total-5)*42
        ordinary=(70+68*(k-1)+32)*42+2*paircost(17)
        left=ordinary-tariff
        # If both R services are removed the B_M*r product has to be made
        # inside the replacement. Give a 27 T discount for one 99-T lift.
        no_r=ordinary+289+317-((direction_total-2)*42-(3*42-99))
        bounds[str(k)]=dict(forward=a,reverse=b,matched_sweep_T=ordinary,
            product_floor_T=tariff,sweep_margin_T=left,
            free_reverse_rank_allowance=5,
            margin_without_both_r_services_replacing_rB_at_99_T=no_r,
            margin_even_with_one_free_closing_T=left+338,
            margin_if_one_native_pair_discount_each_way_T=left+2*(34*42-paircost(17)),
            max_average_T_per_product_for_2000=[ordinary-2000,direction_total-5])
        assert max(left+338,no_r,left+2*(34*42-paircost(17)))<2000
    def leg(d):return dict(calls=d,static_T=sum(d.values()))
    unchanged=div2+pay2+289+317+338*2
    return dict(old=dict(forward=leg(f),reverse=leg(z),total_static_T=base),
                new=dict(forward=leg(f2),reverse=leg(z),total_static_T=repl),
                unbalanced_first_trial_T=repl+42+34,balanced_split_corrections_T=repl+34,extra_T=repl-base,break_even_T=base,strict_win_T=base-1,
                at_least_2000_T_max=base-2000,unchanged_services_T=unchanged,
                new_sweeps_max_for_2000=base-2000-unchanged,
                changed_forward_subkernel=dict(old=71*42+paircost(17)+16*42,
                new=70*42+99+paircost(17)+14*42+99,
                break_even=71*42+paircost(17)+16*42,max_for_2000=71*42+paircost(17)+16*42-2000)),bounds

def projected_rank():
    proof={}
    for name,q0 in (('balanced',EARLY),('unbalanced',FIRST_TRY)):
        # y -> (Q y,Q z y). Rank-one contractions must be divisible by
        # M(z^2), since any deg<=1 multiplier is a unit modulo M(z^2).
        opaque=np.vstack([q0[:,:35],q0[:,1:]])
        ydim=rank(opaque)
        assert ydim==(34 if name=='balanced' else 35)
        if name=='balanced':assert not mm(q0,np.vstack([GZ,zero(1,1)])).any()
        assert rank(q0)==34
        rem=np.vstack([red(eye(36)[::2],M),red(eye(36)[1::2],M)])
        assert rank(np.vstack([q0,rem]))==34
        assert rank(lift_m2(eye(31)))==31
        proof[name]=dict(y_flattening=ydim,rank_one_input_span_max=31,
                         exact_early_scalar_rank=ydim+1,missing_words=2)
    # For C, the 13 ordinary places, infinity and the f0 residue give 16
    # independent coordinates of B. A rank-one input slice must vanish at
    # f0 because any nonzero r of degree <2 is a unit. The upper construction
    # uses 14 rational products plus three scalar products by Karatsuba.
    p=eye(17)
    m=np.vstack([red(p,D0),ev(range(13),17),p[-1:]])
    assert rank(m)==16 and rank(m[2:])==14
    proof['cofactor']=dict(B_flattening=16,rank_one_input_span_in_image_max=14,
                           exact_scalar_rank=17,tariff_including_one_native_K=14*42+99)
    return dict(models=proof,field='0x1053',projection_rank=34,
                join_D_order='even B[17],gamma; odd r[2],C[16]',
                join_N_order='even U[17],H; odd W[17]',chart76=grid76,
                chart16_sha256=sha(CC76.astype('<u2').tobytes()),
                chart17_sha256=sha(BB76.astype('<u2').tobytes()),
                updated_L_rank=rank(XFORM),missing_G=G[:,0].tolist(),
                normalization_point=u,points_with_infinity_minus_one=points,interleaved_points=direct,interleaved_lanes=FAN,sparse_columns=PICK,
                early_forms_sha256=sha(YVIEW.astype('<u2').tobytes()),
                projected_basis_pairs=70,verified_24_basis_pairs=576,
                verified_12_basis_pairs=144,ccx24=99,ccx12=42,ccx_pair=[25,17,17])

def source_pins():
    sy=read(D76/'receipt.json')['VERIFIED']['source']['text_sha256']
    with zipfile.ZipFile(SRC/'vendor'/'dqi_source.zip') as archive:
        service=archive.read('dqi_source/src/controller_work/after_c5/extractor_width/direct_carry_arithmetic.py')
        syn=archive.read('dqi_source/src/controller_work/night_c27/synthesis/fused_crt_synthesis.py')
    assert sha(syn)==sy['fused_crt_synthesis.py']
    fixed='stack/fixed_input/runs/'
    files=['stack/code/confluent_ext.py','stack/code/npclose.py','chart63.py','pair67.py',
           'tensor.py','tower_terms.json','polarized_gf16_kernels.py','stack_core.py','return_pass.py',
           fixed+'20261118T033800Z-dqi-block-source/emit_finish_member.py',
           fixed+'20261118T033800Z-dqi-block-source/emit_source.py',
           fixed+'20261118T032100Z-dqi-outer-splice/held_mask_timing.py']
    out={s:sha((SRC/s).read_bytes()) for s in files}
    out['fused_crt_synthesis.py']=sha(syn)
    out['direct_carry_arithmetic.py']=sha(service)
    assert out[files[0]]==sy['confluent_ext.py'] and out[files[1]]==sy['npclose.py']
    return out

def main():
    prices,bounds=price()
    proof=witnesses()
    shape=projected_rank()
    files=source_pins()
    rows,heads,where=fixtures()
    gates={}
    groups={}
    for tag,blocks in [('edge',[probes()]),('historical',native_blocks(rows,heads,102400,102414)),
                       ('weighted',native_blocks(rows,heads,0,102400))]:
        groups[tag]=test_set(tag,blocks,gates)
    assert gates['CCX']==prices['changed_forward_subkernel']['new']
    n=sum(v['counts']['rows'] for v in groups.values())
    # Non-external quantum allocations. Input/output wires are persistent,
    # including both early-tilt scratch locations inside U,B at the point 0.
    live=[('entry',0),('N evaluation and 15 paired updates',24),('old p1 HMR',0),
          ('finish projected locator',0),('two leading divisions',24),
          ('three lanes without scalar correction',0),('native r division',24),
          ('f0 residue',24),('old p0 HMR',0),('finish paired border and C',0),
          ('join',0),('reverse native r and scalar services',24),
          ('two original S2 closings',24),('exit',0)]
    timeline=[dict(cut=cut,live_Q=865+extra) for cut,extra in live]
    assert 13+71*12==865 and max(v['live_Q'] for v in timeline)==889
    assert n==102926
    assert groups['weighted']['hashes']['join']=='aae699508bb3bec46f03cf05d69ade73229a9f958866607fbc69ca0f48e2621c'
    verify=dict(license='Apache-2.0',source_sha256=files,fixtures=where,
        cut='Before S2 slot 1 through r_0 and C_0 before multi_div at M_0. Matching outer return.',
        tests=groups,rank_certificates=bounds,rectangles=proof,projection=shape,
        simulation=dict(rows=n,local_peaks=timeline,per_execution=dict(gates),old_head_signs=n*48,old_head_sign_errors=0,
            external_live_Q=13,port_Q=852,helper_Q=24,local_peak_Q=889,
            clean_helpers_at_join=24,word_reverse_errors=0,
            scope='Bit planes on changed forward products and old p1 and p0 HMR. Public linear maps on words. Native quotient, scalar and reverse services checked at word boundaries, not gate-expanded.'),
        static_accounting=prices)
    project=dict(build=False,net_saving=None,new_score=None,
        decision='stop_this_factorization',comparison='Frozen outer legs only. No credit for the two central locator legs.',
        reason='The early quotient adds 72 static T and keeps both pivot services.',
        limits=['Conditional scalar-multiplication rank model, no lower bound for arbitrary binary gates or alternate child ports.',
                'Legal unit pivots at this cut. No decoder or verification of the full circuit.'])
    report=dict(VERIFIED=verify,PROJECTED=project)
    text=canonical(report)
    Path('receipt.json').write_text(text,encoding='utf-8',newline='\n')
    hand=dict(license='Apache-2.0',build=False,net_saving=None,new_score=None,
              receipt_sha256=sha(text.encode()),check_sha256=sha(Path(__file__).read_bytes()),
              scope=verify['cut'],baseline_static_T=prices['old']['total_static_T'],
              candidate_static_T=prices['new']['total_static_T'],cost_delta_T=prices['extra_T'],
              break_even_T=prices['break_even_T'],max_T_for_2000=prices['at_least_2000_T_max'],
              local_peak_Q=889,samples={k:v['counts']['rows'] for k,v in groups.items()},
              checked_old_head_signs=n*48,interleaved_lanes=FAN,bound_caps_T=bounds['2'],
              decision=project['decision'],limits=project['limits'])
    Path('handoff.json').write_text(canonical(hand),encoding='utf-8',newline='\n')
    print('VERIFIED',hand['receipt_sha256'],gates,'local delta',prices['extra_T'],flush=True)

if __name__=='__main__':main()
