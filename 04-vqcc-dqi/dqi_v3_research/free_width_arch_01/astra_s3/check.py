# SPDX-License-Identifier: Apache-2.0
"""Algebra and dimension certificates for two S3 factorizations. No gates.
The shared read-only arithmetic and #76 fixtures retain the credits of the
council and its NOTICE (Syed Asad Ali and contributors, James Barlow et al.).
"""
from pathlib import Path
import sys, hashlib, collections, json, math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'chair'))
from core import (np, S, I, M, mul, prod, plus, lift, stress, data, sha, batches, K76,
                  sq, degree, places, divmod2, p, poly, FRONT, COST, limits, score,
                  read, ROOT, cert, R0, old)
P=K76()
H=lift(P)
assert np.array_equal(H,stress.P[0])
def eq(x,y):
    assert x.shape==y.shape and np.array_equal(x,y)
def cat(a,b):
    return np.concatenate([a,b],axis=0)
def der(a):
    return lift(a[1::2])
def mod(f,m):
    return stress.divide(f,m)[1]
def mon(f):
    assert f[-1].all()
    return mul(f,I[f[-1]])
def shift(f,k):
    return cat(np.zeros((k,f.shape[1]),np.int32), f)
def prod2(a,b):
    # a polynomial shared by two inputs b, all in ascending X.
    return np.stack([prod(a,z) for z in b])
def series(a,c,n):
    # [X^-1 ... X^-n] c/a when deg c < deg a
    d=len(a)-1
    s=np.zeros((n,max(a.shape[1],c.shape[1])),np.int32)
    s[:d]=c[::-1]
    for j in range(n):
        k=min(j,d)
        if k:s[j]^=np.bitwise_xor.reduce(mul(a[-1-k:-1],s[j-k:j]),axis=0)
        s[j]=mul(s[j],I[a[-1]])
    return s
def cof(a,b,missing):
    """E*a + C*b=1. The input pair is (n+1,n), b can be short.
    This is batch-polynomial reference arithmetic, never a coherent jump."""
    n=len(b)
    assert len(a)==n+1 and a[-1].all()
    e=np.zeros_like(b)
    c=np.zeros_like(b)
    sizes=degree(b)
    assert min(sizes)>=0
    for m in np.unique(sizes):
        m=int(m)
        mask=sizes==m
        idx=slice(None) if mask.all() else mask
        x=a[:,idx]
        z=b[:m+1,idx]
        missing[idx]+=n-1-m
        if not m:
            c[0,idx]=I[z[0]]
            continue
        r=x.copy()
        for j in range(n,m-1,-1):
            r[j]=mul(r[j],I[z[-1]])
            r[j-m:j]^=mul(z[:-1],r[j])
        sub=missing[idx]
        u,v=cof(z,r[:m],sub)
        if not isinstance(idx,slice):missing[idx]=sub
        e[:m,idx]=v
        c[:,idx]=plus(prod(r[m:],v),u)
    return e,c
def getdual(l):
    a=l[1::2]
    g=mul(l[-2],I[a[-1]])
    b=(l[::2]^mul(a,g))[:-1]
    missing=np.zeros(len(g),np.int32)
    e,c=cof(a,b,missing)
    r=stress.flat(e^mul(g,c),c)
    d=der(prod(l,r))
    assert np.all(d[0]==1) and not d[1:].any()
    return r,missing
def entry(l,u):
    # Remove the odd sized boundary of the input even row.
    a=l[1::2]
    h=mul(u[-1],I[l[-1]])
    return h,np.stack([(u[::2]^mul(a,h))[:-1],u[1::2]])
def hankel(s,y):
    n=y.shape[1]
    return np.stack([np.bitwise_xor.reduce(mul(s[i:i+n],y),axis=1)
                     for i in range(n)],axis=1)
def bezout(l,f):
    # Transpose-free reconstruction of the unweighted inverse on both rows.
    a,b=l[1::2],l[::2]
    u=prod2(b,f[:,::-1])[:,17:]
    v=prod2(a,f[:,::-1])[:,17:]
    y=prod2(a,u)^prod2(b,v)
    assert not y[:,17:].any()
    return y[:,:17]
def inner(a,b):
    return np.bitwise_xor.reduce(mul(a,b),axis=0)
def split_f(f):
    # Public linear coordinates eta=[H F]_+ and r_-1,r_-2. F1 leads.
    fneg=stress.flat(f[1],f[0])[::-1]
    c=prod(H,fneg)
    return c[34:],c[32:34]
def join_f(eta,r):
    c=cat(r,eta).copy()
    for i in range(33,0,-1):
        k=min(32,i)
        c[i-k:i]^=mul(H[32-k:32],c[i])
    return np.stack([c[::2][::-1],c[1::2][::-1]])
def carry(l,eta):
    # [t^31] (A*eta mod H) is a single 16-term dot on the odd payload.
    # Via the fixed Laurent expansion of 1/P it can read eta directly.
    alpha=series(P,eta[1::2],18)
    return inner(l[1::2],alpha)
def pack(l,h,f):
    eta,r=split_f(f)
    lo=mod(prod(l,eta),H)
    k=carry(l,eta)
    t0=h^k^mul(l[-2],r[0])
    t1=mul(l[-1],r[0])^mul(l[-2],r[1])
    t2=mul(l[-1],r[1])
    high=np.stack([t0,t1,t2])
    return plus(lo,prod(H,high))
def inverse_at_H(l):
    # 1/L mod H from L^2=D(t^2). Eight degree-two inversions independently.
    vals=[]
    for d in places():
        a,b=divmod2(sq(l),d)[0]
        norm=sq(a)^mul(a,b)^mul(d,sq(b))
        assert norm.all()
        inv=mul(np.stack([a^b,b]),I[norm])
        vals.append(stress.rem4(prod(stress.rem4(l,d),lift(inv)),d))
    # CRT over eight (not seven) fixed places.
    out=np.zeros((32,l.shape[1]),np.int32)
    for k,d in enumerate(places()):
        fac=poly([int(d),0,1,0,1])
        q,rem=stress.divide(H,fac)
        assert not rem.any()
        w=stress.rem4(q,d)
        assert w[0,0]!=0 and not w[1:].any()
        out^=prod(q,mul(vals[k],I[w[0,0]]))
    return out
def unpack(l,w,invl):
    top,lo=stress.divide(w,H)
    eta=mod(prod(lo,invl),H)
    r1=mul(top[2],I[l[-1]])
    r0=mul(top[1]^mul(l[-2],r1),I[l[-1]])
    h=top[0]^mul(l[-2],r0)^carry(l,eta)
    return h,join_f(eta,np.stack([r0,r1]))
def back(l,w,invl):
    h,f=unpack(l,w,invl)
    y=bezout(l,f)
    out=np.zeros_like(w)
    out[1::2]=y[1]
    out[0:34:2]=y[0]
    out[::2]^=mul(l[1::2],h)
    return out
def inverse_col(l,invl):
    a=der(l)
    q=mod(prod(invl,a),H)
    u,rem=stress.divide(plus(a,prod(l,q)),H)
    assert not rem.any() and len(u)==35
    return u
def step(col,l):
    nxt=np.empty_like(col)
    nxt[0]=0
    nxt[1:]=col[:-1]
    nxt^=mul(l[:-1],mul(col[-1],I[l[-1]]))
    return nxt
def cols(l,first,even=False):
    for j in range(35):
        if not even or not j%2:
            if even:assert not first[-1].any()
            yield first[:-1] if even else first
        first=step(first,l)
def hwords(x):
    return x.T.astype('<u2').tobytes()
def asrank(x):
    # Exactly twelve bits per field element, low to high. Each row, a sample.
    x=x.T
    if x.shape[1]&1:x=np.pad(x,((0,0),(0,1)))
    a=x[:,::2]
    b=x[:,1::2]
    buf=np.stack([a,(a>>8)^(b<<4),b>>4],axis=2).astype(np.uint8)
    return np.ascontiguousarray(buf.reshape(len(x),-1))
def bitdim(packed):
    # Streaming binary echelon rank, with a lazy 6-bit linear-combination table.
    # Leading block, leading bit, known rows. Low-to-high definitions match bytes.
    n=packed.shape[1]*8
    groups=[([0]*6,[0]*64) for _ in range((n+5)//6)]
    count=0
    for row in packed:
        v=int.from_bytes(row,'little')
        while v:
            i=(v.bit_length()-1)//6
            tag=v>>(6*i)
            basis,table=groups[i]
            z=table[tag]
            if z:
                v^=z
                continue
            t=tag
            while t:
                j=t.bit_length()-1
                u=basis[j]
                if not u:
                    basis[j]=v^z
                    count+=1
                    # An uncached pivot consumes the row.
                    v=0
                    break
                z^=u
                t^=u>>(6*i)
            if v:
                table[tag]=z
                v^=z
    return count
def affine(x):
    # x is an array of little-endian packed rows
    return bitdim(x[1:]^x[0])
def runone(x,details=False,compressed=False):
    l=S[x[:,:36].T.astype(np.int32)]
    u=S[x[:,36:].T.astype(np.int32)]
    r,jumps=getdual(l)
    if compressed:charts(l,r)
    rl=mon(l)
    rp=mod(prod(r,H),rl)
    assert not rp[-1].any()
    eq(der(prod(l,rp)),plus(H,np.zeros((69,len(x)),np.int32)))
    h,y=entry(l,u)
    s=series(l[1::2],r[1::2],34)
    f=hankel(s,y)
    w=pack(l,h,f)
    raw=mod(prod(r,u),rl)
    eq(w,mod(prod(rp,u),rl))
    eq(w,mod(prod(raw,H),rl))
    eq(mod(plus(prod(der(l),w),prod(H,u)),rl),np.zeros_like(w))
    invl=inverse_at_H(l)
    eq(back(l,w,invl),u)
    m=inverse_col(l,invl)
    eq(mod(prod(m,w),rl),u)
    # Same interface as #76, in the original coefficient scale.
    out=sq(w)
    d=sq(l)
    eq(mod(plus(prod(der(d),out),prod(lift(sq(P)),sq(u))),mon(d)),np.zeros_like(out))
    if details:return l,r,rp,s,m
    return hwords(out),hwords(sq(raw)),degree(r),degree(rp),jumps


def charts(l,r):
    # Fixed 36-word chart, no assumed degree tag, tested as polynomials.
    c=np.zeros_like(l)
    c[35]=l[35]
    deg=degree(r)

    for j in np.unique(deg):
        j=int(j)
        assert j%2==1 and 1<=j<=33
        s=deg==j
        z=r[:j+1,s]
        u=mon(z)
        q,t=stress.divide(l[:,s],u)
        q=mul(q,I[z[-1]])
        assert not q[1::2].any()
        assert np.all(q[-1]==mul(l[-1,s],I[z[-1]]))
        c[:j+1,s]=z
        c[34:j:-2,s]=q[:-1:2]
    dec=np.zeros_like(l)
    # Work from the packed state only, including the leading scale.
    cut=33-2*np.argmax(c[33:0:-2]!=0,axis=0)
    eq(cut,deg)
    for j in np.unique(cut):
        j=int(j)
        s=cut==j
        z=c[:j+1,s]
        q=cat(c[34:j:-2,s],mul(c[35:36,s],I[z[-1]]))
        if j==1:inv=I[z[-1:]]
        else:inv=getdual(z)[0]
        dec[:,s]=plus(prod(lift(q),z),inv)
    eq(dec,l)
    return c

def recover_four(s,lam,beta,f):
    """Solve four systems from compact generator chart only.
    Row pivot search is a classical test, never a free quantum branch."""
    n=17
    mat=np.array([s[j:j+n] for j in range(n)])
    rhs=np.empty((17,4,len(lam)),np.int32)
    rhs[:,0]=mul(lam,s[17:])
    rhs[:,1]=s[:17]^mul(beta,s[17:])
    rhs[-1,1]^=I[lam]
    rhs[:,2:]=f.transpose(1,0,2)
    a=np.concatenate((mat,rhs),axis=1)
    swaps=0
    for j in range(n):
        pos=np.argmax(a[j:,j]!=0,axis=0)+j
        swap=np.flatnonzero(pos!=j)
        for k in swap:
            i=pos[k]
            a[[j,i],:,k]=a[[i,j],:,k]
        swaps+=len(swap)
        assert a[j,j].all()
        a[j,j:]=mul(a[j,j:],I[a[j,j]])
        tmp=a[:,j].copy()
        tmp[j]=0
        a[:,j:]^=mul(tmp[:,None,:],a[j,j:][None])
    v=a[:,n:]
    v[0,1]^=1
    return stress.flat(cat(v[:,1],beta[None]),cat(v[:,0],lam[None])),v[:,2:].transpose(1,0,2),swaps
def four(x):
    l=S[x[:,:36].T.astype(np.int32)]
    u=S[x[:,36:].T.astype(np.int32)]
    z,_=getdual(l)
    s=series(l[1::2],z[1::2],34)
    _,y=entry(l,u)
    a=l[1:35:2].copy()
    b=l[:34:2].copy()
    b[0]^=1
    rows=np.concatenate([np.stack([a,b]),y])
    f=hankel(s,rows)
    lam,beta=l[-1],l[-2]
    hi=mul(f[0],I[lam])
    lo=mul(hi,beta)^f[1]
    lo[-1]^=I[lam]
    got=cat(lo,hi)
    eq(got,s)
    lr,yr,swaps=recover_four(got,lam,beta,f[2:])
    eq(lr,l)
    eq(yr,y)
    return dict(rows=len(x),row_swaps=swaps,errors=0)

def directed():
    # 17 distinct jumps and two different locators with the same dual AND scale.
    # These are field-level adversaries. No claim that every one splits.
    made=[]
    for d in range(1,18):
        j=35-2*d
        z=np.zeros((j+1,2),np.int32)
        z[0]=7
        z[j]=1
        inv=poly([1]) if j==1 else poly([0,M.inv(7)])
        q=np.zeros((d+1,2),np.int32)
        q[-1]=29
        q[0]=17
        q[d-1,1]^=37
        l=plus(prod(z,lift(q)),inv)
        r,_=getdual(l)
        eq(r[:j+1],z)
        assert not r[j+1:].any()
        assert l[35,0]==l[35,1] and np.any(l[:,0]!=l[:,1])
        if d>=2:
            qx,_=stress.divide(l,z)
            assert qx[0,0]==qx[0,1]
        cd=charts(l,r)
        assert not np.array_equal(cd[:,0],cd[:,1])
        made.append(l)
    # Extreme case A is a multiple of P, yet L is a unit at every place.
    a=prod(P,poly([5,1]))
    b=np.zeros_like(a)
    b[0,0]=1
    made.append(stress.flat(b,a))
    loc=np.concatenate(made,axis=1)
    # Independent check on all 35 payload columns for these cases, both ways.
    z=np.repeat(loc,35,axis=1)
    rows=cat(sq(z),np.tile(np.eye(35,dtype=np.int32),(1,loc.shape[1]))).T
    runone(rows)
    chart_probe=four(rows)
    # All official padding polynomials and arbitrary nontrivial scales.
    padrows=[]
    for t in range(36):
        f=p.pad(t)
        for k in range(t):f=M.pmul(f,[k+1,1])
        d=mul(poly(f),M.mul(t+2,t+2))
        u=prod(poly(p.pad(t)),poly([1+i for i in range(t)])) if t else np.zeros((35,1),np.int32)
        padrows.append(cat(d,u))
    runone(np.concatenate(padrows,axis=1).T)
    return dict(collision_pairs=17,gaps=list(range(2,35,2)),pairs_same_scale_and_Q0=16,
                A_multiple_P=35,four_rhs=chart_probe,basis_cases=len(rows),padding_weights=list(range(36)),padding_cases=36)
def profile(x):
    a=S[x[:,:36].T.astype(np.int32)]
    z,_=getdual(a)
    s=series(a[1::2],z[1::2],34)
    rp=mod(prod(z,H),mon(a))
    m=inverse_col(a,inverse_at_H(a))
    h=asrank(s[:33])
    return dict(L=asrank(a),LR=asrank(cat(a,z)),LC=asrank(cat(a,z[1::2])),
                LR_H=asrank(cat(a,rp[:-1])),Lh=asrank(cat(a,s[:33])),
                Lh1=asrank(cat(a,s)),h=h,dual=asrank(z),
                F=asrank(np.concatenate(list(cols(a,rp,True)))),
                B=asrank(np.concatenate(list(cols(a,m)))))
def ranks(x):
    count=14464
    packed={}
    caps={'F':7808,'B':count}
    for i in range(0,count,1024):
        v=profile(x[i:min(i+1024,count)])
        for k,sub in v.items():
            n=caps.get(k,1536)
            if k not in packed:packed[k]=np.zeros((n,sub.shape[1]),np.uint8)
            if i<n:packed[k][i:i+len(sub)]=sub[:n-i]
    out={}
    for k in list(packed):
        z=packed.pop(k)
        out[k]=dict(rows=len(z),sha256=sha(z),rank=affine(z))
        print('AFFINE',k,len(z),out[k]['rank'],flush=True)
    return out



def screen(rs):
    af=rs['F']['rank']
    ar=rs['B']['rank']
    rows=[]
    for q in range(889,981):
        budgets=limits(q)['S3']
        spare=q-865
        legs=[]
        for r in (af,ar):
            ctrl=max(0,r-432-spare)
            scalars=(r+11)//12
            legs.append(dict(mixed_scalars=scalars,control_bits=ctrl,subtotal_T=ctrl+42*scalars))
        t=sum(row['subtotal_T'] for row in legs)
        bits=sum(row['control_bits'] for row in legs)
        p0=sum(row['mixed_scalars'] for row in legs)
        rows.append(dict(Q=q,spare=spare,cap_T=budgets,forward=legs[0],back=legs[1],
                        minimum_model_T=t,excess_T=t-budgets,whole_model_B=score(q,FRONT+COST+t),
                        needed_scalar_price_lt=(budgets-bits)/p0))
    return dict(model="Single mixed layer in each leg. 42 T per GF4096 multiplication and one per additional independent pure control bit. All extra qubits receive arbitrary initial control functions for free. Not a general circuit bound.",
                rows=rows,best=min(rows,key=lambda x:x['whole_model_B']),
                Q_if_direct_control_bank=dict(forward=af+433,back=ar+433),
                Q_if_immutable_L=dict(C=433+rs['LC']['rank'],R=433+rs['LR']['rank'],
                                     RH=433+rs['LR_H']['rank'],s33=433+rs['Lh']['rank']),
                excluded=len([x for x in rows if x['excess_T']>=0]))

def second_screens(rs):
    # Width and re-computation bound for an explicit restart model.
    # Per panel, a full ordinary descent and its own complete cofactor regrowth.
    extra=rs['Lh']['rank']-rs['L']['rank']
    assert extra==396
    depth=sum(range(17))
    assert depth==136
    regular=101991/102400
    banks=[]
    for q in range(889,981):
        d=q-865
        panels=(extra+d-1)//d
        charge=panels*depth*84*regular
        banks.append(dict(Q=q,panels=panels,subtotal_T=charge,excess_T=charge-limits(q)['S3'],
                          whole_B=score(q,FRONT+COST+charge)))
    assert all(v['excess_T']>0 for v in banks)
    eu=read(ROOT/'receipts'/'euclid17.json')['PROJECTED']['subtotal_T']
    assert eu==82824
    entry=18*42
    border=4*42
    fw=dict(normal_euclid=eu//2,entry=entry,border=border,public_cells=8*297)
    bw=dict(normal_euclid=eu//2,entry=entry,border=border,public_cells=8*726)
    tot=sum(fw.values())+sum(bw.values())
    return dict(panels=dict(extra=extra,minimum_Q_one_bank=865+extra,
             best=min(banks,key=lambda v:v['whole_B']),widths=len(banks),
             breaks=[v for i,v in enumerate(banks) if not i or v['panels']!=banks[i-1]['panels']],
             model="Full normal Euclidean remainder sweep and full cofactor expansion per fresh bank in the forward leg. All remaining costs, including every irregular row and all of the return leg, granted."),
             fused_archive_cells=dict(model="Illustrative separate scalar and cell tariff only. No jump, kappa, control or HMR premium. Variable charge on irregular cases set to zero.",
             normal_weighted=101991,irregular_weighted=409,forward=fw,back=bw,regular_T=tot,
             local_discounted_T=regular*tot,whole_B_889=score(889,FRONT+COST+regular*tot)))

def main():
    x=data()
    directed_stats=directed()
    print('VERIFIED basis and padding',directed_stats,flush=True)
    hh=[collections.Counter(),collections.Counter()]
    weight=[collections.Counter(),collections.Counter()]
    jh=[collections.Counter(),collections.Counter()]
    pay=hashlib.sha256()
    plain=hashlib.sha256()
    for i,b in batches(x,3072):
        j=int(i>=102400)
        out,raw,dr,dh,missing=runone(b,compressed=True)
        for t,h in ((hh,dr),(weight,dh),(jh,missing)):t[j].update(map(int,h))
        pay.update(out)
        plain.update(raw)
        if i==0 or j:print('VERIFIED complete words through',i+len(b),flush=True)
    ref=read(ROOT/'receipts'/'euclid17.json')['VERIFIED']
    assert pay.hexdigest()==ref['original_chart_K_sha256']==old['VERIFIED']['local_sample']['S3_output_sha256']
    assert plain.hexdigest()==ref['raw_K_sha256']
    assert sha(x)==ref['sha_input']
    print('VERIFIED dual degree',hh,weight,jh,pay.hexdigest(),flush=True)
    rs=ranks(x[102399::-1])
    assert rs['F']['rank']==18*34*12 and rs['B']['rank']==(32*35+36+35)*12
    assert rs['LR']['rank']==rs['LR_H']['rank']==rs['Lh1']['rank']==840
    assert rs['LC']['rank']==636 and rs['L']['rank']==432
    cost=screen(rs)
    print('PROJECTED model',cost['best'],flush=True)
    extra=second_screens(rs)
    print('PROJECTED restarts and packing',extra['panels']['best'],extra['fused_archive_cells'],flush=True)
    facts=dict(four_rhs_native=four(np.vstack([x[:512],x[-526:]])),scope="Exact classical identities and binary dimensions only. No reversible program or HMR claim.",
              weighted=102400,historical=14,sha_input=sha(x),out_K76=pay.hexdigest(),out_raw=plain.hexdigest(),
              degree_R=hh,degree_RH=weight,missing_pivots=jh,errors=0,directed=directed_stats,
              rank_rows="native weighted rows in descending zero-based order starting at 102399. Affine dimension after XOR against the first row.",
              rank=rs)
    summary=dict(license="Apache-2.0",VERIFIED=facts,PROJECTED=dict(model=cost,other_screens=extra,
               fixed_T=FRONT+COST,R0=R0,archives_Q=cert['Q'],archives_T=cert['charged_T'],
               forward_T=None,return_T=None,peak_Q=None,HMR=None,net_saving=None,build=False))
    Path('receipt.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
if __name__=='__main__':main()
