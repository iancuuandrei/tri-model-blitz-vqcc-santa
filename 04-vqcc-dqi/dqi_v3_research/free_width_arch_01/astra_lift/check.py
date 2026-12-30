# SPDX-License-Identifier: Apache-2.0
"""Isolated Euclidean transport cell and word-level split for the fixed RS benchmark.
Original transport/recoding/test. Read-only imports from the council (Apache-2.0),
including the earlier Neon gate simulator and its source76 arithmetic credits
(Syed Asad Ali / Matt Liston / Arena). No archive binary or official verifier.
"""
from pathlib import Path
import collections, hashlib, json, math, sys
from functools import cache
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chair"))
from core import (ROOT, M, I, mul, prod, plus, degree, pop, np, p, read, sha, digest,
                  limits, score, COST, S3, batches, C1)
from direct import divide_one, special
from lifting import series, convergents, rational, resize
from pivot import TestSim, inv_into, xorprod, payprod
from chart import vdm, hold, powrow, axpy, equal
from price import tri

def eq(a,b):
    assert np.array_equal(a,b), (a.shape,b.shape)

def blank():
    return dict(cuts=collections.Counter(),zero_Q0=0,zero_D_constant=0,
                child_zero=0,child_jump=0,no_progress=0,scale_not_one=0,
                jumps=collections.Counter(),crossed=0,merge_tariff_T=0)

def transport(A,B,U,V,stop=0,stats=None):
    """Sweep until the next division would leave deg(A) < stop.
    A,U have reciprocal leading coefficients. Degrees are implicit block lengths.
    This routine is a vectorised word model, with no wire claim for normalization.
    """
    top=len(A)-1
    n=top+len(U)-1
    assert len(B)==top and len(V)==n-top and 0<=stop<=top
    assert (mul(A[-1],U[-1])==1).all()
    pending={top:[(A,B,U,V,np.arange(A.shape[1]))]}
    for i in range(top,stop-1,-1):
        if i not in pending:continue
        queue=pending.pop(i)
        if len(queue)==1:a,b,u,v,ids=queue[0]
        else:a,b,u,v,ids=(np.hstack(t) for t in zip(*queue))
        j=n-i
        assert len(a)==i+1 and len(b)==i and len(v)==j and a[-1].all() and u[-1].all()
        deg=degree(b) if i else np.full(a.shape[1],-1)
        for t in np.unique(deg):
            k=int(t)
            ix=deg==t
            s=slice(None) if ix.all() else ix
            x,y,g,f=a[:,s],b[:,s],u[:,s],v[:,s]
            if k<stop:
                c=x[-1]
                if stats is not None:stats["scale_not_one"]+=pop(c!=1)
                yield ids[ix],mul(x,I[c]),mul(y,c),mul(g,c),mul(f,I[c])
            else:
                h=i-k
                if stats is not None:
                    stats["jumps"][h]+=x.shape[1]
                    stats["merge_tariff_T"]+=x.shape[1]*cost_cell(k,j,h)
                z=y[:k+1]
                q,r=divide_one(x,z)
                w=plus(prod(q,g),f)
                assert len(w)==j+h+1 and (mul(w[-1],z[-1])==1).all()
                pending.setdefault(k,[]).append((z,r,w,resize(g,j+h),ids[ix]))
    assert not pending


def flip(d,b):
    """(D,N) <-> (D,Q) by sending an empty right packet through the sweep."""
    out=np.full_like(b,-1)
    for ids,a,r,g,v in transport(d,b,np.ones_like(d[:1]),b[:0]):
        assert len(a)==1 and len(r)==0
        eq(d[:,ids],g)
        out[:,ids]=v
    assert (out>=0).all()
    return out

def window(w,d,steps,back):
    # w = m moments, d ascending monic in X with a nonzero constant.
    z=w.copy()
    for _ in range(steps):
        if back:
            s=z[-1]^np.bitwise_xor.reduce(mul(d[1:-1],z[:-1]),axis=0)
            z[1:]=z[:-1].copy()
            z[0]=mul(s,I[d[0]])
        else:
            s=np.bitwise_xor.reduce(mul(d[:-1],z),axis=0)
            z[:-1]=z[1:].copy()
            z[-1]=s
    return z

def residual(n,d,H,back):
    """Only N,D and H are inputs. Low S is reconstructed, also when X divides d.
    Forward H -> E, backward E -> H. Use z order only inside the series formulas.
    """
    m,L=len(n),len(H)
    low=series(n[::-1],d[::-1],m)
    out=np.empty_like(H)
    active=degree(d[::-1])
    for ne in np.unique(active):
        e=int(ne)
        ix=active==ne
        sl=slice(None) if ix.all() else ix
        if not e:
            out[:,sl]=H[:,sl]
            continue
        d0=d[m-e:,sl]
        start=low[m-e:,sl]
        w=window(start,d0,m,False)
        carry=resize(prod(d0[::-1],w)[e:],L)
        out[:,sl]=(series(H[:,sl]^carry,d0[::-1],L) if back
                   else prod(d0[::-1],H[:,sl])[:L]^carry)
        eq(window(w,d0,m,True),start)
    eq(prod(d[::-1],low)[:m],n[::-1])
    return out

def tail(d,q,X,back):
    """R = D E / (1 + z^2 Q E). No C panel, old N or old S as input."""
    L=len(X)
    x=series(X,d[::-1],L) if back else X
    den=np.zeros_like(x)
    den[0]=1
    if len(q) and L>2:den[2:]=prod(q[::-1],x)[:L-2]
    h=series(x,den,L)
    return h if back else prod(d[::-1],h)[:L]

def inverse(D,N):
    """Only merged D,N are available. No cut, scale or tape enters the routine."""
    s=np.empty((70,D.shape[1]),np.int32)
    cut=np.empty(D.shape[1],np.int32)
    undo=blank()
    for ids,u,v,d,q in transport(D,N,np.ones_like(D[:1]),N[:0],17,undo):
        m=len(q)
        cut[ids]=m
        r=35-m
        rhs=series(v[::-1],u[::-1],2*r)
        if not m:
            s[:,ids]=rhs
            continue
        E=tail(d,q,rhs,True)
        n=flip(d,q)
        H=residual(n,d,E,True)
        s[:,ids]=np.vstack([series(n[::-1],d[::-1],2*m),H])
    return s,cut,undo

def test_block(s,stats,cells):
    D=np.full((36,s.shape[1]),-1,np.int32)
    N=np.full((35,s.shape[1]),-1,np.int32)
    before=stats["merge_tariff_T"]
    label=np.full(s.shape[1],-1,np.int32)
    for idx,nn,dd,pp,qq in convergents(s[:36],18):
        t=s[:,idx]
        m=len(nn)
        label[idx]=m
        r=35-m
        stats["cuts"][m]+=len(idx)
        if not m:
            # Empty left split: child is the original problem, explicitly no progress.
            stats["no_progress"]+=len(idx)
            v,u=rational(t,35)
            D[:,idx]=u[::-1]
            N[:,idx]=v[::-1]
            continue
        d,n=dd[::-1],nn[::-1]
        E=residual(n,d,t[2*m:],False)
        # Reconstruct the second orientation; pp,qq are test oracles only.
        q=flip(d,n)
        eq(q,qq[::-1])
        eq(E,prod(dd,t)[2*m:70])
        rhs=tail(d,q,E,False)
        refC=prod(qq,t)[2*m-2:68]
        eq(rhs,series(E,refC,2*r))
        stats["zero_Q0"]+=pop(q[-1]==0)
        stats["zero_D_constant"]+=pop(d[0]==0)
        stats["child_jump"]+=pop((rhs[0]==0)&rhs.any(axis=0))
        stats["child_zero"]+=pop(~rhs.any(axis=0))
        v0,u0=rational(rhs,r)
        u,v=u0[::-1],v0[::-1]
        if cells is not None:
            kh=degree(q)
            for k in np.unique(kh):
                sl=kh==k
                cells[(m,int(k))].append(np.vstack([d[:,sl],q[:,sl],u[:,sl],v[:,sl]]).astype(np.uint16))
        for sub,a,b,g,f in transport(d,q,u,v,stats=stats):
            assert len(a)==1 and len(b)==0
            D[:,idx[sub]]=g
            N[:,idx[sub]]=f
            stats["crossed"]+=len(sub)
        eq(D[:,idx],plus(prod(d,u),prod(q,v)))
        exp=prod(n,u)
        if m>1:exp=plus(exp,prod(pp[::-1],v))
        eq(N[:,idx],exp)
    assert (D>=0).all() and (N>=0).all() and (label>=0).all()
    eq(series(N[::-1],D[::-1],70),s)
    rec,cut,undo=inverse(D,N)
    assert undo["merge_tariff_T"]==stats["merge_tariff_T"]-before
    eq(cut,label)
    eq(rec,s)
    return D,N

def run_words(x):
    book=[blank() for _ in range(3)]
    cells=collections.defaultdict(list)
    hd=hashlib.sha256()
    hn=hashlib.sha256()
    for pos,b in batches(x,3072):
        s=b.T.astype(np.int32)
        D,N=test_block(s,book[int(pos>=102400)],cells)
        hd.update(np.vstack((N[::-1],D[:-1][::-1])).T.astype("<u2").tobytes())
        # Raw degree padding uses X. Convert to the chair's squarefree padding for comparison only.
        padded=np.empty_like(s)
        val=np.argmax(D!=0,axis=0)
        for a in np.unique(val):
            k=35-int(a)
            ix=val==a
            z=np.array(p.pad(k),np.int32)[:,None]
            padded[:,ix]=np.vstack([prod(z,D[a:,ix])[:-1],prod(z,N[a:,ix])])
        hn.update(padded.T.astype("<u2").tobytes())
    assert hd.hexdigest()==read(ROOT/"receipts"/"lifting.json")["VERIFIED"]["merged_sha256"]
    assert hn.hexdigest()==read(ROOT/"receipts"/"direct.json")["VERIFIED"]["monic_D_N_sha256"]
    directed=np.column_stack([s for _,_,s in special()]+[np.zeros((70,1),np.int32)])
    test_block(directed,book[2],None)
    assert [sum(t["cuts"].values()) for t in book]==[102400,14,631]
    print("word cohorts",book,flush=True)
    return dict(weighted=book[0],historical=book[1],directed=book[2],errors=0,
                merged_sha256=hd.hexdigest(),padded_sha256=hn.hexdigest()),cells

def load_cases():
    x=np.load(ROOT/"tmp"/"S.npy",allow_pickle=False,mmap_mode="r")
    assert x.shape==(102414,70) and x.dtype==np.uint16
    assert sha(x)==read(ROOT/"receipts"/"direct.json")["VERIFIED"]["raw_70_moments_sha256"]
    return x



def cost_cell(k,j,h):
    """Integer CCX tariff of cell with degree gap h, including both scalar inverses."""
    def low(t):return t+min(h,t-1) if t else 0
    def top(t):return h+1+sum(min(t,i) for i in range(1,h+1))
    return (low(k)+low(j)+top(k)+top(j))*42+2*66

def low_add(sim,z,q,dst):
    # Accumulate low t coefficients z*q, preserving z and q. Point zero is present.
    # Inverse Vandermonde rows distribute one product into dirty destinations.
    t=len(dst)
    if t==0:return
    q=q[:t]
    assert len(z)==t
    for pt,row in enumerate(vdm(t+len(q)-1)):
        line=row[:t]
        a=next(j for j,v in enumerate(line) if v)
        scale=line[a]
        ratios=[M.div(v,scale) for v in line]
        head,clear1=hold(sim,q,[M.mul(scale,w) for w in powrow(pt,len(q))])
        factor,clear2=hold(sim,z,powrow(pt,t))
        def fan():
            for j,b in enumerate(ratios):
                if j!=a:axpy(sim,dst[a],dst[j],b)
        fan()
        xorprod(sim,head,factor,dst[a])
        fan()
        clear2()
        clear1()

def head_transform(sim,high,factor,divide):
    """Scale and shear the reversed top h+1 coefficients; nonzero lead required."""
    z=factor[-1]
    inv,clear=inv_into(sim,z)
    a=high[::-1]
    def move(i):
        t=sim.alloc(12)
        xorprod(sim,a[i],inv if divide else z,t)
        sim.swap(a[i],t)
        m=sim.hmr(t)
        payprod(sim,a[i],z if divide else inv,m)
        sim.settle(m)
    for i in (range(len(a)) if divide else reversed(range(len(a)))):
        if not divide:move(i)
        for t in range(1,min(i+1,len(factor))):
            xorprod(sim,a[i-t],factor[-1-t],a[i])
        if divide:move(i)
    clear()

def cell(sim,high,b,lo,u,v,back):
    # Port order (lo, high, b, reserved zero words, u, v).
    # Inverse of the physical map uses exactly the opposite quotient source.
    if back:b,u,lo,v=u,b,v,lo
    head_transform(sim,high,b,True)
    low_add(sim,b[:-1],high,lo)
    low_add(sim,u[:-1],high,v)
    head_transform(sim,high,u,False)
    sim.check_clean()

def measure(m,k,vals):
    # 70 data words plus two explicit leading words, no access to a spare prefix.
    h=m-k
    assert vals.shape[0]==72 and h>=1
    j=35-m
    start=2*m+1
    a,b,u,v=vals[:m+1],vals[m+1:start],vals[start:start+j+1],vals[start+j+1:]
    assert b[k].all() and not b[k+1:].any() and u[-1].all() and a[-1].all()
    q,rem=divide_one(a,b[:k+1])
    w=plus(prod(q,u),v)
    ref=np.vstack([rem,w[j:],b,u,w[:j]])
    assert ref.shape==vals.shape
    wires=[list(range(12*i,12*(i+1))) for i in range(72)]
    args=(wires[k:m+1],wires[m+1:m+k+2],wires[:k],wires[start:start+j+1],wires[start+j+1:])
    sim=TestSim(vals,42,864)
    init=sim.v.copy()
    cell(sim,*args,False)
    equal(sim,wires,ref)
    exact=sim.t_count()
    hmr=sim.next_mid
    mask=0
    for bit in range(3,864,23):
        sim.z_ext(bit,sim.one)
        mask^=sim.v[bit]
    cell(sim,*args,True)
    assert sim.phase==mask and init==sim.v and not sim.hmr_targets
    assert sim.t_count()-exact==exact==cost_cell(k,j,h)
    assert sim.next_mid==2*hmr and sim.hmr_checked_lanes==vals.shape[1]*sim.next_mid
    assert sim.peak==906
    return dict(i=m,k=k,j=j,h=h,cases=vals.shape[1],forward_T=exact,return_T=sim.t_count()-exact,
                aux=42,base_live=864,peak_Q=sim.peak,HMR_per_way=hmr,
                masks_checked=sim.hmr_checked_lanes,observed_nonzero_masks=sum(sim.nonzero),
                all_ops=dict(sim.ops),max_pending=sim.hmr_peak,errors=0)

def gates(cells):
    receipts=[]
    for (m,k),blocks in sorted(cells.items()):
        run=measure(m,k,np.hstack(blocks).astype(np.int32))
        receipts.append(run)
        print("cell",run,flush=True)
    assert sum(x["cases"] for x in receipts)==102414
    # General-width checks independent of the two monic input leads.
    rng=np.random.default_rng(180012)
    tests=[]
    for m,k in [(18,17),(18,16),(18,1),(18,0),(35,0),(35,34),(17,12)]:
        vals=rng.integers(0,4096,size=(72,128),dtype=np.int32)
        vals[m]=np.arange(1,129)
        vals[m+k+1]=np.arange(800,928)
        vals[m+k+2:2*m+1]=0
        vals[36+m]=I[vals[m]]
        tests.append(measure(m,k,vals))
    return dict(scope="Fixed i,k first crossing only, not a controlled jump selector",
                weighted_and_historical=receipts,directed=tests,
                masks_all_cohorts=sum(z["masks_checked"] for z in receipts+tests))



def mirrored_children(s,expected_d,expected_q):
    """From independently solved inner children, emit the SECOND orientation directly.
    This check is for a normal parent only. No N of the parent is supplied.
    """
    assert len(s)==36
    counts=collections.Counter()
    for ids,a,d,p0,q in convergents(s[:18],9):
        m=len(q)
        counts[m]+=len(ids)
        if not m:
            raise AssertionError("mirror sample requires a nonempty inner split")
        y=s[:,ids]
        E=prod(d,y)[2*m:36]
        C=prod(q,y)[2*m-2:34]
        v,u=rational(series(E,C,len(E)),18-m)
        # This is the entire input of the merge: right DN, left DQ.
        for sub,unit,zero,D,Q in transport(u[::-1],v[::-1],d[::-1],q[::-1]):
            assert len(unit)==1 and len(zero)==0
            eq(D,expected_d[:,ids[sub]])
            eq(Q,expected_q[:,ids[sub]])
    return dict(cases=sum(counts.values()),inner_cut=counts,errors=0)

def affine_rank(x):

    # Finite obstruction to a simultaneous affine readout, allowing arbitrary encoding.
    # W = S_m .. S_(2m-1), H = S_(2m) .. S_69.
    s=x[:2048].T.astype(np.int32)
    rows=[]
    mirrors=collections.Counter()
    for ids,n,d,p0,q in convergents(s[:36],18):
        if len(q)==18:
            mirrors.update(mirrored_children(s[:36,ids],d[::-1],q[::-1])["inner_cut"])
            rows.append(np.vstack([d[1:],q,s[18:,ids]]).T.astype("<u2"))
    data=np.vstack(rows)
    assert data.shape[1]==88
    # Padded 16-bit cells are a fixed linear embedding of 12-bit cells.
    base=int.from_bytes(data[0].tobytes(),"little")
    pivots={}
    for row in data[1:]:
        v=int.from_bytes(row.tobytes(),"little")^base
        while v:
            lead=v.bit_length()
            if lead not in pivots:
                pivots[lead]=v
                break
            v^=pivots[lead]
    assert len(pivots)==1056 and sum(mirrors.values())==len(data)==2048
    mirror=dict(cases=len(data),inner_cut=mirrors,errors=0)
    return dict(mirror=mirror,first_input_rows=2048,rows_at_18=len(data),words=88,binary_affine_rank=len(pivots),
                sha256=sha(data),deficit_at_889=len(pivots)-889,deficit_at_906=len(pivots)-906)

@cache
def short_tri(n,e):
    if n<=1:return 0
    return min(short_tri(a,e)+short_tri(n-a,e)+min(a,e)+min(n-a,e)-1 for a in range(1,n))

def sweep_price(i,j):
    # Identical circuit at every normal digit of a fixed path, before movement and gauge erasure.
    return sum(cost_cell(k,j+i-k-1,1) for k in range(i-1,-1,-1))

def node(m,r):
    n=m+r
    L=2*r
    return dict(merge=sweep_price(m,r),flip=sweep_price(m,0),
                pre_post_low=2*tri(m)*42,
                window_roundtrip=(4*tri(m)+2*m)*42+66,
                overlap=(m+min(m,L)-1)*42,
                E_and_final_D=2*short_tri(L,m)*42,
                rescale=(2*m+2*n)*42)

def opt(terms):
    # Integer DP of a named program, no T price inferred for absent operations.
    @cache
    def solve(n):
        if n==1:return (130,1)
        return min((solve(m)[0]+solve(n-m)[0]+sum(v for k,v in node(m,n-m).items() if k in terms),m)
                   for m in range(1,n))
    def details(n):
        if n==1:return collections.Counter(leaf=130),"1"
        m=solve(n)[1]
        l,lt=details(m)
        r,rt=details(n-m)
        l.update(r)
        l.update({k:v for k,v in node(m,n-m).items() if k in terms})
        return l,f"({lt},{rt})"
    ledger,tree=details(35)
    v,m=solve(35)
    assert sum(ledger.values())==v
    return dict(first=m,one_way_T=v,roundtrip_T=2*v,one_way_ledger=ledger,tree=tree,
                margin_at_906=round(limits(906)["DN"]-2*v,6),
                subtotal_B_at_906=round(score(906,S3+COST+2*v),9))

def price():
    normal=node(18,17)
    caps={str(q):dict(DN=round(limits(q)["DN"],6),after_root_cells=round(limits(q)["DN"]-2*normal["merge"],6),
                      after_root_flip_merge=round(limits(q)["DN"]-2*(normal["merge"]+normal["flip"]),6),
                      after_node=round(limits(q)["DN"]-2*sum(normal.values()),6)) for q in (889,906,1056)}
    all_steps=opt(tuple(normal))
    only=opt(("merge","flip"))
    pure=opt(("merge","E_and_final_D"))
    return dict(root_normal_one_way=normal,root_total_T=2*sum(normal.values()),caps=caps,dp=all_steps,
                only_merge_flip_leaves=only,only_merge_D_maps_leaves=pure,
                tree_count=math.comb(68,34)//35,scope="Normal-path tariffs, omitted terms unpriced, no full-circuit score")



def optimistic():
    # Keep only rank-1 products in the two low updates and the *two* separated
    # Toeplitz maps. Drop both high transforms, all leaves and every other term.
    @cache
    def dp(n):
        if n==1:return (0,1)
        def low(k):return k+int(k>1)
        def total(m):
            r=n-m
            mass=sum(low(k)+low(n-k-1) for k in range(m))
            return dp(m)[0]+dp(r)[0]+mass+2*short_tri(2*r,m)
        return min((total(m),m) for m in range(1,n))
    mass,m=dp(35)
    return dict(first=m,one_way_products=mass,subtotal_2way_T=84*mass,
                margin_at_889=round(limits(889)["DN"]-84*mass,6),
                margin_at_906=round(limits(906)["DN"]-84*mass,6))

def main():
    x=load_cases()
    screen=price()
    screen["two_low_and_two_D_only"]=optimistic()
    rank=affine_rank(x)
    print("rank",rank,"cost",screen["two_low_and_two_D_only"],flush=True)
    words,cells=run_words(x)
    circuit=gates(cells)
    tariffs={tag:words[tag].pop("merge_tariff_T") for tag in ("weighted","historical","directed")}
    screen["sum_of_individually_routed_merges_one_way_T"]=tariffs
    mean=tariffs["weighted"]/102400
    screen["weighted_merge_if_individually_routed"]=dict(one_way_T=round(mean,9),
        after_both_at_906=round(limits(906)["DN"]-2*mean,9))
    sources={fn:digest(ROOT/"chair"/fn) for fn in
             ("core.py","lifting.py","price.py","pivot.py","chart.py","direct.py")}
    sources["neon_walk/check.py"]=digest(C1/"neon_walk"/"check.py")
    receipt=dict(SPDX="Apache-2.0",track="astra_lift",
        VERIFIED=dict(input_sha256=sha(x),check_sha256=digest(Path(__file__)),read_only=sources,
            words=words,gate_cell=circuit,affine=rank,gate_scope="One prealigned step per row with fixed dimensions; directed stress separate."),
        PROJECTED=dict(tariff=screen,build=False,net_saving=None,complete_Q=None,charged_T=None,
            excluded=["coherent routing and variable cut", "gauge cleanup", "Mobius stage",
                      "padding and scale to the preserved converter", "full forward/reverse lowering"]))
    output=json.dumps(receipt,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    Path("receipt.json").write_text(output,encoding="utf-8",newline="\n")
    print("masks",circuit["masks_all_cohorts"],"weighted model",mean,"sha",digest(Path("receipt.json")),flush=True)

if __name__=="__main__":
    main()

