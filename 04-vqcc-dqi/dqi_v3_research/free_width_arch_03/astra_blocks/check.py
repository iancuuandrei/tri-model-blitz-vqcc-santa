# SPDX-License-Identifier: Apache-2.0
"""Fixed DQI [4095,4025,71]. CRT for the two adjacent rows, joint tail.
Only field-word identities are exercised. No quantum-resource simulation."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import joint as j
from collections import Counter
from functools import lru_cache
import hashlib, json, math

OUT=Path(__file__).resolve().parent
np=j.np
M,I,prod,jdiv=j.mul,j.I,j.prod,j.series
eq,blank=j.eq,j.blank
PLAN=(23,27,30,32,34,35)
OLD=j.receipt('sweep')['VERIFIED']
PAIR=j.read(j.R2/'astra_join'/'receipt.json')['PROJECTED']['per_path_models']['weighted']
BREF=j.receipt('blocks')['PROJECTED']
cache=lru_cache(None)

# All polynomial arrays run from highest to lowest powers of X, i.e. in
# increasing z order with padded X degree. The top word of D is implicit.
def add_end(x,y):
    z=x.copy()
    if len(y):z[-len(y):]^=y
    return z

def mix(W,x):
    """Fixed field-linear map on a batch. Non-square maps are also used."""
    assert W.shape[1]==len(x)
    out=blank(len(W),x.shape[1])
    for l,row in enumerate(x):
        out^=M(W[:,l:l+1],row)
    return out

@cache
def powers(start,n,w):
    r=np.ones((n,w),np.int32)
    if w:
        x=np.arange(start,start+n,dtype=np.int32)
        for i in range(w-2,-1,-1):r[:,i]=M(r[:,i+1],x)
    return r

@cache
def inverse_vdm(start,n):
    r=np.column_stack((powers(start,n,n),np.eye(n,dtype=np.int32)))
    for i in range(n):
        assert r[i,i]
        r[i]=M(r[i],I[r[i,i]])
        c=r[:,i:i+1].copy()
        c[i]=0
        r^=M(c,r[i])
    eq(r[:,:n],np.eye(n,dtype=np.int32))
    return r[:,n:]

@cache
def modulus(n):
    z=np.ones((1,1),np.int32)
    for i in range(1,n+1):
        z=np.vstack((z,[[0]])).astype(np.int32)
        z[1:]^=M(i,z[:-1])
    assert not mix(powers(1,n,n+1),z).any()
    return z

def ev(x,n,start=1):
    return mix(powers(start,n,len(x)),x)

def interp(x,start=1):
    return mix(inverse_vdm(start,len(x)),x)

def split(x,g):
    """Division in X. Quotient and n-word remainder form a linear bijection."""
    n=len(g)-1
    # j.prod allocates its batch from the first input.
    u=jdiv(x,g,len(x)-n)
    w=x^prod(u,g)
    assert not w[:-n].any()
    return u,w[-n:]

def glue(w,r,g):
    return add_end(prod(w,g),r)

def low_push(d,q,h,t):
    """Only the tiny quotient rows. Report a classical refusal on a defect."""
    ix=np.flatnonzero(q[0]!=0)
    d,q,h=d[:,ix],q[:,ix],h[:,ix]
    for _ in range(t):
        ok=h[0]!=0
        if not ok.all():
            ix=ix[ok]
            d,q,h=d[:,ok],q[:,ok],h[:,ok]
        if not len(ix):break
        d,q,h=j.push(d,q,h,1)
    return ix,d,q

def low_pop(a,b,t):
    h=a[:0]
    for _ in range(t):
        a,b,h=j.pop_step(a,b,h,1)
    assert b[0].all()
    return a,b,h

def controls(a,b,t,previous=False):
    """Read t unit controls from 2t leading words of each row. When testing
    the older B0 as well, take one more coefficient of each true input row."""
    w=2*t+int(previous)
    a,b=j.cut(a,w),j.cut(b,w)
    ok=np.ones(a.shape[1],bool)
    rev=[]
    for _ in range(t):
        ok&=b[0]!=0
        inv=I[np.where(b[0]!=0,b[0],1)]
        d=M(b,inv)
        c=a[1]^d[1]
        rev.append((inv,c))
        q=M(a[2:]^d[2:]^M(c,d[1:-1]),b[0])
        a,b=d[:-2],q
    if previous:ok&=b[0]!=0
    return ok,rev[::-1]

def matrix(a,b,t):
    ok,pars=controls(a,b,t)
    assert ok.all()
    rho,c=pars[0]
    one=np.ones_like(rho)
    v,u=np.stack((one,c)),rho[None]
    x,y=I[rho][None],a[:0]
    def lift(f,q):
        r=np.vstack((f,blank(1,f.shape[1])))
        r[1:]^=M(c,f)
        if len(q):r[2:]^=M(rho,q)
        return r
    for rho,c in pars[1:]:
        v,u,x,y=lift(v,x),lift(u,y),M(v,I[rho]),M(u,I[rho])
    return v,u,x,y

def scaled(b):
    assert b[0].all()
    return np.vstack((b[0],M(I[b[0]],b[1:])))

def unscaled(b):
    return np.vstack((b[0],M(b[0],b[1:])))

def ext_a(v,u,dl,rl,lam):
    # t-1 extension samples of the *same* first row, before overwriting R.
    n=len(dl);p=len(u)-1
    return M(ev(v,p,n+1),ev(dl,p,n+1))^M(M(ev(u,p,n+1),lam),ev(rl,p,n+1))

def border(al,tau,lead,u,y,g,together=False):
    # Leading coefficient of sa is free from dl. Values on p further nodes
    # complete its interpolation. sb = polynomial part (y sa)/u in X.
    n=len(al);p=len(tau)
    gv=ev(g,p,n+1)
    assert gv.all()
    st=M(I[gv],tau^ev(al,p,n+1))
    sa=np.vstack((lead,interp(st^M(powers(n+1,p,p+1)[:,:1],lead),n+1)))
    if together:return sa,None
    inv=I[u[0]]
    sb=jdiv(M(prod(y,sa),inv),M(u,inv),p)
    return sa,sb

def release(al,pl,mu,mat,g):
    """From output remainders alone (plus tiny matrix), recover tau.
    Use only the leading p,p+1 words for the two high quotients."""
    v,u,x,y=mat
    n=len(al);p=len(u)-1
    # pl = bl/mu. Absorb mu into the two polynomial controls.
    def high(f,h,L):
        z=prod(M(h,mu),pl[:L])[:L].copy()
        if L>1:z[1:]^=prod(f,al[:L-1])[:L-1]
        return jdiv(z,g,L)
    rd=high(y,u,p)
    rq=high(x,v,p+1)
    sa=M(ev(v,p,n+1),ev(rd,p,n+1))^M(ev(u,p,n+1),ev(rq,p,n+1))
    return ev(al,p,n+1)^M(ev(g,p,n+1),sa)

def twin(al,pl,at,bt,g,t):
    """Recover both carries and erase the extensions with the same products.
    al is r_t and pl = b_l/mu = r_(t-1). Only t leading words are needed.
    Corrections of at and bt begin at z^(2t), after the control readout."""
    ok,pars=controls(at,bt,t)
    assert ok.all()
    # h_i is the top coefficient of the i-th remainder. A short inverse
    # staircase suffices because multiplication by X loses just one word.
    h=[None]*t
    r,s=al[:t],pl[:t]
    h[t-1]=s[0]
    for i in range(t-1,0,-1):
        rho,c=pars[i]
        gamma_inv=M(pars[i-1][0],I[rho])
        cross=r[:i]^s[1:i+1]^M(g[1:i+1],s[0])^M(c,s[:i])
        r,s=s[:i],M(gamma_inv,cross)
        h[i-1]=s[0]
    # Simultaneously recover P_t = sa and P_(t-1) = sb/mu.
    P,L=h[0][None],al[:0]
    for i in range(1,t):
        rho,c=pars[i]
        y=np.vstack((P,h[i]))
        y[1:]^=M(c,P)
        if i>1:y[2:]^=M(M(rho,I[pars[i-1][0]]),L)
        P,L=y,P
    n=len(al)
    check=ev(al,t-1,n+1)^M(ev(g,t-1,n+1),ev(P,t-1,n+1))
    return check,P,L

def transfer(chat,bhat,di,zslot,tau,T,mat,g,back,together=False):
    """Read-only mixed frame. No external H,D,A or incoming scale.
    zslot contains R_i on zero u_i and a_i otherwise. Deduces the old
    leading row and H from the small adjacent pair, with no long row."""
    a0=chat
    b0=unscaled(bhat)
    t=len(mat[1]);n=len(di)
    dh,qh,hh=low_pop(a0,b0,t)
    h=jdiv(hh,g,2*t)
    dl=interp(di)
    v,u,x,y=mat
    vi,ui=ev(v,n),ev(u,n)
    zeros=ui==0
    ai=zslot.copy()
    ai[zeros]=M(vi[zeros],di[zeros])
    al=interp(ai)
    sa,sb=border(al,tau,dl[0],u,y,g,together)
    # a = g*(a0+sa)+al. The very same sa and al supply the long
    # residual and the outgoing polynomial, including the boundary.
    A=glue(add_end(a0,sa),al,g)
    D=glue(dh,dl,g)
    L=len(T)
    carry=j.cut(prod(A,h)[2*t:],L)
    den,num=(A,D) if back else (D,A)
    tail=jdiv(prod(num,T)[:L]^carry,den,L) if L else T
    return tail,sa,sb,al,ai,dl,dh,qh,h,A,D,vi,ui

def enter(d,q,e,t):
    k=2*t-1;n=len(q)-k
    assert n>=t and 2*t<len(e)
    g=modulus(n)
    dh,dl=split(d,g)
    qh,ql=split(q,g)
    hh=prod(e[:2*t],g)[:2*t]
    ids,a0,b0=low_push(dh,qh,hh,t)
    if not len(ids):return ids,None
    lam=qh[0,ids]
    dl,rl=dl[:,ids],M(ql[:,ids],I[lam])
    v,u,x,y=matrix(a0,b0,t)
    tau=ext_a(v,u,dl,rl,lam)
    di,ri=ev(dl,n),ev(rl,n)
    ui=ev(u,n)
    slot=np.where(ui==0,ri,M(ev(v,n),di)^M(M(ui,lam),ri))
    return ids,(a0,scaled(b0),di,slot,tau,e[2*t:,ids])

def leave(state,t,stats,witness,together=False):
    a0,bhat,di,slot,tau,T=state
    n=len(di);g=modulus(n)
    b0=unscaled(bhat)
    mat=matrix(a0,b0,t)
    v,u,x,y=mat
    V,sa,sb,al,ai,dl,dh,qh,H,A,D,vi,ui=transfer(*state,mat,g,False,together)
    mu=b0[0];lam=qh[0]
    zeros=ui==0
    yi=ev(y,n)
    # Generic p_i = (d_i+y_i*a_i)/(mu*u_i); special p_i uses R_i.
    w=I[np.where(zeros,1,M(mu,ui))]
    pi=M(w,di)^M(M(yi,w),ai)
    if zeros.any():
        idx=np.where(zeros)
        U=np.broadcast_to(I[mu],zeros.shape)[idx]
        L=np.broadcast_to(lam,zeros.shape)[idx]
        pi[idx]=M(M(ev(x,n)[idx],U),di[idx])^M(M(M(yi[idx],L),U),slot[idx])
    pl=interp(pi)
    if together:
        wipe,again,penultimate=twin(al,pl,a0,b0,g,t)
        eq(again,sa)
        btop=unscaled(add_end(bhat,penultimate))
    else:btop=add_end(b0,sb)
    B=glue(btop,M(pl,mu),g)
    # Reload controls from the corrected pair and erase extension words.
    m2=matrix(add_end(a0,sa),btop,t)
    for lhs,rhs in zip(mat,m2):eq(lhs,rhs)
    clear=tau^(wipe if together else release(al,pl,mu,m2,g))
    assert not clear.any()
    stats['extension_words_cleared']+=int(tau.size)
    stats['zero_u_nodes']+=int(np.count_nonzero(zeros))
    stats['zero_u_cases']+=int(np.count_nonzero(zeros.any(axis=0)))
    if witness is not None and t==witness.get("t",5) and len(D)==19 and witness['left']>0:
        l=min(witness['left'],len(mu))
        f=np.vstack((a0[1:,:l],bhat[:,:l],di[:,:l],slot[:,:l],T[:,:l],tau[:,:l]))
        assert f.shape==(69+t,l)
        witness['raw'].append(f.T.astype('<u2'))
        witness['left']-=l
    return A,B,V

def unleave(A,B,V,t,together=False):
    n=len(B)-t-(2*t-1);g=modulus(n)
    at,al=split(A,g)
    bt,bl=split(B,g)
    mat=matrix(at,bt,t)
    v,u,x,y=mat
    mu=bt[0];pl=M(bl,I[mu])
    if together:tau,sa,penultimate=twin(al,pl,at,bt,g,t)
    else:tau=release(al,pl,mu,mat,g)
    ai,pi=ev(al,n),ev(pl,n)
    ui,yi=ev(u,n),ev(y,n)
    di=M(yi,ai)^M(M(ui,mu),pi)
    # Obtain the normalized original scale for the exceptional zero nodes
    # only after the two short rows have been uncorrected.
    dl=interp(di)
    if together:
        a0=add_end(at,sa)
        b0=unscaled(add_end(scaled(bt),penultimate))
    else:
        sa,sb=border(al,tau,dl[0],u,y,g)
        a0,b0=add_end(at,sa),add_end(bt,sb)
    slot=ai.copy()
    zero=(ui==0)
    if zero.any():
        lam=low_pop(a0,b0,t)[1][0]
        mask=np.where(zero)
        z=M(pi[mask],np.broadcast_to(mu,zero.shape)[mask])^M(ev(x,n)[mask],di[mask])
        slot[mask]=M(z,I[M(yi[mask],np.broadcast_to(lam,zero.shape)[mask])])
    return a0,scaled(b0),di,slot,tau,V

def unenter(state,t,together=False):
    a0,bhat,di,slot,tau,V=state
    n=len(di);g=modulus(n)
    mat=matrix(a0,unscaled(bhat),t)
    T,sa,sb,al,ai,dl,dh,qh,H,A,D,vi,ui=transfer(*state,mat,g,True,together)
    lam=qh[0]
    z=ui==0
    ri=np.where(z,slot,M(slot^M(vi,di),I[np.where(z,1,M(ui,lam))]))
    rl=interp(ri)
    assert not (ext_a(*mat[:2],dl,rl,lam)^tau).any()
    Q=glue(qh,M(rl,lam),g)
    return D,Q,np.vstack((H,T))


def recover_cut(s):
    z=blank(70,s.shape[1])
    deg=np.full(s.shape[1],-1,np.int32)
    adj=np.zeros_like(deg)
    for ids,_,d,_,q,e in j.packets(s):
        z[:,ids]=j.join(d,q,e)
        deg[ids]=len(q)
        if len(q):adj[ids]=j.first(q)+1
    assert (deg>=0).all() and (deg<=18).all()
    return z,deg,adj

def direct(z,lev,select,stop,back=False,bits=None,hist=None):
    if not select.any():return
    seq=range(int(lev[select].max()),stop,-1) if back else range(int(lev[select].min()),stop)
    for m in seq:
        ids=np.flatnonzero(select&(lev==m))
        if not len(ids):continue
        d,q,e=j.unpack(z[:,ids],m)
        scan=q if back else e[:stop-m]
        for k,it in j.groups(j.first(scan)):
            if not back and k==len(scan):continue
            h=k+1
            g=m-h if back else m+h
            js=ids[it]
            op=j.pop_step if back else j.push
            z[:,js]=j.join(*op(d[:,it],q[:,it],e[:,it],h))
            lev[js]=g
            if bits is not None:bits[js]|=np.int64(1<<g)
            if hist is not None:hist[f'single_h{h}']+=len(js)

def threshold(z,levels,lo,hi,stats,witness,back,together=False):
    t=hi-lo
    use=np.ones(len(levels),bool)
    ids=np.flatnonzero(levels==(hi if back else lo))
    if len(ids) and 2<=t<=5 and hi<35:
        d,q,e=j.unpack(z[:,ids],hi if back else lo)
        if not back:
            ix,state=enter(d,q,e,t)
            if len(ix):
                parts=leave(state,t,stats,witness,together)
        else:
            yes,_=controls(d,q,t,True)
            ix=np.flatnonzero(yes)
            if len(ix):
                state=unleave(d[:,ix],q[:,ix],e[:,ix],t,together)
                parts=unenter(state,t,together)
        if len(ix):
            js=ids[ix]
            z[:,js]=j.join(*parts)
            levels[js]=lo if back else hi
            stats[f'{lo}_{hi}']+=len(js)
            use[js]=False
    direct(z,levels,use,lo if back else hi,back,hist=stats)

def binrank(raw):
    # Exact affine rank over GF(2); top four bits in each u16 are zero.
    piv={}
    a=int.from_bytes(raw[0].tobytes(),'little')
    for row in raw[1:]:
        v=int.from_bytes(row.tobytes(),'little')^a
        while v:
            i=v.bit_length()
            if i not in piv:
                piv[i]=v
                break
            v^=piv[i]
    return len(piv)

def digest(z):
    return hashlib.sha256(z).hexdigest()

def one_set(raw,key,witness=None):
    srcsha=digest(np.asarray(raw,dtype='<u2').tobytes())
    fs=[hashlib.sha256() for _ in range(3+len(PLAN))]
    group={k:hashlib.sha256() for k in ('weighted','historical','directed')}
    counts,undo,paths=Counter(),Counter(),Counter()
    for pos,s in j.pieces(raw,2048):
        before,m,g=recover_cut(s)
        z=before.copy()
        lev=m.copy()
        fs[0].update(j.canonical_bytes(z))
        ref,rl=z.copy(),lev.copy()
        all_ids=np.ones(len(m),bool)
        mask=np.left_shift(np.int64(1),m.astype(np.int64))
        for idx,(lo,hi) in enumerate(zip((18,)+PLAN,PLAN)):
            threshold(z,lev,lo,hi,counts,witness,False)
            # Single-step oracle for every intermediate word, including V.
            direct(ref,rl,all_ids,hi,bits=mask)
            eq(z,ref);eq(lev,rl)
            fs[3+idx].update(j.canonical_bytes(z))
        eq(j.degree_code(z),lev)
        fs[1].update(j.canonical_bytes(z))
        subset='directed' if key=='designed' else ('weighted' if pos<102400 else 'historical')
        assert subset!='weighted' or pos+len(m)<=102400
        group[subset].update(j.canonical_bytes(z))
        if subset=='weighted':
            a,c=np.unique((mask<<6)|g,return_counts=True)
            for w,l in zip(a,c):
                w=int(w)
                cuts=tuple(i for i in range(36) if (w>>(i+6))&1)
                paths[cuts,w&63]+=int(l)
        # Derive all labels and branch choices again from the output alone.
        lev=j.degree_code(z)
        for lo,hi in reversed(list(zip((18,)+PLAN,PLAN))):
            threshold(z,lev,lo,hi,undo,None,True)
        eq(z,before);eq(lev,m)
        fs[2].update(j.canonical_bytes(z))
        if not pos or (pos//2048)%16==15:print('checked',key,pos+len(m),flush=True)
    hh=[h.hexdigest() for h in fs]
    assert hh[0]==hh[2]==OLD[key]['frame_sha']
    assert hh[1]==hh[-1]==OLD[key]['final_DQ_sha']
    assert all(counts[k]==undo[k] for k in counts if k not in ('zero_u_nodes','zero_u_cases','extension_words_cleared'))
    return dict(cases=len(raw),source_sha256=srcsha,frame_sha=hh[0],final_DQ_sha=hh[1],inverse_frame_sha=hh[2],
        per_end_sha=dict(zip(PLAN,hh[3:])),subsets_final_DQ_sha={k:h.hexdigest() for k,h in group.items() if h.digest()!=hashlib.sha256().digest()},
        forward=dict(counts),return_route=dict(undo),oracle_mismatches=0,reverse_mismatches=0,
        extension_release_errors=0),paths

def chart_rank(sample):
    z=np.vstack(sample['raw'])
    assert z.shape==(2048,74)
    r=[binrank(z[:,:i]) for i in range(70,75)]
    assert r==[840,852,864,876,888]
    return dict(rows=len(z),sha256=j.sha(z),rank_bits_by_words=dict(zip(range(70,75),r)),
        fields='ahat[1:],scaled(bhat),di,primary_or_exception,T,extension; m18 t5 first 2048 eligible, little-endian uint16')

# Projection and control prices are deliberately separated from field tests.
def tri(a,b,c):
    L=2*(c-b)
    return j.tri(L,a)+j.tri(L,b)

def poly(l):
    return max(0,2*l-1)

def split_cost(a,b):
    t=b-a;p=t-1
    k=2*t-1;n=a-k
    assert 2<=t<=5 and b<35 and n>=t
    tiny=sum(2*i-1 for i in range(k,k+t))
    wash=poly(p-1)+2*poly(p)+poly(p+1)+2*p
    return dict(small_rows=tiny,both_high_rows=4*n,extension=2*p,second_border=poly(p),release=wash)

def edge(a,b,mode):
    t=b-a
    regular=sum(2*i-1 for i in range(a,b))
    short=sum(tri(i,i+1,b) for i in range(a,b))
    long=tri(a,b,35)
    if mode=='old' or t==1:
        return regular+short+long
    assert b<35 and 2<=t<=5
    h=split_cost(a,b)
    if mode=='open':h['release']=h['second_border']=0
    if mode=='norinse':h['release']=0
    ret=sum(h.values())+short+long
    if mode=='carry':
        # u is supplied. deg floor(AH/z^(2t))<b permits b evaluations.
        ret+=b
    return ret

def summary(count,q=889):
    T=84*count
    return dict(products_each=count,Q_hypothesis=q,forward_T=42*count,return_T=42*count,
        replacement_T=T,whole_B=j.whole3(T,q),margin300_T=j.budget3(q,300)-T,margin290_T=j.budget3(q,290)-T)

def census():
    # Exhaust all compositions with lengths <=5 and a final non-fused unit.
    modes=('open','norinse','closed','carry')
    rows={};totals=Counter()
    def dynamic(mode):
        dist={18:(51,(),1,1)}
        for b in range(19,36):
            opts=[]
            for a in range(max(18,b-(1 if b==35 else 5)),b):
                w,plan,count,allcount=dist[a]
                opts.append((w+edge(a,b,mode),plan+(b,),count,allcount))
            cost,plan=min((v[0],v[1]) for v in opts)
            dist[b]=(cost,plan,sum(v[2] for v in opts if v[0]==cost),sum(v[3] for v in opts))
        w,plan,wins,n=dist[35]
        return dict(**summary(w),cuts=plan,cooptimal=wins,partitions=n)
    for a,b in zip((18,)+PLAN,PLAN):
        dct=split_cost(a,b) if b-a>1 else dict(single_row=2*a-1)
        dct.update(internal_tail=sum(tri(i,i+1,b) for i in range(a,b)),long_tail=tri(a,b,35))
        assert sum(dct.values())==edge(a,b,'closed')
        rows[f'{a}_{b}']=dict(terms=dct,old_each=edge(a,b,'old'),closed_each=sum(dct.values()))
        totals.update(dct)
    def fixed(mode):
        return 51+sum(edge(a,b,mode) for a,b in zip((18,)+PLAN,PLAN))
    assert fixed('old')==1217 and fixed('closed')==sum(totals.values())+51
    oldpair=51+sum(edge(a,min(a+2,35),'old') for a in range(18,35,2))
    assert oldpair==1370
    assert BREF['full_normal_optimum']['profile_averaged_T']==84*fixed('old')
    search={k:dynamic(k) for k in modes}
    width={}
    for mode in ('closed','open'):
        w=search[mode]['products_each']
        q=min(range(889,1151),key=lambda q:j.whole3(84*w,q))
        width[mode]=dict(best=summary(w,q),with_43_scratch_and_4_words=summary(w,931))
    return dict(astra_join=summary(oldpair),old_blocks=summary(fixed('old')),
        tested_plan={mode:summary(fixed(mode)) for mode in modes},blocks=rows,
        optimized=search,widths_889_to_1150=width)

def priced_path(P,g):
    if len(P)==1:return Counter()
    d=Counter()
    g0=g
    d['scales']=P[0]-g+P[-1]-(P[-1]-P[-2])
    for a,b in zip(P,P[1:]):
        d['old_rows']+=2*a-g
        g=b-a
    # Pair consecutive h=1 steps at even indices only.
    i=0
    while i<len(P)-1:
        a,b=P[i:i+2]
        if i+2<len(P) and a>=18 and a%2==0 and P[i+2]==a+2:
            b=P[i+2];i+=1
            d['paired_transfer']+=2
        d['paired_transfer']+=tri(a,b,35)
        i+=1
    # Old threshold comparison and our exact fallback policy.
    for lo,hi in zip((18,)+PLAN,PLAN):
        where=max(i for i,v in enumerate(P) if v<=lo)
        steps=[x for x in P if lo<x<=hi]
        if not steps:continue
        a=P[where]
        prev=g0 if not where else a-P[where-1]
        fuse=(hi<35 and hi-lo>1 and prev==1 and a==lo and len(steps)==hi-lo)
        initial=a
        for b in steps:
            d['old_block_transfer']+=tri(a,b,hi)
            if not fuse:
                d['fallback_rows']+=2*a-prev
                d['fallback_transfer']+=tri(a,b,35)
                d['fallback_steps']+=1
                if b-a!=1:d['fallback_nonunit']+=1
            prev=b-a;a=b
        if hi<35:d['old_block_transfer']+=tri(initial,a,35)
        if fuse:
            d['fused_open']+=edge(lo,hi,'open')
            d['fused_closed']+=edge(lo,hi,'closed')
            d['fused_steps']+=hi-lo
    return d

def profiles(paths):
    den=sum(paths.values());assert den==102400
    fees=Counter()
    for (P,g),c in paths.items():
        for k,w in priced_path(P,g).items():fees[k]+=w*c
    base=fees['old_rows']+fees['scales']
    pairs=base+fees['paired_transfer']
    blocks=base+fees['old_block_transfer']
    new=fees['scales']+fees['fallback_rows']+fees['fallback_transfer']
    assert pairs*84/den==PAIR['paired_T']
    assert blocks*84/den==BREF['table']['schedules'][4]['profile_averaged_T']
    assert fees['old_rows']==PAIR['products_per_direction_sum']['high']
    return dict(classes=len(paths),cases=den,counts=dict(fees),astra_join=summary(pairs/den),
        old_blocks=summary(blocks/den),open=summary((new+fees['fused_open'])/den),closed=summary((new+fees['fused_closed'])/den))

def save(name,data):
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def twin_price():
    """Four versions of the same conditional price, no physical gate credit."""
    def parts(a,b):
        t=b-a
        if t==1:return dict(row=2*a-1,whole_tail=tri(a,b,35))
        plain=split_cost(a,b)
        return dict(small=plain['small_rows'],large=plain['both_high_rows'],extra=2*(t-1),
            high_prefix=t*(t-1),both_corrections=(t-1)**2,
            inside=sum(tri(i,i+1,b) for i in range(a,b)),whole_tail=tri(a,b,35))
    def solve(version,limit=5):
        prices={18:(51,(),1,1)}
        for b in range(19,36):
            options=[]
            for a in range(max(18,b-(1 if b==35 else limit)),b):
                price,ends,count,allcount=prices[a]
                bucket=parts(a,b)
                price+=sum(bucket.values())
                if b-a>1:
                    if version in ('carry','carry_and_clear'):price+=b
                    if version in ('clear','carry_and_clear'):
                        price+=bucket['high_prefix']+bucket['both_corrections']
                options.append((price,ends+(b,),count,allcount))
            win,schedule=min((r[0],r[1]) for r in options)
            prices[b]=(win,schedule,sum(k for a,_,k,_ in options if a==win),sum(l for _,_,_,l in options))
        price,cuts,co,total=prices[35]
        return dict(**summary(price),cuts=cuts,partitions=total,cooptimal=co)
    results={name:solve(name) for name in ('shared','carry','clear','carry_and_clear')}
    best=results['shared']
    cuts=best['cuts']
    assert cuts==(22,26,30,34,35)
    tables={}
    for key,plan in (('anchor',PLAN),('winner',cuts)):
        ledger={f'{a}_{b}':parts(a,b) for a,b in zip((18,)+plan,plan)}
        n=51+sum(sum(d.values()) for d in ledger.values())
        old=51+sum(edge(a,b,'old') for a,b in zip((18,)+plan,plan))
        tables[key]=dict(cuts=plan,terms=ledger,edges=51,shared=summary(n),old_same_cuts=summary(old))
    assert best['products_each']==tables['winner']['shared']['products_each']
    count=best['products_each']
    grid=[summary(count,q) for q in range(889,1151)]
    # If t is capped further, the number of active extension words changes.
    caps={}
    for t in range(1,6):
        opt=solve('shared',t)
        extent=max(b-a-1 for a,b in zip((18,)+opt['cuts'],opt['cuts']))
        width=max(889,840+12*extent+43)
        caps[t]=dict(**opt,incl_43_disjoint=summary(opt['products_each'],width))
    return dict(screens=results,plans=tables,by_max_t=caps,best_width=min(grid,key=lambda r:r['whole_B']),
        widths_below_300=[row['Q_hypothesis'] for row in grid if row['whole_B']<300],
        at_919=summary(count,919),reference_budget_at_889_T=[j.budget3(889,w) for w in (300,290)],
        model='shared charges the short inverse staircase and both carries once. clear adds a second copy of this arithmetic. carry adds one b-point AH per nontrivial block. No physical width claimed.')

def twin_test(raw,plan,want_rank=False):
    """Independent extra replay. The complete fixture test above uses release()."""
    fwd,rev=Counter(),Counter()
    witness=dict(raw=[],left=2048,t=4) if want_rank else None
    stamps=[hashlib.sha256() for _ in range(3)]
    for _,s in j.pieces(raw,2048):
        before,m,_=recover_cut(s)
        z=before.copy();lev=m.copy();ref=z.copy();rl=lev.copy()
        for lo,hi in zip((18,)+plan,plan):
            threshold(z,lev,lo,hi,fwd,witness,False,True)
            direct(ref,rl,np.ones(len(rl),bool),hi)
            eq(z,ref);eq(lev,rl)
        back=z.copy();deg=j.degree_code(back)
        for lo,hi in reversed(list(zip((18,)+plan,plan))):
            threshold(back,deg,lo,hi,rev,None,True,True)
        eq(deg,m);eq(back,before)
        for hd,x in zip(stamps,(before,z,back)):hd.update(j.canonical_bytes(x))
    output=dict(cases=len(raw),source_sha256=digest(raw.astype('<u2').tobytes()),cuts=plan,
        frame_sha=stamps[0].hexdigest(),final_DQ_sha=stamps[1].hexdigest(),inverse_frame_sha=stamps[2].hexdigest(),
        forward=dict(fwd),return_route=dict(rev),mismatches=0)
    if want_rank:
        W=np.vstack(witness['raw'])
        assert W.shape==(2048,73)
        ranks=[binrank(W[:,:k]) for k in range(70,74)]
        assert ranks==[840,852,864,876]
        output['affine_witness']=dict(rows=len(W),rank_bits_by_words=dict(zip(range(70,74),ranks)),sha256=j.sha(W))
    return output

def supplement(receipt,handoff):
    facts,p=receipt['VERIFIED'],receipt['PROJECTED']
    src=j.source();extra=j.extras()
    r=twin_price()
    picked=np.vstack((src[:98304:16],src[100352:]))
    assert len(picked)==8192+14
    best=r['screens']['shared']['cuts']
    twin=dict(scope='Extra word test of the common recurrence. Weighted indices 0:98304:16 and 100352:102400, then all historical, separately all directed.',
        winner_local=twin_test(picked,best,True),winner_directed=twin_test(extra,best),
        anchor_history=twin_test(src[-14:],PLAN),anchor_directed=twin_test(extra,PLAN))
    assert twin['winner_directed']['final_DQ_sha']==twin['anchor_directed']['final_DQ_sha']==facts['designed']['final_DQ_sha']
    assert twin['anchor_history']['final_DQ_sha']==facts['local']['subsets_final_DQ_sha']['historical']
    # The per-activation change is independent of the data. Use the actual
    # aggregate for the 102400, removing historical activations first.
    C=Counter(facts['local']['forward'])-Counter(twin['anchor_history']['forward'])
    delta=0
    for a,b in zip((18,)+PLAN,PLAN):
        k=f'{a}_{b}'
        delta+=C[k]*(edge(a,b,'closed')-sum(r['plans']['anchor']['terms'][k].values()))
    r['anchor_conditional_weighted']=summary(p['conditional_weighted']['closed']['products_each']-delta/102400)
    r['anchor_weighted_products_removed_per_sense_sum']=delta
    facts['shared_border_extra']=twin
    p['shared_border']=r
    handoff['verified']['shared_border_sample']=dict(weighted=8192,historical=14,directed=664,
        errors=0,rank=twin['winner_local']['affine_witness'])
    handoff['projected']['shared_border']=r['screens']
    handoff['projected']['extension_plus_43']=r['at_919']
    print('shared border screen',r['screens'],r['widths_below_300'],r['at_919'],flush=True)
    print('shared border supplement',twin['winner_local'],flush=True)
    save('receipt.json',receipt)
    save('handoff.json',handoff)

def main():
    book=census()
    print('full normal screen',book['tested_plan']['closed'],book['optimized'],flush=True)
    witness=dict(raw=[],left=2048)
    directed,_=one_set(j.extras(),'designed')
    src=j.source()
    local,hist=one_set(src,'local',witness)
    bench=profiles(hist)
    rank=chart_rank(witness)
    assert local['source_sha256']==OLD['source_hash']
    print('conditional profiles',bench,flush=True)
    print('ranks',rank,'cohorts',local['forward'],directed['forward'],flush=True)
    scope='Fixed DQI RS [4095,4025,71], word identities. CRT on full ordinary blocks. Other paths use exact scalar steps. Classical labels only.'
    facts=dict(scope=scope,schedule=PLAN,weighted=102400,historical=14,directed=664,
        local=local,designed=directed,anchor=rank,canonical_layout='cases first, interleaved D[1:],Q, then E, little-endian uint16',
        frame_words=70,simultaneous_extension_words_max=4,full_F_formed=False,gate_prototype=False)
    missing=['coherent cut, switches, alignment, zero-pivot routing and uncomputation',
        'matrix controls and reciprocal generation, restoration of short operands, nonlinear scratch',
        'carry and many header terms, in-place realization of evaluation and rank tariffs, all signs',
        'complete path price, final Q to N, integration with the existing solver']
    proj=dict(full_normal=book,conditional_weighted=bench,assumed_T_per_product_per_sense=42,
        fixed_T_at_889=94896+j.S3+j.COST,certified_reference_B=306.231705418,
        conventions='open grants second border and erasure. norinse includes second border. closed includes both and extension erasure, carry adds a separate block carry proxy. None is a gate quote.',
        peak_Q=None,forward_T=None,return_T=None,HMR=None,new_score=None,missing=missing,net_saving=None,build=False)
    receipt=dict(VERIFIED=facts,PROJECTED=proj)
    handoff=dict(track='astra_blocks',input='normalized D[1:],Q,E at last cut m<=18, classical m',
        output='normalized parent D[1:],Q and zero residual, interleaved to 70 words',
        compatible_with='joint.join, joint.push, joint.pop_step, degree_code. Same interface before and after each threshold.',
        forward_T=None,return_T=None,peak_Q=None,HMR=None,scope=scope,
        verified=dict(cases=103078,frame_words=70,extension_words=4,errors=0,anchor=rank,
            local_final=local['final_DQ_sha'],directed_final=directed['final_DQ_sha']),
        projected=dict(normal_tested=book['tested_plan']['closed'],normal_min=book['optimized']['closed'],
            weighted_conditional=bench['closed'],net_saving=None,build=False),
        missing=missing,net_saving=None,build=False)
    supplement(receipt,handoff)

if __name__=='__main__':main()
