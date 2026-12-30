# SPDX-License-Identifier: Apache-2.0
"""Local H/X trees for the fixed 35-degree DQI instance. No circuit emission."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import six as j
import numpy as np
from functools import lru_cache as memo0
from collections import Counter
import json, hashlib
memo=memo0(None)
N=35
SINGLE=85110-2*17*213
EDGE=6084
FIXED=SINGLE+EDGE
CAP=j.room6(290)
assert FIXED==83952 and abs(CAP-175134.459)<.001

@memo
def conv(a,b,n,step=1):
    """Price a cut product P[:a]*Q[:b](z^step) mod z^n."""
    a=min(a,n); b=min(b,(n+step-1)//step)
    if a<=0 or b<=0:return 0
    direct=sum(min(a,n-step*h) for h in range(b))
    return min(direct,a+step*(b-1)) # full interpolation or just the necessary pairs

@memo
def cross(d,l,r):
    # l known words to r following words with kernel support 1..d.
    return min(l+r-1,sum(max(0,min(r,d-h)) for h in range(l)))

@memo
def series(d,n):
    # Divide by a polynomial with constant 1 and degree d, truncating to n.
    if n<=1 or not d:return 0
    return min(series(d,l)+series(d,n-l)+cross(d,l,n-l) for l in range(1,n))

@memo
def series_floor(d,n):
    if n<=1 or not d:return 0
    return min(d,n-1)+min(series_floor(d,l)+series_floor(d,n-l) for l in range(1,n))

@memo
def inverse_cost(d,n):
    # U=1/A=A*U(z)^2. The upper half uses only lower-index U words.
    if n<=1:return 0
    best=10**9
    for h in range((n+1)//2,n):
        c=inverse_cost(d,h)
        for e in range(2):
            out=range(h+(e-h)%2,n,2)
            if out:c+=min((n+1)//2+len(out)-1,
                sum(max(0,z//2-(max(0,z-d)+1)//2+1) for z in out))
        best=min(best,c)
    return best

@memo
def solve_cost(deg,n,numer,parities,bound=False):
    # Ordinary division or normalize the denominator once.
    deg=min(deg,n-1)
    direct=parities*series(deg,n)+min(parities*n,deg+numer)
    if bound:direct=parities*series_floor(deg,n)
    # In H, n=t+r, numer=2t. In X, n=2(t+r), numer=t.
    span=n-1 if parities==2 else (n-numer-1 if numer>1 else 0)
    return min(direct,(n-1 if bound else inverse_cost(deg,n))+parities*span)

@memo
def reverse_cost(k,count,p):
    # Need F,V from count reversed unit steps and p low words of D,Q.
    peels=0; row=0; acc=0
    for g in range(count):
        m=k-g
        assert m>=2
        n=min(m-1,p+2*(count-g-1))
        # f0=a0/b0, f1=(a1+f0 b1)/b0. Inverses granted.
        peels+=3
        # q_0,...,q_(n-1); factor b starts at 1 because f has degree 1.
        # n+1 possible b terms. Interpolate or pay only active pairs.
        if n:row+=min(n+2,m,2*n-int(n==m-1))
        if g:acc+=g+2
    return peels,row,acc

@memo
def post(k,r,reuse=False):
    n=2*r-2
    return (0 if k==1 or reuse else conv(k+1,k,n))+conv(min(n,2*k),r-1,n,2)

@memo
def feedback(i,v):
    # D Q X^2, upper v pairs need correction. Direct triangular feedback.
    if not i or v<=0:return 0
    p=2*v
    return (0 if i==1 else conv(i+1,i,p))+sum(min(p-2*h,2*i) for h in range(v))

@memo
def fused(i,r):
    if i==0:return 84*r
    if r==1:return 213
    # R_j = t A_j + A_0 [BT]_(j-2) + t [Q(R^2+1)]_(j-2).
    scale_B=min(i,r-2)
    scale_Q=0 if i==1 else max(0,min(i,r-3))
    tail=conv(i+1,r-1,r-1)
    lag=sum(min(i,r-2*h-1) for h in range(1,(r-2)//2+1))
    return 213+42*(2*(r-1)+min(i,r-1)+scale_B+scale_Q+tail+lag)

@memo
def quote(i,k,b,src,dst,mode):
    # Ordinary full traversal only. Returns T/sense tariff components.
    t=k-i;r=b-k; L=t+r
    options=[]
    if (src=='H' or not i) and t==1 and (dst=='H' or r==1):
        options.append(('R',0,0,0,0,0,0,0,0,fused(i,r)))
    if src=='X' and i and t==r==1:
        options.append(('pairX',0,0,0,0,0,0,0,0,435))
    if src=='H' and i:
        v=max(0,r-t-1)
        p=2*v
        inv,row,acc=reverse_cost(k,t,p)
        # Entire F,V then product, solve in the two parities.
        options.append(('H',inv,row,acc,2*t if t>1 else 0,solve_cost(k,L,2*t,2),feedback(i,v),
                        post(k,r) if dst=='H' else 0,t,0))
    else:
        p=2*L if i else 0
        # Following t-1 steps we need D (formerly the second row).
        inv,row,acc=reverse_cost(k,t-1,p)
        den=conv(k+1,i+1,2*L) if i else 0
        options.append(('X',inv,row,acc,den,solve_cost(k+i,2*L,t,1),0,
                        post(k,r,t==1) if dst=='H' else 0,t-1,0))
        if i==0: # F=A, parity version also permitted
            options.append(('H0',inv,row,acc,2*t if t>1 else 0,solve_cost(k,L,2*t,2),0,
                            post(k,r) if dst=='H' else 0,t-1,0))
    def total(q):
        name,inv,row,acc,den,div,lag,after,g,add=q
        if mode in ('rank','omit_acc','omit_rows'):
            if name=='R':
                return 84*r if i==0 else 213+42*(3*(r-1))
            if name=='pairX':return 435
            h=name=='H'
            p=2*max(0,r-t-1) if h else (2*L if i else 0)
            row=sum(min(k-jj-1,p+2*(g-jj-1)) for jj in range(g))
            if name=='X':
                den=min(k+i+1,2*L) if i else 0
                div=solve_cost(k+i,2*L,t,1,True)
            else:
                den=2*t if t>1 else 0
                div=solve_cost(k,L,2*t,2,True)
            lag=0
            have=k==1 or (t==1 and name=='X')
            after=((0 if have else min(2*k,2*r-2))+2*r-2) if dst=='H' else 0
            inv=0
            if mode=='omit_rows':row=0
            if mode=='omit_acc':acc=0
        if mode=='no_post':lag=after=0
        if mode=='free_history':inv=row=acc=0
        return 42*(inv+row+acc+den+div+lag+after)+add
    return tuple((total(q),q) for q in options)

def optimize(n=35,h_only=False,limit=35,metric='price',lock=0,mode='full'):
    @memo
    def rec(i,b,src):
        if b-i==1:return 0,0,0,0,()
        best=None
        for k in range(i+1,b):
            if i==0 and b>lock and k<lock:continue
            for dst in ('H',) if h_only or b==k+1 else ('H','X'):
                candidates=quote(i,k,b,src,dst,mode)
                if limit<35:candidates=[v for v in candidates if v[1][-2]<=limit]
                if not candidates:continue
                if metric=='history':price,q=min(candidates,key=lambda v:(v[1][-2],v[0]))
                else:price,q=min(candidates,key=lambda v:(v[0],v[1][-2]))
                peels=q[-2]
                l=rec(i,k,src);r=rec(k,b,dst)
                if l is None or r is None:continue
                cost=l[0]+r[0]+price
                history=l[1]+r[1]+peels
                depth=max(l[2],r[2],peels)
                widths=l[3]+r[3]+b-k
                key={'price':(cost,history,depth,widths),'history':(history,cost,depth,widths),
                     'windows':(widths,cost,history,depth)}[metric]
                if best is None or key<best[0]:
                    best=key,(cost,history,depth,widths,l[4]+((i,k,b,src,dst,price,q),)+r[4])
        return best[1] if best else None
    best=rec(0,n,'H')
    rec.cache_clear()
    return best


def groups(a):
    for p in np.unique(a):
        yield int(p),np.flatnonzero(a==p)

def scale_square(x):
    y=j.blank(2*len(x)-1,x.shape[1])
    y[::2]=j.sq(x)
    return y

def pad(x,n):
    if len(x)>=n:return x[:n]
    y=j.blank(n,x.shape[1]); y[:len(x)]=x
    return y

def prod_low(u,v,n):
    if n==0 or len(u)==0 or len(v)==0:return j.blank(n,u.shape[1])
    return pad(j.prod(u[:n],v[:n]),n)

def step_back(a,b,h):
    d=b[h-1:]
    f=j.ag.solve(a[:h+1],d,h+1)
    w=a^j.prod(f,d)
    assert not w[:h+1].any()
    return d,w[h+1:],f

def local_R(a,d,q,xy,T,back):
    # At the pivot only. T=H_i[2:2+2r]. Avoid a historical read.
    r=len(T)//2
    z=T.copy()
    if not len(q):
        for h in (range(1,r+1) if back else range(r,0,-1)):
            inp=xy[1] if h==1 else z[h-2]
            z[2*h-2:2*h]^=j.mul(a,j.sq(inp))
        return z
    u=j.I[a[0]]
    R=j.blank(r+1,T.shape[1]);R[0]=1
    R[1]=j.mul(u,a[1])
    B=j.mul(a[0],d[:r-1])
    Q=j.mul(u,q[:max(0,r-3)])
    for h in range(1,r+1):
        if h>=2:
            if h<len(a):R[h]=j.mul(u,a[h])
            n=min(h-1,len(B))
            R[h]^=np.bitwise_xor.reduce(j.mul(B[:n],z[h-2::-1][:n]),axis=0)
            for w in range(1,(h-2)//2+1):
                ix=h-2-2*w
                if ix<len(Q):R[h]^=j.mul(Q[ix],j.sq(R[w]))
        if back:z[2*h-2:2*h]^=j.mul(xy,j.sq(R[h]))
    if not back:
        z[::2]^=j.mul(xy[0],j.sq(R[1:]))
        z[1::2]^=j.mul(xy[1],j.sq(R[1:]))
    return z

def leaf(z,lev,v,k,entry,back,stats):
    # v and stats are used for independent forward comparisons only.
    block=entry and entry[6][0]=='R'
    if back:
        sel=np.flatnonzero(lev==k)
        if not len(sel):return
        a,b,_=j.ag.decode(z[:2*k+1,sel],k)
        stream=((k-1-g,sel[s]) for g,s in groups(j.first(b)))
    else:
        stream=groups(lev.copy())
    for i,ix in stream:
        if i<0:continue
        h=k-i
        assert h>=1
        if back:
            a,b,_=j.ag.decode(z[:2*k+1,ix],k)
            d,q,f=step_back(a,b,h)
            xy=j.sh(j.inv_series(prod_low(d,a,h+1),h+1),h-1)
        else:
            d,q,xy=j.ag.decode(z[:2*k+1,ix],i)
            assert not xy[:h-1].any()
            keep=np.flatnonzero(xy[h-1]!=0)
            if not len(keep):continue
            if len(keep)!=len(ix):
                d,q,xy=d[:,keep],q[:,keep],xy[:,keep]
                ix=ix[keep]
            den=prod_low(scale_square(d),xy[h-1:],h+1)
            f=j.inv_series(den,h+1)
            a=j.prod(f,d)
            if i:a[h+1:]^=q
            b=j.sh(d,h-1)
            ok=v['level'][ix]>=k
            if ok.any():
                assert h==1
                j.eq(v['f'][k-1][:,ix[ok]],f[:,ok])
            stats['verified_f']+=int(ok.sum())
            stats['unit' if h==1 else 'jump']+=len(ix)
        if block and h==1:
            win=slice(2*k+1,2*entry[2]+1)
            z[win,ix]=local_R(a,d,q,xy,z[win,ix],back)
            if not back:stats['fused']+=len(ix)
        z[:2*k+1,ix]=j.ag.encode(d,q,xy) if back else j.ag.encode(a,b,a[:0])
        lev[ix]=i if back else k

def short_rows(A,B,i,k,b):
    # k actual, no waiting or crossing jumps. Only prefix reads, no tape.
    t=k-i
    p=2*max(0,b-k-t-1) if i else 0
    count=t if i else t-1
    w=p+2*count
    a=A[:w];d=B[:w]
    F=j.homogeneous(A.shape[1]);V=F[:0]
    ok=np.ones(A.shape[1],dtype=bool)
    for g in range(count):
        if not d[0].all():
            ok&=d[0]!=0
            # Dummy arithmetic only on lanes deferred to the jump routine.
            d=d.copy();d[0,~ok]=1
        f=j.ag.solve(a[:2],d[:2],2)
        nxt=j.prod(F,f)
        if len(V):nxt[2:]^=V
        F,V=nxt,F
        w-=2
        n=min(k-g-1,w)
        q=a[2:2+n].copy()
        if n:
            q^=j.mul(f[1],d[1:1+n])
            m=min(n,len(d)-2)
            if m:q[:m]^=j.mul(f[0],d[2:2+m])
        a,d=d[:w],q
    if i:return ok,(a,d,F,V)
    return ok,(j.homogeneous(A.shape[1]),A[:0],A,F)

def pieces_live(A,B,i,k,b,s):
    # Fall back to the full live pair for a jump or unfinished left node.
    ix=np.arange(A.shape[1])
    if not s:
        ok,out=short_rows(A,B,i,k,b)
        if ok.all():
            yield ix,i,*out,True
            return
        if ok.any():yield ix[ok],i,*(x[:,ok] for x in out),True
        ix=ix[~ok];A=A[:,~ok];B=B[:,~ok]
    one=j.homogeneous(len(ix))
    stack=[(ix,A,B,one,one[:0])]
    while stack:
        ids,a,d,F,V=stack.pop()
        if len(d)<=i:
            yield ids,len(d),a,d,F,V,False
            continue
        for g,sub in groups(j.first(d)):
            h=g+1
            prev,q,f=step_back(a[:,sub],d[:,sub],h)
            u=j.prod(F[:,sub],f)
            if len(V):u[h+1:]^=V[:,sub]
            stack.append((ids[sub],prev,q,u,j.sh(F[:,sub],g)))

def tri(X,P,shift,invert):
    # X -> X + z^shift P X^2, or its triangular inverse.
    if len(X)<=shift or not len(P):return X
    y=X.copy()
    src=y if invert else X
    for g in range((len(X)-shift+1)//2):
        at=shift+2*g
        n=min(len(P),len(X)-at)
        y[at:at+n]^=j.mul(P[:n],j.sq(src[g]))
    return y

def join(z,lev,entry,back,stats):
    i,k,b,source,target,_,q=entry
    assert source==target=='H'
    for m,ix in groups(lev):
        if m<0:continue
        if m<=i:
            if not back:stats['join_bypass']+=len(ix)
            continue
        if q[0]=='R':
            assert m==k
            _,B,_=j.ag.decode(z[:2*k+1,ix],m)
            ix=ix[B[0]==0]
            if not len(ix):continue
        A,B,R=j.ag.decode(z[:2*k+1,ix],m)
        s=2*(k-m);n=2*(b-k)
        assert len(R)==s and not R[:s//2].any()
        for sel,l,D,Q,F,V,short in pieces_live(A,B,i,m,b,s):
            cols=ix[sel];a=A[:,sel];d=B[:,sel]
            t=m-l
            assert len(F)==t+1 and len(V)==t
            start=2*t+s
            # Reference arithmetic for the reciprocal and product coefficients.
            # The tariff separately optimizes how to compute these coefficients.
            J=t+(s+n)//2
            U=j.inv_series(a[:J],J)
            offset=j.prod(j.prod(F,V),scale_square(U))[start:start+n]
            assert len(offset)==n
            ab=prod_low(a,d,n+s-2)
            delay=2*t+2
            p=max(0,n+s-delay)
            dq=prod_low(D,Q,p)
            Y=z[2*m+1:2*b+1,cols].copy()
            if back:
                X=tri(Y,ab,2,True)
                Y=tri(X,dq,delay,False)
                Y[s:]^=offset
            else:
                Y[s:]^=offset
                X=tri(Y,dq,delay,True)
                Y=tri(X,ab,2,False)
                stats['block']+=len(sel)
                stats['regular_slice' if short else 'full_live_fallback']+=len(sel)
                if s:stats['waiting']+=len(sel)
                if l<i:stats['cross']+=len(sel)
                if len(Q) and p:
                    stats['feedback']+=len(sel)
                    stats['feedback_nonzero']+=int(np.sum((X!=np.vstack((R[:,sel],z[2*k+1:2*b+1,cols]^offset))).any(axis=0)))
            assert not s or np.array_equal(Y[:s],R[:,sel])
            z[2*k+1:2*b+1,cols]=Y[s:]

def tabulate(answer):
    plan={x[1]:x for x in answer[-1]}
    assert sorted(plan)==list(range(1,35))
    assert all(x[3]==x[4]=='H' for x in plan.values())
    return plan

def run_portion(z,lev,plan,lo,hi,back,stats=None,v=None):
    for k in (range(hi,lo-1,-1) if back else range(lo,hi+1)):
        entry=plan.get(k)
        if back and entry:join(z,lev,entry,True,None)
        leaf(z,lev,v,k,entry,back,stats)
        if not back and entry:join(z,lev,entry,False,stats)

def check_one(v,plans,counts,hs):
    n=len(v['level'])
    raw=np.vstack((j.homogeneous(n),v['S']))
    inp=np.hstack((raw,raw))
    initial=np.zeros(2*n,dtype=np.int32);initial[n:]=-1
    # Compare both independently computed prefixes at their common degree-14 cut.
    first=None
    for key,plan in plans.items():
        z=inp.copy();lev=initial.copy()
        run_portion(z,lev,plan,1,13,False,counts[key],v)
        j.eq(z[:,n:],raw)
        if first is None:first=z,lev
        else:j.eq(z,first[0]);j.eq(lev,first[1])
    assert all(plans['best'][k]==plans['locked'][k] for k in range(14,35))
    run_portion(z,lev,plan,14,35,False,counts['shared'],v)
    j.eq(z[:,n:],raw)
    final=j.ag.unscale(z[:,:n])
    # Separate empirical checks of the terminal scaling convention.
    for name,want in [('scale',z[0,:n]),('scale_inv',j.I[z[0,:n]])]:
        counts['shared'][name+'_different']+=int((final[0]!=want).sum())
        for h,block in [('D',slice(1,None,2)),('Q',slice(2,None,2))]:
            counts['shared'][h+'_'+name+'_different']+=int((final[block]!=j.mul(z[block,:n],want)).sum())
    degree=j.degree_code(final[1:])
    j.eq(lev[:n],degree)
    # Recreate from terminal words alone, including retained scale. No v, f, old S.
    z=np.hstack((j.ag.unscale(final,True),z[:,n:]))
    lev=np.hstack((degree,initial[n:]))
    for h,t in zip(hs,(v['S'],final[1:],final)):
        h.update(j.canonical_bytes(t))
    counts['shared']['cases']+=n
    counts['shared']['full_degree']+=int(np.sum(degree==35))
    counts['shared']['no_jump']+=int(np.sum(v['level']==degree))
    counts['shared']['expected_f']+=int(v['level'].sum())
    run_portion(z,lev,plan,14,35,True)
    j.eq(z[:,n:],raw)
    for key,plan in plans.items():
        a=z.copy();b=lev.copy()
        run_portion(a,b,plan,1,13,True)
        j.eq(a,inp);j.eq(b,initial)

def replay(plans):
    old=j.rec5('raw35')['VERIFIED']['cohorts']
    out={}
    for cohort in ('historical','directed','weighted'):
        hs=[hashlib.sha256() for _ in range(3)]
        counts={k:Counter() for k in ('best','locked','shared')}
        for start,v in j.batches6(cohort,size=8192):
            check_one(v,plans,counts,hs)
        names=('input','final_DQ_sha','gauge_normal')
        hashes={k:h.hexdigest() for k,h in zip(names,hs)}
        print('VERIFIED',cohort,counts['shared']['cases'],hashes['final_DQ_sha'],flush=True)
        for key,d in hashes.items():assert d==old[cohort][key],(cohort,key,d)
        for tag in plans:
            c=counts[tag]+counts['shared']
            assert c['expected_f']==c['verified_f']
            assert c['fused']+c['block']+c['join_bypass']==34*c['cases']
        assert counts['shared']['cases']==old[cohort]['rows']
        scale={k:v for k,v in counts['shared'].items() if k.endswith('_different')}
        out[cohort]={'hashes':hashes,'terminal_scale_check':scale,**{tag:{k:v for k,v in (counts[tag]+counts['shared']).items() if k not in scale} for tag in plans}}
    return out

def compact(a):
    return dict(model_each=a[0],recovered_multipliers=a[1],
                max_at_one_join=a[2],sum_right_pairs=a[3])

def description(a):
    seq=[(i,k,b,src,dst,q[0],p,q[8]) for i,k,b,src,dst,p,q in a[-1]]
    assert [x[1] for x in seq]==list(range(1,35))
    assert sum(x[-2] for x in seq)==a[0]
    return dict(**compact(a),nodes=seq)

def terms(a):
    dep=['quotient','previous_row','continuant','numerator_or_denominator',
         'series_and_projection','old_quadratic','new_quadratic']
    vals={k:42*sum(x[-1][idx] for x in a[-1]) for idx,k in enumerate(dep,1)}
    vals['fused_or_Xpair']=sum(x[-1][-1] for x in a[-1])
    assert sum(vals.values())==a[0]
    return vals

def scenario(front):
    return dict(front_T_model=front,room_before_290=CAP-front,
                score_B_under_external_assumptions=j.score6(front))

def main():
    best=optimize(h_only=True)
    locked=optimize(h_only=True,lock=7)
    plans={k:tabulate(a) for k,a in [('best',best),('locked',locked)]}
    x=optimize()
    print('H',best[:4],'H7',locked[:4],'H or X',x[:4],flush=True)
    # Measured row-only terms from council 05; no gate experiment here.
    base5=4281-(168+1473+2*213)
    base7=base5+1485-213
    c5=optimize(5,True)[0]
    c7=optimize(7,True)[0]
    p5=base5+c5;p7=base7+c7
    assert (base5,base7,p5,p7)==(2214,3486,3735,7029)
    assert sum(w[5] for w in locked[4] if w[1]<7)==c7
    old_sites=list(range(7,34,2))
    ports=sum(84*(k+5)+222 for k in old_sites)
    proxy=sum(24*(k-1) for k in old_sites)
    assert (2*ports,2*proxy)==(65016,12768)
    assert FIXED+2*(9927-base7+14*213)==102798
    old=102798+2*(ports+proxy)
    assert old==180582
    after=locked[0]-c7-14*213
    reprice=old-2*4161+2*(p7-4281-1485)-2*(ports+proxy)+2*after
    assert reprice==FIXED+2*locked[0]
    cost=dict(
        fixed_single_rows_both=SINGLE,outer_edges_assumed_both=EDGE,
        all_window_room_each_exclusive=(CAP-FIXED)/2,
        previous=dict(verified_closed5_each=4281,verified_closed7_each=9927,
                      verified_5to7_extra_each=4161,regular_rows_5to7_each=1485,
                      other14_ports_each=ports,other14_proxy_each=proxy,front_with_proxy=old,
                      reextract_other14_if_one_per_noninitial_step=sum(m-1 for m in old_sites)),
        local=dict(solo_rows_closed5_each=base5,solo_rows_closed7_each=base7,
                   model_closed5_each=p5,model_closed7_each=p7,
                   extra_5to7_vs_repriced5_each=p7-p5-1485,
                   effective_extra_vs_old5_each=p7-4281-1485,
                   replaces_all_closed7_keep_old14=scenario(old+2*(p7-9927))),
        other14=dict(repriced_each_after_removing_14_slope_terms=after,
                     change_each_from_old_ports_plus_proxy=after-ports-proxy,
                     keep_measured7_replace_only_14=scenario(102798+2*after)),
        locked7_H=scenario(reprice),best_H=scenario(FIXED+2*best[0]),
        mixed_pricing_only=scenario(FIXED+2*x[0]),threshold_290_exclusive=CAP)
    # First optimize the price of full kernels. Then rerun the entire DP for
    # a floor within the separately charged product model and sensitivity cases.
    alt=dict(no_reverse=compact(optimize(limit=0)),at_most_four=compact(optimize(limit=4)),
             at_most_eight=compact(optimize(limit=8)),fewest_right_pairs=compact(optimize(metric='windows')),
             fewest_recovered=compact(optimize(metric='history')))
    def profile(mode):
        quote.cache_clear()
        y=optimize(mode=mode)
        return dict(**compact(y),front_tariff=FIXED+2*y[0])
    profiles={m:profile(m) for m in ('rank','omit_acc','omit_rows','free_history','no_post')}
    assert profiles['rank']['front_tariff']>CAP
    quote.cache_clear()
    tests=replay(plans)
    assert sum(t['best']['cases'] for t in tests.values())==103078
    verified=dict(word_only=True,source='j.batches6, raw35 terminal hashes for comparison only',
                  cases_per_tree=103078,duplicate_inactive_lanes_per_tree=103078,
                  shared_suffix='same state and degree after join at cut 13, suffix 14..35 run once',
                  mismatches_terminal_hashes=0,mismatches_f_tape=0,restoration_errors=0,bypass_errors=0,
                  cohorts=tests,fields=['start','cut','end','in','out','kernel','tariff_each','peeled_f'],
                  replayed_H_trees={k:[list(v[:3])+[v[6][0]] for v in t.values()] for k,t in plans.items()},
                  replayed_fields=['start','cut','end','kernel'],Q=None,gate_T=None,HMR=None)
    projected=dict(scope='Ordinary 35-step price model only. Rank floor is for separate bilinear kernels. Not a circuit bound.',
                   cost=cost,terms_each={'best_H':terms(best),'locked7_H':terms(locked),'mixed':terms(x)},
                   price_fields=verified.pop('fields'),schedules={'best_H':description(best),'locked7_H':description(locked),
                        'mixed_not_replayed':description(x)},price_profiles=profiles,alternative_objectives=alt,
                   live_words=71,clean_words_after_control_and_packet=2,
                   terminal='Retain scale, infer degree at output. Conversion and S3 not costed beyond the edge convention.',
                   complete_Q=None,gate_T=None,full_T=None,HMR=None,new_score=None,net_saving=None,build=False)
    missing=['wire schedule with only two clean field words, inverse masks and HMR',
             'inactive control synthesis, stops and jumps at the gate level',
             'terminal normalization and S3 interface','mixed tree price only']
    hand=dict(track='astra_route',scope='35-degree H windows, live local rewind, H/X price DP',
              verified={'trees':2,'cases_each':103078,'restoration_errors':0,
                        'terminal_hash_errors':0,'max_nonfused_recovery_best_H':best[2],
                        'gate_T':None,'Q':None},
              projected={'locked7_H':cost['locked7_H'],'best_H':cost['best_H'],
                         'mixed_model_only':cost['mixed_pricing_only'],'separate_kernel_floor':profiles['rank'],
                         'closed7_model_each':p7,'other14_model_each':after,
                         'build':False,'net_saving':None},
              missing=missing,build=False,net_saving=None)
    for name,doc in [('receipt',dict(VERIFIED=verified,PROJECTED=projected)),('handoff',hand)]:
        path=Path(__file__).with_name(name+'.json')
        path.write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')
        assert json.loads(path.read_text(encoding='utf-8'))==json.loads(json.dumps(doc))
    print('PROJECTED',cost,profiles,alt,flush=True)
if __name__=='__main__':main()
