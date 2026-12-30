# SPDX-License-Identifier: Apache-2.0
"""One-residual continuants for the fixed RS benchmark. No build or external data.
Read-only council arithmetic and bit-plane simulator under Apache-2.0, including
the earlier Neon primitives and source76 credits Syed Asad Ali / Matt Liston / Arena.
"""
from pathlib import Path
from collections import Counter, defaultdict
from functools import cache
import hashlib, json, sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import shared as sh
from shared import np, mul, I, prod, pop, resize
from pivot import TestSim, inv_into, xorprod, payprod, add, zero, g, bitpack
from chart import equal, pack
from cross import member
nb = member('neon_blocks')


def eq(a,b):
    assert np.array_equal(a,b), (a.shape,b.shape)


def zeros(k,x):
    return np.zeros((k,x.shape[1]),np.int32)


def dot(a,b):
    return np.bitwise_xor.reduce(mul(a,b),axis=0)


def in_place_div(x,d):
    assert (d[0]==1).all()
    for i in range(len(x)-1):
        k=min(len(x)-1-i,len(d)-1)
        if k:x[i+1:i+1+k]^=mul(x[i],d[1:k+1])
    return x


def tail_product(x,d,lo):
    # Mutate just the remaining suffix in high-to-low order, before erasing the prefix.
    for i in range(len(x)-1,lo-1,-1):
        k=min(len(d),i+1)
        x[i]=dot(d[:k],x[i-k+1:i+1][::-1])
    return x[lo:]


def projective(d,q,e,s,h):
    """No scalar inversion. D=d/t, Q=q/t, E=e/s; t=d[0].
    The only series transformed is e. Control polynomials may be as long as
    the current continuants. NumPy temporaries are not a wire allocation.
    """
    t=d[0]; a=e[h-1].copy(); c=mul(t,a)
    assert c.all() and s.all() and not e[:h-1].any() and 2*h<=len(e)
    # g = c / (d R) through degree h, R=e/z^(h-1). G=c^h g.
    R=e[h-1:2*h]
    if h==1:
        G=np.stack([c,mul(t,R[1])])
        if len(q):G[1]^=mul(d[1],a)
        scale=t
    else:
        # First solve R Y = A, then d g = t Y. Both passes keep
        # coefficient i scaled by c^i. No D R moment slab, even at h=r.
        R=R.copy()
        G=zeros(h+1,d); G[0]=1
        power=G[0].copy()
        for j in range(1,h+1):
            R[j]=mul(R[j],mul(t,power))
            G[j]=dot(R[1:j+1],G[:j][::-1])
            if j<h:power=mul(power,c)
        scale=mul(t,power)
        power=G[0].copy()
        for j in range(1,h+1):
            if j<len(d):R[j]=mul(d[j],mul(a,power))
            k=min(j,len(q))
            if k:G[j]^=dot(R[1:k+1],G[j-k:j][::-1])
            if j<h:power=mul(power,c)
        del R
        # The h+1 coefficient scratch is dead before the suffix lift.
        # Scale the quotient to a single common denominator.
        for j in range(1,h+1):
            if j==1:power=c
            G[h-j]=mul(G[h-j],power)
            if j<h:power=mul(power,c)
    B=G[0]
    dn=prod(mul(G,s),d)
    if len(q):dn[h+1:]^=mul(mul(B,a),q)
    tn=dn[0]
    assert tn.all()
    # H=[d' e]_(>=2h). Transform in place into t^l H/d, at precision l.
    y=tail_product(e,dn,2*h)
    l=len(y)
    if l:
        power=np.ones_like(t)
        for i in range(1,l):
            if i<len(d):d[i]=mul(d[i],power)
            power=mul(power,t)
            k=min(i,len(q))
            y[i]=mul(y[i],power)
            if k:y[i]^=dot(d[1:k+1],y[i-k:i][::-1])
        sn=mul(mul(tn,s),power)
        # The outgoing q slots already contain the unmodified d. Apply the
        # final triangular rescaling without storing a vector of powers.
        power=t
        for i in range(l-2,-1,-1):
            y[i]=mul(y[i],power)
            if i:power=mul(power,t)
    else:sn=np.ones_like(s)
    return dn,y,sn,scale


def advance(d,q,e,s,h):
    # The outgoing q vector occupies the space of the old d plus h-1 gaps.
    qn=zeros(len(q)+h,d)
    qn[h-1:]=d
    dn,en,sn,f=projective(d,q,e,s,h)
    qn[h-1:]=mul(qn[h-1:],mul(mul(s,s),f))
    return dn,qn,en,sn


def groups(keys):
    for k in np.unique(keys):
        active=keys==k
        yield int(k),slice(None) if active.all() else active


def valuation(x):
    if not len(x):return np.zeros(x.shape[1],np.int32)
    return np.where(x.any(axis=0),np.argmax(x!=0,axis=0)+1,0)


def collapse(items):
    if len(items)==1:return items[0]
    return tuple(np.hstack(xs) for xs in zip(*items))


def forward(d,q,e,stats,gate_cases=None,snapshots=None,tag=None):
    """Terminal uses 35 slots per polynomial, no degree argument on output."""
    m=len(q); n=d.shape[1]
    result=zeros(70,d)
    idx=np.arange(n)
    work={m:[(idx,d.copy(),q.copy(),e.copy(),np.ones(n,np.int32))]}
    stats['cuts'][m]+=n
    for j in range(m,36):
        if j not in work:continue
        ix,A,B,Y,s=collapse(work.pop(j))
        assert len(B)==j and len(Y)==2*(35-j)
        if j==26 and m==18 and snapshots is not None:
            # Write-only witness. No old moments or old controls read by the step.
            snapshots.append((ix,np.vstack([mul(A[1:],I[A[0]]),mul(B,I[A[0]])])))
        for h,k in groups(valuation(Y)):
            ids=ix[k]
            num=len(ids)
            a,b,y,r=A[:,k],B[:,k],Y[:,k],s[k]
            if j==m:
                stats['first'][h]+=num
                if gate_cases is not None:
                    gate_cases[(m,h,tag)].append(np.vstack([a[1:],b,y]).astype('<u2'))
            if not h:
                inv=I[a[0]]
                result[:j,ids]=mul(a[1:],inv)
                result[35:35+j,ids]=mul(b,inv)
                stats['terminal'][j]+=num
                stats['terminal_t_not_one']+=pop(a[0]!=1)
                stats['terminal_s_not_one']+=pop(r!=1)
                continue
            assert j+h>18 and 2*h<=len(y)
            stats['steps'][h]+=num
            stats['cells'][j,h]+=num
            stats['scaled_pivots']+=pop(y[h-1]!=r)
            stats['s_discarded_on_last_step']+=pop(r!=1) if j+h==35 else 0
            dn,qn,en,sn=advance(a,b,y,r,h)
            work.setdefault(j+h,[]).append((ids,dn,qn,en,sn))
    assert not work
    return result


def unroll(terminal,export):
    """Two independent operations. Either peel into u,v or restore E locally.
    No cut, degree, old D,Q,E, signs, labels or quotient data are arguments.
    """
    out=np.full_like(terminal,-1)
    cuts=np.full(terminal.shape[1],-1,np.int32)
    deg=sh.degree(terminal[:35]|terminal[35:])+1
    work=defaultdict(list)
    for j,k in groups(deg):
        ids=np.arange(len(deg))[k]
        d=np.vstack([np.ones((1,len(ids)),np.int32),terminal[:j,k]])
        q=terminal[35:35+j,k]
        x=zeros((1 if export else 2)*(35-j),d)
        v=resize(d[:1],36-j) if export else d[:0]
        work[j].append((ids,d,q,x,v))
    for j in range(35,-1,-1):
        if j not in work:continue
        ix,D,Q,X,V=collapse(work.pop(j))
        if j<=18:
            cuts[ix]=j
            tail=np.vstack([resize(X,35-j),resize(V[1:],35-j)]) if export else X
            out[:,ix]=np.vstack([D[1:],Q,tail])
            continue
        for h,k in groups(valuation(Q)):
            assert 0<h<=j
            a=I[Q[h-1,k]]
            d=mul(Q[h-1:,k],a)
            assert (d[0]==1).all()
            G,rem=sh.divide_one(D[::-1,k],d[::-1])
            q=mul(rem[::-1],I[a])
            if export:
                v=prod(G[::-1],V[:,k])
                if len(X):v[h+1:]^=mul(X[:,k],I[a])
                x=np.vstack([zeros(h-1,d),mul(V[:,k],a)])
            else:
                x=zeros(2*h+len(X),d)
                x[h-1]=a
                if len(X):
                    x[2*h:]=X[:,k]
                    tail_product(x[2*h:],d,0)
                in_place_div(x,D[:,k])
                v=d[:0]
            work[j-h].append((ix[k],d,q,x,v))
    assert not work and (out>=0).all() and (cuts>=0).all()
    return out,cuts


def inverse_export(d,q,u,v):
    # From exported words only, with the packet boundary in the interface.
    a=prod(d,v)
    if len(q):a[2:]^=prod(q,u)
    e=zeros(2*len(u),d)
    e[:len(u)]=u
    return in_place_div(e,a)


def book():
    return dict(cuts=Counter(),first=Counter(),terminal=Counter(),steps=Counter(),
                cells=Counter(),scaled_pivots=0,terminal_t_not_one=0,
                terminal_s_not_one=0,s_discarded_on_last_step=0)



def degree_xor(sim):
    # j = 35 XOR the adjacent integer differences (i XOR (i-1)) above j. A 16+19 cut keeps
    # only one high suffix flag live during the 19 low tests.
    label=list(range(840,846))
    def mark(i,flag):
        for k,r in enumerate(label):
            if (i^(i-1))>>k&1:sim.cx(flag,r)
    for k,r in enumerate(label):
        if 35>>k&1:sim.x(r)
    def toggle(i,z,prev):
        b=12*(i-1)
        pair=list(range(b,b+12))+list(range(420+b,432+b))
        zero(sim,pair,z,prev)
    def extend(start,end,link,use):
        stack=[]
        for i in range(start,end,-1):
            z=sim.alloc(1)
            toggle(i,z,link)
            if use:mark(i,z)
            stack.append((i,z,link))
            link=z
        return stack
    def pop_stack(stack):
        for i,z,prev in reversed(stack):
            toggle(i,z,prev)
            sim.release(z)
    high=extend(35,19,None,True)
    _,link,_=high.pop()
    pop_stack(high)
    low=extend(19,0,link,True)
    pop_stack(low)
    high=extend(35,20,None,False)
    pop_stack(high+[(20,link,high[-1][1])])
    sim.check_clean()


def degree_check(t,labels,ledger):
    raw=pack(t)+bitpack(labels)[:6]
    sim=g.ExactGateSim(raw,len(labels),43,846)
    degree_xor(sim)
    assert sim.v[:840]==raw[:840] and not any(sim.v[840:])
    ops=sim.ops.copy()
    f=sim.t_count();mid=sim.next_mid
    phase=0
    for bit in range(7,840,31):
        sim.z_ext(bit,sim.one)
        phase^=sim.v[bit]
    after=sim.ops.copy()
    degree_xor(sim)
    assert sim.v[:846]==raw and not any(sim.v[846:]) and sim.phase==phase
    assert not sim.hmr_targets and sim.ops-after==ops
    assert sim.peak==889 and 2*f==sim.t_count()==4792
    assert sim.next_mid==2*mid and sim.hmr_checked_lanes==2*mid*len(labels)
    fixed=dict(peak_Q=sim.peak,base_live=846,forward_T=f,return_T=f,
               HMR_each=mid,ops_each=dict(ops))
    assert ledger.setdefault('kernel',fixed)==fixed
    ledger['rows']+=len(labels)
    ledger['HMR_checks']+=sim.hmr_checked_lanes


def batch(s,stats,cells,rank_cases,tag,degree_log):
    labels=np.full(s.shape[1],-1,np.int32)
    t=zeros(70,s)
    z=zeros(70,s)
    for ids,n,d,p,q,e in sh.packets(s):
        m=len(q);r=35-m
        snapshots=[] if rank_cases is not None else None
        terminal=forward(d,q,e,stats,cells,snapshots,tag)
        for ix,w in snapshots or ():
            rank_cases.append(np.vstack([w,e[16:,ix],d[1:18,ix],e[:16,ix]]).T.astype('<u2'))
        t[:,ids]=terminal
        packed,cuts=unroll(terminal,True)
        assert np.all(cuts==m)
        eq(packed[:2*m],np.vstack([d[1:],q]))
        u,v=packed[2*m:2*m+r],np.vstack([d[:1],packed[2*m+r:]])
        eq(inverse_export(d,q,u,v),e)
        restored,cuts=unroll(terminal,False)
        eq(restored,np.vstack([d[1:],q,e]))
        assert np.all(cuts==m)
        ru,rv=sh.right_reference(d,q,e)
        eq(u,ru);eq(v,rv)
        labels[ids]=m+np.maximum(1+sh.degree(ru),sh.degree(rv))
        z[:,ids]=packed
    assert (labels>=0).all()
    degree_check(t,labels,degree_log)
    return t,z



def scale_replace(sim,x,f,recip):
    t=sim.alloc(12)
    xorprod(sim,x,f,t)
    sim.swap(x,t)
    mask=sim.hmr(t)
    payprod(sim,x,recip,mask)
    sim.settle(mask)


def pivot_and_d(sim,a,d):
    # This map (a,d) -> (1/a,d/a) is its own inverse. The second norm
    # tower erases the displaced scalar, without a surviving gauge.
    inv,finish=inv_into(sim,a)
    for x in d:scale_replace(sim,x,inv,a)
    tmp=sim.alloc(12)
    add(sim,inv,tmp)
    finish()
    sim.swap(a,tmp)
    inv,finish=inv_into(sim,a)
    add(sim,inv,tmp)
    sim.release(tmp)
    finish()


def reciprocal_unit(sim,b):
    # On a unit including implicit 1, each sweep raises to 1+2^k.
    # After k=1,2,4,... the exponent is 2^(2k)-1. Lower sources stay live.
    k=1
    while (1<<k)<=len(b):
        f=1<<k
        for i in range(len(b),f-1,-1):
            for j in range(1,i//f+1):
                t=i-f*j
                if t==0:
                    sim.xor_linear_cols(b[j-1],b[i-1],nb._lin_cols_mul(1,k))
                elif t==j:
                    w=sim.alloc(12);add(sim,b[j-1],w)
                    nb.xorprod_frob(sim,w,b[j-1],b[i-1],k)
                    add(sim,b[j-1],w);sim.release(w)
                else:nb.xorprod_frob(sim,b[j-1],b[t-1],b[i-1],k)
        k*=2


def gate(sim,j,h,back):
    # Physical output order: Q'[h:], D'[h+1:], Q'[:h], D'[1:h+1], E'.
    # For public h the h-1 empty slots can hold R_2..R_h during the lift.
    regs=[list(range(12*i,12*i+12)) for i in range(70)]
    d,q,e=regs[:j],regs[j:2*j],regs[2*j:]
    assert 0<h<=35-j
    gaps,a,b,t=e[:h-1],e[h-1],e[h:2*h],e[2*h:]
    parts=Counter()
    def charged(name,fn,*args):
        old=sim.t_count()
        fn(*args)
        parts[name]+=sim.t_count()-old
    def normalize():
        for w,gap in zip(b[1:],gaps):add(sim,w,gap)
        inv,done=inv_into(sim,a)
        for w in q:scale_replace(sim,w,a,inv)
        for w in b:scale_replace(sim,w,inv,a)
        done()
        reciprocal_unit(sim,b)
    def denormalize():
        reciprocal_unit(sim,b)
        inv,done=inv_into(sim,a)
        for w in b:scale_replace(sim,w,a,inv)
        for w in q:scale_replace(sim,w,inv,a)
        done()
        for w,gap in zip(b[1:],gaps):add(sim,w,gap)
    def high():
        # beta -> g -> beta in the same h positions.
        for x,y in zip(d,b):add(sim,x,y)
        nb.tri_toeplitz_inplace(sim,d,b,1,True)
        for x,y in zip(d[h:],q):add(sim,x,y)
        nb.toeplitz_block_xor(sim,d,b,q,h-1)
        nb.tri_toeplitz_inplace(sim,d,b,1,False)
        for x,y in zip(d,b):add(sim,x,y)
    def low():
        if not t:return
        w=sim.alloc(12);xorprod(sim,a,b[0],w)
        nb.toeplitz_block_xor(sim,b+q,[a,w]+gaps,t,h)
        masks=sim.hmr(w);payprod(sim,a,b[0],masks);sim.settle(masks)
    def uncopy():
        if not gaps:return
        reciprocal_unit(sim,b)
        for x,y in zip(b[1:],gaps):xorprod(sim,a,x,y)
        reciprocal_unit(sim,b)
    if not back:
        charged('normalize',normalize)
        charged('new_D_high',high)
        charged('multiply_D_new',nb.tri_toeplitz_inplace,sim,b+q,t,1,False)
        charged('prefix_read',low)
        charged('divide_D_old',nb.tri_toeplitz_inplace,sim,d,t,1,True)
        charged('clear_prefix',uncopy)
        charged('write_Q_and_clear_scale',pivot_and_d,sim,a,d)
    else:
        charged('write_Q_and_clear_scale',pivot_and_d,sim,a,d)
        charged('clear_prefix',uncopy)
        charged('divide_D_old',nb.tri_toeplitz_inplace,sim,d,t,1,False)
        charged('prefix_read',low)
        charged('multiply_D_new',nb.tri_toeplitz_inplace,sim,b+q,t,1,True)
        charged('new_D_high',high)
        charged('normalize',denormalize)
    sim.check_clean()
    return dict(parts)


def gate_reference(vals,j,h):
    # Independent canonical step, using just the current incident residual.
    d=np.vstack([np.ones_like(vals[:1]),vals[:j]])
    q,e=vals[j:2*j],vals[2*j:]
    a=e[h-1]
    assert a.all() and not e[:h-1].any()
    g=sh.series(d[:1],mul(prod(d,e[h-1:2*h])[:h+1],I[a]),h+1)
    dn=prod(g,d)
    if j:dn[h+1:]^=mul(a,q)
    qn=np.vstack([zeros(h-1,d),mul(d,I[a])])
    re=prod(dn,e)[:len(e)]
    eq(re[h-1],a)
    assert not re[h:2*h].any()
    en=sh.series(re[2*h:],d,len(e)-2*h)
    return np.vstack([qn[h:],dn[h+1:],qn[:h],dn[1:h+1],en])


def measure(vals,j,h):
    assert vals.shape[0]==70
    target=gate_reference(vals,j,h)
    regs=[list(range(12*i,12*i+12)) for i in range(70)]
    sim=TestSim(vals,48,840)
    init=sim.v.copy()
    forward=gate(sim,j,h,False)
    equal(sim,regs,target)
    fT=sim.t_count(); nm=sim.next_mid
    op=sim.ops.copy()
    phase=0
    for bit in range(1,840,13):
        sim.z_ext(bit,sim.one)
        phase^=sim.v[bit]
    prev=sim.ops.copy()
    rev=gate(sim,j,h,True)
    eqT=sim.t_count()-fT
    assert init==sim.v and sim.phase==phase and not sim.hmr_targets
    assert forward==rev and fT==eqT==sum(forward.values())
    assert sim.next_mid==2*nm
    assert sim.hmr_checked_lanes==vals.shape[1]*sim.next_mid
    assert sim.peak<=888 and sim.live==840
    return dict(j=j,h=h,rows=vals.shape[1],forward_T=fT,return_T=eqT,
                per_way=forward,HMR_each=nm,HMR_checks=sim.hmr_checked_lanes,
                HMR_peak=sim.hmr_peak,observed_nonzero=sum(sim.nonzero),
                peak_Q=sim.peak,forward_ops=dict(op),reverse_ops=dict(sim.ops-prev),
                input_sha256=sh.sha(vals.T.astype('<u2')),output_sha256=sh.sha(target.T.astype('<u2')),
                wrong_value=0,dirty=0,wrong_phase=0)




def affine(x):
    first=int.from_bytes(x[0].tobytes(),'little')
    pivots={}
    for row in x[1:]:
        v=int.from_bytes(row.tobytes(),'little')^first
        while v:
            k=v.bit_length()
            if k not in pivots:
                pivots[k]=v
                break
            v^=pivots[k]
    return len(pivots)


def overlap(rows):
    x=np.ascontiguousarray(np.vstack(rows)[:3072],dtype='<u2')
    assert x.shape==(3072,103)
    ranks=dict(state=affine(x[:,:70]),with_old_E_low=affine(x[:,list(range(70))+list(range(87,103))]),
               with_old_D=affine(x[:,:87]),all=affine(x))
    return dict(rows=len(x),m=18,consumed=8,live=70,simultaneous_D=17,simultaneous_E=16,
                sha256=sh.sha(x),ranks=ranks,
                gap_889=ranks['all']-889,gap_1150=ranks['all']-1150)


@cache
def reciprocal_cost(h):
    total=0
    k=1
    while (1<<k)<=h:
        total+=sum(range(h-(1<<k),0,-(1<<k)))
        k*=2
    return total


@cache
def price(j,h):
    tri=lambda n,m:nb._tri_dp(n,m,1)[0]
    cross=nb._cross_mul_cost
    l=2*(35-j-h); t=l//2
    rho=reciprocal_cost(h)
    high=cross(j,h,j,h-1)
    step=dict(normalize=66+42*(j+h+rho),
              new_D_high=42*(2*tri(h,j)+high),
              multiply_D_new=42*tri(l,j+h),divide_D_old=42*tri(l,j),
              prefix_read=42*(int(l>0)+cross(l,h+1,j+h,h)),
              clear_prefix=42*(h-1+2*rho),write_Q_and_clear_scale=132+42*j)
    # Padded right capacity t. Separate gates for reading a and for the two
    # scale groups, so no scalar norm stack has to coexist with a Toeplitz call.
    export=dict(read_pivot_old_D=132+42*j,
        read_g=42*tri(h,j),old_Q_high=42*high,divide_Q_U=66*int(j+t>0)+42*(j+t),
        write_v=42*(tri(h,t)+cross(t,h,t,h-1)),scale_v_into_u=66*int(t>0)+42*t)
    return step,export


def screen(stats):
    def total(hist):
        res=Counter()
        for (j,h),n in hist.items():
            step,ex=price(j,h)
            res['transitions']+=n
            res['write_suffix']+=n*step['multiply_D_new']
            res['read_old_D']+=n*step['divide_D_old']
            res['old_prefix']+=n*step['prefix_read']
            res['other_step']+=n*sum(step[k] for k in ('normalize','new_D_high','clear_prefix','write_Q_and_clear_scale'))
            res['export']+=n*sum(ex.values())
            res['suffix_words_each_pass']+=n*2*(35-j-h)
        return res
    def audit(hist,n):
        c=total(hist)
        f=sum(c[k] for k in ('write_suffix','read_old_D','old_prefix','other_step'))
        a=c['write_suffix']+c['read_old_D']
        return dict(cases=n,counts_one_way=c,mean_transitions=c['transitions']/n,
            mean_T_both_two_triangular_only=2*a/n,
            mean_T_both_advance_only=2*f/n,
            mean_T_both_export_only=2*c['export']/n,
            mean_T_both_with_export=2*(f+c['export'])/n)
    weighted=audit(stats['weighted']['cells'],102400)
    normal=audit(Counter({(j,1):1 for j in range(18,35)}),1)
    widths=[]
    for width in range(889,1151):
        p=sh.entry_budget(width); b=p['replace_tail_and_right_exclusive_T']
        r=sh.entry_budget(width,290)['replace_tail_and_right_exclusive_T']
        root=p['left_T']+p['root_except_EF_T']
        a=weighted['mean_T_both_two_triangular_only']
        full=weighted['mean_T_both_with_export']
        fixed=sh.COST+sh.S3
        widths.append(dict(Q=width,cap300=b,cap290=r,over300_access=a-b,over300_combined=full-b,
             only_access_B=sh.score(width,fixed+root+a),all_B=sh.score(width,fixed+root+full),
             front_T=root+full,over_whole_front_access=a-p['DN_exclusive_T']))
    return dict(scope='Canonical per-path tariff including suffix input/output, root model and separate export. No coherent routing or qualification.',
         normal17=normal,weighted=weighted,width_count=len(widths),
         best_cap300=max(widths,key=lambda x:x['cap300']),best_cap290=max(widths,key=lambda x:x['cap290']),
         minimum_score=min(widths,key=lambda x:x['all_B']),
         most_favorable_access=min(widths,key=lambda x:x['only_access_B']),
         at_1150=widths[-1],entry=sh.entry_budget(),R0=sh.R0,outside_front_T=sh.COST+sh.S3,
         width_digest=hashlib.sha256(json.dumps(widths,sort_keys=True).encode()).hexdigest())


def all_words():
    x,y=sh.source(),sh.directed()
    assert y.shape==(631,70)
    stats={t:book() for t in ('weighted','historical','directed')}
    cases=defaultdict(list)
    ranks=[]
    degree_log=dict(rows=0,HMR_checks=0,dirty=0,wrong_value=0,wrong_phase=0)
    hashers={k:[hashlib.sha256() for _ in range(2)] for k in stats}
    for i,b in [(len(x),y)]+list(sh.batches(x,1024)):
        tag='weighted' if i<102400 else ('historical' if i<len(x) else 'directed')
        probe=ranks if i<102400 and sum(len(r) for r in ranks)<3072 else None
        values=batch(b.T.astype(np.int32),stats[tag],cases,probe,tag,degree_log)
        for hd,a in zip(hashers[tag],values):hd.update(a.T.astype('<u2').tobytes())
        if not i%20480 or i>=102400:print('words',i+len(b),tag,flush=True)
    for k,n in zip(stats,(102400,14,631)):
        st=stats[k]
        assert sum(st['cuts'].values())==sum(st['terminal'].values())==n
        st['terminal_sha256'],st['export_sha256']=[a.hexdigest() for a in hashers[k]]
    report=dict(projective_forward='division free until final normalization',
            input_sha256=sh.sha(x),directed_sha256=sh.sha(y),cohorts=stats,
            mismatch_reference=0,mismatch_export_inverse=0,mismatch_terminal_inverse=0,
            mismatch_cut=0,explicit_F_words=0,second_residual_series=0)
    assert degree_log["rows"]==103045
    return report,cases,overlap(ranks),degree_log


def all_gates(cases):
    results=[];covered=Counter();idle=Counter();excluded=Counter()
    for j,h in sorted(set((j,h) for j,h,_ in cases),reverse=True):
        arrays=[]
        counts=Counter()
        for tag in ('weighted','historical','directed'):
            group=cases.get((j,h,tag),[])
            counts[tag]=sum(x.shape[1] for x in group)
            arrays.extend(group)
        if not h:
            idle.update(counts)
            assert all(not x[2*j:].any() for x in arrays)
            continue
        if not ((j in (17,18) and h<=2) or (j,h) in ((16,8),(0,35))):
            excluded.update(counts)
            continue
        result=measure(np.hstack(arrays).astype(np.int32),j,h)
        assert price(j,h)[0]==result['per_way']
        result['cohorts']=counts
        results.append(result);covered.update(counts)
        print('gates',j,h,counts,result['forward_T'],result['HMR_checks'],flush=True)
    assert covered+idle+excluded==Counter(weighted=102400,historical=14,directed=631)
    return dict(scope='First normalized transition, fixed j,h. Empty residual has no transition. No selectors.',
        active_tested=covered,terminal_no_step=idle,untested_active=excluded,
        signed_checks=sum(r['HMR_checks'] for r in results),details=results)


def write(name,obj):
    Path(name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n',
                          encoding='utf-8',newline='\n')


def main():
    words,cases,aff,degree_log=all_words()
    print('affine',aff,'degree',degree_log,flush=True)
    proj=screen(words['cohorts'])
    print('tariff',proj['weighted'],proj['minimum_score'],flush=True)
    for item in words['cohorts'].values():
        item['cells']={f'{j},{h}':n for (j,h),n in item['cells'].items()}

    gates=all_gates(cases)
    src={'check.py':Path(__file__),'shared.py':Path(sh.__file__),
         'neon_blocks/check.py':Path(nb.__file__),'pivot.py':sh.OLD/'chair'/'pivot.py',
         'neon_walk/check.py':Path(nb.g.__file__)}
    missing=['coherent cut, nonzero search, stop, jump and degree routing',
             'coherent composition and gate export','projective scale erasure',
             'complete width, signed phase, T and downstream interface']
    verified=dict(words=words,gate=gates,degree=degree_log,overlap=aff,hashes={k:sh.digest(v) for k,v in src.items()})
    projected=dict(model=proj,missing=missing,forward_T=None,return_T=None,peak_Q=None,HMR=None,net_saving=None,build=False)
    write('receipt.json',dict(SPDX='Apache-2.0',track='astra_carry',VERIFIED=verified,PROJECTED=projected))
    handoff=dict(SPDX='Apache-2.0',track='astra_carry',input='D[1:m+1], Q[:m], E[:2r]. D0=1 implicit.',
        output='D,Q,u,v with zero high padding, or a full terminal D,Q from which the cut and E are recovered',
        compatible_with='shared.packets and right_reference, z order. Replaces conversion plus right child only when exported.',
        forward_T=None,return_T=None,peak_Q=None,HMR=None,
        scope='Word sweep and two independent inverses. Gate figures only for isolated prealigned first steps and terminal degree cleanup.',
        verified=dict(word_rows=103045,gate_rows=gates['active_tested'],degree=degree_log,
            HMR_checks=gates['signed_checks']+degree_log['HMR_checks'],
            first_18_1=next({k:r[k] for k in ('forward_T','return_T','peak_Q','HMR_each')} for r in gates['details'] if r['j']==18 and r['h']==1),
            simultaneous_affine_rank=aff['ranks']['all'],receipt_sha256=sh.digest(Path('receipt.json'))),
        projected=dict(weighted=proj['weighted'],best_width=proj['minimum_score']),missing=missing,net_saving=None,build=False)
    write('handoff.json',handoff)
    print('receipt',handoff['verified'],flush=True)


if __name__=='__main__':main()
