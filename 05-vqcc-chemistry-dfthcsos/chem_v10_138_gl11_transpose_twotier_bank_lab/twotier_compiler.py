# SPDX-License-Identifier: Apache-2.0
"""Bank-aware XOR synthesis for 11-bit selection and five 7-bit signed words.

An arbitrary stiff mask per transition is supported. Input addresses are
in PUBLIC order. The physical low lines after transposition are a[7..10].
All low degrees refer to the transition, never a standalone output word.
"""
from check138 import *
from projection import ORDER,BASIS,Table,MODES
from window138 import emit_global_lazy_cczif
from algebra import Lin,each,dot,pack
from gl11_shears import apply_affine_vec
from itertools import combinations
MATRIX=np.eye(11,dtype='u1')[[7,8,9,10,0,1,2,3,4,5,6]]
assert np.array_equal(apply_affine_vec(MATRIX,0,np.arange(2048)),((np.arange(2048)&127)<<4)|(np.arange(2048)>>7))
def bit(i):
    return 7*(i//6)+i%6
def contract(delta,stiff,m,L):
    assert delta.dtype==np.uint8 and delta.shape[1]==5 and 1024<len(delta)<=1536
    assert not np.any((delta^(delta>>1))&32)
    assert m in (5,10,15,20,30) and L in (1,4,6,8,10,12,15)
    A=len(delta)
    low_count=(A+127)//128
    ii=np.arange(A)
    v=delta&63
    coef=np.zeros((128,16,5),'u1')
    coef[ii%128,ii>>7]=v
    for b in [1,2,4,8]:
        for i in range(16):
            if i&b:coef[:,i]^=coef[:,i^b]
    # The legal low values are a prefix in each bank. Monomials beyond
    # this prefix vanish identically, so choose zero for their coefficients.
    coef[128*np.arange(16)[None,:]+np.arange(128)[:,None]>=A]=0
    soft=~np.asarray(stiff,bool)
    assert len(soft)==128
    assert not (coef[soft]%(1<<(6-m//5))).any()
    assert not coef[soft][:,ORDER[L:]].any()
    low=[int(i) for i in ORDER if 0<i<low_count]
    assert set(low)==set(range(1,low_count))
    hi=alg.vectors(coef[:,0])
    plane={i:[pack(coef[:,i,j]>>b&1) for j in range(5) for b in range(6)] for i in low}
    return v,hi,plane,low
def basis_form(rows):
    # XOR controls in a minimal spanning set of high truth tables.
    # Return (low linear form on monomials, high truth table).
    span=Lin();ans=[];masks=[]
    for i,x in rows:
        if span.add(x,1<<len(ans)):
            ans.append(x);masks.append(0)
        for k in each(span.solve(x)):masks[k]^=1<<i
    return list(zip(masks,ans))
def pair_terms(out,terms):
    if len(terms)%2:terms=terms+[(0,0)]
    return [(out,u,v,x,y) for (u,x),(v,y) in zip(terms[::2],terms[1::2])]
def direct(plane,low,cols):
    return [p for c in cols for p in pair_terms(1<<bit(c),basis_form([(i,plane[i][c]) for i in low]))]
def three(plane,low,cols):
    # For three low monomials with the same stiff support a rank-2
    # output direction exists iff one of the seven nonzero low forms
    # vanishes. Enumerate nullspace bases and use independent duals.
    assert len(low)==3
    d=len(cols)
    span=Lin();dual=[]
    for eq in range(1,8):
        kernel=Lin()
        for j,c in enumerate(cols):
            x=dot(eq,[plane[i][c] for i in low])
            residue,comb=kernel.reduce(x,1<<j)
            if residue:kernel.add(residue,comb)
            elif span.add(comb,1<<len(dual)):dual.append(comb)
        if len(dual)==d:break
    for j in range(d):
        if span.add(1<<j,1<<len(dual)):dual.append(1<<j)
    fans=[0]*d
    for j,c in enumerate(cols):
        for k in each(span.solve(1<<j)):fans[k]^=1<<bit(c)
    ans=[]
    for f,vector in zip(fans,dual):
        terms=basis_form([(i,dot(vector,[plane[i][c] for c in cols])) for i in low])
        ans+=pair_terms(f,terms)
    return ans
def block(plane,low,cols):
    base=direct(plane,low,cols)
    if len(low)<3 or len(cols)<3:return base
    best=base
    for t in range(1,len(low)//3+1):
        cand=[]
        for i in range(t):cand+=three(plane,low[i*3:i*3+3],cols)
        cand+=direct(plane,low[3*t:],cols)
        if len(cand)<len(best):best=cand
    return best
def split(plane,low,stiff,m,L):
    # Coarse coefficient rectangle and its two disjoint stiff-only
    # complements. Classify on actual truth-table support to absorb
    # hidden zero modes and partial last rows.
    coarse=[i for i in low if i in ORDER[:L]]
    fine=[i for i in low if i not in coarse]
    main=[c for c in range(30) if c%6>=6-m//5]
    extra=[c for c in range(30) if c not in main]
    S=pack(stiff)
    cand=[]
    for regions in [[(low,extra),(fine,main)],[(fine,list(range(30))),(coarse,extra)]]:
        ps=[]
        for ids,cols in regions:
            ps+=block(plane,ids,cols)
        assert all((u|v)&~S==0 for _,_,_,u,v in ps)
        pc=direct(plane,coarse,main)
        cand.append((ps,pc))
    # A joint write may include one coarse and one stiff-only term.
    # Preserve truth-table zeros when fusing across region boundaries.
    joint=block(plane,low,list(range(30)))
    cand.append(([p for p in joint if not ((p[3]|p[4])&~S)],[p for p in joint if (p[3]|p[4])&~S]))
    ps,pc=min(cand,key=lambda p:(len(p[0])+len(p[1]),len(p[1])))
    reconstruct={i:[0]*35 for i in low}
    for fan,ma,mb,u,v in ps+pc:
        for i in each(fan):
            for j in each(ma):reconstruct[j][i]^=u
            for j in each(mb):reconstruct[j][i]^=v
    assert all([reconstruct[i][bit(c)] for c in range(30)]==plane[i] for i in low)
    return ps,pc
def compile_loader(x,y,stiff,m,L,seed=138):
    delta=x^y
    v,hi,P,low=contract(delta,stiff,m,L)
    ps,pc=split(P,low,stiff,m,L)
    # #131 lazy high-function steering accepts arbitrary paired writes.
    # Pure low/high corrections fold in each product's cross terms.
    # High degree low-only products outside the legal domain vanish.
    lo=[0]*16
    for fan,ma,mb,_,_ in ps+pc:
        for i in each(ma):
            for j in each(mb):
                if (i|j)>len(low):lo[i|j]^=fan
    model=(np.empty((128,0)),list(range(30)),hi,lo,len(low))
    # A saturated high span can fail to admit quadratic cleanup.
    # Retry with another exact write order, retaining the same tensor.
    import random
    for k in range(26):
        plan=ps+pc
        if k>=10:random.Random(seed+997*k).shuffle(plan)
        try:
            raw,meta=emit_global_lazy_cczif(v,model,plan,borrow=True,seed=seed+997*k,gl11_M=MATRIX)
            meta.update(seed=seed+997*k,retry=k)
            break
        except (StopIteration,AssertionError,ValueError,KeyError):
            if k==25:raise
    meta.update(stiff_writes=len(ps),other_writes=len(pc),K=int(sum(stiff)),m_soft=m,L_soft=L,
        stiff=np.flatnonzero(stiff),plan='138 three-mode duals + 131 paired emitter')
    return raw,meta
def demo(r,fi,nj,m,L,j):
    t0=time.time();tab=Table(r)
    q,js=tab.make(fi,nj,m,L)
    if j<0:j=int(js[0])
    stiff=tab.z['stiff'][fi,:,j]
    x=q[:,j*5-5:5*j] if j else np.zeros((tab.a,5),'u1')
    y=q[:,j*5:5*j+5]
    raw,info=compile_loader(x,y,stiff,m,L)
    print(info,len(raw),peak(),time.time()-t0,flush=True)
    stats=verify_single_kmb(raw,x,y,mode='sign',salt='V10-138',repeats=8)
    print(stats,peak(),flush=True)
if __name__=='__main__':demo(*map(int,sys.argv[1:]))

