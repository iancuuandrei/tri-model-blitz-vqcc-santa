# SPDX-License-Identifier: Apache-2.0
"""Only arithmetic of the prescribed RS(4095,4025) moment front."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import six as j
import numpy as np
import json
from functools import lru_cache
from hashlib import sha256
F=j.mul; Q=j.sq; I=j.I
xor=np.bitwise_xor.reduce

def roll(a,b,u,v):
    n=len(a)
    out=j.blank(n+1,a.shape[-1])
    out[:-1]=F(u,a)
    out[1:]^=F(v,a)
    if n>1:out[2:]^=b
    return out,a

def pivots(s,m):
    a=np.ones_like(s[:1]);b=a[:0]; hit=(a[0]>0);lev=np.zeros_like(s[0])
    for k in range(m):
        d=Q(a[::-1])
        g=xor(F(d,s[0:2*k+1:2]),axis=0)
        h=xor(F(d,s[1:2*k+2:2]),axis=0)
        hit &= g!=0;lev+=hit
        u=I[g]; v=F(Q(u),h)
        a,b=roll(a,b,u,v)
    return a,b,hit,lev

def powers(x,n):
    a=np.ones((n,)+x.shape,dtype=np.int32)
    for k in range(1,n): a[k]=F(a[k-1],x)
    return a

def weighted(x,w):
    return xor(F(powers(x,70),w),axis=1)

def lam(x):
    # x: (69,B), Lagrange basis evaluated at the 10 low coefficients
    n=x.shape[1];t=j.blank(10,n);t[0]=1
    for xi in x:
        r=F(t,xi);r[1:]^=t[:-1];t=r
    p=I[x]
    prod=np.ones_like(x)
    for xi in x:
        u=x^xi
        prod=F(prod,u+(u==0))
    c=F(p,I[prod])
    L=np.empty((10,)+x.shape,dtype=np.int32)
    for k in range(10):
        L[k]=F(c,t[k])
        if k:L[k]^=F(p,L[k-1])
    return L



# Count nonlinear scalar nodes of the particular field networks. Constant
# linear maps, copies and Frobenius are outside M. A fresh-output oracle
# uncomputes its entire network after XOR-copying the payload.
class Cost:
    def __init__(self):
        self.M=self.inv=0
    def times(self,a,b):
        self.M+=max(a.shape[0] if a.ndim==2 else 1,b.shape[0] if b.ndim==2 else 1)
        return F(a,b)
    def inverse(self,a):
        assert (a!=0).all()
        self.inv+=1
        return I[a]
    def pair(self):
        return np.array([self.M,self.inv],dtype=np.int64)

@lru_cache(maxsize=None)
def grid(n):
    nodes=np.arange(n,dtype=np.int32)
    V=powers(nodes,n).T.copy()
    # Invert V over the benchmark field, only constants.
    mat=np.concatenate((V,np.eye(n,dtype=np.int32)),axis=1)
    for k in range(n):
        assert mat[k,k]!=0
        row=F(mat[k],I[mat[k,k]])
        mat^=F(mat[:,k,None],row)
        mat[k]=row
    j.eq(mat[:,:n],np.eye(n,dtype=np.int32))
    return V,mat[:,n:]

def linear(mat,x):
    return xor(F(mat[:,:,None],x[None]),axis=1)

def poly(a,b,cost):
    n=len(a)+len(b)-1
    V,W=grid(n)
    return linear(W,cost.times(linear(V[:,:len(a)],a),linear(V[:,:len(b)],b)))

def next_row(a,b,l,h,cost):
    if len(a)==1:return np.stack([l,h]),a
    t=poly(a,np.stack([l,h]),cost)
    t[2:]^=b
    return t,a

def dot(a,y,cost):
    assert len(a)==len(y)
    return xor(cost.times(Q(a[::-1]),y),axis=0)

def chart_from_live(a,b,packet):
    # Recover L_i and M_i by backward division, retaining reciprocal leaders.
    # No tape inputs and no S anywhere in this map.
    c=Cost()
    m=len(b);a0=a[0];L=j.blank(m,a.shape[-1]);N=L.copy()
    invs=[None]*(m+1);invs[m]=packet
    rows=[None]*m
    for i in range(m,1,-1):
        rows[i-1]=b; r=invs[i-1]=c.inverse(b[0])
        L[i-1]=l=c.times(a[0],r)
        N[i-1]=v=c.times(a[1]^c.times(b[1],l),r)
        if i==2:low=a[2:]^c.times(v,b[1:])
        else:low=a[2:]^poly(np.stack([l,v]),b[1:],c)[1:]
        a,b=b,low
    assert (b==1).all()
    L[0],N[0]=a
    odd=j.blank(m,L.shape[-1])
    for i in range(m):
        odd[i]=c.times(Q(invs[i+1]),N[i])
        if i:odd[i]^=c.times(Q(invs[i]),dot(rows[i][1:],odd[:i],c))
    return np.vstack([a0,L,odd]),c.pair()

def chart_from_raw(S,m):
    # Optional front starting at (1,S). Stop before creating row m.
    c=Cost()
    a=np.ones_like(S[:1]);b=a[:0];odd=S[1:2*m:2]
    L=j.blank(m,S.shape[-1])
    for k in range(m):
        g=dot(a,S[:2*k+1:2],c) if k else S[0]
        L[k]=l=c.inverse(g)
        if k+1<m:
            h=dot(a,odd[:k+1],c) if k else S[1]
            a,b=next_row(a,b,l,c.times(Q(l),h),c)
    a0=c.times(a[0],L[-1])
    packet=c.inverse(a0)
    return np.vstack([a0,L,odd]),packet,c.pair()

def decode(chart,packet,need_even):
    # D_i[0] is nonzero on this branch. Recover M_i from the odd stream,
    # and optionally S_even from the triangular norm equations.
    c=Cost();m=(len(chart)-1)//2
    L=chart[1:m+1];odd=chart[m+1:]
    a=np.ones_like(chart[:1]);b=a[:0]
    if need_even:
        r=[None]*(m+1);r[m]=packet
        for i in range(m-1,0,-1):r[i]=c.times(L[i],r[i+1])
        S=j.blank(2*m,len(packet));S[1::2]=odd;S[0]=r[1]
    else:S=None
    for i,l in enumerate(L):
        if i and need_even:
            tail=dot(a[1:],S[:2*i:2],c)
            S[2*i]=c.times(r[i],r[i+1])^c.times(Q(r[i]),tail)
        h=dot(a,odd[:i+1],c) if i else odd[0]
        a,b=next_row(a,b,l,c.times(Q(l),h),c)
    j.eq(a[0],chart[0])
    return a,b,S,c.pair()

def projection(a,b,S,T,back):
    # AB costs 2m. Transpose multiplication by a linear polynomial at
    # m finite nodes and infinity. Only infinity reads T[0], and only
    # toggles elements 2 and 3. Thus no dirty copy of T[0] is needed.
    c=Cost();m=len(b)
    C=poly(a,b,c)
    V,W=grid(m)
    U=Q(S[m:2*m]);dual=linear(W.T,U)
    nodes=np.arange(m,dtype=np.int32)
    monic_low=xor(F(W,F(V[:,-1],nodes)[None,:]),axis=1)
    t=T.copy()
    def infinity():
        weight=Q(t[0])^xor(F(monic_low[:,None],U),axis=0)
        t[2:]^=c.times(C[:2],weight)
    def finite():
        for p in (0,1):
            values=linear(V,C[p::2][::-1])
            z=c.times(values,dual)
            t[p]^=xor(z,axis=0)
            t[p+2]^=xor(F(nodes[:,None],z),axis=0)
    if back:finite();infinity()
    else:infinity();finite()
    return t,c.pair()


# Two sets of 5 six-element and 2 two-element fourth-power orbits.
# The shared 35th point is 1. The ten syndrome differences are zero
# outside the selected parity or parities. The last scalar is w_R(1).
EXAMPLES = {
    'odd': ([15,1170,2239,51,2156,3215,2876],
            [206,2055,64,2144,2210,2036,1970], [1,70,71,1,70], 3214),
    'even': ([43,136,2071,2124,74,3214,2876],
             [2774,2234,2147,2051,2925,1970,3215], [1,0,0,0,0], 458),
    'sum': ([1437,1176,201,191,2283,3214,2876],
            [2051,234,2508,2664,2104,2036,1970], [0,1,70,70,1], 2876)
}

def orbit(seeds):
    x=[]
    for seed,n in zip(seeds,[6]*5+[2]*2,strict=True):
        t=np.array([seed],dtype=np.int32)
        for _ in range(n):
            x.append(int(t[0]));t=Q(Q(t))
        assert t[0]==seed
    return x

def verify_examples():
    out={}
    for kind,(left,right,d,cw) in EXAMPLES.items():
        union=np.array(orbit(left)+[1]+orbit(right),dtype=np.int32)[:,None]
        assert len(np.unique(union))==69 and union.min()>0 and union.max()<4096
        delta=j.blank(10,1)
        if kind!='even':delta[::2,0]=d
        if kind!='odd':delta[1::2,0]=d
        w=xor(F(lam(union),delta[:,None]),axis=0).ravel()
        pts=np.column_stack([union[:35,0],np.r_[union[35:,0],1]])
        wg=np.column_stack([w[:35],np.r_[w[35:],cw]])
        wg[34,0]^=cw
        assert np.all(wg!=0) and np.all(wg<4096)
        S=weighted(pts,wg)
        j.eq((S[:10,0]^S[:10,1])[:,None],delta);j.eq(S[10:,0],S[10:,1])
        a,b,ok,_=pivots(S,5);assert ok.all()
        A,B,ok,lev=pivots(S,35);assert ok.all() and (lev==35).all()
        # Check the final locator vanishes at the inverses of all 35 points.
        j.eq(xor(F(A[:,None],powers(I[pts],36)),axis=0),np.zeros_like(pts))
        j.eq(a[:,0],a[:,1]);assert np.any(b[:,0]!=b[:,1])
        u=S[:10:2];v=S[1:10:2]
        keep={'even':u,'odd':v,'sum':u^v}[kind]
        j.eq(keep[:,0],keep[:,1])
        x,h,_=j.head6(S,5,a,b)
        assert np.any(h[:,0]!=h[:,1])
        chk,_=projection(a,b,S[:10],S[10:14],False);j.eq(chk,h)
        # Direct orthogonality certificate at the cut, independent of lev.
        for n in range(5,10):assert not xor(F(a,S[n-5:n+1][::-1]),axis=0).any()
        out[kind]=dict(points=pts.T.tolist(),weights=wg.T.tolist(),
                       S_prefix=S[:10].T.tolist(),tail_shared=S[10:,0].tolist(),
                       levels=lev.tolist(),A=a[:,0].tolist(),B=b.T.tolist(),
                       packet=int(I[a[0,0]]),retained=keep[:,0].tolist(),
                       X=x.T.tolist(),H=h.T.tolist())
    # Dilation of the mixed witness gives all 4095 nonzero ratios alpha/beta.
    # Check every ratio with the recurrence through 7 in addition to the proof.
    sbase=np.concatenate((np.array(out['sum']['S_prefix']).T,
            np.tile(np.array(out['sum']['tail_shared'])[:,None],(1,2))),axis=0)
    ratios=np.arange(1,4096,dtype=np.int32)
    scaled=F(sbase[:14,:,None],powers(ratios,14)[:,None,:])
    proj=F(scaled[:10:2],ratios)^scaled[1:10:2];j.eq(proj[:,0],proj[:,1])
    s=scaled.reshape(14,-1);a,b,ok,_=pivots(s,5);assert ok.all()
    j.eq(a[:,:4095],a[:,4095:]);assert pivots(s,7)[2].all()
    _,h,_=j.head6(s,5,a,b)
    assert np.all(np.any(h[:,:4095]!=h[:,4095:],axis=0))
    return out

def advance(a,b,H):
    # Two regular baseline rows, at word level only.
    h=H.copy()
    for i in (0,1):
        x,y=h[:2];assert (x!=0).all()
        w=F(y,I[x])
        l=I[F(Q(a[0]),x)];v=F(l,w)
        if i==0:h=h[2:]^F(Q(w^F(a[1],I[a[0]])),h[:2])
        a,b=roll(a,b,l,v)
    return a,b

def rewind(a,b):
    for i in (0,1):
        l=F(a[0],I[b[0]]);v=F(a[1]^F(l,b[1]),I[b[0]])
        pair=np.stack((I[F(a[0],b[0])],F(v,Q(I[a[0]]))))
        if i==0:y=pair
        else:H=np.vstack((pair,y^F(Q(F(a[1],I[a[0]])),pair)))
        low=a[2:]^F(v,b[1:]);low[:-1]^=F(l,b[2:])
        a,b=b,low
    return a,b,H

def check_live(A,B,packet,T,back):
    # Toggle a fresh 10-word bank, clear the inputs except A[0].
    chart,p=chart_from_live(A,B,packet)
    d,q,_,cd=decode(chart,packet,False)
    erased=np.vstack((A[1:],B))^np.vstack((d[1:],q))
    assert not erased.any()
    # Only chart, packet and T cross this cut. Rebuild the rows inside
    # the projection and copy them out before uncomputing this network.
    a,b,S,de=decode(chart,packet,True)
    result,z=projection(a,b,S,T,back)
    bank=erased^np.vstack((a[1:],b))
    a=np.vstack((chart[:1],bank[:5]));b=bank[5:]
    restored,pp=chart_from_live(a,b,packet)
    assert not (restored[1:]^chart[1:]).any()
    assert (pp==p).all()
    return a,b,result,chart,S,(p,cd,de,z)

def totals(pm,r):
    p,d,de,z=pm
    ab=np.array([10,0])
    entry=2*(p+d)
    raw_entry=2*(r+de)
    use_copy=2*de+z+ab
    finish=2*p
    def cost(arr):
        return dict(M=int(arr[0]),I=int(arr[1]))
    return dict(one_evaluation=dict(
            live_to_chart=cost(p),raw_to_chart_and_packet=cost(r),
            restore_rows=cost(d),restore_rows_and_even=cost(de),
            AB_and_projection=cost(z)),
        reversible_word_schedule=dict(
            live_entry=cost(entry),raw_entry_with_packet=cost(raw_entry),
            use_including_recovery_and_copy_of_rows=cost(use_copy),
            erase_chart_using_recovered_rows=cost(finish),
            live_join_each_direction=cost(entry+use_copy+finish),
            raw_through_H5_each_direction=cost(raw_entry+use_copy+finish)))

def verify_corpus():
    digests={k:sha256() for k in ('chart','after_join','after_rows','restored')}
    n=at5=at7=0;ledger=None
    for pos,v in j.batches6(size=2048):
        k=len(v['level']);assert pos==n
        n+=k
        p=j.site6(v,5);sel=p['sel'];end=v['level']>=7
        at5+=int(sel.sum());at7+=int(end.sum())
        raw=np.vstack((np.ones_like(v['S'][:1]),v['S']))
        state=raw.copy();a0,b0=p['A'],p['B']
        state[:11,sel]=np.vstack((a0,b0))
        start=state.copy();chart_all=state.copy()
        packet=np.zeros_like(state[0]);packet[sel]=I[a0[0]]
        at_entry=packet.copy()
        if sel.any():
            u=packet[sel]
            a,b,h,chart,old,pm=check_live(state[:6,sel],state[6:11,sel],u,state[11:15,sel],False)
            # Old S below is used only for the separate raw fork and assertions.
            j.eq(old,v['S'][:10,sel]);j.eq(h,p['H']);j.eq(a,a0);j.eq(b,b0)
            rchart,rpack,r=chart_from_raw(v['S'][:10,sel],5)
            j.eq(rchart,chart);j.eq(rpack,u)
            da,db,dS,rcost=decode(rchart,rpack,True)
            j.eq(dS,v['S'][:10,sel]);j.eq(da,a);j.eq(db,b)
            assert (rcost==pm[2]).all()
            chart_all[:11,sel]=chart
            state[:15,sel]=np.vstack((a,b,h))
            here=totals(pm,r)
            if ledger is None:ledger=here
            assert ledger==here
        j.eq(state[:,~sel],start[:,~sel]);j.eq(chart_all[:,~sel],start[:,~sel])
        j.eq(state[15:],start[15:]);j.eq(chart_all[11:],start[11:])
        after_join=state.copy();after_rows=start.copy()
        if end.any():
            a,b=advance(state[:6,end],state[6:11,end],state[11:15,end])
            ra,rb=j.rows6(v,7);j.eq(a,ra[:,end]);j.eq(b,rb[:,end])
            after_rows[:15,end]=np.vstack((a,b));packet[end]=I[a[0]]
            aa,bb,hh=rewind(after_rows[:8,end],after_rows[8:15,end])
            state[:15,end]=np.vstack((aa,bb,hh));packet[end]=I[aa[0]]
        j.eq(after_rows[:,~end],start[:,~end]);j.eq(after_rows[15:],start[15:])
        j.eq(state,after_join);j.eq(packet,at_entry)
        if sel.any():
            a,b,T,ic,is_,im=check_live(state[:6,sel],state[6:11,sel],packet[sel],state[11:15,sel],True)
            j.eq(ic,chart_all[:11,sel]);j.eq(is_,old);j.eq(T,p['T'])
            state[:15,sel]=np.vstack((a,b,T))
            assert totals(im,r)==ledger
        j.eq(state,start);j.eq(packet,at_entry)
        for key,arr in zip(digests,(chart_all,after_join,after_rows,state),strict=True):
            digests[key].update(np.ascontiguousarray(arr.T,dtype='<u2').tobytes())
    assert n==103078
    return dict(total=n,cut_5_active=at5,cut_5_bypass=n-at5,rows_to_7_active=at7,
        rows_to_7_bypass=n-at7,word_mismatches=0,
        sha256_u16le_case_major_71_words={k:h.hexdigest() for k,h in digests.items()}),ledger

def main():
    witnesses=verify_examples()
    corpus,prices=verify_corpus()
    assert prices['reversible_word_schedule']['live_join_each_direction']==dict(M=400,I=16)
    assert prices['reversible_word_schedule']['raw_through_H5_each_direction']==dict(M=436,I=20)
    verdict='A plus one fixed mixing of the two raw parities is noninjective. The L/odd chart works at word level but the priced schedule misses the target.'
    verified=dict(track='astra_storage',scope='RS(4095,4025), regular 5 to 7, field words only',
        corpus=corpus,chart='A0,L1..L5,S1,S3,S5,S7,S9; L_i=f_i[0]',
        word_prices=prices,
        price_model='M is a variable field product, I a field inversion. Constants, Frobenius and XOR are linear. Fresh network evaluations are undone at the same M,I cost after copy. Projection shears act directly. Temporary work is unrestricted.',
        collision_pairs=witnesses,nonzero_mixture_ratios_checked_to_7=4095,
        all_three_base_pairs_have_35_regular_steps=True,
        verdict=verdict,Q=None,gate_T=None)
    projected=dict(build=False,net_saving=None,Q=None,gate_T=None,score_B=None,
        join_budget_T_each=1437,conditional_products_if_42T_and_everything_else_free=1437//42,
        scope='No width-compliant implementation or new front score. No claims about other charts.')
    missing=['Ancillary word bank and arithmetic temporaries within the 24 spare qubits',
        'Gate synthesis, masked execution, inverse packet handling on physical wires, HMR signs, phase and scratch',
        'Generation of control, skipped steps, later joins and final interface']
    hand=dict(track='astra_storage',scope=verified['scope'],
        verified=dict(corpus=corpus,word_prices=prices,collision_pairs=3,mixture_ratios=4095,verdict=verdict,Q=None,gate_T=None),
        projected=projected,missing=missing,build=False,net_saving=None)
    for name,value in [('receipt.json',dict(VERIFIED=verified,PROJECTED=projected)),('handoff.json',hand)]:
        Path(name).write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')
    print('VERIFIED',corpus,prices,flush=True)
    for k,v in witnesses.items():print(k,v['A'],v['B'],v['H'],flush=True)

if __name__=='__main__':main()
