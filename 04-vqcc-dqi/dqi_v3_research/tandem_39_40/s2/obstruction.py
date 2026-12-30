# SPDX-License-Identifier: Apache-2.0
"""Finite checks for the point-payment identity and the two-step obstruction."""
import math
import numpy as np
from field import (X,I,TR,NC,grid,mul,sq,rank,norm,prod,divmod2,append_product,
                   rawmul,eval_at)

def character_bound():
    # Orbit corresponding to linearized functions of lambda in F*. A scaled
    # C, its inverse or its GF8 child cannot turn one point product into
    # the required projection. This check is separate from the extra-CCZ bound.
    def orbit(e):
        return {(e<<j)%4095 for j in range(12)}
    one=orbit(1)
    weights=set()
    for e in (130,-130,-1170):
        weights.update(orbit(e))
    all_weights=weights|{(u+v)%4095 for u in weights for v in one}
    assert one.isdisjoint(all_weights)
    # Averaging an F2-bilinear form b(rho*x,rho^-1*y) over F* gives
    # Tr(c*x*y), even if b was not initially symmetric.
    assert sum(1 for i in range(12) for j in range(12)
               if ((1<<i)-(1<<j))%4095==0)==12
    # Stronger projection in the 24-bit variable d. For fixed later quotient
    # F, D is affine in d. These spectator products have no exponent of
    # Hamming weight <=2 and none supported at d=0 only.
    modulus=(1<<24)-1
    z=4097*65
    single={((q*z)<<j)%modulus for j in range(24) for q in (1,-1,-9)}
    terms=single|{(u+(1<<j))%modulus for u in single for j in range(24)}
    weights=[x.bit_count() for x in terms]
    assert min(weights)>2 and max(weights)<24 and 0 not in terms
    return dict(linearized=sorted(one),other_weights=len(all_weights),collisions=0,
        extension_powers=len(terms),min_weight=min(weights),max_weight=max(weights))

def c_mask_check():
    # At P=0 and E=1 the current dirty CRT and its entire next
    # closing are affine in v, while the lost child masks are quartic.
    from itertools import combinations
    idx=np.array(list(combinations(range(24),4)),dtype=np.int32)
    words=1<<idx
    cols=np.zeros(len(idx),dtype=np.int32)
    for subset in range(16):
        d=np.zeros(len(idx),dtype=np.int32)
        for j in range(4):
            if subset>>j&1:
                d^=words[:,j]
        cols^=NC[norm((d&4095,d>>12),2048)]
    assert len(cols)==10626 and rank(cols)==6
    return dict(order_four_columns=len(cols),rank=6,nonzero_projections_degree_four=63)

def mask_rank_checks():
    # The 24x24 alternating matrix [[0,M],[M,0]] has rank 24 for
    # every nonzero trace coefficient. Test all 4095 distinct M.
    u=(1<<np.arange(12,dtype=np.int32))
    tiles=TR[mul(X[1:,None,None],mul(u[:,None],u[None,:]))]
    words=tiles@u
    assert all(rank(row)==12 for row in words)
    bounds={}
    for kept in (0,1,2,3,6):
        # A k-dimensional directly retained n-span times arbitrary
        # head parities can change the alternating rank by at most 2k.
        need=24-2*kept
        # Contract the 3-form of an affine CCZ in h. The projected
        # P x v block has rank <=2, <=4 after alternation. A product
        # separating P from the D factors has rank <=1, <=2 resp.
        general=math.ceil(4095*math.ceil(need/4)/(4096-512))
        sep=math.ceil(4095*math.ceil(need/2)/(4096-1024))
        bounds[kept]=dict(min_rank=need,arbitrary_affine_CCZ=general,
            head_separated_CCZ=sep)
    assert bounds[0]["arbitrary_affine_CCZ"]==7 and bounds[0]["head_separated_CCZ"]==16
    # An alternating coefficient after multiplicative averaging is still
    # linear in the original h directions. It can have rank at most three
    # per extra affine CCZ. The target is h -> K*h with K != 0.
    for B in (1,2,7,93,3717):
        assert rank(mul(B,1<<np.arange(12,dtype=np.int32)))==12
    return bounds

def polarity(u,v):
    # Polar form of the quadratic-extension norm, independent of kappa.
    return int(mul(u[0],v[1])^mul(u[1],v[0]))

def check_grid(r,k,H,U,M,den):
    # Verify a basis of D in the CRT formula and every mixed pair in
    # the paid point identity, as coefficient equalities over F.
    b=np.arange(r,dtype=np.int32)
    eye=np.eye(r+1,dtype=np.int32)
    d,_=divmod2(eye,k)
    v=mul(prod(d,[int(U[0]^U[1]),int(U[1])],k),I[M])
    vals=np.stack([eval_at(eye,int(x)) for x in b])
    u=mul(vals,den[:,None])
    V=np.bitwise_xor.reduce(u,axis=0)
    W=np.bitwise_xor.reduce(mul(b[:,None],u),axis=0)
    assert np.array_equal(v[1],V) and np.array_equal(v[0],eye[-1]^W^V)
    assert all(eval_at(H,int(x))==0 for x in b)
    # In z-coordinates D = hH + sum z_j H*f(beta_j)/(x+beta_j).
    # All products p*D sampled at the grid are independent of h.
    # In the polar part the mixed pairs z_i z_j have weights beta_i+beta_j.
    def polar(x,y):
        z=mul(x[:,None],y[None,:])
        return z^z.T
    h=eye[-1]
    direct=polar(d[0],d[1])
    diagonal=norm(d,k)
    X0=sq(v[0])^mul(k,sq(V))
    for p,q in ((1,0),(0,1)):
        Z=np.bitwise_xor.reduce(mul((p^mul(q,b))[:,None],u),axis=0)
        left=mul(M,polar(Z,W^h)^mul(q,polar(h,W)))
        right=mul(M,polar(Z,V)^mul(q,polar(h,V)))
        assert np.array_equal(left,mul(p,direct)) and np.array_equal(right,mul(q,direct))
        l=mul(M,mul(Z,W^h)^mul(p,X0^sq(V))^mul(q,sq(W)^mul(h,W)))
        r0=mul(M,mul(Z,V)^mul(q,X0^sq(V)^mul(h,V))^mul(p,sq(V)))
        assert np.array_equal(l,mul(p,diagonal)) and np.array_equal(r0,mul(q,diagonal))
    cross=polarity(U,(1,0)),polarity(U,(0,1))
    w=polarity(U,(0,1)),polarity(U,(k,1))
    assert int(mul(cross[0],w[1])^mul(cross[1],w[0]))==M
    return cross,w

def two_step(rows,j):
    i,r,t,k=rows[j]
    H,U,M,den=grid(r,k)
    c,e=check_grid(r,k,H,U,M,den)
    rec=dict(slot=i,r=r,H_at_root=U.tolist(),Norm_H=M,T_1=c,T_X=e)
    if i==32:
        return rec
    k2=rows[j+1][-1]
    # Explicit nonzero 2x2x2 differences with d=0 excluded from the cube.
    # E=1 and E=X give independent orientations for every nonzero mask.
    cases=[]
    for E,T in (([1],c),([0,1],e)):
        unit=np.zeros(r,dtype=np.int32)
        unit[:len(E)]=E
        assert norm(divmod2(unit,k2)[0],k2)!=0
        # One trace coefficient giving 1 on a nonzero T entry.
        z=0 if T[0]!=0 else 1
        L=np.zeros(2,dtype=np.int32)
        L[1-z]=int(np.flatnonzero(TR[mul(X,T[z])])[0])
        b0=1
        while any(not norm(np.array([b0,0])^mul(h,U)^prod(E+[0]*(2-len(E)),[vv,0],k),k)
                  or not norm(np.array([b0,0])^mul(h,U)^prod(E+[0]*(2-len(E)),[0,vv],k),k)
                  for h in (0,1) for vv in (0,1)):
            b0+=1
        alt=0
        for direction in (0,1):
            partial=0
            for hp in (0,1):
                for vv in (0,1):
                    for h in (0,1):
                        P=np.array([hp*(direction==0),hp*(direction==1)],dtype=np.int32)
                        V=np.array([vv*(direction==1),vv*(direction==0)],dtype=np.int32)
                        D=mul(H,h)^append_product(unit,V)
                        D[0]^=b0
                        d,_=divmod2(D,k)
                        n=norm(d,k)
                        assert n
                        val=TR[mul(n,mul(P[0],L[0])^mul(P[1],L[1]))]
                        partial^=int(val)
                        # Next numerator D changes by V*E, so the quotient tail
                        # is independent of V after the next ordinary closing.
                        y,_=divmod2(unit,k2)
                        b,_=divmod2(D,k2)
                        q=mul(prod(b,[y[0]^y[1],y[1]],k2),I[norm(y,k2)])
                        rr,F=divmod2(D^append_product(unit,q),k2)
                        assert not rr.any()
                        if not vv:
                            if not h:
                                f0=F
                            else:
                                f1=F
                        else:
                            assert np.array_equal(F,f1 if h else f0)
            alt^=partial
        assert alt==1
        cases.append(dict(E=E,mask=L.tolist(),offset=b0,alternating_bit=alt))
    rec.update(next_kappa=k2,cubes=cases)
    return rec

def certificate(rows):
    results=[two_step(rows,j) for j in range(len(rows))]
    p=mask_rank_checks()
    return dict(aggregate=dict(boundaries=32,repeated_roots=16,
        two_step_cubes=64,actual_grid_basis_words=sum(r+1 for _,r,_,_ in rows),
        phase_product_pairs=sum(r*(r+1)//2 for _,r,_,_ in rows),
        nonsingular_trace_pairings=4095,exceptional_masks_E1=4096,
        exceptional_nonzero_masks_both=0,
        mask_adaptive_grid_extra_CCZ=math.ceil(12/3),extra_CCZ=p),scaling=character_bound(),child=c_mask_check(),slots=results)



