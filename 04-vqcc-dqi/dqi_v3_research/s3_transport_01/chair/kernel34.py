# SPDX-License-Identifier: Apache-2.0
"""Kernel of the 11 by 10 suffix projection. Honest synthetic frame
counterexample constructed with a prescribed short rational relation."""
from coords import *
def vector(x):return list(map(int,x[:,0]))
def arr(v):return np.array(v,dtype=np.int32)[:,None]
def m(i):return arr([Z.d[i],1,1])
def interpolate(s,values):
    a=np.zeros((2*(8-s),1),np.int32)
    for j in range(s,8):a^=Z.lift(Z.mul(values[j],Z.beta[s,j]),Z.quotient(Z.P[s],j))
    for j in range(s,8):Z.eq(Z.rem(a,j),values[j])
    return a
def ker(a,b):
    # For F=m0*m1, vanishing of the projection means
    # A*eta=F*m2*u, B*eta=F*v (mod P) with deg u<4, deg v<5.
    # Return the 10 by 9 congruence in CRT coordinates.
    blocks=[]
    for j in SITES+(3,):
        basis=Z.rem(np.eye(5,dtype=np.int32),j)
        L=Z.km(Z.rem(b,j),Z.rem(m(2),j),j)
        A=Z.rem(a,j)
        blocks.append(np.concatenate([Z.km(L[:,None,:],basis[:,:4,None],j),
                         Z.km(A[:,None,:],basis[:,:,None],j)],axis=1))
    return np.concatenate(blocks,axis=0).astype(F.Z)
def collision():
    rng=np.random.default_rng(763417)
    def draw(n):return rng.integers(1,4096,(n,1),dtype=np.int32)
    # Choose the quotients once. Vary only the synthetic test family,
    # never the scalar schedule or the public points.
    for attempt in range(32):
        u=draw(4);v=draw(5);b=draw(11)
        w=Z.poly(m(2),u)
        den={j:Z.rem(v,j) for j in range(3,8)}
        if any(not a.any() for a in den.values()):continue
        reb={j:Z.rem(b,j) for j in range(3,8)}
        if any(not a.any() for a in reb.values()):continue
        values={j:Z.ratio(Z.km(reb[j],Z.rem(w,j),j),den[j],j) for j in den}
        a=Z.lift(draw(2),Z.P[3])
        a[:10]^=interpolate(3,values)
        z=Z.poly(a,v)^Z.poly(b,w)
        assert not any(Z.rem(z,j).any() for j in range(3,8))
        A,B=a,b
        for i in (2,1,0):A,B=Z.restore(A,B,draw(2),draw(2),i)
        if not A[-1,0]:continue
        D=np.zeros((36,1),dtype=np.int32);D[1::2]=Z.sq[A];D[:34:2]=Z.sq[B]
        N=np.zeros((35,1),dtype=np.int32)
        st=Counter()
        good,gamma,border,even,aa,bb,r,q,hs,Y=Z.split_source(D,N,st)
        if not len(good):continue
        Z.eq(aa[3],a);Z.eq(bb[3],b)
        F0=Z.poly(m(0),m(1));U=Z.poly(F0,w);V=Z.poly(F0,v)
        assert len(U)==10 and len(V)==9
        eta={j:np.zeros((2,2,1),dtype=np.int32) for j in range(8)}
        for j in range(3,8):
            e=Z.ratio(Z.rem(V,j),reb[j],j)
            eta[j][:,0]=e
            Z.eq(Z.km(Z.rem(a,j),e,j),Z.rem(U,j))
            Z.eq(Z.km(reb[j],e,j),Z.rem(V,j))
        z3=Z.mul(Z.beta[3,3],Z.km(reb[3],eta[3][:,0],3))
        x=np.vstack([eta[j][:,0] for j in SITES]+[z3])
        M=projection(aa,bb)[:,:,0];C=ker(a,b)[:,:,0]
        assert x.any() and not F.lin(M,x).any()
        assert not F.lin(C,np.vstack([u,v])).any()
        assert 10-Z.rank(M)==9-Z.rank(C)>0
        # Construct the original numerator by inverting the true #76
        # centre and deflation, so both calls are at the same D.
        heads=[]
        for i in range(8):
            h=Z.mul(Z.beta[i,i],Z.km(Z.rem(bb[i],i)[:,None],eta[i],i))
            if i<7:h^=Z.km(q[i],Z.contract(aa[i+1],eta,i,i+1),i)
            heads.append(h)
        assert not np.stack(heads[:3]).any()
        sig=np.bitwise_xor.reduce([s[1] for s in heads],axis=0)
        tau=np.zeros((2,1),dtype=np.int32)
        K=Z.pack(aa,even,eta,tau,gamma,border)
        Z.eq(gamma,np.zeros_like(gamma))
        for i in range(8):
            tau^=Z.mul(r[i][1],sig);sig^=heads[i][1]
            heads[i]^=Z.mul(q[i],tau)
        assert not sig.any()
        payload=Z.mul(tau,bb[8][0])[None]
        for i in reversed(range(8)):
            payload=Z.by_m(payload,i)^Z.lift(heads[i],aa[i+1][:,None])
        N[:34:2]=Z.sq[payload[:,0]];N[1::2]=Z.sq[payload[:,1]]
        assert N.any() and K.any()
        zeroN=np.zeros_like(N)
        ok,out=Z.check_batch(np.hstack((D,D)),np.hstack((zeroN,N)),Counter())
        assert len(ok)==2 and not out[:,0].any()
        Z.eq(out[:,1:],K)
        assert Z.rank(M)==9
        return dict(attempt=attempt,A3=vector(a),B3=vector(b),u=vector(u),v=vector(v),
                    D=vector(D),nonzero_N=vector(N),nonzero_K76=vector(K),input_difference=vector(x),
                    projection_image=vector(F.lin(M,x)),rank=Z.rank(M),
                    congruence_rank=Z.rank(C),pivot_failures=sum(val for key,val in st.items() if key.startswith('s3_')),
                    prior_heads_difference=0,tau_difference=0,gamma_difference=0,border_difference=0,
                    distinct_K=True,admissible_converter=True,distribution_membership_claim=False)
    raise AssertionError('no regular construction')
if __name__=='__main__':
    data=collision()
    print('VERIFIED collision',data)
    result('kernel',data,dict(scope='Synthetic pair at the quadratic converter boundary. No claim of membership in the weighted challenge ensemble or of reachability from S1/S2.'))
