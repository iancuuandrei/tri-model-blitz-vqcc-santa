# SPDX-License-Identifier: Apache-2.0
"""Sharp five-symbol supplement for arbitrary regular converter inputs.
The code verifies all ranks 5..10, including output injectivity and
regularity of the entire quadratic converter for the six frames."""
from kernel34 import *
def additional(a,b):
    # Existing input ordering (eta4..eta7, z3), each a pair.
    # Retain eta4 and z3, plus the degree-8 coefficient of V=B3 eta mod P3.
    base=np.eye(10,dtype=np.int32)
    t=np.zeros((10,a.shape[1]),np.int32)
    t[8]=1
    for j in SITES:
        v=Z.rem(b,j);u=Z.beta[3,j]
        t[2*(j-4)]=Z.mul(v[0],u)
        t[2*(j-4)+1]=Z.mul(v[1],Z.sm(u,Z.d[j]))
    return np.concatenate([np.broadcast_to(base[[8,9,0,1],:,None],(4,10,a.shape[1])),t[None]],axis=0).astype(F.Z)
def certify_basis(a,b):
    # Check every column of the extra functional against interpolation.
    T=additional(a,b)[:,:,0]
    for v in np.eye(10,dtype=np.int32):
        values={3:Z.mul(v[8:,None],Z.R[3])}
        for j in SITES:values[j]=Z.km(Z.rem(b,j),v[(j-4)*2:(j-4)*2+2,None],j)
        g=interpolate(3,values)
        assert T[-1,int(v.argmax())]==g[8,0]
def witness(rank):
    rng=np.random.default_rng(763460+rank)
    def draw(n):return rng.integers(1,4096,(n,1),dtype=np.int32)
    # Force A3/B3 == m2*u/v mod P3. At rank 5 take u=0,v=1.
    # At rank 10 no prescribed relation is needed.
    for attempt in range(16):
        b=draw(11);a=draw(12)
        reb={j:Z.rem(b,j) for j in range(3,8)}
        if not all(v.any() for v in reb.values()):continue
        if rank<10:
            u=draw(rank-5) if rank>5 else arr([0])
            v=draw(rank-4) if rank>5 else arr([1,0])
            if not all(Z.rem(v,j).any() for j in reb):continue
            w=Z.poly(m(2),u)
            values={j:Z.ratio(Z.km(reb[j],Z.rem(w,j),j),Z.rem(v,j),j) for j in reb}
            a=Z.lift(draw(2),Z.P[3])
            a[:10]^=interpolate(3,values)
        A,B=a,b
        for i in (2,1,0):A,B=Z.restore(A,B,draw(2),draw(2),i)
        if not A[-1,0]:continue
        D=np.zeros((36,1),dtype=np.int32);D[1::2]=Z.sq[A];D[:34:2]=Z.sq[B]
        N=np.zeros((35,1),dtype=np.int32)
        st=Counter()
        good,gamma,border,even,aa,bb,r,q,hs,Y=Z.split_source(D,N,st)
        if not len(good):continue
        Z.eq(aa[3],a);Z.eq(bb[3],b)
        M=projection(aa,bb)[:,:,0];C=ker(a,b)[:,:,0]
        if Z.rank(M)!=rank:continue
        H=additional(a,b)[:,:,0];certify_basis(a,b)
        assert 10-Z.rank(M)==9-Z.rank(C)
        assert Z.rank(np.vstack([M,H]))==10
        # The full #76 final cells distinguish all independent suffix
        # variations, for earlier h and tau held fixed at zero. Recover
        # eta2..0 by undoing the identical q-corrected head relation.
        coordinates=np.eye(10,dtype=np.int32)
        T={j:np.zeros((2,2,10),np.int32) for j in range(8)}
        for j in SITES:T[j][:,0]=coordinates[2*(j-4):2*(j-4)+2]
        T[3][:,0]=Z.ratio(Z.mul(Z.R[3],coordinates[8:]),Z.rem(b,3),3)
        for i in (2,1,0):
            delta=Z.km(q[i],Z.contract(aa[i+1],T,i,i+1),i)
            T[i]=Z.ratio(Z.mul(Z.R[i],delta),Z.rem(bb[i],i)[:,None],i)
        tau=np.zeros((2,10),np.int32)
        # Z.pack expects the same batch size for the border and the payload.
        K=Z.pack(aa,even,T,tau,np.zeros(10,np.int32),np.zeros(10,np.int32))
        assert Z.rank(Z.rt[K])==10
        missing=10-rank
        if rank==5:
            assert Z.rank(np.vstack([M,H[:4]]))==9
            assert not any(Z.rem(a,j).any() for j in range(3,8))
        return dict(rank=rank,deficit=missing,rank_congruence=Z.rank(C),rank_plus_four=Z.rank(np.vstack([M,H[:4]])),
             rank_plus_five=10,final_output_rank_after_root=10,attempt=attempt,D=vector(D),
             A3=vector(a),B3=vector(b),all_pivots_pass=True,
             zero_r=[i for i in range(8) if not r[i].any()],missing_input_bits_one_row=12*missing)
    raise AssertionError(('unconstructed rank',rank))
def main():
    family=[witness(n) for n in range(5,11)]
    print('VERIFIED ranks',[(f['rank'],f['rank_congruence'],f['rank_plus_four'],f['rank_plus_five'],f['zero_r']) for f in family])
    result('supplement',dict(witnesses=family,min_rank=5,max_rank=10,
        worst_extra_symbols=5,labels=['z3[0]','z3[1]','eta4[0]','eta4[1]','V[8]']),
        dict(scope='Exact universal statement on regular quadratic converter frames and arbitrary row data at fixed prior heads. No new resource score or claim about the full distribution.'))
if __name__=='__main__':main()
