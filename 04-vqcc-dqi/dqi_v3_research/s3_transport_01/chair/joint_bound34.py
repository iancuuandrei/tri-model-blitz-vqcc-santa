# SPDX-License-Identifier: Apache-2.0
"""Joint bilinear cut on two RHSs. A scalar in a quadratic extension of
GF(2^24) separates all 48 output bits even when C and both Y are mixed.
The determinant and full-radical tests use the real 28 weighted terms.
"""
from slices34 import *
from fractions import Fraction
def binary_rank(ns):
    piv={}
    for v in ns:
        v=int(v)
        while v:
            i=v.bit_length()
            if i not in piv:piv[i]=v;break
            v^=piv[i]
    return len(piv)
def rank24(L,H):
    # Restrict scalars back to F=GF(2^12). X^2=X+d0. The rank doubles.
    T=np.block([[L,Z.mul(Z.d[0],H)],[H,L^H]]).astype(np.int32)
    r=Z.rank(T)
    assert r%2==0
    return r//2
def binary_certificate():
    # K=F[X]/m0. t_j=X+c_j is a root of m_j in K.
    # L=K[Y]/(Y^2+Y+X*d0), irreducible since Tr_K/2(X*d0)=Tr_F/2(d0)=1.
    # Pack L coefficients on 48 bits. Multiplication by Y maps K into YK.
    roots=trcheck()['poles']
    assert Z.word.gf_trace12(Z.d[0])==1
    assert power((0,Z.d[0]),4096)==(Z.d[0],Z.d[0])
    rows=[]
    e=np.arange(24);bits=1<<(e%12)
    alpha=np.stack((bits*(e<12),bits*(e>=12))).astype(np.int32)
    for i in range(7):
        for j in range(i+1,8):
            wt=int(Z.wt[i,i+1,j]);assert wt
            T=Z.mul(wt,Z.km(alpha[:,:,None],alpha[:,None,:],j))
            # Nondegenerate binary trace of the low coefficient.
            test=np.vectorize(Z.word.gf_trace12,otypes=[np.int32])(T[0])
            rk=binary_rank(sum(test[:,l].astype(np.int64)<<l for l in range(24)))
            assert rk==24
            q=[]
            for h,(c,_) in enumerate(roots):
                low=T[0]^Z.mul(c,T[1]);high=T[1]
                # Entries are K-coordinates of the image of the 24x24
                # bit tensor. Validate the output contraction independently.
                L=alpha[0]^Z.mul(c,alpha[1])
                a=[int(u)|(int(v)<<12) for u,v in zip(L,alpha[1])]
                assert binary_rank(a+[x<<24 for x in a])==48
                r=rank24(low,high)
                assert r==2-int(j==h)
                q.append(r)
            rows.append(dict(frame=i,source=j,weight=wt,rank_at_roots=q,trace_binary_rank=rk))
    # Verify a full-rank CRT input restriction at every nonempty
    # subset. No assumption of independence from S1/S2 on real samples.
    subsets=0
    for i in range(7):
        for mask in range(1,1<<(7-i)):
            sites=[j for j in range(i+1,8) if mask>>(j-i-1)&1]
            k=len(sites);M=np.eye(2*k,dtype=np.int32)
            mat=np.vstack([Z.rem(M,j) for j in sites])
            assert Z.rank(mat)==2*k
            ranks=[sum(row['rank_at_roots'][h] for row in rows
                        if row['frame']==i and row['source'] in sites) for h in sites]
            assert set(ranks)=={2*k-1}
            subsets+=1
    return dict(blocks=rows,verified_bit_pairs=576*len(rows),
         distinct_CRT_restrictions=subsets,output_binary_basis=48)
def bound(k,m,griesmer=True):
    if not k:return 0
    # m independent RHSs. Joint radical on (C,Y1,...,Ym) is zero.
    rr=24*(1+m)*k-(2*k-1)
    # Any binary combination of outputs has polar rank 48*k.
    code=sum(ceil(Fraction(24*k,1<<i)) for i in range(24*m))
    return max(rr,code if griesmer else 0)
def cost(k,opt):
    if not k:return 0
    if opt=='base':v=2*min(99*k,42*(2*k+1))
    elif opt=='single':v=2*bound(k,1)
    elif opt=='joint':v=bound(k,2)
    else:raise ValueError(opt)
    return 2*99+v
def enumerate_models():
    out={}
    base=read(HOME.parent/'s3_scalar_02/RESULTS.json')['CERTIFIED']
    price=Fraction(str(base['official_score']))/Fraction(99921998959,307200)
    for typ in ('base','single','joint'):
        # The cost of the exterior q actions and each stream stay fixed.
        # Nothing is charged for work registers, HMR or preparing the factors.
        costs=[cost(k,typ) for k in range(8)]
        outleg=sum(costs)+7*(557+810)
        table=[]
        for mask in range(128):
            active=[j for j in range(1,8) if mask>>(j-1)&1]
            sizes=[sum(j not in active for j in range(i+1,8)) for i in range(7)]
            pf=sum(465+478*j if j in active else 868 for j in range(1,8))
            inleg=pf+sum(costs[k] for k in sizes)
            table.append(dict(sites=active,sizes=sizes,forward=inleg,reverse=outleg,
                  both=inleg+outleg,saving_ceiling_T=28845-inleg-outleg))
        table.sort(key=lambda t:(t['both'],t['sites']))
        ideal=table[0]['saving_ceiling_T']
        out[typ]=dict(costs=costs,best=table[0],next=table[1:3],all_streamed=next(x for x in table if len(x['sites'])==7),
             no_stream=next(x for x in table if not x['sites']),
             total_choices=len(table),best_conditional_score_floor_B=float((Fraction(str(base['official_score']))-price*ideal)/10**9),
             gap_T_to_300_exclusive=float((Fraction(str(base['official_score']))-300*10**9)/price-ideal))
    assert out['base']['best']['saving_ceiling_T']==93
    assert out['base']['all_streamed']['saving_ceiling_T']==-3963
    assert out['joint']['best']['sites']==[]
    assert out['joint']['best']['saving_ceiling_T']==6456
    return out
if __name__=='__main__':
    data=binary_certificate()
    data['rank_floor_one']=[bound(k,1) for k in range(1,8)]
    data['rank_floor_two']=[bound(k,2) for k in range(1,8)]
    assert data['distinct_CRT_restrictions']==247
    print('VERIFIED',data['verified_bit_pairs'],data['distinct_CRT_restrictions'],data['rank_floor_one'],data['rank_floor_two'])
    costs=enumerate_models()
    for k,v in costs.items():print('PROJECTED',k,v['best'],v['best_conditional_score_floor_B'])
    result('joint_bound',data,dict(models=costs,scope='Depth-one Boolean contractions over the full local input space. Fixed q actions and streaming costs. No net prediction for other schedules, reachable-only maps, lower width, phase strategies or multilevel AND circuits.'))
