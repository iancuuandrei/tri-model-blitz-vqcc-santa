# SPDX-License-Identifier: Apache-2.0
"""A cut and a reconstruction bound for the dual-trace proposal. No assumption on term order."""
from lift_test import *
import importlib.util
def experiment():
    code=HOME/'neon_walk'/'check.py'
    module=importlib.util.spec_from_file_location('walk_proof',code)
    w=importlib.util.module_from_spec(module);module.loader.exec_module(w)
    return w
def main():
    w=experiment()
    terms=w.tensor_dual64_42()
    def tensor(x,y):return sum(y<<(12*j) for j in bits(x))
    assert rank2([tensor(a,b) for a,b,z in terms])==42
    groups=[terms[i:i+6] for i in range(0,len(terms),6)]
    per=[];checks=[]
    for slot in (0,1,2):
        sizes=[min(rank2(t[slot] for t in s) for g in groups for s in it.combinations(g,n)) for n in range(7)]
        per.append(sizes)
        checks.append(collections.Counter(rank2(t[slot] for j in pick for t in groups[j]) for pick in it.combinations(range(7),4)))
    print('place ranks',per,checks,flush=True)
    assert all(v=={12:35} for v in checks)
    # Any four groups on a given port have linearly independent images.
    # The number of spent terms per evaluation point is enough, independent of order.
    def floor(v,s):return sum(sorted([per[s][i if s==2 else 6-i] for i in v])[-4:])
    cut={};hist=collections.Counter()
    for v in it.combinations_with_replacement(range(7),7):
        a,b,c=(floor(v,s) for s in range(3));t=sum(v)
        score=a+b+c
        if t not in cut or score<cut[t][0]:cut[t]=(score,v,(a,b,c))
        hist[t]+=1
    k=max(range(43),key=lambda j:cut[j][0]);lower=cut[k][0]
    print('best cut',k,cut[k],[cut[j][0] for j in range(43)])
    # Paying arbitrary R masks via Clifford on live N,X forms requires ALL their coordinates.
    # The mixed polar of Tr(m*(N0*X1+N1*X0)) consists of two nonsingular scalar pairings.
    def pairings(width,mul):
        return [[mul(1<<j,1<<k) for k in range(width)] for j in range(width)]
    def ranks(width,mul):
        table=pairings(width,mul)
        return collections.Counter(rank2([sum(((a&mask).bit_count()&1)<<j for j,a in enumerate(row)) for row in table]) for mask in range(1,1<<width))
    r6=ranks(6,lambda x,y:w.M6[x][y]);r12=ranks(12,M.mul)
    assert r6=={6:63} and r12=={12:4095}
    # Each nonzero X mask has polar rank 48 over the 48 original u,T bits. For each
    # surviving projection of X, a depth-one AND representation therefore has weight >=24.
    # With 3 retained functions at most, at least 9 pure X directions don't need those functions.
    retained=24-6-6-9
    d=12-retained
    series=[(24+(1<<j)-1)>>j for j in range(d)];recovery=sum(series)
    assert d==9 and recovery==51
    print('repayment',r6,r12,series,recovery,flush=True)
    save('trace_width',dict(VERIFIED=dict(scope="Cut on the 42-term second contraction, with linear control access and no recomputation. Separate lower bound for isolated depth-one reconstruction of the preimages for ordinary HMR settlement.",
        input_sha256=digest(HOME/'neon_walk'/'check.py'),port_rank_profiles=per,quadruples_per_port=35,independent_products=42,
        distributions=sum(hist.values()),best_cut_after=k,one_minimizer=cut[k][1],port_lower_bounds=cut[k][2],
        min_extra_width=lower,minimum_Q=865+lower,bounds_per_cut=[cut[j][0] for j in range(43)],mask_ranks_6=r6,mask_ranks_12=r12,
        griesmer_terms=series,minimum_added_depth_one_T=recovery,phase17_live_bits_retained=retained),
        PROJECTED=dict(optimistic_static_T_if_free_forward_overlap=158+recovery,
            max_static_T_saved_if_all_R_masks_active_S3=16*(218-158-recovery),
            max_static_T_saved_if_all_R_masks_active_total=22*(218-158-recovery),
            charged_saving=None,build=False)))
if __name__=='__main__':main()
