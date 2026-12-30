# SPDX-License-Identifier: Apache-2.0
"""A union-rank debit for sequential realization of a set of temporaries.
Does not charge this debit again when the data products themselves supply
the controls. Only separate synthesis is evaluated."""
from common import *
from tree_ranks import normal_path,append
from gauge_tree import pair
def old_d_rank(hist):
    out=[]
    for k in range(19,35):
        base={};append(base,hist[k][:2*k+1]);v=len(base)
        for i in range(18,k):
            append(base,hist[i][2*k+1:])
            u=base.copy();H=hist[i][2*i+1:2*k+1]
            append(u,H)
            full=len(u)
            assert full==v+(i-17)*24*(35-k)+24*(k-i)
            # Add the old d_0,d_1,... needed by the division. Prefixes
            # included in a larger independent set inherit independence.
            rank=[0]
            di=hist[i][[0]+list(range(1,2*i+1,2))]
            for r in range(min(i+1,2*(35-k))):
                append(u,di[r:r+1]);rank.append(len(u)-full)
            out.append(dict(i=i,k=k,H_all=v+24*(35-k)+24*(k-i),extra_D_prefix=rank))
    return out
def solve(rank,q,mode):
    # All normal, one independent decoding interval per edge. Grant q
    # bits of arbitrary data at entry to each node, including prior caches.
    opt={(i,i+1):(0,[]) for i in range(18,35)}
    for t in range(2,18):
        for i in range(18,36-t):
            b=i+t
            terms=[]
            for k in range(i+1,b):
                a,la=opt[i,k];c,lc=opt[k,b]
                r=rank[i,k]
                need=r['H_all']
                if mode=='H_D':need+=r['extra_D_prefix'][min(i+1,2*(b-k))]
                extra=max(0,need-q)
                fee=pair(i,k,b)*42
                terms.append((a+c+fee+extra,la+[(i,k,b,fee,extra)]+lc))
            opt[i,b]=min(terms)
    w,terms=opt[18,35]
    T=2*(28725+w)
    return dict(Q=q,added_per_sense=sum(r[-1] for r in terms),base_transfer_T_per_sense=sum(r[-2] for r in terms),
        T=T,B=whole3(T,q),margin300=budget3(q)-T,margin290=budget3(q,290)-T,terms=terms)
def main():
    src=source()
    idx,hist=normal_path(src)
    witness=old_d_rank(hist)
    ref=rec3('tree_ranks')['VERIFIED']
    assert sha(idx)==ref['idx_hash'] and all(sha(x)==ref['row_hashes'][str(k)] for k,x in hist.items())
    pairs={(r['i'],r['k']):r for r in witness}
    screens={}
    for mode in ('H','H_D'):
        rows=[solve(pairs,q,mode) for q in range(889,1151)]
        screens[mode]=dict(at_889=rows[0],best=min(rows,key=lambda x:x['B']))
        print('PROJECTED separate serial access',mode,screens[mode]['best'])
    done3('serial',dict(scope='Affine rank of all values exposed at some time within one intervention. Same valid 2500 rows as tree_ranks. Counts a recoverable d prefix too.',source_hash=sha(src),
        ranks=witness,idx_hash=sha(idx)),dict(
            screens=screens,scope='Only for a separate X/CX/CCX(+HMR) operand-generation stage. Does not cover overlapping products or avoiding H. Constant degree labels assumed free.',
            new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
