# SPDX-License-Identifier: Apache-2.0
from l12 import *
from priority66_153 import _mapped_pairs
from deadcell_opt_166 import _solve_gf2_vec
from bench169 import bench
def refit(w,dead,k):
    fd=data(w,dead,k)
    X=fd['X_m'][1:]
    P=X[:,P66,:].reshape(91,96)
    Q=X[:,Q66,:].reshape(91,96)
    free=[6,7,9,10,11]
    for mask in range(1,1<<len(fd['bank_gens'][57])):
        p=P.copy();q=Q.copy();ed=[]
        for i in each(mask):
            e,v=fd['bank_gens'][57][i]
            p[57]^=v[np.array(P66)-1].ravel()
            q[57]^=v[np.array(Q66)-1].ravel()
            ed+=e
        N=d._gf2_nullspace(np.delete(p,free,0))
        if stats(np.delete(p,free,0))[-1]<86:continue
        L=d._gf2_nullspace(np.delete(q,[3,4,5]+free,0))
        for h in free:
            gs=fd['bank_gens'][h]
            A=np.stack([v[np.array(P66)-1].ravel() for _,v in gs]).T
            B=np.stack([v[np.array(Q66)-1].ravel() for _,v in gs]).T
            U=(N@A)&1;t=(N@p[h])&1
            r=_solve_gf2_vec(np.vstack([U,(L@B)&1]),np.r_[t,(L@q[h])&1])
            if r is None:r=_solve_gf2_vec(U,t)
            if r is None:break
            for i in np.flatnonzero(r):ed+=gs[i][0]
        else:
            yield apply_edits_to_words(w,k,ed)
def solve12(x,y,seed=169):
    X,fan,emit=prep(x,y)
    pp=solve_block_plane143(X[:,P66],fan,[10],seed=seed,tries=16,bw=48)
    if not pp:return
    p=_mapped_pairs(pp[0],[1<<c for c in P66])
    for sd in range(seed,seed+20):
        qq=solve_block_plane143(X[:,Q66],fan,[10],seed=sd,tries=14,bw=48)
        if not qq:continue
        q=_mapped_pairs(qq[0],[1<<c for c in Q66])
        orders=[list(o)+[15] for o in itertools.permutations([6,10,12,14]) if o.index(14)>0]
        order=min(orders,key=lambda o:sum(bool((ma|mb)&((1<<o[-2])|(1<<15))) for _,ma,mb,*_ in q))
        out=emit([p,q],[[3,5,7],order],sd)
        if out and out[1]['expected_one_way']<=173:
            out[1].update(engine='matched66_169',dt=[10,10],seed=sd)
            return *out,'trajectory'
if __name__=='__main__':
    w,fac,_=load_candidate_input(Z)
    dead=compute_givens_deadmask(w,fac['tree_edges'])
    for k in (12,14,10):
        for ww in itertools.chain([w],refit(w,dead,k)):
            x,y=pair(ww,k)
            X,fan,emit=prep(x,y)
            print(k,stats(X[1:,P66].reshape(91,96)),stats(X[1:,Q66].reshape(91,96)),flush=True)
            out=solve12(x,y)
            if out:
                print(k,out[1],flush=True)
                bench(f'matched_B{k}',x,y,out)
                break
