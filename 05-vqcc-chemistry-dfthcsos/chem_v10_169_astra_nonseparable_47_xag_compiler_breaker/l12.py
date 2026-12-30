# SPDX-License-Identifier: Apache-2.0
from joint import *
from deadcell_opt_166 import _gf2_rank
def stats(X,m=16,t=10):
    phi=[pack(r) for r in d._gf2_nullspace(X)]
    n=X.shape[1]//m
    F=[[dot(a,[(r>>(i*m))&((1<<m)-1) for i in range(n)]) for r in phi[:t]] for a in range(1<<n)]
    ps=[(s,a,b) for a in range(1,1<<n) for b in range(a+1,1<<n) if (a^b)>b for s in nullv(F[a]+F[b],m)]
    S={}
    for s,a,b in ps:
        insert(S,lift(s,a,m));insert(S,lift(s,b,m))
    return len(phi),len(ps),len(S)
if __name__=='__main__':
    w,fac,_=load_candidate_input(Z)
    dead=compute_givens_deadmask(w,fac['tree_edges'])
    for k in [10,12,14]:
        fd=data(w,dead,k)
        for group in [P66,Q66]:
            M=fd['X_m'][1:,group,:].reshape(91,96)
            dep=d._gf2_nullspace(M.T).T
            print(k,group,stats(M),[(i+1,len(gs)) for i,gs in enumerate(fd['bank_gens']) if gs and not dep[i].any()])
            print([(i+1,len(gs),_gf2_rank(np.stack([v[np.array(group)-1].ravel() for _,v in gs]))) for i,gs in enumerate(fd['bank_gens']) if gs])
