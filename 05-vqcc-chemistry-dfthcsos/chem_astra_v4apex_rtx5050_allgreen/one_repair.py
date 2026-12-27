# SPDX-License-Identifier: Apache-2.0
"""One-body coordinate and within-loader pair moves preserving the selected parities."""
import itertools
from readback import np, dm
from scipy.optimize import linear_sum_assignment
from column_prune import N, STEP, parity

def assignments(H,rows):
    ev,vec=np.linalg.eigh(H)
    i,j=linear_sum_assignment(-np.abs(rows@vec))
    vals=np.empty_like(ev)
    vals[i]=ev[j]
    return (rows.T*vals)@rows-H,vals

def local_steps():
    d=[]
    for i in range(5):
        for v in (-4,-3,-2,-1,1,2,3,4):
            a=np.zeros(5,int); a[i]=v
            d.append(a)
    for i,j in itertools.combinations(range(5),2):
        for v,w in itertools.product((-2,-1,1,2),repeat=2):
            a=np.zeros(5,int); a[i]=v; a[j]=w
            d.append(a)
    return np.array(d)
def repair(H,q,edges,parts,rounds=5):
    q=q.copy()
    rows=dm.reconstruct_u_vectors(q.astype(float)/64,edges)
    err,vals=assignments(H,rows)
    cost=np.vdot(err,err)
    masks={p["j"]:p["P"] for p in parts}
    moves=local_steps()
    rng=np.random.default_rng(6005)
    for it in range(rounds):
        start=cost
        for i in rng.permutation(N):
            row=q[i]
            x=(row.astype(int)+64)%128-64
            choices=[]
            for j in range(15):
                sl=slice(5*j,5*j+5)
                p=x[sl]+moves
                c=(p[((p>=-32)&(p<=31)).all(1)]%128).astype("u1")
                if j in masks:
                    P=masks[j]
                    c=c[parity(c,P)==parity(row[None,sl],P)[0]]
                elif it==0:
                    c=c[(np.abs((c.astype(int)-x[sl]+64)%128-64).sum(1)<=2)]
                new=np.broadcast_to(row,(len(c),75)).copy()
                new[:,sl]=c
                choices.append(new)
            trials=np.vstack(choices)
            cand=dm.reconstruct_u_vectors(trials.astype(float)/64,edges)
            v=rows[i]
            a=vals[i]
            delta=2*a*(((cand@err)*cand).sum(1)-v@err@v+a*(1.-(cand@v)**2))
            if delta.min()>=-1.e-12: continue
            for j in np.argsort(delta)[:4]:
                if delta[j]>=-1.e-12: break
                old=rows[i].copy()
                rows[i]=cand[j]
                E,val=assignments(H,rows)
                f=np.vdot(E,E)
                if f<cost-1.e-12:
                    cost,err,vals=f,E,val
                    q[i]=trials[j]
                    break
                rows[i]=old
        if start-cost<5.e-11 or cost<.018**2: break
    return q,float(np.sqrt(cost)*1000)
