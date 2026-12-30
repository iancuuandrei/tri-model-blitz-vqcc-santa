# SPDX-License-Identifier: Apache-2.0
"""Keep all 92 independent high functions live for L=6 or L=8.
Generate only two quadratic low functions at a time, then HMR and reuse.
Adapted from #80 BankBuilder and chains80. The optimizer is independent.
"""
from emit82 import *
class StaticLow(BankBuilder):
    def open_low(self,mons,vec,lo_anf):
        stage=0 if mons[0]==1 else 1
        self.limit=94
        assert all(not x&~sum(1<<k for k in [0]+sum(self.plan,[])) for x in lo_anf)
        super().open_low(self.plan[stage],vec,lo_anf)
def static_low(prev,post):
    n,j=prev.shape
    D,phys,g,E=relabel(prev,post,0,4,False,True)
    lo,hi,X,idx,fan,L=decompose(D,16,j)
    assert L in (6,8) and n==1473 and j==5
    basis_pairs=[[(1,3),(4,12)],[(2,8)]] if L==6 else [[(1,5),(2,3)],[(4,12),(8,10)]]
    plan=[[1,2,4,8,3,12],[10]] if L==6 else [[1,2,4,8,3,5],[12,10]]
    C={k:packed((np.arange(16)&k)==k) for k in sum(plan,[])}
    groups=[]
    for group in basis_pairs:
        pairs=[]
        for b,s in enumerate(fan):
            Z=(X>>b)&1
            def coeff(k):
                if k.bit_count()==1:return packed(Z[:,k])
                a=k&-k
                return packed(Z[:,k]^Z[:,a]^Z[:,k^a])
            for a,k in group:
                f,d=coeff(a),coeff(k)
                if f or d:pairs.append((s,C[a],C[k],f,d))
        groups.append(pairs)
    pairs=sum(groups,[])
    x,y=bilinear(lo,hi,pairs,j)
    cb=StaticLow(n,j,16,g,phys,0,0,82,True);cb.plan=plan
    # The parent assumes 4 and 7 low temporaries. Here each phase uses
    # at most 2, making all H-1 high functions permanent on the reachable set.
    cb.limit=99
    cb.compile(groups,x,y)
    assert cb.static and cb.ev==0 and cb.next<=128
    return cb.ops,dict(A=n,J=j,m=len(idx),L=L,H=len(g),low=cb.low_cost,high=cb.high_cost,
        writes=len(pairs),ccx=cb.cc,solver='static82',evictions=cb.ev,seed=82)
def emit_static(q,k):
    prev,post=q[:,5*k-5:5*k],q[:,5*k:5*k+5]
    key='static_'+hasharr(np.hstack((prev,post)))[:32]
    ops,s=static_low(prev,post)
    r=record(key,ops,prev,post,dict(s,k=k,m16=s['m'],L16=s['L'],use_gauge=True,post=hasharr(post),prev=hasharr(prev)))
    save('proof/'+key+'.json',r)
    print(k,s['m'],s['L'],s['solver'],r['ccx'],r['nq'],r['peak'],flush=True)
    return r
if __name__=='__main__':
    for name in sys.argv[1:]:
        q=np.load('tables/'+name+'.npz')['angle_words']
        r=emit_static(q,14);save('results/'+name+'_static.json',r)
    check()
