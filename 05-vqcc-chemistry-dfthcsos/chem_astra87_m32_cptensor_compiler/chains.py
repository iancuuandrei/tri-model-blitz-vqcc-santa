# SPDX-License-Identifier: Apache-2.0
"""Connected 15-loader synthetic trials with an initially empty word register."""
from proof_lab import *
def chain(A,budget,s):
    H=(A+31)//32
    rng=random.Random(A*10000+budget*100+s)
    prev=[0]*A
    receipts=[]
    for k in range(15):
        active=128 if not k else s
        basis=H-7+26-5*(active==64)
        R=budget-basis
        controls=[(int(rng.randrange(5,11)),j) for j in range(5)]
        def gen():return packed(rng.randrange(s) for _ in range(5))
        hi=[gen() for _ in range(H)];lo=[gen() for _ in range(32)]
        u=[rng.randrange(1,1<<H) for _ in range(R)]
        v=[rng.randrange(1,1<<32) for _ in range(R)]
        w=[gen() for _ in range(R)]
        if k==0 and s==64:
            hi=[phys(x)^sum(int(h&m==m)<<i for m,i in zip((3,5,6,9,10),gauge_indices())) for h,x in enumerate(hi)]
            lo=list(map(phys,lo));w=list(map(phys,w))
        post=[]
        for a,x in enumerate(prev):
            h=a//32;l=apply_gates(a,controls)
            d=hi[h]^lo[l]
            for i,j,c in zip(u,v,w):
                if (i>>h)&(j>>l)&1:d^=c
            post.append(x^(d if active==128 else phys(d)))
        cfg=dict(s=active,basis=basis,gates=controls,L=31,u=u,v=v,w=list(map(word,w)),hi=list(map(word,hi)),lo=list(map(word,lo)))
        proof=prove(compile_cp(prev,post,cfg),prev,post)
        assert proof['ccx']==budget
        receipts.append(dict(k=k,basis=basis,R=R,**proof))
        prev=post
    return dict(A=A,s=s,budget=budget,pass_ccx=sum(r['ccx'] for r in receipts),receipts=receipts)
if __name__=='__main__':
    runs=[]
    for A in (1473,1346,1219):
        for s in (64,128):
            for budget in (135,149,170,183):
                runs.append(chain(A,budget,s))
                print(A,s,budget,peak(),flush=True)
                save('chain_proofs.json',dict(peak_bytes=peak(),pid=os.getpid(),chains=runs))
    batch()
