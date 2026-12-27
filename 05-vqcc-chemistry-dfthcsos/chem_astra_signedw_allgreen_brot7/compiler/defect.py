# SPDX-License-Identifier: Apache-2.0
"""A masked high-rank test on 3+8. The completion is checked before pricing any lift."""
from linear import *
from relation import data
from archive import dump
def geometry(w,dead,k,r=2,tries=5000,both=True):
    rows,_=data(k,w);N=(1<<152)-1
    F=[x&N for x in FREE]+[(x*sum(1<<(j*32)for j in range(5)))&N for x in (1<<u for u in range(32))]
    Fixed=[sum(((v>>i)&1)<<(j+1) for j,v in enumerate(rows[:-1]))for i in range(210) if i//7%6<2]
    K=perp(F+Fixed,152);rng=Random(31121+37*k+1231*r)
    H=[]
    for j in range(5):
        d=dead[:1216,k*5+j].copy()
        if k and both:d|=dead[:1216,k*5+j-5]
        H.append(list(map(int,np.flatnonzero(d))))
    order=sorted(range(5),key=lambda j:len(H[j]))
    report=dict(k=k,r=r,both=both,dimension=len(K),dead=list(map(len,H)),trials=tries,best=0)
    if any(len(h)<7*r for h in H):
        report.update(reason='too few coordinates for arbitrary all-bit completion');return report,None
    for it in range(tries):
        Z=[mul(rng.getrandbits(len(K)),K)for _ in range(r)]
        if len(span(Z))!=r:continue
        S={};total=0
        for j in order:
            cols=[]
            for a in H[j]:
                h,l=divmod(a,8);y=(1<<(l-1)) if l else 127
                cols.append(sum(((z>>h)&1)<<(7*s)for s,z in enumerate(Z))*y)
            S[j]=span(cols);total+=len(S[j])
            if len(S[j])!=7*r:break
        else:
            changed=w.copy()
            for j in order:
                for t in range(2,6):
                    bits0=(6*j+t)*7
                    rhs=0
                    for q,z in enumerate(Z):
                        y=mul(z>>1,rows)>>bits0
                        rhs^=(y&127)<<(7*q)
                    sol=solve(S[j],rhs)
                    for i in bits(sol):
                        a=H[j][i];idx=5*k+j
                        if not dead[a,idx]:idx-=5
                        assert dead[a,idx]
                        changed[a,idx]^=96 if t==5 else 1<<t
            new,_=data(k,changed)
            assert all(mul(z>>1,new)==0 for z in Z)
            rank=len(span(new[:-1]))
            report.update(best=total,attempt=it,rank=rank,defect=151-rank,changed=int((w!=changed).sum()))
            return report,(Z,changed)
        report['best']=max(total,report['best'])
    return report,None
def run(path,folder,tries):
    d=np.load(path);w=d['angle_words'];dead=deadmask(w,d['tree_edges'])
    root=Path(folder);root.mkdir(exist_ok=True)
    stats=[]
    for k in (11,7,5,1,0):
        for both in (True,False):
            for r in (2,3,1):
                rec,solution=geometry(w,dead,k,r,tries,both)
                stats.append(rec);print(rec,flush=True)
                if solution:
                    Z,c=solution
                    assert np.array_equal(deadmask(c,d['tree_edges']),dead)
                    assert not np.any((w!=c)&~dead)
        dump(root/'defects.json',stats)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]))