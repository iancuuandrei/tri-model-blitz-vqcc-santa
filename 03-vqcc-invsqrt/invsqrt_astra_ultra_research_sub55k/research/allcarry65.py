# SPDX-License-Identifier: Apache-2.0
"""Check all retained carry decompositions for a cheaper following lift bit."""
from support6 import *
from coal65 import bases
from lift_joint import rank
def loop():
    J,H,X,Y,c1=support()
    data=[];pp=bases();one=(1<<len(J))-1
    F=BASE/'scratch/allcarry65.txt'
    def ex(w,x):
        r=0
        for i,k in enumerate(w):
            if (x>>i)&1:r^=k
        assert x<1<<len(w)
        return r
    memo={}
    for line in F.read_text().splitlines():
        ind,p,q,k,l,a,b,c,d,aff0,v,g,m=map(int,line.split())
        mask,pos,cc,_=pp[(ind+2)//2]
        s=X[pos];V=[X[i]^(s if mask>>i&1 else 0)for i in cc]
        for j,t in [(p,q),(k,l),(a,b)]:V.append(ex(V,j)&ex(V,t))
        base=ex(V[:8]+[one],aff0)^V[8]^(ex(V,c)&ex(V,d))
        ens=ex(V,g)&ex(V,m)
        diff=ens^ex(V+[one],v)
        assert base^((s^(one if ind&1 else 0))&diff)==c1
        entry=dict(line=line,axis=mask,mux=pos);data.append(entry)
        # Compare maximal and three feature bases, also allowing the leading product.
        for n,E in [(5,[base,ens]),(4,[ens]),(3,[])]:
            W=V[6:]+E
            key=tuple(W)
            if key not in memo:
                B=X+[c1]+W
                r=rank([one]+B)
                f=list(eqns(len(J),B,H+[H[0]^H[1]]))
                ff=list(eqns(len(J),B+[H[1]],[H[0]]))
                memo[key]=dict(rank=r,solutions=f,after_high=ff)
            entry[n]=memo[key]
    hits=[(i,k,b[k])for i,b in enumerate(data) for k in (3,4,5)if b[k]['solutions'] or b[k]['after_high']]
    print(len(data),'representations',len(memo),'tested','hits',len(hits),str(hits[:1])[:220])
    write('allcarry65',dict(projected_networks=7935844,addresses=len(J),sets=252,hits=hits,results=data))
if __name__=='__main__':loop()
