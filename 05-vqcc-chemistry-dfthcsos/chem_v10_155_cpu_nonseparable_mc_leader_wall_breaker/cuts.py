# SPDX-License-Identifier: Apache-2.0
from math155 import *
from collections import Counter
def shear_scan(k,A):
    # Any nonzero direction v pairs the 16 low points. The fibre x=0
    # containing the origin fixes one orientation, leaving 2^7 choices.
    y=target(k,A)[:A//16*16].reshape(-1,16).tolist()
    count=Counter();rbest=999;best=None
    for v in range(1,16):
        sides=[i for i in range(16) if i<(i^v)]
        u=[sum((r[a]^r[sides[0]])<<(30*(i-1)) for i,a in enumerate(sides) if i) for r in y]
        w=[sum((r[a^v]^r[v])<<(30*(i-1)) for i,a in enumerate(sides) if i) for r in y]
        # Constant row differences u_i XOR w_i survive swapping both low columns.
        difference=[a^b for a,b in zip(u,w)]
        for switch in range(128):
            mask=sum(((1<<30)-1)<<(30*i) for i in each(switch))
            a0=u[0]^(difference[0]&mask)
            rk=rank(difference+[a^(z&mask)^a0 for a,z in zip(u[1:],difference[1:])])
            count[rk]+=1
            if rk<rbest:rbest=rk;best=[v,switch]
    return dict(rank_histogram=count,best=best,minimum=rbest)
def separate(k,A):
    n=A//16*16
    addr=np.arange(n)
    x,y=endpoints(k,A)
    z=target(k,A)[:n]
    fixed=[(1<<n)-1]+[pack(addr>>i&1) for i in range(11)]+[pack(((x[:n,i]>>5)^(x[:n,i]>>6))&1) for i in range(5)]
    # For p=1..15, one high parity of bits 0..3, three low coordinate wires.
    spaces={}
    for p in range(1,16):
        j=next(each(p))
        reduced=[v for v in range(16) if v>>j&1==0]
        low=addr&~(1<<j)&15
        bit=np.array([(int(i)&p).bit_count()%2 for i in addr])
        bank=(addr&~15)+(bit<<j)
        pairs=np.array([v^(((v&p).bit_count()&1)<<j) for v in reduced])
        for shift in (0,15):
            columns=[]
            for w in pairs[1:]:
                v=((z[bank^int(w)]^z[bank])>>shift)&32767
                columns.extend(pack((v>>t)&1) for t in range(15))
            # Included nonlinear low terms in the actual pool cost.
            pool=columns+[pack((low&v)==v) for v in reduced if v.bit_count()>1]
            rr=rank([(1<<n)-1]+columns)-1
            spaces[p,shift]=pool,(rr+1)//2,rr
    scores=Counter();mincase=None
    for a,b in itertools.permutations(range(1,16),2):
        X,c,r=spaces[a,0];Y,d,s=spaces[b,15]
        initial=rank(fixed)
        h=rank(fixed+X+Y)-initial
        writes=c+d
        scores[h+writes]+=1
        row=[h+writes,h,writes,a,b,r,s]
        if mincase is None or row<mincase:mincase=row
    return dict(histogram=scores,mincase=mincase,fields='total pool writes first_parity second_parity rank1 rank2')
if __name__=='__main__':
    r={}
    for A in [1473,1408]:
        r[A]={'halves':separate(1,A),'shears':{}}
        print(A,r[A],flush=True)
        for k in (1,2,3,6,9,11,13):
            r[A]['shears'][k]=shear_scan(k,A)
            print(k,r[A]['shears'][k],flush=True)
    save('cuts.json',r)

