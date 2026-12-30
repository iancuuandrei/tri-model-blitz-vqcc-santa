# SPDX-License-Identifier: Apache-2.0
"""Interleave adjacent full MAIN adjoints. Test all relative prefix cuts,
generously granting every other earlier carry for free when testing a sign."""
from time_span import *
from itertools import combinations
def vectors(x):
    one=(1<<len(x))-1
    bits=[pack((x>>j)&1) for j in range(19)]
    a,b=bits[17:19];d=[one]+bits[10:17]+[one,0];r0=bits[:10]
    def adder(r,s):
        u=[0]
        for j in range(9):u.append(u[-1]^((d[j]^u[-1])&(r[j]^s^u[-1])))
        return u,[d[j]^r[j]^u[j] for j in range(10)]
    A,r1=adder(r0,a)
    B,r2=adder(r1[1:]+[a],b)
    carry={'A'+str(j):A[j] for j in range(2,10)}
    carry.update({'B'+str(j):B[j] for j in range(2,10)})
    return one,d[1:8],r0,r1,r2,a,b,carry
def probe(x,maxdepth=9):
    one,q,r0,r1,r2,sa,sb,values=vectors(x)
    tests=0;free=[]
    for i in range(1,maxdepth+1):
        for j in [-1]+list(range(0,min(i,9)))+([9] if i==9 else []):
            base=r1[:i+1]+r0[i+1:]+[sa]
            if j>=0:base[1:2+j]=r2[:j+1]
            data=[one]+q+base+[sb]
            names=['A'+str(u) for u in range(2,min(i,8)+1)]+['B'+str(u) for u in range(2,min(j,8)+1)]
            for nm in names:
                if int(nm[-1])<=2:continue
                t=nm[0]+str(int(nm[-1])-1)
                # The tested variable and its direct anchor are excluded.
                # All other present carries are granted, including ones from
                # the opposite adder. Even this larger span can miss a repair.
                others=[v for v in names if v!=t and v!=nm]
                rows=data+[values[k] for k in others]
                l=Lin(len(x),False);tests+=1
                for m,w in enumerate(rows):
                    l.add(w)
                    for s in rows[1:m]:l.add(w&s)
                if l.answer(values[nm]) is not None:
                    free.append([i,j,nm,len(others)])
    return dict(n=len(x),key_digest=digest(x.tobytes()),tests=tests,hits=free)
if __name__=='__main__':
    test=np.random.default_rng(4031).choice(1<<19,size=2048,replace=False)
    t=probe(test)
    print(t['tests'],len(t['hits']),t['hits'][:12],flush=True)
    write('paircarry',t)
