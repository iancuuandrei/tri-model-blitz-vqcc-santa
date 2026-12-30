# SPDX-License-Identifier: Apache-2.0
"""Adversarial full-row witness sets, subsequent carry and product traces.
For simplicity use the first inverse's *output* as independent variables.
This grants the replay access to the following row's input and ALL carries
at once (even though real pebbling is strictly more constrained)."""
from time_span import *
from itertools import combinations
def matrix(seed=22713,n=12288):
    M=(1<<n)-1;u=np.random.default_rng(seed).integers(0,1<<21,n)
    W=[pack((u>>j)&1) for j in range(21)]
    A,B,C,D=W[17:21]
    div=[M]+W[10:17]+[M,0]
    def adder(X,s):
        K=[0]
        for j in range(9):K.append(K[-1]^((K[-1]^div[j])&(K[-1]^X[j]^s)))
        return K[1:],[X[j]^div[j]^K[j] for j in range(10)]
    R=W[:10]
    V,U=adder(R,M^A)
    y,n1=adder(R[1:]+[A],B)
    z,n2=adder(n1[1:]+[B],C)
    w,n3=adder(n2[1:]+[C],D)
    ans=dict(N=n,seed=seed,inputs_sha256=digest(u.tobytes()),cases=[])
    for r in (0,1,2,3):
        v=W[:18+r]
        if r>=1:v+=y[1:]
        if r>=2:v+=z[1:]
        if r>=3:v+=w[1:]
        L=Lin(n,True)
        results={};spans=[]
        for d in range(4):
            for pind in combinations(range(len(v)),d):
                a=M
                for j in pind:a&=v[j]
                L.add(a,pind)
            spans.append(len(L.b))
            for i,a in enumerate(V):
                if i+1 in results:continue
                q=L.answer(a)
                if q is not None:results[i+1]=[d,q]
        print('rows',r,'columns',len(v),'ranks',spans,'degrees',[(a,q[0]) for a,q in results.items()],flush=True)
        ans['cases'].append(dict(rows=r,columns=len(v),ranks=spans,representations=results))
        assert check_rss()<475000000
    write('adjacent65',ans)
if __name__=='__main__':matrix()
