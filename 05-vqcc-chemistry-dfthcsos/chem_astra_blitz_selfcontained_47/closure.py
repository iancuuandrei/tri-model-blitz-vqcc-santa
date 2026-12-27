# SPDX-License-Identifier: Apache-2.0
from linear import *
def put_basis(q):
    # Build the entire reachable subspace of quadratic signs, taking
    # a triangular basis in the original coordinates and reversing it.
    early=[];terms=[];measure=[];live=[];S={}
    def append(v,g):
        add(S,v,1<<len(terms));terms.append(g)
    def admit(i):
        append(q[i],str(i))
        for j in live:append(q[i]&q[j],f'{i}.{j}')
        live.append(i)
    append(ALL,'~')
    for i in range(11):admit(i)
    pend=[i for i in q if i>=46]
    while pend:
        T=S.copy()
        for i in pend:
            result=add(T,q[i],1<<(5000+i))
            if result!=None:break
        else:return
        src=(result>>5000)^(1<<i)
        if src:
            for j in bits(src):q[i]^=q[j]
            early.append('l '+str(i)+' = '+' '.join(str(j) for j in bits(src)))
        f=result&((1<<5000)-1)
        measure.append('m '+str(i)+' = '+' '.join(terms[j] for j in bits(f)))
        pend.remove(i);admit(i)
    return early+measure[::-1],sum(len(l.split())-3 for l in early)

