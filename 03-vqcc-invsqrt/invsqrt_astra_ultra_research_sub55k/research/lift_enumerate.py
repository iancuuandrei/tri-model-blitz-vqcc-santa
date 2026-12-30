# SPDX-License-Identifier: Apache-2.0
"""Search the three-product lift cleanup by degree and cofactor restrictions."""
from lift_phase import *
def dataset(h):
    s,idx,k,hidden,y=lift_vars(h)
    X=[s[j] for j in [0,1,4,5,6,7,8,9,11]]
    z=sum(c<<i for i,c in enumerate(X))
    vals,at,rev=np.unique(z,return_index=True,return_inverse=True)
    for v in y:assert np.all(v[at][rev]==v)
    return vals,[t[at] for t in X],[t[at] for t in y]
def degrees(B,degree,one):
    cols=[one]
    for j in range(1,degree+1):
        for sub in combinations(B,j):
            x=one
            for y in sub:x&=y
            cols.append(x)
    return cols
def filter1():
    vals,x,targets=dataset(variant(6))
    one=(1<<len(vals))-1;s=list(map(pack,x))
    C=degrees(s,4,one)
    A=[0]
    for v in s:A.extend([c^v for c in A])
    Y=pack(targets[1])
    test=[]
    f=BASE/'scratch/lift9.txt'
    f.write_text(''.join(f'{j} {r1} {r2}\n' for j,r1,r2 in zip(vals,targets[1],targets[2])),encoding='ascii')
    for j,m in enumerate(A):
        if j==0:continue
        if all(solve([q&v for q in C],Y&v) is not None for v in (m,m^one)):test.append(j)
    print(len(test),test[:50])
    t=set(test);pairs=[(i,j)for i,j in combinations(test,2) if i^j in t and i^j>j]
    print('pairs',len(pairs))
    write('lift9',dict(keys=vals.tolist(),y1=targets[1].tolist(),y2=targets[2].tolist(),prepass=test,first_gates=len(pairs)))
if __name__=='__main__':filter1()
