# SPDX-License-Identifier: Apache-2.0
"""Exact certificate for the binary polarized cross-term lower bound.
A hypothetical [21,12,6] code can be punctured and parity-extended to an
even [21,12,>=6]. MacWilliams and the even dual subcode's weight mod 4
rule out every integral distribution. No imported code tables.
"""
from fractions import Fraction as F
from math import comb as c
from itertools import product
def run():
    n=21
    inds=range(6,n+1,2)
    def K(i,k):
        return sum((-1)**j*c(i,j)*c(n-i,k-j)for j in range(k+1))
    w=len(inds)
    bound={1:1212,2:645,3:425,4:180,5:92,6:22,10:7}
    bnd=lambda i:1652+sum(a*K(i,k)for k,a in bound.items())
    # Sum A_i bnd(i) = 4096*(1652 + weighted sum of dual B).
    assert bnd(0)==7340032 and all(bnd(i)<=0 for i in inds)
    slack=bnd(0)//4096-1652
    assert slack==140
    cases=[]
    rows=[0,*bound]
    a=[[F(K(i,k))for i in inds]+[F(j==k)for j in rows]for k in rows]
    for j in range(w):
        p=next(i for i in range(j,w)if a[i][j])
        a[j],a[p]=a[p],a[j]
        b=a[j];b=[x/b[j]for x in b]
        a=[[x-row[j]*y for x,y in zip(row,b)]for row in a];a[j]=b
    num=0
    for tup in product(*(range(1+slack//x)for x in bound.values())):
        if sum(x*y for x,y in zip(tup,bound.values()))>slack:continue
        num+=1
        rhs=[4096*z-c(n,k)for k,z in zip(rows,[1,*tup])]
        vals=[sum(x*y for x,y in zip(r[w:],rhs))for r in a]
        if all(x.denominator==1 and x>=0 for x in vals):
            D=[F(c(n,k)+sum(K(i,k)*int(x) for i,x in zip(inds,vals)),4096) for k in range(22)]
            if not all(x.denominator==1 and x>=0 for x in D):continue
            D=list(map(int,D))
            assert sum(D)==512 and sum(D[::2])==256
            # q(v)=sum_{i<j} v_i v_j = wt(v)/2 mod 2 on even-weight v.
            # Thus |sum (-1)^q|^2 is 0 or |space| * |polar radical|.
            wsum=sum(D[::4])-sum(D[2::4])
            assert wsum*wsum not in {0,*(256*(1<<j) for j in range(9))}
            cases.append(dict(dual_5_6_10=[D[k]for k in (5,6,10)],quadratic_sum=wsum))
    assert num==90 and len(cases)==6
    return dict(binary_21_12_6=False,ever_possible_dual_tuples=num,integral_cases=cases,
        cross_term_lower=22)
if __name__=='__main__':print(run())
