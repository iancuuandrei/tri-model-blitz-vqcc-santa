# SPDX-License-Identifier: Apache-2.0
"""A tiny affine-form compiler, with one recorded gate per binary product."""
from inspect import signature
class Xor:
    def __init__(self,a,bits):self.a=a;self.bits=set(bits)
    def __xor__(self,b):
        if isinstance(b,int):
            assert b in (0,1)
            return Xor(self.a,self.bits^({-1} if b else set()))
        assert self.a is b.a
        return Xor(self.a,self.bits^b.bits)
    __rxor__=__xor__
    def __and__(self,b):
        assert self.a is b.a
        assert -1 not in self.bits|b.bits
        k=len(self.a['inputs'])+len(self.a['gates'])
        self.a['gates'].append(dict(left=sorted(self.bits),right=sorted(b.bits)))
        return Xor(self.a,[k])
def graph(fn):
    vs=list(signature(fn).parameters)
    a=dict(gates=[],inputs=vs)
    result=fn(*(Xor(a,[j]) for j in range(len(vs))))
    if isinstance(result,Xor):result=(result,)
    a['outputs']=[sorted(z.bits) for z in result]
    return a
def quadratic_forms(fn):
    # Recover the constant, first derivatives and mixed derivatives at zero.
    n=len(signature(fn).parameters)
    values=lambda i:fn(*[(i>>k)&1 for k in range(n)])
    v=values(0)
    out=[]
    for i,c in enumerate(v):
        terms=[[]] if c else []
        terms+=[[j] for j in range(n) if c^values(1<<j)[i]]
        for j in range(n):
            for k in range(j+1,n):
                if c^values(1<<j)[i]^values(1<<k)[i]^values((1<<j)|(1<<k))[i]:
                    terms.append([j,k])
        for a in range(1<<n):
            pred=sum(all((a>>j)&1 for j in term) for term in terms)&1
            assert pred==values(a)[i]
        out.append(terms)
    return out
