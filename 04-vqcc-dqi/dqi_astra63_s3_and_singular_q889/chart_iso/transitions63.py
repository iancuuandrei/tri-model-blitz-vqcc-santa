# SPDX-License-Identifier: Apache-2.0
"""Build 63C. Keep the recursive inputs in their current chart between steps.
Verify the composition and its inverse on every field basis column at generation time.
"""
from functools import cache
def freeze(mat):return tuple(map(tuple,mat))
def install(f,counts):
    from source_maps import inverse,transpose,mv
    @cache
    def transition(a,b):
        n=len(a)
        assert n==len(b) and all(len(r)==n for r in (*a,*b))
        def compose(u,v):
            cols=transpose(v)
            return tuple(tuple(mv(cols,row))for row in u)
        direct=compose(b,inverse(a))
        assert compose(direct,a)==b and compose(inverse(direct),b)==a
        counts['verified_chart_maps']+=1
        counts['verified_chart_basis_columns']+=2*n
        return direct
    def change(a,b):return transition(freeze(a),freeze(b))
    def entry(size,d,prior):
        target=f['chart'](size,d)
        if prior is None:return target
        old=f['chart'](size,prior) if prior>=0 else f['ev'](size)
        return change(old,target)
    f.update(change63=change,entry63=entry)
