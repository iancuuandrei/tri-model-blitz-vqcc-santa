# SPDX-License-Identifier: Apache-2.0
"""Search feasible last-layer orders with a linear decoder and co-modified output."""
from half_search import lin,rref,rowrep,pack
from functools import cache
from itertools import combinations
def dataset(cost):
    import ast
    from pathlib import Path
    if cost==20:
        ns={}
        for node in ast.parse(Path('inverse20.py').read_text()).body:
            if isinstance(node,ast.Assign) and node.targets[0].id in ('NORM','LINEAR','LO','HI','CORRECTION'):
                exec(compile(ast.Module(body=[node],type_ignores=[]),'expr','exec'),ns)
        x,w,c,d=[pack(i) for i in range(4)]
        raw=[lin(x,2)]
        for a,b,v in ns['NORM']:
            if v&8:raw[0]^=lin(x,a)&lin(x,b)
        assert len(raw)==1
        g=list(ns['LO'])+[(a<<3,b<<3,v)for a,b,v in ns['HI']]
        base=x+w+raw
    else:
        import test_arithmetic
        from inverse19 import geometry
        x,w,c,d=[pack(i)for i in range(4)]
        _,_,r,_,rm,post,known,gg,_=geometry()
        raw=[lin(x[:3],u)&lin(x[3:],v) for u,v in r]
        if cost==19:
            base=x+[lin(raw,m)for m in rm[:4]]+w
            g=[(a,b,sum(((m&v).bit_count()%2)<<j for j,m in enumerate(post)))for a,b,v in gg]
        else:
            from inverse17 import GATES
            base=x+w+raw;g=GATES
    if cost!=20:c=[a^b for a,b in zip(c,d)]
    gates=[(lin(base,a),lin(base,b),m)for a,b,m in g]
    return x,w,c+d,gates

def search(cost):
    x,w,out,g=dataset(cost)
    n=len(g)
    @cache
    def state(s):
        live=w[:];y=out[:]
        for j,(a,b,m) in enumerate(g):
            if s>>j&1:
                live.extend((a,b))
                for k in range(6):
                    if m>>k&1:y[k]^=a&b
        return rref(live+y)
    levels={0:(9,[])}
    for mask in range(1,1<<n):
        pre=state(mask);opt=(100,[])
        for j,(a,b,m) in enumerate(g):
            if not (mask>>j)&1:continue
            rem=mask^(1<<j);post=state(rem)
            assert all(rowrep(v,[*pre,a&b]) is not None for v in post)
            C=rref([a,b])
            # A row version not in the control plane may be replaced in situ by its sum with the product.
            require=len(rref([*post,*C]))
            peak=max(len(pre),require)
            opt=min(opt,(max(peak,levels[rem][0]),[j]+levels[rem][1]))
        levels[mask]=opt
    mask=(1<<n)-1
    print(cost,levels[mask])
    print('initial coordinates',len(state(mask)))
    for j in levels[mask][1]:
        a,b,m=g[j];after=mask^(1<<j)
        pre=state(mask);post=state(after)
        print(j,len(pre),len(post),len(rref([*pre,*post])),[z for z in range(6)if rowrep(x[z],pre) and not rowrep(x[z],post)])
        mask=after
if __name__=='__main__':
    search(20)
    try:search(19);search(17)
    except ImportError:raise


