# SPDX-License-Identifier: Apache-2.0
"""Exceptional three-spaces for distance two. Compute block restrictions of S intersect Sym^2(V)."""
from distance import *
def run():
    full=json.loads((root/'results/distance.json').read_text())
    xs,W,data=g.setup()
    us,ws,_=g.canonical()
    rows=[]
    for V in full['exceptional_inputs']:
        assert len(g.matrix(V))==3 and len(V)==len(set(V))==7
        mapv=g.matrix([g.symmetric(x) for x in xs])
        q=[g.reduce_by(mapv,g.symmetric(x))for x in V]
        assert len(g.matrix([v for v,_ in q]))==3
        ys=set()
        for mask in range(128):
            a,c=[g.xsum(p[j]for i,p in enumerate(q)if mask>>i&1)for j in (0,1)]
            if not a:ys.add(c)
        assert len(ys)==8
        dims=[];block=[]
        for i,u in enumerate(us):
            idx=[xs.index(v)for v in u if v in xs]
            assert len(idx)==6
            def coords(x):return sum(((x>>j)&1)<<k for k,j in enumerate(idx))
            proj={coords(v)for v in ys}
            slices={sum(((W[j]&m).bit_count()%2)<<k for k,j in enumerate(idx)) for m in range(4096)}
            assert len(slices)==8
            dims.append([len(proj),len(slices.intersection(proj))])
            if proj==slices:block.append(i)
        rows.append(dict(V=V,dims=dims,matching_blocks=block))
    print(rows)
    (root/'results/planes_check.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':run()
