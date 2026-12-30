# SPDX-License-Identifier: Apache-2.0
from distance import *
def check():
    full=json.loads((root/'results/distance.json').read_text())
    xs,W,data=g.setup()
    assert len(full['exceptional_inputs'])==2
    rows=[]
    for V in full['exceptional_inputs']:
        mapv=g.matrix([g.symmetric(x) for x in xs])
        q=[g.reduce_by(mapv,g.symmetric(x))for x in V]
        out=set()
        for mask in range(128):
            a,c=[g.xsum(p[j]for i,p in enumerate(q)if mask>>i&1)for j in (0,1)]
            if a or not c:continue
            columns=[g.xsum(x for j,x in enumerate(V) if (mask>>j)&(x>>i)&1) for i in range(12)]
            assert columns==[g.xsum(x for j,x in enumerate(xs)if(c>>j)&(x>>i)&1)for i in range(12)]
            out.add((c,len(g.matrix(columns))))
        assert len(out)==7
        rows.append(dict(input=V,intersection=sorted(out)))
    print(rows,flush=True)
    (root/'results/exceptions.json').write_text(json.dumps(rows,indent=2)+'\n')
    assert all(r==3 for t in rows for c,r in t['intersection'])
if __name__=='__main__':check()
