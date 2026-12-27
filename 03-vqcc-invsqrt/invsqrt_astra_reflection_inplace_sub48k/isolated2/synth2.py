# SPDX-License-Identifier: Apache-2.0
from synth import *
def trytwo(kind,i):
    for p in range(max(2,i+2),9):
        choices=[i+2] if kind=='y' else range(1,7)
        for w in choices:
            rows,inputs=cases(kind,i,p,w)
            vals=dict(rows)
            if len(vals)!=len(rows):continue
            n=len(inputs)+1
            if len(inputs)>8:continue
            cols=[(1<<len(vals))-1]+[sum((v>>j&1)<<i for i,v in enumerate(vals)) for j in range(n-1)]
            y=sum(t<<i for i,t in enumerate(vals.values()))
            def affine(c,m):return reduce(xor,(v for j,v in enumerate(c) if m>>j&1),0)
            q=[(1<<a,1<<b) for a,b in itertools.combinations(range(1,n),2)]
            best=None
            for pair in itertools.combinations(q,2):
                C=cols+[affine(cols,a)&affine(cols,b) for a,b in pair]
                m=solve(makebasis(qterms(C)),y)
                if m is None:continue
                g,ops=factor(m,len(C))
                out=affine(C,g)
                for a,b in ops:out^=affine(C,a)&affine(C,b)
                assert out==y
                val=dict(inputs=inputs,linear=g,prep=pair,ops=ops,rows=len(vals),price=2+len(ops))
                if not best or val['price']<best['price']:best=val
            if best:return best
    return None
if __name__=='__main__':
    data=json.loads(Path('net.json').read_text())
    for name in ['y2','s2','r3','s3','y3']:
        net=trytwo(name[0],int(name[1]))
        data[name]=net
        print(name,net,flush=True)
    Path('net2.json').write_text(json.dumps(data,indent=2))
