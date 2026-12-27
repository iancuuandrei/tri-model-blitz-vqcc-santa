"""Evaluate the complete degree <=2 common-control space on reachable inputs."""
from pathlib import Path
import numpy as np, itertools, io, zipfile,json
from tables import vec,span,null,bits,xor
def pack_product(x,y):
    # Coordinates are address constant, address bits, data bits. Drop the
    # address-only part. Replace squares z_i*z_i by z_i.
    cross=[(a,b) for a,b in itertools.combinations(range(30),2)]
    out=0
    for i in bits(x):
        for j in bits(y):
            a,b=sorted((i,j))
            if b<12:continue
            if a==0 or a==b:t=b-12
            elif a<12:t=30+(b-12)*11+(a-1)
            else:t=360+cross.index((a-12,b-12))
            out^=1<<t
    return out
def analyse(words):
    n=len(words);base=[(1<<n)-1]+[vec(np.arange(n)>>i&1) for i in range(11)]
    left=[0]*30;rows=[]
    for k in range(15):
        right=[vec((a>>j)&1) for a in words[:,k*5:k*5+5].T for j in range(6)]
        d=[x^y for x,y in zip(left,right)]
        matrix=d+[x&y for x in d for y in base[1:]]
        matrix+=[(left[i]&left[j])^(right[i]&right[j]) for i,j in itertools.combinations(range(30),2)]
        ker=null(matrix)
        prev=null(base+left);nxt=null(base+right)
        prods=[pack_product(x,y) for x in prev for y in nxt]
        assert all(xor(matrix[i] for i in bits(s))==0 for s in prods)
        r=len(span(prods))
        rows.append(dict(k=k,columns=len(matrix),linear_invariants=len(null(d)),quadratic_kernel=len(ker),
                       incoming_affine_checks=len(prev),outgoing_affine_checks=len(nxt),
                       products_of_endpoint_checks=r,unexplained=len(ker)-r))
        left=right
    return rows
res={}
for k in ('release','b63'):
    with zipfile.ZipFile(k+'/best.zip') as z,np.load(io.BytesIO(z.read('submission.npz'))) as t:
        res[k]=analyse(t['angle_words'])
for k in ('submission_v3.npz','submission_28_63_24_j5_rank426.npz'):
    with np.load(Path('inputs')/k) as t:res[k]=analyse(t['angle_words'])
for k,rows in res.items():print(k,[(r['quadratic_kernel'],r['unexplained']) for r in rows],flush=True)
Path('logs/wordspace.json').write_text(json.dumps(res,indent=2))

