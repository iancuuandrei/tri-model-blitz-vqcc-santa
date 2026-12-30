# SPDX-License-Identifier: Apache-2.0
"""Row assignment for one signed parity expansion with clean carry replay."""
import sum35 as J
from env35 import *
import sumlogic as S
import random,itertools
def expand(k=11):
    coeff=J.schedule()
    digits={m:a for m,a in coeff.items() if m}
    constant=coeff[0]
    cols=[]
    for j in range(9):
        col=[(m,(v%4)//2)for m,v in digits.items()if v&1]
        d=k*(1+int(j==0))-len(col)
        assert d>=0,(j,d)
        if not d and (constant-sum(v for m,v in col))%2:
            i=next((i for i,(m,v)in enumerate(col)if digits[m] in (-1,1)),0)
            col[i]=(col[i][0],1-col[i][1])
        for m,b in col:digits[m]+=2*b
        digits={m:v//2 for m,v in digits.items()}
        used=(d-1)//2 if d else 0
        constant-=sum(b for m,b in col)+used
        if d:
            col.append((0,constant&1))
            if d%2==0:col.append((0,0))
            for i in range(used):col.extend([(-i-1,0),(-i-1,1)])
        cols.append(col)
        constant//=2
    return cols,(S.xors(m for m,v in digits.items()if v&1),constant&1)
def try_row(row):
    c=core.Tape(35);c.tag('A');c.reclaim(range(22,33))
    src=[j if m else ONE if b else None for j,(m,b) in enumerate(row)]
    target=list(range(10,20))
    if not NW.feasible(src[1:],target,src[0],2):return 100
    try:
        core.plus(c,src[1:],target,src[0])
        return c.toffolis_exp()+c.toffolis_exp(c.rev(c.ops))
    except (ValueError,TypeError,IndexError,AssertionError):return 100
@lru_cache(None)
def fee(flags):
    return try_row(tuple((int(f==2),int(f==1))for f in flags))
def cost(row):return fee(tuple(2 if m else b for m,b in row))
def rank(row):
    a=[m for m,b in row if m]
    return len(a)==S.rank(a)
def make_candidate(k,rng):
    cols,top=expand(k)
    rows=[[]for i in range(k)]
    for j,col in enumerate(cols):
        aux={m:rng.randrange(1,1<<14) for m,b in col if m<0}
        col=[(aux.get(m,m),b)for m,b in col]
        rng.shuffle(col)
        active=list(range(k))*(1+int(j==0))
        rng.shuffle(active)
        for mask,b in sorted(col,key=lambda z:not z[0]):
            i=next((i for i in active if rank(rows[i]+[(mask,b)])),None)
            if i is None:return
            active.remove(i);rows[i].append((mask,b))
    return rows,top
def search(limit=1100):
    rng=random.Random(384)
    best=9999
    for k in (11,12):
        try:expand(k)
        except AssertionError:continue
        for trial in range(limit):
            pair=make_candidate(k,rng)
            if not pair:continue
            rows,top=pair
            w=sum(map(cost,rows))
            if w<best and all(cost(row)<100 for row in rows):
                best=w;save('chain_rows.json',dict(rows=rows,top=top,costs=list(map(cost,rows))))
                print('lowest',k,trial,best,list(map(cost,rows)),flush=True)
def run_rows(c,T,aux,y):
    info=read(ROOT/'chain_rows.json')
    for row in info['rows']:
        src,undo=S.basis(c,T,[(m,b)for m,b in row if m])
        seq=iter(src)
        src=[next(seq) if m else ONE if b else None for m,b in row]
        core.plus(c,src[1:],y,src[0])
        undo()
    S.contribute(c,T,y[-1],info['top'])
def build():
    import compose
    J.run_rows=run_rows
    return compose.build('chain')
if __name__=='__main__':
    if not (ROOT/'chain_rows.json').exists() or 100 in read(ROOT/'chain_rows.json')['costs']:search(620)
    build()
