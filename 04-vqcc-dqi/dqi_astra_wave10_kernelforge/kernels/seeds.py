# SPDX-License-Identifier: Apache-2.0
# Keep actual polynomial basis seeds. Check them against the field from scratch.
import json,sys,hashlib
from pathlib import Path
from itertools import product
here=Path(__file__).resolve().parent
seeds=here/'seeds'
seeds.mkdir(exist_ok=True)
def mul(x,y):
    r=0
    while y:
        if y&1:r^=x
        x<<=1;y>>=1
        if x&4096:x^=0x1053
    return r
def power(x,n):
    r=1
    while n:
        if n&1:r=mul(r,x)
        n>>=1;x=mul(x,x)
    return r
def dual(a,x):return sum(((a&mul(x,1<<i)).bit_count()&1)<<i for i in range(12))
def twist(t,x,y):
    u=power(mul(x,y),4094);v=power(mul(x,mul(y,y)),4094)
    return [(dual(a,x),dual(b,y),mul(c&4095,u)^(mul(c>>12,v)<<12)) for a,b,c in t]
def check(name,t,paired=False):
    for i,j in product(range(12),repeat=2):
        actual=0
        for a,b,c in t:
            if (a>>i)&(b>>j)&1:actual^=c
        w=mul(1<<i,1<<j)
        if paired:w|=mul(w,1<<j)<<12
        assert actual==w,(name,i,j,actual,w)
    data=''.join(f'{a} {b} {c}\n' for a,b,c in t).encode()
    (seeds/(name+'.dat')).write_bytes(data)
    print(name,len(t),hashlib.sha256(data).hexdigest())
def kara64():
    # Build a GF(64) product through five evaluations over GF(4).
    gf=[x for x in range(4096) if power(x,64)==x]
    u=next(x for x in gf if mul(x,x)==x^1)
    g=next(x for x in gf if power(x,4)!=x)
    base=[1,u,g,mul(g,u),mul(g,g),mul(mul(g,g),u)]
    h=next(x for x in range(4096) if power(x,64)==x^1)
    def table(base):
        t={0:0}
        for j,c in enumerate(base):t.update({x^c:w|1<<j for x,w in list(t.items())})
        assert len(t)==(1<<len(base))
        return t
    coords=table(base+[mul(c,h) for c in base])
    points=[0,1,u,1^u,None]
    def at(p,k):return [power(p,i) if p is not None else int(i==k-1) for i in range(k)]
    evs=[at(p,5) for p in points]
    M=[a+[int(i==j) for j in range(5)] for i,a in enumerate(evs)]
    for j in range(5):
        row=next(i for i in range(j,5) if M[i][j]);M[j],M[row]=M[row],M[j]
        inv=power(M[j][j],4094);M[j]=[mul(k,inv) for k in M[j]]
        for k in range(5):
            if k!=j:M[k]=[x^mul(M[k][j],y) for x,y in zip(M[k],M[j])]
    terms=[]
    for ix,r in enumerate([1^h,mul(h,h)^h,h]):
        for j,p in enumerate(points):
            vals=at(p,3)
            def eval_word(x):
                x=coords[x];x=[x&63,x>>6,(x&63)^(x>>6)][ix]
                val=0
                for bit in range(6):
                    if x>>bit&1:val^=mul(vals[bit//2],u if bit&1 else 1)
                return coords[val]
            a,b=[sum((eval_word(1<<i)>>d&1)<<i for i in range(12)) for d in (0,1)]
            y=0
            for k in range(5):y^=mul(power(g,k),M[k][5+j])
            z=mul(y,r)
            for x,w in ((a,mul(z,1^u)),(b,z),(a^b,mul(z,u))):terms.append((x,x,w))
    return terms
def main(ref):
    base=here.parent/'folded'
    wr=json.loads(next((base/'stack/fixed_input').rglob('minorcircuit_22187.json')).read_text())['terms']
    for i,(x,y) in enumerate([(1,1),(3,21),(123,2026)]):check('wr'+str(i),twist(wr,x,y),True)
    check('toom_base',json.loads((base/'tower_terms.json').read_text())['terms'])
    for p in sorted(ref.glob('a2_*.txt')):
        if '__' in p.name:continue
        txt=p.read_text().splitlines();assert txt[0]=='1 12 42'
        t=[tuple(int(z,16) for z in l.split()) for l in txt[1:]]
        i=int(p.stem[-2:])
        check(p.stem,twist(t,1 if not i else 5*i+2,1 if not i else 11*i+5))
    check('kara64',kara64())
if __name__=='__main__':main(Path(sys.argv[1]))