import safety,sys,glob,json
import wires
from functools import cache
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations
F=wires.GF2Field(12)
def load_terms():
    return json.load(open(glob.glob('clean/stack/fixed_input/runs/*return-payments/minorcircuit*json')[0]))['terms']
def pull(m,c):
    return sum(((x&m).bit_count()&1)<<j for j,x in enumerate(c))
def act(c,x):
    r=0
    for j,w in enumerate(c):
        if x>>j&1:r^=w
    return r
@cache
def scale(l,x):return pull(l,[F.mul(1<<j,x)for j in range(12)])
@cache
def orbit(l):return tuple(sorted(scale(l,F.pow(2,a))for a in range(0,4095,585)))
def rank(L):
    piv={}
    for x in L:
        while x:
            k=x.bit_length()-1
            if k not in piv:piv[k]=x;break
            x^=piv[k]
    return len(piv)
def pieces(T):
    D=defaultdict(list)
    for i,(l,r,w)in enumerate(T):D[orbit(l),orbit(r)].append(i)
    return list(sorted(D.values(),key=lambda g:(-len(g),g[0])))
def sqmask(r):
    return pull(r,[F.square(1<<i)for i in range(12)])
def mul2(a,b):
    u,v=a&4095,a>>12;x,y=b&4095,b>>12
    return F.mul(u,x)^F.mul(2048,F.mul(v,y))^((F.mul(u,x)^F.mul(u^v,x^y))<<12)
def sc(a,t):return F.mul(a&4095,t)^(F.mul(a>>12,t)<<12)
def rowdata():
    return [json.loads(l)['align'] for l in open('products.jsonl')if '"align":'in l]
if __name__=='__main__':
    T=load_terms()
    for I in pieces(T):
        a,b,c=zip(*(T[i]for i in I));m=[w&4095 for w in c];n=[w>>12 for w in c]
        print(I,rank(a),rank(b),rank(m),rank(n),rank(c),orbit(a[0])[0],orbit(b[0])[0],orbit(sqmask(b[0]))[0])
    x=json.load(open('clean/tower_terms.json'))['terms']
    for I in pieces(x):
        a,b,c=zip(*(x[i]for i in I))
        print('mul12',I,rank(a),rank(b),rank(c),orbit(a[0])[0],orbit(b[0])[0])

