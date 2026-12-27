"""cstat.py file.prog|front ids... : structure of programs (size classes, users, private cones, shapes of the targets)"""
import sys,json,math,collections; sys.path.insert(0,'tools')
from elf import *
P=load_puzzles(PUZ)
def rd(path):
    L=open(path).read().split('\n'); i=0
    while i<len(L):
        if L[i][:2] in('J ','R '):
            h=L[i].split(); n=int(h[-1]); yield h[1],[[a[0],int(a[1]),int(a[2]),int(a[3])] for a in (l.split() for l in L[i+1:i+1+n])]; i+=1+n
        else: i+=1
def stat(id,prog):
    p=P[id]; der,order=ssa(p,prog); T=set(p.targets); B=sorted(math.log2(t) for t in p.targets)[len(p.targets)*3//4]; top=2**(B*0.72)
    rc=collections.Counter()
    for v in order:
        o,a,b=der[v]; rc[a]+=1
        if a!=b: rc[b]+=1
    big=[v for v in order if v>top]; mid=[v for v in order if v<=top]
    def cone(x):
        c=collections.Counter(); F=[x]; i=0
        while i<len(F):
            o,a,b=der[F[i]]; i+=1
            for u in {a,b}:
                if u in der and u not in T:
                    c[u]+=1
                    if c[u]==rc[u]: F.append(u)
        return len(F)
    f=collections.Counter(cone(x) for x in T if x in der)
    # shape: number of big values on the path of a target that only it uses, and terms
    sh=collections.Counter()
    for x in T:
        if x not in der or x<=top: sh['small']+=1; continue
        o,a,b=der[x]; k=lambda u:'P' if u in der and der[u][0]=='*' and u>top else 'T' if u in T else 'I' if u>top else 'm'
        sh[o+''.join(sorted(k(a)+k(b)))]+=1
    sz=[0]*8
    for v in order: sz[min(7,int(8*math.log2(v)/B)) if v>1 else 0]+=1
    rcm=collections.Counter(min(6,rc[v]) for v in mid)
    ops=collections.Counter((der[v][0], 'B' if v>top else 'm') for v in order)
    print(f"{id} n {len(order)} big {len(big)} mid {len(mid)} sizes {sz} cones {dict(sorted(f.items()))} users {dict(sorted(rcm.items()))} ops {dict(ops)} shapes {dict(sh.most_common(7))}")
if sys.argv[1]=='front':
    F=load_progs(FRONT,P)
    for i in sys.argv[2:]: stat(i,F[i])
else:
    for id,pr in rd(sys.argv[1]):
        if len(sys.argv)<3 or id in sys.argv[2:]: stat(id,pr)
