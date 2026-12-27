"""clos.py file.prog|front ids... : additive closure of the middle layer: triples, one-operation coverage near half size, spare derivations"""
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
    p=P[id]; der,order=ssa(p,prog); V=set(order)|set(p.starts); B=sorted(math.log2(t) for t in p.targets)[len(p.targets)*3//4]; top=2**(B*0.72)
    M=sorted(v for v in V if v<=top); Vs=V; big=[v for v in V if v>top]
    core=[v for v in M if 2**(B/2-4)<=v<=2**(B/2+2)]
    tri=sum(1 for i,a in enumerate(M) for b in M[:i+1] if a+b in Vs); pr=sum(1 for i,a in enumerate(M) for b in M[:i+1] if b>1 and a*b in Vs)
    s1=set()
    for i,a in enumerate(M):
        for b in M[:i+1]:
            s1.add(a+b); s1.add(a-b); 
            if b>1:
                s1.add(a*b)
                if a%b==0: s1.add(a//b)
    lo,hi=2**(B/2-1),2**(B/2)
    d1=sum(1 for v in s1 if lo<=v<hi)/(hi-lo)
    bt=sum(1 for i,a in enumerate(big) for b in big if a>b and a-b in Vs)
    # number of derivations per value inside V (sums and products)
    alt=collections.Counter()
    for v in order:
        if v>top: continue
        k=0
        for a in M:
            if a<v and v-a in Vs and v-a>=a: k+=1
            if a>v and a-v in Vs: k+=1
            if a>1 and v%a==0 and v//a in Vs and v//a>=a: k+=1
        alt[min(k,6)]+=1
    print(f"{id} n {len(order)} mids {len(M)} core {len(core)} big {len(big)} | sum triples {tri} ({tri/len(M)**2:.4f}) products {pr} | S1 density at B/2 {d1:.5f} per mid^2 {d1*(hi-lo)/len(M)**2:.4f} | big differences in V {bt} | derivations per mid {dict(sorted(alt.items()))}")
if sys.argv[1]=='front':
    F=load_progs(FRONT,P)
    for i in sys.argv[2:]: stat(i,F[i])
else:
    for id,pr in rd(sys.argv[1]):
        if len(sys.argv)<3 or id in sys.argv[2:]: stat(id,pr)
