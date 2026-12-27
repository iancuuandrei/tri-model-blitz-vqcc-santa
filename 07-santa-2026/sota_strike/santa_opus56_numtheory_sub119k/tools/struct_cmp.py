import sys; sys.path.insert(0,'tools')
from elf import *
from collections import Counter
P=load_puzzles(PUZ); F=load_progs(FRONT,P); C=load_progs(CLEAN,P)
def rd(path):
    L=open(path).read().split('\n'); i=0; o={}
    while i<len(L):
        if L[i].startswith('R '):
            f=L[i].split(); n=int(f[-1]); o[f[1]]=[[a[0],int(a[1]),int(a[2]),int(a[3])] for a in (l.split() for l in L[i+1:i+1+n])]; i+=1+n
        else: i+=1
    return o
M=rd(sys.argv[1])
def stat(p,prog):
    der,order=ssa(p,prog); T=set(p.targets); S=set(p.starts); use=Counter()
    for v,(o,a,b) in der.items(): use[a]+=1; use[b]+=(b!=a)
    ops=Counter(o for o,a,b in der.values()); n=len(der); bits=[v.bit_length() for v in der]; big=max(t.bit_length() for t in T)
    # private cone size of every target : values reachable only through it
    users={}
    for v,(o,a,b) in der.items():
        for z in {a,b}: users.setdefault(z,set()).add(v)
    cone=[]
    for t in T:
        dead={t}; ch=True; o2=[v for v in reversed(order)]
        for v in o2:
            if v in dead or v in T or v in S: continue
            u=users.get(v,set())
            if u and u<=dead: dead.add(v)
        cone.append(len(dead))
    q=[sum(1 for b in bits if lo<=b<lo+big/5) for lo in [0,big/5,2*big/5,3*big/5,4*big/5]]
    mulb=[ (min(a.bit_length(),b.bit_length())) for v,(o,a,b) in der.items() if o=='*']
    return f"n {n} cones sum {sum(cone)} avg {sum(cone)/len(cone):.2f} hist {sorted(Counter(cone).items())} shared {n-sum(cone)} | size fifths {q} | ops {dict(ops)} | uses1 {sum(1 for v in der if use[v]==1)} 2 {sum(1 for v in der if use[v]==2)} 3+ {sum(1 for v in der if use[v]>2)} | mul min-operand bits med {sorted(mulb)[len(mulb)//2]}"
for k in M:
    print(k,len(P[k].targets),'targets'); print('  front',stat(P[k],F[k])); print('  mine ',stat(P[k],M[k])); print('  clean',stat(P[k],C[k]))
