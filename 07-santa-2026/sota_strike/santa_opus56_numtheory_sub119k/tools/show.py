import sys, math
sys.path.insert(0,'tools')
from elf import *
P=load_puzzles(); F=load_progs(FRONT,P)
def fac(n):
    r=[];d=2
    while d*d<=n and d<200000:
        while n%d==0: r.append(d); n//=d
        d+=1
    if n>1: r.append(n)
    return '.'.join(map(str,r))
for k in sys.argv[1:]:
    p=P[k]; der,order=ssa(p,F[k]); T=set(p.targets)
    uses=collections.Counter() if False else {}
    for v,(op,a,b) in der.items():
        for x in {a,b}: uses[x]=uses.get(x,0)+1
    print('=====',k,'S',p.starts,'L',p.L,'2^%.1f'%math.log2(p.L),'targets',len(p.targets),'len',len(F[k]))
    for v in order:
        op,a,b=der[v]
        print('%s %18d = %d %s %d   uses %d   [%s]'%('T' if v in T else ' ',v,a,op,b,uses.get(v,0),fac(v)))
