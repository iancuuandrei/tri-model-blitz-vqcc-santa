import sys, csv, json, math, collections
sys.path.insert(0,'tools')
from elf import *
P=load_puzzles(); F=load_progs(FRONT,P); C=load_progs(CLEAN,P)
def lf(n): return math.lgamma(n+1)/math.log(2)
def firstmoment(p, kap=0.6, reg=None):
    """smallest n with E[#value sets] >= 1 under the crude model: helper choices 2^kap*k^2 each / h!, each target hit prob 2^kap*n^2/L_eff"""
    T=[t for t in p.targets if t not in p.starts]; m=len(T); s=len(p.starts)
    bits=sum(math.log2(t) for t in T)
    for n in range(m, 4000):
        h=n-m; tot=0
        # each step has 2^kap * k^2 results with k = pool size (starts + earlier)
        tot=sum(kap+2*math.log2(min(k+s, reg or 10**9)) for k in range(1,n+1)) - lf(h) - bits
        if tot>=0: return n
rows=[]
for k,p in P.items():
    T=[t for t in p.targets if t not in p.starts]
    fam='tiny' if p.L<=20 else 'independent' if max(p.starts)>=100 else 'structured'
    n=len(F[k]); rows.append(dict(id=k,fam=fam,m=len(T),ns=len(p.starts),bL=math.log2(p.L),bits=sum(math.log2(t) for t in T),n=n,c=len(C[k]),peak=peak_live(p,F[k]),fm=firstmoment(p) if T else 0))
json.dump(rows,open('data/analysis2.json','w'))
print('family totals')
for fam in ('tiny','independent','structured'):
    g=[r for r in rows if r['fam']==fam]
    print('%-12s puzzles %4d  frontier %6d  clean %6d  gap %5d  bits/instr %.2f  ops/target %.2f  first-moment n %6d (%.3f of frontier)  at48 %d'%(fam,len(g),sum(r['n'] for r in g),sum(r['c'] for r in g),sum(r['c']-r['n'] for r in g),sum(r['bits'] for r in g)/max(1,sum(r['n'] for r in g)),sum(r['n'] for r in g)/sum(r['m'] for r in g),sum(r['fm'] for r in g),sum(r['fm'] for r in g)/sum(r['n'] for r in g),sum(r['peak']>=48 for r in g)))
print()
print('by family and bits(L)')
for fam in ('independent','structured'):
    for lo,hi in ((0,25),(25,32),(32,36),(36,41),(41,47),(47,51),(51,56),(56,58),(58,61)):
        g=[r for r in rows if r['fam']==fam and lo<=r['bL']<hi]
        if not g: continue
        print('%-12s L 2^%d-2^%d  puzzles %3d m %.1f  frontier %6d (%.1f avg)  clean-frontier %5d  fm %.1f avg ratio %.3f  bits/instr %.2f  ops/t %.2f at48 %d/%d'%(fam,lo,hi,len(g),sum(r['m'] for r in g)/len(g),sum(r['n'] for r in g),sum(r['n'] for r in g)/len(g),sum(r['c']-r['n'] for r in g),sum(r['fm'] for r in g)/len(g),sum(r['fm'] for r in g)/sum(r['n'] for r in g),sum(r['bits'] for r in g)/sum(r['n'] for r in g),sum(r['n'] for r in g)/sum(r['m'] for r in g),sum(r['peak']>=48 for r in g),len(g)))
import collections
print(sorted(collections.Counter(round(r['bL'],1) for r in rows if r['fam']!='tiny').items(), key=lambda x:-x[1])[:20])
