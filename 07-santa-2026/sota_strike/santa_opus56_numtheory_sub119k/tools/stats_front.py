import sys, math, collections
sys.path.insert(0,'tools')
from elf import *
P=load_puzzles(); F=load_progs(FRONT,P)
bench=json.load(open('data/bench12.json'))
def triples(vals,L):
    S=set(vals); out=[]
    v=sorted(S)
    for i,a in enumerate(v):
        for b in v[i:]:
            if a+b in S: out.append((a,b,a+b,'+'))
            if a>1 and a*b in S: out.append((a,b,a*b,'*'))
    return out
hist=collections.Counter(); pcs=collections.Counter(); usesh=collections.Counter(); alt=collections.Counter(); ops=collections.Counter()
for k in bench:
    p=P[k]; der,order=ssa(p,F[k]); S=set(p.starts); T=set(p.targets); vals=list(S)+order
    tr=triples(vals,p.L); nd=collections.Counter()
    for a,b,c,o in tr:
        nd[c]+=1
        if a!=b: nd[a]+=1; nd[b]+=1
    ref=collections.Counter()
    for v,(o,a,b) in der.items():
        for x in {a,b}: ref[x]+=1
    def pc(x):
        r=dict(ref); dead=0; st=list({der[x][1],der[x][2]})
        while st:
            u=st.pop(); r[u]-=1
            if r[u]==0 and u not in S and u not in T:
                dead+=1; st+=list({der[u][1],der[u][2]})
        return dead
    pcv=[pc(x) for x in order]
    b=[math.log2(x) for x in order]
    print(k,'n',len(order),'tri',len(tr),'pc hist',sorted(collections.Counter(pcv).items()),'uses',sorted(collections.Counter(ref[x] for x in order).items())[:12])
    print('    bits hist', [sum(1 for y in b if lo<=y<lo+8) for lo in range(0,64,8)], 'nd', sorted(collections.Counter(nd[x] for x in order).items())[:8], 'ops',collections.Counter(der[x][0] for x in order))
